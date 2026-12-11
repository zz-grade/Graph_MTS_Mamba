"""The same group memory and embedding residual for three sequence tasks."""
import torch
from torch import nn
from torch.nn import functional as F


class RelationMemory(nn.Module):
    """Inputs have shape [batch,time,variable]; groups use zero-based variable IDs."""

    def __init__(self, native, groups, task):
        super().__init__()
        if task not in ('classify', 'forecast', 'impute'):
            raise ValueError(f'Unknown task {task!r}')
        self.task = task
        self.native = native
        conv = native.embedding.value_embedding.tokenConv
        if (conv.padding != 'same' or conv.padding_mode != 'replicate' or conv.groups != 1
                or conv.stride != (1,) or conv.dilation != (1,) or conv.bias is not None):
            raise ValueError('Expected the 271 stride-one, bias-free replicate/same input convolution')
        groups = tuple(tuple(g) for g in groups)
        self.groups = groups
        if any(len(set(g)) != len(g) or len(g) < 2 for g in groups):
            raise ValueError('Each relation group needs at least two distinct variables')
        ids = sorted({i for g in groups for i in g})
        if ids and (ids[0] < 0 or ids[-1] >= conv.in_channels):
            raise ValueError('Variable outside the input channels')
        self.owners = [(i, [j for j, g in enumerate(groups) if i in g]) for i in ids]
        self.register_buffer('ids', torch.tensor(ids, device=conv.weight.device, dtype=torch.long))
        if not ids:
            return
        width = conv.out_channels
        membership = conv.weight.new_tensor([[i in g for i in ids] for g in groups])
        self.register_buffer('membership', membership)
        opts = dict(device=conv.weight.device, dtype=conv.weight.dtype)
        self.node = nn.Linear(width, 16, bias=False, **opts)
        # Three variable fields and one group-retention field. The parent's unused
        # feedback field has no role in the no-feedback equations.
        self.fields = nn.Linear(16, 4 * 32, bias=False, **opts)
        self.evidence = nn.Linear(32, 8, bias=False, **opts)
        self.query = nn.Linear(32, 8, bias=False, **opts)
        self.demand = nn.Linear(width, 8, bias=False, **opts)
        self.revision = nn.Linear(8, 32, bias=False, **opts)
        self.gain = nn.Linear(8, 1, **opts)
        self.ports = nn.ModuleDict({str(i): nn.Linear(32 * len(slots), width, bias=False, **opts)
                                    for i, slots in self.owners})
        self.time_read = nn.Linear(width, width, bias=False, **opts)
        self.graph_read = nn.Linear(width, width, bias=False, **opts)
        for layer in (self.demand, self.revision, self.gain, self.graph_read):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.gain.bias)

    def get_extra_state(self):
        return dict(version=1, task=self.task, groups=self.groups)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError('Checkpoint task or ordered group manifest differs from this model')

    def _inputs(self, x, valid, observed):
        if x.ndim != 3 or not x.is_floating_point() or not x.size(1):
            raise ValueError('Expected floating [B,T,V] with at least one time step')
        if valid is None:
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if valid.shape != x.shape[:2]:
            raise ValueError('valid must have shape [B,T]')
        valid = valid.bool()
        if observed is None:
            if self.task == 'impute':
                raise ValueError('Imputation requires observed[B,T,V], True for visible values')
            visible = valid.unsqueeze(-1) & x.isfinite()
        else:
            if observed.shape != x.shape or observed.dtype != torch.bool:
                raise ValueError('observed must be a boolean tensor with shape [B,T,V]')
            visible = observed & valid.unsqueeze(-1) & x.isfinite()
        return torch.where(visible, x, 0.), valid, visible

    def _signals(self, x, valid, visible, conv):
        raw = x.index_select(-1, self.ids).transpose(1, 2)
        visible = visible.index_select(-1, self.ids)
        kernels = conv.weight.index_select(1, self.ids)
        weights = torch.einsum('ed,dvk->vek', self.node.weight, kernels)
        encoded = F.conv1d(F.pad(raw, (weights.size(-1)-1, 0), mode='replicate'),
                           weights.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        encoded = encoded.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
        values, keys, rates, retention = self.fields(F.layer_norm(encoded, (16,))).chunk(4, -1)
        # Reproduce the native value convolution on a prefix ending at t.
        left = conv._reversed_padding_repeated_twice[0]
        idx = torch.arange(kernels.size(-1), device=x.device).clamp_max(left)
        prefix = F.pad(raw, (left, 0), mode='replicate').unfold(-1, left+1, 1)
        query_kernels = torch.einsum('jd,dvk->vjk', self.demand.weight, kernels)
        member_query = torch.einsum('bvtk,vjk->btvj', prefix.index_select(-1, idx), query_kernels)
        def group_sum(tensor):
            return torch.einsum('b...vc,gv->b...gc', tensor, self.membership)
        current_mask = visible[..., None].to(x.dtype)
        present_count = group_sum(current_mask)
        query = group_sum(member_query * current_mask) / present_count.clamp_min(1)
        keep = (group_sum(retention * current_mask) / present_count.clamp_min(1)).sigmoid()
        values, keys, rates = values.tanh(), keys.tanh(), rates.sigmoid()
        last = torch.zeros_like(values[:, 0])
        seen = torch.zeros_like(visible[:, 0, :, None])
        history = torch.zeros_like(keep[:, 0])
        outputs = []
        for t in range(x.size(1)):
            available = visible[:, t, :, None]
            key = keys[:, t] * available
            pairs = group_sum(seen.to(x.dtype)) * present_count[:, t]
            pairs = pairs - group_sum((seen & available).to(x.dtype))
            observation = (group_sum(last) * group_sum(key) - group_sum(last * key)) / pairs.clamp_min(1)
            # Fully observed cold start matches 271: the native query may open
            # the writer at t=0 even though every past member state is zero.
            can_write = (pairs > 0) | (present_count[:, t] >= 2)
            rho = torch.where(can_write, keep[:, t], 1.)
            carry = rho * history
            current = (1-rho) * observation
            evidence = self.evidence(F.rms_norm(current, (32,), eps=1e-5))
            response = self.query(F.rms_norm(carry + current, (32,), eps=1e-5)).tanh()
            joint = (evidence + response + evidence * response + query[:, t]).tanh()
            write = current + (1-rho) * self.revision(joint)
            history = carry + write
            factor = 2 * self.gain(joint).sigmoid()
            read = F.layer_norm(history + (factor-1) * carry, (32,))
            outputs.append(read * valid[:, t, None, None])
            last = torch.where(available, rates[:, t]*last + (1-rates[:, t])*values[:, t], last)
            seen = seen | available
        return torch.stack(outputs, 1)

    def tokens(self, x, valid=None, *, observed=None):
        x, valid, visible = self._inputs(x, valid, observed)
        emb = self.native.embedding
        if not self.owners:
            return emb(x)
        conv = emb.value_embedding.tokenConv
        states = self._signals(x, valid, visible, conv)
        value = emb.value_embedding(x)
        padded = F.pad(x.transpose(1, 2), conv._reversed_padding_repeated_twice, mode='replicate')
        for i, slots in self.owners:
            temporal = F.conv1d(padded[:, i:i+1], conv.weight[:, i:i+1]).transpose(1, 2)
            base = self.time_read(temporal)
            graph = self.ports[str(i)](states[:, :, slots].flatten(2))
            value = value + (F.silu(base + self.graph_read(graph)) - F.silu(base))
        return emb.dropout(value + emb.position_embedding(x))

    def forward(self, x, valid=None, *, observed=None):
        z = self.native.seq(self.tokens(x, valid, observed=observed))
        if self.task == 'classify':
            votes = self.native.pool(z) * self.native.readout(z)
            return (votes if valid is None else votes * valid.bool().unsqueeze(-1)).sum(1)
        y = self.native.out(z)
        if self.task == 'forecast':
            return self.native.time(y.transpose(1, 2)).transpose(1, 2)
        return y
