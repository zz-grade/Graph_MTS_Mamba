"""271-76 base: original graph writeback and direct supervision of the same SSM.

Inputs are [B,T,V]. Wrap an existing 271-compatible backbone, with no
dependency on a run folder, dataset, saved checkpoint or specific SSM type.
"""
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

D = 128
R = 32


def prefix(keep, drive):
    """Inclusive zero-initialized recurrence s[t] = keep[t] * s[t-1] + drive[t]."""
    a, b, step = keep, drive, 1
    while step < b.size(1):
        b = torch.cat((b[:, :step], b[:, step:] + a[:, step:] * b[:, :-step]), 1)
        if 2 * step < b.size(1):
            a = torch.cat((a[:, :step], a[:, step:] * a[:, :-step]), 1)
        step *= 2
    return b


def relations(v, k, a, b, m):
    past = F.pad(prefix(a, (1 - a) * v)[:, :-1], (0, 0, 1, 0))
    size = m.sum(1)
    # Sum over ordered pairs i != j without allocating a quadratic edge tensor.
    joint = (F.linear(past, m) * F.linear(k, m) - F.linear(past * k, m)) / (size * (size - 1))
    return prefix(b, (1 - b) * joint)


class Graph(nn.Module):
    def __init__(self, members, ids, node):
        super().__init__()
        self.register_buffer("ids", torch.tensor(ids))
        self.register_buffer("incidence", torch.tensor([[float(i in g) for i in ids] for g in members]))
        self.node_weight = node.weight
        self.fields = nn.Linear(16, 5 * R, bias=False)

    def forward(self, x, valid, conv):
        batch, t = x.shape[:2]
        mask = valid[:, :, None, None]
        raw = (x * valid.unsqueeze(-1)).index_select(-1, self.ids).transpose(1, 2)
        # This is a live slice: gradients reach the original input convolution.
        kernel = conv.weight.index_select(1, self.ids)
        weights = torch.einsum("cd,dvk->vck", self.node_weight, kernel)
        value = F.conv1d(F.pad(raw, (weights.size(-1) - 1, 0), mode="replicate"),
                         weights.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        value = value.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
        v, k, a, _, b = self.fields(F.layer_norm(value, (16,))).chunk(5, -1)
        m = self.incidence
        b = torch.einsum("btvc,gv->btgc", b, m / m.sum(1, keepdim=True)).sigmoid()

        def pack(z):
            return z.permute(0, 3, 1, 2).reshape(batch * R, t, -1).contiguous()

        r = relations(pack(v.tanh()), pack(k.tanh()), pack(1 - mask * (1 - a.sigmoid())),
                      pack(1 - mask * (1 - b)), m)
        r = r.reshape(batch, R, t, -1).permute(0, 2, 3, 1)
        return F.layer_norm(r, (R,)) * mask


class _Tail(nn.Module):
    """Register the actual shared modules once. Never copy or alter the caller's core."""
    def __init__(self, core, labeled):
        super().__init__()
        if labeled:
            self.readout, self.pool = core.readout, core.pool
        self.seq = core.seq
        if not labeled:
            self.out = core.out

    def head(self, h, valid):
        if hasattr(self, "pool"):
            return (self.pool(h) * self.readout(h) * valid.unsqueeze(-1)).sum(1)
        return self.out(h)


class Base271(nn.Module):
    """Structure 271-76/base. 'members' is an ordered list of zero-based variable lists.

    core.embedding: project DataEmbedding_cls (or compatible)
    core.seq: [B,T,128] -> [B,T,128], including normalization and activation
    classification: core.pool and core.readout
    reconstruction: core.out
    """
    def __init__(self, core, members, *, task):
        super().__init__()
        if task not in ("classification", "reconstruction"):
            raise ValueError("task must be classification or reconstruction")
        self.labeled = task == "classification"
        self.embedding = core.embedding
        self.native = _Tail(core, self.labeled)
        conv = self.embedding.value_embedding.tokenConv
        if (conv.out_channels != D or conv.groups != 1 or conv.stride != (1,)
                or conv.dilation != (1,) or conv.bias is not None
                or conv.padding != "same" or conv.padding_mode != "replicate"):
            raise ValueError("Expected the original 128-wide, bias-free same/replicate tokenConv")
        n = conv.in_channels
        members = [list(g) for g in members]
        if not members:
            raise ValueError("Empty graph: use the original pure model")
        for group in members:
            if (len(group) < 2 or len(set(group)) != len(group)
                    or any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 or i >= n
                           for i in group)):
                raise ValueError("Each group needs at least two distinct in-range variable indices")
        ids = sorted(set().union(*members))
        self.memberships = [[j for j, g in enumerate(members) if i in g] for i in range(n)]
        node = nn.Linear(D, 16, bias=False)
        self.outputs = nn.ModuleDict()
        by_count = {}
        for i in ids:
            slots = self.memberships[i]
            self.outputs[str(i)] = nn.Linear(len(slots) * R, D, bias=False)
            by_count.setdefault(len(slots), []).append(i)
        self.read_pair = nn.Linear(D * 2, D, bias=False)
        self.graph = Graph(members, ids, node)
        self.blocks = list(by_count.values())
        # Retain the original choice of mathematically equivalent read kernels.
        self.serial_ports = not self.labeled and len(ids) < 7
        for j, owners in enumerate(self.blocks):
            self.register_buffer("index_" + str(j), torch.tensor(owners), persistent=False)
            slots = [g for i in owners for g in self.memberships[i]]
            self.register_buffer("slots_" + str(j), torch.tensor(slots), persistent=False)
        # The graph contribution starts at exactly zero. Keep the time half live.
        with torch.no_grad():
            self.read_pair.weight[:, D:].zero_()

    def _valid(self, x, valid):
        if x.ndim != 3 or x.size(-1) != len(self.memberships) or x.size(1) == 0:
            raise ValueError("Expected [batch, time, variable] with nonempty time axis")
        if valid is None:
            return x.new_ones(x.shape[:2])
        if valid.shape != x.shape[:2]:
            raise ValueError("valid must have shape [batch, time]")
        return valid.to(device=x.device, dtype=x.dtype)

    def tokens(self, x, valid=None):
        """Input of the SSM, including graph writeback, position and dropout."""
        valid = self._valid(x, valid)
        b, t, _ = x.shape
        conv = self.embedding.value_embedding.tokenConv
        states = self.graph(x, valid, conv)
        base = self.embedding.value_embedding(x)
        width = conv.kernel_size[0]
        left = (width - 1) // 2
        padded = F.pad(x.transpose(1, 2), (left, width - 1 - left), mode="replicate")
        if self.serial_ports:
            for key, out in self.outputs.items():
                i = int(key)
                temporal = F.conv1d(padded[:, i:i+1], conv.weight[:, i:i+1]).transpose(1, 2)
                ports = states[:, :, self.memberships[i], :].flatten(2)
                packet = torch.cat((temporal, out(ports)), dim=-1)
                time, rel = packet.split(D, dim=-1)
                wt, wg = self.read_pair.weight.split(D, dim=1)
                baseline = F.linear(time, wt)
                delta = F.silu(baseline + F.linear(rel, wg)) - F.silu(baseline)
                base = base + delta
            return self.embedding.dropout(base + self.embedding.position_embedding(x))
        padded = padded.unfold(2, width, 1)
        wt, wg = self.read_pair.weight.chunk(2, 1)
        # Batching by equal number of memberships preserves every member's port.
        for j, ids in enumerate(self.blocks):
            idx = getattr(self, "index_" + str(j))
            slots = getattr(self, "slots_" + str(j))
            times = padded.index_select(1, idx).transpose(0, 1).reshape(len(ids), b * t, -1)
            kernels = conv.weight.index_select(1, idx).permute(1, 2, 0)
            baseline = F.linear(torch.bmm(times, kernels), wt)
            own = states.index_select(2, slots).reshape(b * t, len(ids), -1).transpose(0, 1)
            ports = torch.stack([self.outputs[str(i)].weight for i in ids])
            graph = F.linear(torch.bmm(own, ports.transpose(1, 2)), wg)
            delta = (F.silu(baseline + graph) - F.silu(baseline)).sum(0)
            base = base + delta.reshape(b, t, -1)
        return self.embedding.dropout(base + self.embedding.position_embedding(x))

    def features(self, x, valid=None):
        """Formal sequence representation before the task head."""
        return self.native.seq(self.tokens(x, valid))

    def forward(self, x, valid=None):
        """The only path needed at deployment."""
        valid = self._valid(x, valid)
        return self.native.head(self.features(x, valid), valid)

    def direct(self, x, valid=None):
        valid = self._valid(x, valid)
        return self.native.head(self.native.seq(self.embedding(x)), valid)


    def paired(self, observed, valid=None):
        """Same observed values, shared dropout draws, two differentiable graphs."""
        devices = [observed.device.index] if observed.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            formal = self(observed, valid)
        return formal, self.direct(observed, valid)

    def objective(self, x, target, valid=None):
        """Return (total, formal loss, direct loss). One backward on total.

        For classification pass integer labels [B]. For reconstruction pass
        the boolean mask [B,T,V] whose True entries must be reconstructed.
        """
        if self.labeled:
            formal, direct = self.paired(x, valid)
            a, b = F.cross_entropy(formal, target), F.cross_entropy(direct, target)
        else:
            if target.shape != x.shape or target.dtype != torch.bool or not target.any():
                raise ValueError("Expected a nonempty boolean reconstruction mask matching x")
            if valid is not None and (target & ~valid.bool().unsqueeze(-1)).any():
                raise ValueError("Do not reconstruct padding")
            observed = x.masked_fill(target, 0.)
            formal, direct = self.paired(observed, valid)
            a = ((formal - x).square() * target).sum() / target.sum()
            b = ((direct - x).square() * target).sum() / target.sum()
        # This is the base arm: no third auxiliary pass and no renormalization.
        return (4*a + 4*b) / 9., a, b
