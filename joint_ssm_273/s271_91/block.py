"""271-91. The group state and the unpooled incoming edges have independent gates."""
import torch
from torch import nn
from torch.nn import functional as F

if "." in __package__:
    from ..s271_76_base.block import D, prefix
    from ..s271_77b import S27177B
else:
    from s271_76_base.block import D, prefix
    from s271_77b import S27177B


class LayerRead(nn.Module):
    def __init__(self, ids, ref):
        super().__init__()
        self.by_id = {v: j for j, v in enumerate(ids)}
        self.gates = nn.Parameter(ref.new_zeros(2, 2*D+1))

    def get_extra_state(self):
        return dict(variant="S271-91", order=("history", "edge"), ids=tuple(self.by_id))

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Incompatible 271-91 layer layout")

    def forward(self, time, high, low):
        common = F.linear(time, self.gates[:, :D], self.gates[:, -1])
        gains = tuple(2*torch.sigmoid(common[..., i:i+1] +
                      F.linear(v, self.gates[i:i+1, D:2*D])) for i, v in enumerate((high, low)))
        return gains[0]*high + gains[1]*low


class EdgeInput(nn.Module):
    def __init__(self, net):
        super().__init__()
        g = net.graph
        self.ids = tuple(g.ids.tolist())
        groups = g.incidence.bool().cpu()
        self.layout = tuple(tuple(row) for row in groups.tolist())
        self.slots = []
        for j in range(len(self.ids)):
            member_of = groups[:, j].nonzero().flatten()
            self.slots.append(member_of.tolist())
            # A directed pair shared by two groups occurs once on the low path.
            present = groups[member_of].any(0)
            present[j] = False
            self.register_buffer(f"src_{j}", present.nonzero().flatten(), persistent=False)
        self.sender = nn.Parameter(net.read_pair.weight.new_zeros(len(self.ids), D, 32))
        self.levels = LayerRead(self.ids, self.sender)

    def get_extra_state(self):
        # Same underlying edge layout as the original 88 adapter.
        return dict(variant="S271-88", ids=self.ids, groups=self.layout)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Incompatible input variant, member order or groups")

    def short(self, past, key, j):
        """Sum P_i (s_i[t-1] * k_j[t]) over the receiver's unique neighbors."""
        src = getattr(self, f"src_{j}")
        pair = past.index_select(2, src) * key[:, :, j:j+1]
        # No activation buffer with shape (B,T,E,128). Products are summed by
        # one linear op per receiver, with input slots indexed by source.
        weights = self.sender.index_select(0, src).transpose(0, 1).flatten(1)
        return F.linear(pair.flatten(2), weights)

    def states(self, graph, x, valid, conv):
        """Return 77B group states and the two factors used by its ordered edges."""
        if graph.mode != "real":
            raise ValueError("Only normal forward is supported, diagnostic modes are not training arms")
        batch, time = x.shape[:2]
        mask = valid[:, :, None, None].to(x.dtype)
        raw = (x * valid.unsqueeze(-1)).index_select(-1, graph.ids).transpose(1, 2)
        kernels = torch.einsum("cd,dvk->vck", graph.node_weight, conv.weight.index_select(1,graph.ids))
        value = F.conv1d(F.pad(raw, (kernels.size(-1)-1,0), mode="replicate"),
                         kernels.flatten(0,1).unsqueeze(1), groups=raw.size(1))
        value = value.unflatten(1,(-1,16)).permute(0,3,1,2)
        fields = F.layer_norm(value, (16,))
        v, k, a, _, b = graph.fields(fields).chunk(5,-1)
        m = graph.incidence
        b = torch.einsum("btvc,gv->btgc", b, m / m.sum(1,keepdim=True)).sigmoid()
        def pack(z):
            return z.permute(0,3,1,2).reshape(batch*32,time,-1).contiguous()
        def unpack(z):
            return z.reshape(batch,32,time,-1).permute(0,2,3,1)
        v, k = pack(v.tanh()), pack(k.tanh())
        a, b = pack(1-mask*(1-a.sigmoid())), pack(1-mask*(1-b))
        past = F.pad(prefix(a, (1-a)*v)[:,:-1],(0,0,1,0))
        size = m.sum(1)
        joint = (F.linear(past,m)*F.linear(k,m)-F.linear(past*k,m))/(size*(size-1))
        q, key = unpack(past).contiguous(), unpack(k).contiguous()
        if time < 4:
            change = torch.zeros_like(unpack(joint))
        else:
            live = valid.bool() & F.pad(valid[:,:-1].bool(),(1,0),value=False)
            eligible = live.unfold(1,3,1).all(-1)
            updates = []
            for i, n in enumerate(graph.sizes):
                s, d, src, dst, rev = getattr(graph, f"indices{i}").unbind(0)
                edge = q.index_select(2,s) * key.index_select(2,d)
                updates.append(graph.change(edge, eligible, src, dst, rev, n, "real"))
            change = torch.stack(updates,dim=2)
        # Optional 271-101 increment. 91 alone has no extra parameters or reads.
        if hasattr(self, "episode"):
            change = change + self.episode(q, key, valid)
        r = unpack(prefix(b,(1-b)*(joint+pack(change))))
        state = F.layer_norm(r,(32,))
        return state*mask, q, key


class S27191(S27177B):
    """Wrap the same core as 77B. Construct on CPU before creating the optimizer."""
    def __init__(self, core, members, *, task="classification", seed=2021, frozen=False):
        super().__init__(core, members, task=task, seed=seed, frozen=frozen)
        self.graph.edge_input = EdgeInput(self)

    def relation_states(self, x, valid=None):
        """Group-only view used by T24 with its own masked input."""
        return self.graph.edge_input.states(
            self.graph, x, self._valid(x, valid), self.embedding.value_embedding.tokenConv
        )[0]

    def tokens(self, x, valid=None):
        valid = self._valid(x, valid)
        b, t, _ = x.shape
        conv = self.embedding.value_embedding.tokenConv
        adapter = self.graph.edge_input
        states, past, keys = adapter.states(self.graph, x, valid, conv)

        levels = adapter.levels

        def combine(ids, time, high):
            # One compact variable index per receiving port, even for overlapping groups.
            indices = [levels.by_id[int(receiver)] for receiver in ids]
            low = torch.stack([(adapter.short(past, keys, j) * valid.unsqueeze(-1)).flatten(0, 1)
                               for j in indices])
            return levels(time, high, low)

        base = self.embedding.value_embedding(x)
        padded = F.pad(x.transpose(1, 2), conv._reversed_padding_repeated_twice, mode="replicate")
        if self.serial_ports:
            for key, out in self.outputs.items():
                i = int(key)
                temporal = F.conv1d(padded[:, i:i+1], conv.weight[:, i:i+1]).transpose(1, 2)
                ports = states[:, :, self.memberships[i], :].flatten(2)
                packet = torch.cat((temporal, out(ports)), dim=-1)
                time, rel = packet.split(D, dim=-1)
                wt, wg = self.read_pair.weight.split(D, dim=1)
                baseline = F.linear(time, wt)
                update = combine((i,), baseline.reshape(1, b*t, D),
                                 F.linear(rel, wg).reshape(1, b*t, D)).reshape(b, t, D)
                delta = F.silu(baseline + update) - F.silu(baseline)
                base = base + delta
            return self.embedding.dropout(base + self.embedding.position_embedding(x))
        padded = padded.unfold(2, conv.kernel_size[0], 1)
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
            graph = combine(ids, baseline, graph)
            delta = (F.silu(baseline + graph) - F.silu(baseline)).sum(0)
            base = base + delta.reshape(b, t, -1)
        return self.embedding.dropout(base + self.embedding.position_embedding(x))
