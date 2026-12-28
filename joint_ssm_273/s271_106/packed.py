"""Batch the exact S271-102 equations for the 100-step reconstruction protocol.

One edge value per ordered pair, one source/target context per group membership.
No learned parameter, input, or return type changes. The reference path remains
available for checking nonzero projections and selected weights.
"""
import torch
import torch.nn.functional as F
from .s271_102 import S271102, prefix


class Packed102(S271102):
    def __init__(self, core, members, *, seed=2021):
        super().__init__(core, members, task="reconstruction", seed=seed)
        self.embedding.requires_grad_(False)
        self.native.requires_grad_(False)
        self.frozen = True   # Enforce eval on the shared core with net.train().
        self.reference = False
        g = self.graph
        a = g.edge_input
        neighbors = [getattr(a, 'src_%d' % j).tolist() for j in range(len(a.ids))]
        n, width = len(neighbors), max(map(len, neighbors))
        assert not self.serial_ports and all(neighbors)
        self.n, self.width = n, width
        ix = {(i, j): j * width + p for j, row in enumerate(neighbors) for p, i in enumerate(row)}
        self.unique_edges = len(ix)
        self.tile = 32
        src = torch.zeros(n * width, dtype=torch.long)
        rev = torch.zeros_like(src)
        active = torch.zeros_like(src, dtype=torch.bool)
        for (s, t), pos in ix.items():
            src[pos], rev[pos], active[pos] = s, ix[t, s], True
        nmem = sum(g.sizes)
        adj = torch.zeros(2 * nmem, n * width)
        groups = torch.zeros(len(g.sizes), n * width)
        nodes = torch.zeros(len(g.sizes), nmem)
        offset = 0
        for group, size in enumerate(g.sizes):
            s, d, u, v, _ = getattr(g, 'indices%d' % group)
            ids = torch.tensor([ix[i, j] for i, j in zip(s.tolist(), d.tolist())])
            adj[offset + u, ids] = 1 / (size - 1)
            adj[nmem + offset + v, ids] = 1 / (size - 1)
            groups[group, ids] = 1 / (size * (size - 1))
            nodes[group, offset:offset+size] = 1 / size
            offset += size
        assert torch.equal(groups.any(0), active)
        for arr in (adj, groups, nodes):
            torch.testing.assert_close(arr.sum(-1), torch.ones(arr.shape[0]))
        for name, arr in dict(src=src, rev=rev, active=active.view(n, width),
                              adj=adj, groups=groups, nodes=nodes).items():
            self.register_buffer(name, arr, persistent=False)
        for j, ids in enumerate(self.blocks):
            self.register_buffer("rows_%d" % j, torch.tensor([a.levels.by_id[i] for i in ids]),
                                 persistent=False)

    def _change(self, edge, eligible):
        # Same factorization as edge_pair271_77/frozen_anomaly/fast77.py.
        c = self.graph.change
        b, t = edge.shape[:2]
        proj = F.linear(edge.diff(dim=1), torch.cat(c.time.weight.chunk(2, 1), 0))
        diff = F.silu(proj[:, :-1, :, :16] + proj[:, 1:, :, 16:]) * eligible[:, :, None, None]
        d = diff.flatten(0, 1)
        g = c.g(edge[:, 2:]).flatten(0, 1)
        def avg(mat, val):
            return torch.bmm(mat.expand(val.shape[0], -1, -1), val)
        out, inc = avg(self.adj, torch.cat((d, g), 2)).chunk(2, 1)
        node = F.silu(c.node(torch.cat((out[:, :, :16], inc[:, :, :16]), 2)))
        wd, ws, wt = c.m.weight.split((16, 32, 32), 1)
        s, r = F.linear(node, torch.cat((ws, wt), 0)).chunk(2, -1)
        update = avg(self.groups, g * F.linear(d, wd))
        update = update + avg(self.nodes, out[:, :, 16:] * s + inc[:, :, 16:] * r)
        return F.pad(c.out(update).view(b, t-2, len(self.graph.sizes), 32), (0, 0, 0, 0, 2, 0))

    def _low(self, edge, fields, valid):
        a = self.graph.edge_input
        m = a.memory
        n, width = self.n, self.width
        b, t = edge.shape[:2]
        # Invalid padding never participates in either softmax, the recurrent
        # input, the current port or the group averages.
        absent = ~self.active.unsqueeze(-1)
        src = m.source.index_select(0, self.src).view(n, width, 4)
        logp = F.log_softmax(src * m.receiver[:, None, :], -1).masked_fill(absent, -torch.inf)
        p, c = logp.exp(), logp.softmax(1)
        wi, wr, wx = m.scores.weight.split((32, 32, 16), 1)
        inc, rev, val = F.linear(edge, torch.cat((wi, wr, m.value.weight), 0)).split((2, 2, 8), -1)
        score = (inc + rev.index_select(2, self.rev)).view(b, t, n, width, 2)
        score = score + F.linear(fields, wx, m.scores.bias).unsqueeze(3)
        put, request = score.masked_fill(absent, -torch.inf).unbind(-1)
        alpha = F.pad(request, (0, 1)).softmax(-1)[..., :-1]
        w = put.sigmoid() * valid[:, :, None, None]
        def mix(z, mat):
            z = z.view(b*t, n, width).transpose(0, 1)
            return torch.bmm(z, mat).transpose(0, 1).reshape(b, t, n, 4)
        query, keep = mix(alpha, p), 1 - mix(w, c)
        weighted = w.unsqueeze(-1) * val.view(b, t, n, width, 8)
        drive = c.transpose(1, 2) @ weighted
        state = prefix(keep.unsqueeze(-1), drive)
        old = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), 1)
        history = m.output((query.unsqueeze(-1) * old).sum(-2) * valid[:, :, None, None])
        send = a.sender.index_select(0, self.src).view(n, width, 128, 32)
        weights = send.masked_fill(absent.unsqueeze(-1), 0).transpose(1, 2).flatten(2)
        current = torch.bmm(edge.view(b*t, n, -1).transpose(0, 1), weights.transpose(1, 2))
        return (current.transpose(0, 1).reshape(b, t, n, 128) + history) * valid[:, :, None, None]

    def _pair(self, past, key, fields, valid):
        b, t = past.shape[:2]
        edge = past.index_select(2, self.src).view(b, t, self.n, self.width, 32) * key.unsqueeze(3)
        edge = edge.flatten(2, 3)
        live = valid.bool() & F.pad(valid[:, :-1].bool(), (1, 0), value=False)
        return self._change(edge, live.unfold(1, 3, 1).all(-1)), self._low(edge, fields, valid)

    def _states(self, x, valid, conv):
        g = self.graph
        assert g.mode == "real"
        batch, time = x.shape[:2]
        mask = valid[:, :, None, None]
        raw = (x * valid.unsqueeze(-1)).index_select(-1, g.ids).transpose(1, 2)
        kernels = torch.einsum("cd,dvk->vck", g.node_weight, conv.weight.index_select(1, g.ids))
        value = F.conv1d(F.pad(raw, (kernels.size(-1)-1, 0), mode="replicate"),
                         kernels.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        fields = F.layer_norm(value.unflatten(1, (-1, 16)).permute(0, 3, 1, 2), (16,))
        v, k, a, _, b = g.fields(fields).chunk(5, -1)
        m = g.incidence
        b = torch.einsum("btvc,gv->btgc", b, m / m.sum(1, keepdim=True)).sigmoid()
        def pack(z):
            return z.permute(0, 3, 1, 2).reshape(batch*32, time, -1).contiguous()
        def unpack(z):
            return z.reshape(batch, 32, time, -1).permute(0, 2, 3, 1)
        v, k = pack(v.tanh()), pack(k.tanh())
        a, b = pack(1-mask*(1-a.sigmoid())), pack(1-mask*(1-b))
        past = F.pad(prefix(a, (1-a)*v)[:, :-1], (0, 0, 1, 0))
        size = m.sum(1)
        joint = (F.linear(past, m)*F.linear(k, m) - F.linear(past*k, m))/(size*(size-1))
        inputs = unpack(past).contiguous(), unpack(k).contiguous(), fields, valid
        if batch <= self.tile:
            change, low = self._pair(*inputs)
        else:
            from torch.utils.checkpoint import checkpoint
            parts = []
            for args in zip(*(x.split(self.tile) for x in inputs)):
                if torch.is_grad_enabled():
                    parts.append(checkpoint(self._pair, *args, use_reentrant=False, preserve_rng_state=False))
                else:
                    parts.append(self._pair(*args))
            change, low = (torch.cat(block) for block in zip(*parts))
        group = unpack(prefix(b, (1-b)*(joint+pack(change))))
        return F.layer_norm(group, (32,))*mask, low

    def tokens(self, x, valid=None):
        if self.reference or x.size(1) < 4:
            return super().tokens(x, valid)
        valid = self._valid(x, valid)
        b, t, _ = x.shape
        conv = self.embedding.value_embedding.tokenConv
        states, low = self._states(x, valid, conv)
        base = self.embedding.value_embedding(x)
        padded = F.pad(x.transpose(1, 2), conv._reversed_padding_repeated_twice, mode="replicate")
        padded = padded.unfold(2, conv.kernel_size[0], 1)
        wt, wg = self.read_pair.weight.chunk(2, 1)
        for j, ids in enumerate(self.blocks):
            idx, slots = getattr(self, "index_%d" % j), getattr(self, "slots_%d" % j)
            times = padded.index_select(1, idx).transpose(0, 1).reshape(len(ids), b*t, -1)
            kernels = conv.weight.index_select(1, idx).permute(1, 2, 0)
            baseline = F.linear(torch.bmm(times, kernels), wt)
            own = states.index_select(2, slots).reshape(b*t, len(ids), -1).transpose(0, 1)
            ports = torch.stack([self.outputs[str(i)].weight for i in ids])
            high = F.linear(torch.bmm(own, ports.transpose(1, 2)), wg)
            side = low.index_select(2, getattr(self, "rows_%d" % j)).flatten(0, 1).transpose(0, 1)
            graph = self.graph.edge_input.levels(baseline, high, side)
            delta = (F.silu(baseline + graph) - F.silu(baseline)).sum(0)
            base = base + delta.reshape(b, t, -1)
        return self.embedding.dropout(base + self.embedding.position_embedding(x))
