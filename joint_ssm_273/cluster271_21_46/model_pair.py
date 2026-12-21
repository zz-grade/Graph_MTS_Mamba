"""Frozen reconstruction models for the two separately trained 271 views."""

import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from classify271_a3.writeback import owners
from classify271_ab.relation import _prefix, lag, rms
from frozen271.model271 import Frozen271, enable
from helpers import reset
from model import Classifier, Extended
from .history import ContentMemory

BACKBONES = {
    "lru": "LRU",
    "linoss_im": "LinOSS-IM",
    "lrc_real": "LrcSSM",
    "mamba2": "Mamba-2",
    "mamba3": "Mamba-3",
}


class Reconstruction(nn.Module):
    def __init__(self, kind, nvar):
        super().__init__()
        reset(2021)
        cls = Classifier if kind in ("lru", "mamba2") else Extended
        cfg = dict(enc_in=nvar, num_kernels=3, seq_len=96, dropout=0.1, num_class=nvar)
        m = cls(cfg, kind)
        self.embedding, self.seq = m.embedding, m.seq
        self.out = nn.Linear(128, nvar)

    def encode(self, x):
        return self.seq(self.embedding(x))

    def forward(self, x):
        return self.out(self.encode(x))


def packed(x):
    return x.permute(0, 3, 1, 2).reshape(len(x) * 32, x.size(1), -1).contiguous()


def unpacked(x, b):
    return x.reshape(b, 32, x.size(1), -1).permute(0, 2, 3, 1)


class Capture(nn.Module):
    width = 64

    def __init__(self, first, groups):
        super().__init__()
        assert first.mode == "no_feedback" and first.width == 32
        self.first = first
        self.rows = [(g, i) for g, row in enumerate(groups) for i in row]
        ids = first.ids.tolist()
        assert ids == sorted(set().union(*groups))
        assert len(self.rows) == len(set(self.rows)) and all(len(g) >= 2 for g in groups)
        assert [list(first.groups[s]["nodes"]) for s in first.slots] == [list(r) for r in groups]
        self.register_buffer(
            "which_group", torch.tensor([g for g, i in self.rows]), persistent=False
        )
        self.register_buffer(
            "which_member", torch.tensor([ids.index(i) for g, i in self.rows]), persistent=False
        )
        self.register_buffer(
            "second_incidence",
            F.one_hot(self.which_group, len(groups)).T.float().contiguous(),
            persistent=False,
        )
        self.project1 = nn.Linear(32, 32, bias=False)
        self.fields2 = nn.Linear(32, 4 * 32, bias=False)
        self.project2 = nn.Linear(32, 32, bias=False)

        self.edge_map = nn.Parameter(self.project2.weight.new_zeros(32, 32))
        # Pack groups separately. Two occurrences of a variable have distinct rows.
        incidence = self.second_incidence
        sizes = incidence.sum(-1).long()
        m = int(sizes.max())
        slot = torch.arange(m, device=sizes.device)[None, :]
        valid = slot < sizes[:, None]
        indices = slot + (sizes.cumsum(0) - sizes)[:, None]
        edge = valid[:, :, None] & valid[:, None, :]
        edge &= ~torch.eye(m, device=sizes.device, dtype=torch.bool)[None]
        self.register_buffer(
            "row_index", indices.masked_fill(~valid, 0).flatten(), persistent=False
        )
        self.register_buffer("arcs", edge, persistent=False)
        assert torch.equal(
            self.row_index[valid.flatten()], torch.arange(len(self.rows), device=sizes.device)
        )
        assert torch.equal(edge.sum((1, 2)), sizes * (sizes - 1))

        present = self.arcs.any(-1)
        self.register_buffer("real_slots", present.flatten().nonzero().flatten(), persistent=False)
        self.register_buffer(
            "denom", (present.sum(-1) - 1).to(self.edge_map)[:, None, None], persistent=False
        )

    def member_fields(self, x, valid):
        # Reproduce DualState.signals, including the left-padded graph convolution.
        f = self.first
        raw = (x * valid[:, :, None]).index_select(-1, f.ids).transpose(1, 2)
        kernels = torch.einsum("cd,dvk->vck", f.node_weight, f.kernels)
        pad = F.pad(raw, (kernels.size(-1) - 1, 0), mode="replicate")
        signal = F.conv1d(pad, kernels.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        signal = signal.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
        v, k, a, _, d = f.fields(F.layer_norm(signal, (16,))).chunk(5, -1)
        return v, k, a, d

    def grouped(self, x):
        return x.index_select(2, self.row_index).unflatten(2, self.arcs.shape[:2])

    def changes(self, h, k):
        # Axes [batch,time,group,receiver,sender]. No 32-wide edge tensor.
        # 1 + tanh(s/2) == 2 sigmoid(s). Padding and self-edges have zero message.
        query = F.linear(rms(k), self.edge_map)
        logits = query @ rms(h).transpose(-1, -2)
        return (logits * (0.5 / math.sqrt(32))).tanh() * self.arcs

    def scan(self, fields, valid, second=False):
        v, k, a, d = fields
        inc = self.second_incidence if second else self.first.incidence
        mask = valid[:, :, None, None]
        count = inc.sum(1)
        keep = torch.einsum("btvc,gv->btgc", d, inc / count[:, None]).sigmoid()
        gate = packed(1 - mask * (1 - a.sigmoid()))
        retention = packed(1 - mask * (1 - keep))
        past = lag(_prefix(gate, (1 - gate) * packed(v.tanh())))
        key = packed(k.tanh())
        # Exact ordered-pair mean excluding self-edges. Only pass 2 reweights it.
        pooled = F.linear(past, inc) * F.linear(key, inc) - F.linear(past * key, inc)
        pooled = pooled / (count * (count - 1))
        incoming = None
        if second:
            h = self.grouped(unpacked(past, len(v)))
            q = self.grouped(unpacked(key, len(v)))
            delta = self.changes(h, q)
            pooled = pooled + packed((q * (delta @ h)).sum(-2)) / (count * (count - 1))
            if hasattr(self, "reader"):
                incoming = rms(q * ((self.arcs.to(delta) + delta) @ h) / self.denom)
                incoming = incoming.flatten(2, 3).index_select(2, self.real_slots)
        state = _prefix(retention, (1 - retention) * pooled)
        return F.layer_norm(unpacked(state, len(v)), (32,)) * mask, incoming

    def capture(self, x, valid):
        fields = self.member_fields(x, valid)
        v = fields[0].tanh().index_select(2, self.which_member)
        r1, _ = self.scan(fields, valid)
        z1 = self.project1(v * r1.index_select(2, self.which_group))
        r2, incoming = self.scan(self.fields2(z1).chunk(4, -1), valid, second=True)
        z2 = self.project2(r2.index_select(2, self.which_group))
        return z1, z2, incoming


class View(Frozen271):
    """No reinitialization of the shared embedding, backbone or reconstruction head."""

    def __init__(self, core, design, arm):
        if arm not in ("21", "46"):
            raise ValueError(arm)
        reset(2021)
        conv = core.embedding.value_embedding.tokenConv
        groups = design["members"]
        donor = SimpleNamespace(
            groups=[dict(nodes=g) for g in groups],
            slots=list(range(len(groups))),
            width=32,
            encoder=SimpleNamespace(node_map=nn.Linear(128, 16, bias=False).to(conv.weight)),
        )
        # Frozen271 moves the embedding from its wrapper. Leave core intact.
        wrapper = nn.Module()
        wrapper.embedding, wrapper.seq, wrapper.out = core.embedding, core.seq, core.out
        super().__init__(wrapper.requires_grad_(False), donor)
        old = self.memberships
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2712000 + 2021)
            module = Capture(self.graph, groups).to(conv.weight)
            row = {pair: t for t, pair in enumerate(module.rows)}
            by_owner = [[row[s, i] for s in slots] for i, slots in enumerate(old)]
            ports = nn.ModuleDict()
            for key, p in self.outputs.items():
                size = len(old[int(key)])
                assert (p.in_features, p.out_features) == (size * 32, 128)
                # Keep original columns for the first 32 values of each group.
                added = nn.Linear(size * 32, 128, bias=False)
                new = nn.Linear(size * 64, 128, bias=False).to(conv.weight)
                with torch.no_grad():
                    a = new.weight.view(128, size, 64)
                    a[:, :, :32].copy_(p.weight.view(128, size, 32))
                    a[:, :, 32:].copy_(added.weight.view(128, size, 32))
                ports[key] = new
        self.memberships, self.outputs = by_owner, ports
        self.graph, self.graph_width = module, 64
        if len(self.graph.first.ids) >= 7:
            enable(self)
        if arm == "46":
            self.graph.reader = ContentMemory(design["length"]).to(conv.weight)
        self.eval()
        for name, param in self.named_parameters():
            if param.requires_grad != name.startswith(("read_pair.", "outputs.", "graph.")):
                raise RuntimeError(f"Unexpected frozen boundary at {name}")

    def encode(self, x):
        valid = x.new_ones(x.shape[:2])
        u = self.embedding.value_embedding(x)
        pos = self.embedding.position_embedding(x)
        z1, z2, incoming = self.graph.capture(x, valid)
        current = owners(self, torch.cat((z1, z2), -1), self.read_pair.weight[:, 128:])
        source = u + current
        if hasattr(self.graph, "reader"):
            r = self.graph.reader
            events = r.store(z1, incoming, valid)
            h, _ = r.read(r.query(z1, z2, u), events, valid)
            history = owners(self, torch.cat((torch.zeros_like(h), h), -1), r.output.weight)
            source = source + history
        return self.native.seq(self.embedding.dropout(source + pos))

    def forward(self, x):
        return self.native.out(self.encode(x))


@torch.no_grad()
def features(net, x):
    """One 640-D vector per complete sequence. No fitting or labels here."""
    net.eval()
    rows = []
    for z in x.split(16):
        h = net.encode(z)
        segments = F.adaptive_avg_pool1d(h.transpose(1, 2), 4).flatten(1)
        rows.append(torch.cat((segments, h.std(dim=1, unbiased=False)), 1).cpu())
    return torch.cat(rows).numpy().astype("float64")
