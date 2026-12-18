"""Two passes of 271. No data loaders, clustering heads, or trained weights."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

WIDTH = 32
ARMS = ("raw", "deep", "gnn")  # A, B, optional common parent


def _prefix(a, x):
    """Compose per-channel affine updates, without dividing by products of gates."""
    step = 1
    while step < x.size(1):
        x = torch.cat((x[:, :step], x[:, step:] + a[:, step:] * x[:, :-step]), 1)
        if 2 * step < x.size(1):
            a = torch.cat((a[:, :step], a[:, step:] * a[:, :-step]), 1)
        step *= 2
    return x


class _Scan(torch.autograd.Function):
    """Keep just the gates and states, including on long UEA sequences."""
    @staticmethod
    def forward(ctx, a, drive):
        state = _prefix(a, drive)
        ctx.save_for_backward(a, state)
        return state

    @staticmethod
    def backward(ctx, grad):
        a, state = ctx.saved_tensors
        # dL/ds[t] = upstream[t] + a[t+1] * dL/ds[t+1].
        rev = torch.cat((torch.zeros_like(a[:, :1]), a[:, 1:].flip(1)), 1)
        adj = _prefix(rev, grad.flip(1)).flip(1)
        return adj * lag(state), adj


def lag(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.e-5)


def update(gate, value, valid):
    keep = 1 - valid * (1 - gate.sigmoid())
    return _Scan.apply(keep, (1 - keep) * value)


class Relation(nn.Module):
    """One row per (group, variable) after pass one. No cross-group edges."""
    width = 64

    def __init__(self, first, groups, arm, score_budget=4_194_304):
        super().__init__()
        if arm not in ARMS or not groups or score_budget < 1:
            raise ValueError("Specify raw, deep or gnn and a nonempty group list")
        if first.mode != "no_feedback" or first.width != WIDTH:
            raise ValueError("Expected 271 no_feedback with 32 channels")
        if [first.groups[s]["nodes"] for s in first.slots] != groups:
            raise ValueError("Group order differs from the classification config")
        if any(len(g) < 2 or len(set(g)) != len(g) for g in groups):
            raise ValueError("Each group needs at least two distinct members")
        self.first, self.arm = first, arm
        self.score_budget = score_budget
        self.sizes = [len(g) for g in groups]
        self.rows = [(g, i) for g, members in enumerate(groups) for i in members]
        loc = {v: i for i, v in enumerate(first.ids.tolist())}
        self.register_buffer("which_group", torch.tensor([g for g, _ in self.rows]), persistent=False)
        self.register_buffer("which_member", torch.tensor([loc[i] for _, i in self.rows]), persistent=False)
        inc = F.one_hot(self.which_group, len(groups)).T.float().contiguous()
        self.register_buffer("second_incidence", inc, persistent=False)
        self.register_buffer("arcs", ~torch.eye(max(self.sizes), dtype=torch.bool), persistent=False)
        # Order and names match the original two-pass implementation.
        self.project1 = nn.Linear(WIDTH, WIDTH, bias=False)
        self.fields2 = nn.Linear(WIDTH, 4 * WIDTH, bias=False)
        self.project2 = nn.Linear(WIDTH, WIDTH, bias=False)
        self.edge_map = nn.Parameter(torch.zeros(WIDTH, WIDTH))
        if arm == "deep":
            self.edge_map2 = nn.Parameter(torch.zeros_like(self.edge_map))
            self.edge_map3 = nn.Parameter(torch.zeros_like(self.edge_map))

    def fields1(self, x, valid, conv):
        # Live slices preserve the gradient to the *same* embedding in joint mode.
        g = self.first
        raw = (x * valid[..., None]).index_select(-1, g.ids).transpose(1, 2)
        kernels = torch.einsum("cd,dvk->vck", g.node_weight, conv.weight.index_select(1, g.ids))
        padded = F.pad(raw, (kernels.size(-1) - 1, 0), mode="replicate")
        enc = F.conv1d(padded, kernels.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        enc = enc.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
        v, k, a, _, d = g.fields(F.layer_norm(enc, (16,))).chunk(5, -1)
        return v, k, a, d

    def _edges(self, h, k):
        """A frame is independent here. Only h starts from the previous time step."""
        n = h.size(-2)
        mask = self.arcs[:n, :n]
        maps = (self.edge_map, self.edge_map2, self.edge_map3) if self.arm == "deep" else (self.edge_map,)
        query = rms(k)
        for mat in maps:
            score = F.linear(query, mat) @ rms(h).transpose(-1, -2)
            delta = torch.tanh(score * (0.5 / math.sqrt(WIDTH)))
            if self.arm != "deep":
                # The caller already included the unit-weight term for the single pass.
                return (k * ((delta * mask) @ h)).sum(-2) / (n * (n - 1))
            h = k * (((1 + delta) * mask) @ h) / (n - 1)
        return h.mean(-2)

    def _spatial(self, past, key):
        # Each group gets all its own edges. Tile only independent batch/time
        # frames so deep propagation never truncates neighbours or resets time.
        batch, steps = past.shape[:2]
        results = []
        for h, k, n in zip(past.split(self.sizes, 2), key.split(self.sizes, 2), self.sizes):
            frames = max(1, self.score_budget // (n * n))
            parts = []
            for a, b in zip(h.flatten(0, 1).split(frames), k.flatten(0, 1).split(frames)):
                if torch.is_grad_enabled() and a.size(0) * n * n >= self.score_budget // 2:
                    y = checkpoint(self._edges, a, b, use_reentrant=False, preserve_rng_state=False)
                else:
                    y = self._edges(a, b)
                parts.append(y)
            results.append(torch.cat(parts, 0).view(batch, steps, WIDTH))
        return torch.stack(results, 2)

    def layer(self, fields, valid, second=False):
        v, k, a, d = fields
        inc = self.second_incidence if second else self.first.incidence
        size = inc.sum(-1)
        mask = valid[:, :, None, None]
        past = lag(update(a, v.tanh(), mask))
        key = k.tanh()
        if second and self.arm == "deep":
            pooled = self._spatial(past, key)
        else:
            # Original 271 sum over ordered distinct pairs, excluding the diagonal.
            def total(u):
                return F.linear(u.transpose(-1, -2), inc).transpose(-1, -2)
            pooled = (total(past) * total(key) - total(past * key)) / (size * (size - 1))[:, None]
            if second:
                pooled = pooled + self._spatial(past, key)
        keep_logits = torch.einsum("btvc,gv->btgc", d, inc / size[:, None])
        state = update(keep_logits, pooled, mask)
        return F.layer_norm(state, (WIDTH,)) * mask

    def forward(self, x, valid, conv):
        fields = self.fields1(x, valid, conv)
        original = fields[0].tanh().index_select(2, self.which_member)
        r1 = self.layer(fields, valid)
        z1 = self.project1(original * r1.index_select(2, self.which_group))
        r2 = self.layer(self.fields2(z1).chunk(4, -1), valid, second=True)
        operand = original if self.arm == "raw" else z1
        z2 = self.project2(operand * r2.index_select(2, self.which_group))
        return torch.cat((z1, z2), -1)
