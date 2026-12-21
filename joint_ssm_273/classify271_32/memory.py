"""271-32 receiver-specific memory. Pure PyTorch, no task head or data loader."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from classify271_ab.relation import WIDTH, Relation, lag, rms, update


def scan(obs, rate, routing, state):
    """Read before writing. Shapes B,T,N,D / B,T,N,N. Return reads and final carry."""
    reads = []
    for p, sample, eta in zip(routing.unbind(1), obs.unbind(1), rate.unbind(1)):
        read = torch.bmm(p, state)
        reads.append(read)
        # Separate current access from how much borrowed history survives.
        retained = torch.lerp(state, read, eta)
        state = torch.lerp(retained, sample, eta)
    return torch.stack(reads, 1), state


class PacedRelation(Relation):
    """Extend the unmodified A3 graph. One independent state per (group, member)."""

    def __init__(self, source, span):
        if type(source) is not Relation or source.arm != "raw" or span < 2:
            raise ValueError("Expected the A3 raw graph and a sequence length >= 2")
        nn.Module.__init__(self)
        for name, child in source.named_children():
            self.add_module(name, child)
        for name, buf in source.named_buffers(recurse=False):
            self.register_buffer(name, buf, persistent=False)
        self.rows, self.sizes = source.rows, source.sizes
        self.arm, self.score_budget = "paced", source.score_budget
        self.edge_map = source.edge_map
        self.span = span
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2713000 + 2021)
            self.update = nn.Linear(64, WIDTH, bias=True).to(self.edge_map)
            self.context = nn.Linear(64, WIDTH, bias=False).to(self.edge_map)
            self.out30 = nn.Linear(WIDTH, WIDTH, bias=False).to(self.edge_map)
            with torch.no_grad():
                self.update.weight.zero_()
                half = torch.logspace(0, math.log10(span), WIDTH, dtype=torch.float64)
                self.update.bias.copy_(torch.logit(-torch.expm1(-math.log(2.) / half)))
            self.direction = nn.Parameter((torch.randn(WIDTH) / math.sqrt(WIDTH)).to(self.edge_map))
        self.train(source.training)

    def _block(self, h, q, z, mask, state):
        # Rows are receivers, columns senders. h is lagged, q is current.
        n = h.size(2)
        arcs = self.arcs[:n, :n]
        past, query = rms(h).transpose(-1, -2), rms(q)
        score = F.linear(query, self.edge_map) @ past
        delta = torch.tanh(score * (0.5 / math.sqrt(WIDTH))) * arcs
        correction = (q * (delta @ h)).sum(-2)
        weights = arcs.to(delta) + delta
        obs = rms(q * (weights @ h) / (n - 1))
        features = torch.cat((z, obs), -1)
        rate = self.update(features).sigmoid() * mask
        context = self.context(features).sigmoid() * mask
        affinity = ((query * self.direction) @ past).abs() * weights / (n - 1) * mask
        eye = torch.eye(n, device=h.device, dtype=h.dtype)
        routing = (eye + affinity) / (1 + affinity.sum(-1, keepdim=True))
        old, carry = scan(obs, rate, routing, state)
        return correction, context * old, carry

    def _group(self, h, q, z, mask):
        # Tile by frames. All ordered edges stay present, including across tile
        # boundaries. The differentiable carry is never reset within a sequence.
        batch, steps, n, width = h.shape
        frames = max(1, self.score_budget // (n * n))
        chunk = min(batch, frames)
        dt = max(1, min(steps, frames // chunk, 512))
        heavy = batch * steps * n * n > self.score_budget or steps > 512
        totals, memories = [], []
        for i in range(0, batch, chunk):
            rows = slice(i, i + chunk)
            carry = h.new_zeros((min(batch - i, chunk), n, width))
            changes, values = [], []
            for t in range(0, steps, dt):
                pos = (rows, slice(t, t + dt))
                args = h[pos], q[pos], z[pos], mask[pos], carry
                if heavy and torch.is_grad_enabled():
                    change, value, carry = checkpoint(
                        self._block, *args, use_reentrant=False, preserve_rng_state=False)
                else:
                    change, value, carry = self._block(*args)
                changes.append(change)
                values.append(value)
            totals.append(torch.cat(changes, 1))
            memories.append(torch.cat(values, 1))
        return torch.cat(totals, 0), torch.cat(memories, 0)

    def forward(self, x, valid, conv):
        valid = valid.to(x)
        fields = self.fields1(x, valid, conv)
        original = fields[0].tanh().index_select(2, self.which_member)
        r1 = self.layer(fields, valid)
        z1 = self.project1(original * r1.index_select(2, self.which_group))
        v, k, a, d = self.fields2(z1).chunk(4, -1)
        inc, mask = self.second_incidence, valid[:, :, None, None]
        size = inc.sum(-1)
        past = lag(update(a, v.tanh(), mask))
        key = k.tanh()

        def total(u):
            return F.linear(u.transpose(-1, -2), inc).transpose(-1, -2)

        denom = (size * (size - 1))[:, None]
        pooled = (total(past) * total(key) - total(past * key)) / denom
        changes, memories = [], []
        for h, q, z in zip(*(u.split(self.sizes, 2) for u in (past, key, z1))):
            change, memory = self._group(h, q, z, mask)
            changes.append(change)
            memories.append(memory)
        pooled = pooled + torch.stack(changes, 2) / denom
        keep = torch.einsum("btvc,gv->btgc", d, inc / size[:, None])
        r2 = F.layer_norm(update(keep, pooled, mask), (WIDTH,)) * mask
        # A3 uses P2(LN(group)), without another multiplication by the variable.
        z2 = self.project2(r2.index_select(2, self.which_group))
        return torch.cat((z1, z2 + self.out30(torch.cat(memories, 2))), -1)
