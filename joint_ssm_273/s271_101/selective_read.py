"""S271-100 candidate increment for ONE fixed, complete, directed group.

Input p,k of shape [B,T,N,D] are the two 91 factors in local member order.
Output change [B,T,D] is to be added to joint+change *before* the 91 scan.
This isolated prototype is for shape checks, not a training entry.
"""
import torch
from torch import nn
from torch.nn import functional as F


def _outgoing(a, b, c, d):
    """Old a_i*b_j, new c_u*d_v. Keep the old source i. Last axis = member."""
    def total(x):
        return x.sum(-1, keepdim=True)

    def others(x):
        return total(x) - x

    out, incoming = c * others(d), d * others(c)
    old = a * others(b)
    same = a * c * others(b * d)
    reverse = a * d * others(b * c)
    terms = [same, reverse, old * out - same, a * others(b * incoming) - same,
             a * others(b * out) - reverse, old * incoming - reverse]
    terms.append(old * total(out) - sum(terms))
    return torch.stack(terms, -2)


def roles(a, b, c, d):
    """[...,D,N] factors -> [...,N,14,D] sums. No hard-coded benefit for any role."""
    outgoing = _outgoing(a, b, c, d)
    # Transpose both snapshots to fix the old destination, then restore role order.
    incoming = _outgoing(b, a, d, c)[..., [0, 1, 3, 2, 5, 4, 6], :]
    return torch.cat((outgoing, incoming), -2).transpose(-3, -1)


def prior_adjusted(logits, penalty, allowed):
    """Only earlier queries may penalize a record in the current query."""
    used = penalty.masked_fill(~allowed, 0)
    prior = F.pad(used[:, :, :-1].cumsum(2), (0, 0, 1, 0))
    return (logits - prior).masked_fill(~allowed, -torch.inf)


def select(values, logits, penalty, allowed):
    """Dimensions B, old time s, query time t, old member i, [hidden].
    A null logit of zero supplies an additional zero-valued candidate.
    """
    scores = prior_adjusted(logits, penalty, allowed)
    weights = torch.cat((scores, torch.zeros_like(scores[:, :1])), 1).softmax(1)
    real = weights[:, :-1]
    by_member = (real.unsqueeze(-1) * values).sum(1)
    return by_member, real


class SelectiveRead(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.compare = nn.Linear(14 * dim, width, bias=False)
        self.lag = nn.Parameter(torch.zeros(width))
        self.decisions = nn.Linear(width, 2, bias=False)
        self.project = nn.Linear(width, dim, bias=False)
        nn.init.zeros_(self.project.weight)

    @staticmethod
    def _prepare(p, k, valid):
        if p.ndim != 4 or p.shape != k.shape or valid.shape != p.shape[:2]:
            raise ValueError("expected matched [B,T,N,D] factors, [B,T] validity")
        _, time, n, _ = p.shape
        if n < 2 or time < 1:
            raise ValueError("empty/singleton groups are bypassed outside this module")
        valid = valid.bool()
        a, b = [x.masked_fill(~valid[:, :, None, None], 0).transpose(-2, -1)
                for x in (p, k)]
        return a, b, valid, torch.arange(time, device=p.device)

    def _evidence(self, a, b, valid, idx, start, end):
        n = a.size(-1)
        # Only linear in N. Quadratic in time. No [N,N] edge tensor.
        evidence = roles(a[:, start:end, None], b[:, start:end, None],
                         a[:, None], b[:, None])
        others = n - 2
        counts = [1, 1, others, others, others, others, others * (n - 3)] * 2
        counts = (evidence.new_tensor(counts) * (n - 1)).clamp_min(1)
        evidence = (evidence / counts[:, None]).flatten(-2)
        lag = idx[None, :] - idx[start:end, None]
        allowed = (lag.gt(0) & valid[:, start:end, None] & valid[:, None, :]).unsqueeze(-1)
        log_lag = lag.clamp_min(1).to(a.dtype).log()[None, :, :, None, None]
        z = F.silu(self.compare(evidence)) * (2 * (log_lag * self.lag).sigmoid())
        logits, raw = self.decisions(z).unbind(-1)
        return z, logits, F.relu(raw), allowed

    def forward(self, p, k, valid, details=False):
        args = self._prepare(p, k, valid)
        z, logits, penalty, allowed = self._evidence(*args, 0, p.size(1))
        by_member, alpha = select(z, logits, penalty, allowed)
        delta = self.project(by_member.mean(-2))
        if details:
            return delta, (z, logits, penalty, allowed, by_member, alpha)
        return delta

    def _partial(self, a, b, valid, idx, start, end):
        z, *args = self._evidence(a, b, valid, idx, start, end)
        scores = prior_adjusted(*args)
        # Scale by a constant. A block with no valid keys contributes zero.
        pivot = scores.detach().amax(1).clamp_min(0)
        mass = (scores - pivot[:, None]).exp()
        return pivot, mass.sum(1), (mass.unsqueeze(-1) * z).sum(1)

    def blocked(self, p, k, valid, block_size):
        """The same read using shared softmax statistics over chunks of old times."""
        from torch.utils.checkpoint import checkpoint

        if block_size < 1:
            raise ValueError("block_size must be positive")
        args = self._prepare(p, k, valid)
        pivot = p.new_zeros(p.shape[:3])
        denom = torch.ones_like(pivot)  # one null record globally, not per chunk
        numer = p.new_zeros(*p.shape[:3], self.lag.numel())
        for start in range(0, p.size(1), block_size):
            chunk = (*args, start, min(start + block_size, p.size(1)))
            if torch.is_grad_enabled():
                part = checkpoint(self._partial, *chunk, use_reentrant=False)
            else:
                part = self._partial(*chunk)
            scale, den, num = part
            current = torch.maximum(pivot, scale)
            left, right = (pivot - current).exp(), (scale - current).exp()
            numer = left.unsqueeze(-1) * numer + right.unsqueeze(-1) * num
            denom = left * denom + right * den
            pivot = current
        return self.project((numer / denom.unsqueeze(-1)).mean(-2))
