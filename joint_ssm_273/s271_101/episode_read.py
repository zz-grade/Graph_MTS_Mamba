"""S271-101 candidate. One fixed subgraph, no dataset / training integration.

Run check_episode.py from this directory or import this module from the project.
Input p,k [batch,time,member,channel] are the same two factors used for S271-100.
The extra states keep the two outer member indices while eliminating the middle.
"""
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .selective_read import SelectiveRead, select
else:
    from selective_read import SelectiveRead, select


def observed(p, k):
    """Ordered pair evidence. Self edges are excluded only for raw observations."""
    x = p.unsqueeze(3) * k.unsqueeze(2)
    diag = torch.eye(p.size(2), dtype=torch.bool, device=p.device)
    return x.masked_fill(diag[None, None, :, :, None], 0)


def extend(previous, weights, p, k, transform):
    """From a->b in earlier records and b->c now, form a new entry indexed by a,c."""
    # weights[B,s,t,b] ranks earlier completions s at a fixed connector b.
    past = torch.einsum("bstj,bsijd->btijd", weights, previous)
    # sum_b Z_ab (p_b k_c) excluding b == c, no [n,n,n] tensor.
    z = transform(past) * p.unsqueeze(2)
    return (z.sum(3, keepdim=True) - z) * k.unsqueeze(2) / (p.size(2) - 1)


class EpisodeRead(nn.Module):
    """Read old completions independently of the current raw directed edges."""
    def __init__(self, dim):
        super().__init__()
        self.left = nn.Linear(2 * dim, dim, bias=False)
        self.right = nn.Linear(2 * dim, dim, bias=False)
        self.scores = nn.Linear(dim, 2, bias=False)

    def forward(self, records, cue, allowed):
        # Keep the end member until after the temporal read. Query factors are
        # learned, with no hard-coded requirement of a reverse or closing edge.
        l, r = self.left(cue), self.right(cue)
        z = torch.einsum("bsijd,btid->bstjd", records, l)
        z = (z / records.size(2)) * r[:, None]
        now, later = self.scores(z).unbind(-1)
        by_end, weights = select(z, now, F.relu(later), allowed)
        return by_end.mean(2), weights


class EpisodeIncrement(nn.Module):
    """S271-100 plus independently accessible two- and three-interaction records."""
    def __init__(self, dim, width):
        super().__init__()
        self.base = SelectiveRead(dim, width)
        self.combine = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(2))
        self.reader = nn.ModuleList(EpisodeRead(dim) for _ in range(2))
        self.out = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(2))
        for projection in self.out:
            nn.init.zeros_(projection.weight)

    def forward(self, p, k, valid, details=False):
        increment, (_, _, _, allowed, _, alpha) = self.base(p, k, valid, details=True)
        valid = valid.bool()
        keep = valid[:, :, None, None]
        p, k = p.masked_fill(~keep, 0), k.masked_fill(~keep, 0)
        cue = torch.cat([p, k], -1)
        count = valid.long().cumsum(1)
        h = observed(p, k)
        trace = {}
        for level, (w, read, project) in enumerate(
                zip(self.combine, self.reader, self.out), start=2):
            h = extend(h, alpha, p, k, w)
            # Only completed records from strictly earlier valid positions.
            past = allowed & (count[:, :, None, None] >= level)
            summary, alpha = read(h, cue, past)
            increment = increment + project(summary)
            if details:
                trace[level] = dict(record=h, weights=alpha, summary=summary)
        return (increment, trace) if details else increment
