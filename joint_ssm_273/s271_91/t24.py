"""Optional T24 objective for full-length sequences. Inputs are two masks, never labels."""
import torch
from torch import nn
from torch.nn import functional as F

from .block import S27191


def pool(h):
    a = F.adaptive_avg_pool1d(h.transpose(1, 2), 4).flatten(1)
    return torch.cat((a, h.std(dim=1, unbiased=False)), 1)


def relation_pool(r):
    # Keep a separate ordered 160-vector for each group.
    b, t, g, d = r.shape
    return pool(r.transpose(1, 2).reshape(b*g, t, d)).reshape(b, g*5*d)


def contrast(p, q):
    """Each column is a distribution of soft assignments across this batch."""
    k = p.shape[1]
    columns = F.normalize(torch.cat((p.T, q.T), dim=0), dim=1)
    ids = torch.arange(2*k, device=p.device)
    sim = (columns @ columns.T / .5).masked_fill(ids[:, None] == ids, -torch.inf)
    loss = F.cross_entropy(sim, (ids+k) % (2*k))
    for scores in (p, q):
        f = scores.mean(0)
        loss = loss + (f * torch.log((k*f).clamp_min(1.e-12))).sum()
    return loss


def mlp(size, k):
    return nn.Sequential(nn.Linear(size, 64), nn.SiLU(), nn.Linear(64, k), nn.Softmax(dim=-1))


class T24(nn.Module):
    """Fixed SSM and reconstruction head. Pass a preloaded Pure core on CPU."""
    def __init__(self, core, members, k, *, seed=2021):
        super().__init__()
        self.net = S27191(core, members, task="reconstruction", seed=seed)
        self.net.native.requires_grad_(False).eval()
        self.net.embedding.requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.fh = mlp(640, k)
            self.fr = mlp(160*len(self.net.graph.sizes), k)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.net.native.eval()
        return self

    def forward(self, x):
        """Return the 640-dimensional representation before clustering."""
        return pool(self.net.features(x))

    def objective(self, x, mask, other):
        """Use a complete logical batch for cluster contrast. True means hidden."""
        for m in (mask, other):
            if m.shape != x.shape or m.dtype != torch.bool or not m.any():
                raise ValueError("Expected a nonempty boolean mask of shape [B,T,V]")
        a = x.masked_fill(mask, 0.)
        valid = a.new_ones(a.shape[:2])
        with torch.random.fork_rng(devices=[a.device.index] if a.is_cuda else []):
            hf = self.net.features(a, valid)
        h0 = self.net.native.seq(self.net.embedding(a))
        r = self.net.relation_states(x.masked_fill(other, 0.), valid)
        aux = contrast(self.fh(pool(hf)), self.fr(relation_pool(r)))

        def error(h):
            pred = self.net.native.head(h, valid)
            return ((pred-x).square()*mask).sum() / mask.sum()

        f, d = error(hf), error(h0)
        return (4*f + 4*d)/9. + .1*aux, f, d, aux
