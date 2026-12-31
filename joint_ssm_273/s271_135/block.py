"""271-135: one learned inbound degree per receiver and time, on 134's graph."""
import math
from typing import NamedTuple

import torch
from torch import nn

if "." in __package__:
    from ..s271_134.block import ReceiverRouter, S271134, R
else:
    from s271_134.block import ReceiverRouter, S271134, R


class DegreeSelection(NamedTuple):
    logits: torch.Tensor          # [B,T,receiver,source], diagonal -inf
    weights: torch.Tensor         # same order as logits
    unused: torch.Tensor          # 1 iff no real neighbor was selected
    degree_logits: torch.Tensor   # [B,T,receiver,0..N-1]
    degree: torch.Tensor          # includes forced zero at unavailable positions


def degree_choice(logits, degree_logits, eligible):
    """Hard top-d in both modes, soft proxy for training.

    For sorted scores with exponentials v, Z_d=sum(v[:d]). In the proxy,
    rank r has expected weight v_r * sum_{d>=r} Pr(d)/Z_d (one-based).
    A reverse cumulative sum avoids constructing N adjacency matrices.
    Backpropagate the dense softmax proxy to edge scores separately as in 134.
    """
    active = eligible.bool()[..., None]
    n = logits.size(-1)
    with torch.no_grad():
        degree = degree_logits.argmax(-1).masked_fill(~active, 0)
        values, order = logits.detach().sort(dim=-1, descending=True, stable=True)
        values, order = values[..., :-1], order[..., :-1]  # discard masked diagonal
        if values.element_size() < 4:
            values = values.float()
        v = (values - values[..., :1]).exp()
        total = v.cumsum(-1)
        ranks = torch.arange(1, n, device=logits.device)
        norm = total.gather(-1, (degree - 1).clamp_min(0).unsqueeze(-1))
        selected = (v / norm) * (ranks <= degree.unsqueeze(-1))
        hard = torch.zeros_like(logits).scatter_(-1, order, selected.to(logits.dtype))
    weights = hard
    if torch.is_grad_enabled():
        if degree_logits.requires_grad:
            p = degree_logits.to(v.dtype).softmax(-1)[..., 1:]
            tail = (p / total).flip(-1).cumsum(-1).flip(-1)
            proxy = torch.zeros_like(logits).scatter(-1, order, (v * tail).to(logits.dtype))
            weights = weights + (proxy - proxy.detach())
        if logits.requires_grad:
            soft = logits.softmax(-1)
            weights = weights + (soft - soft.detach())
    weights = weights * active.unsqueeze(-1)
    return DegreeSelection(logits, weights, (degree == 0).to(weights.dtype), degree_logits, degree)


class DegreeRouter(ReceiverRouter):
    """Reuse 134's actual score projections and prior, replacing its null logit."""
    def __init__(self, prior, seed):
        n = prior.size(0)
        super().__init__(prior, n - 1, seed)
        del self.null, self.k
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 135)
            self.degree_net = nn.Sequential(nn.Linear(2 * R, 16), nn.SiLU(), nn.Linear(16, n))
            # No global random preference for a particular degree at step zero.
            nn.init.zeros_(self.degree_net[0].bias)
            nn.init.zeros_(self.degree_net[2].bias)

    def forward(self, past, current, valid):
        scores = (self.query(current) @ self.key(past).transpose(-2, -1)) / math.sqrt(16)
        scores = scores + self.prior_scale[0] * self.rho.abs() + self.prior_scale[1] * self.rho
        scores = scores.masked_fill(self.diagonal, -torch.inf)
        # Mean of h_j(t-1) * k_i(t) over j != i, before selection.
        incoming = current * ((past.sum(-2, keepdim=True) - past) / (past.size(-2) - 1))
        distribution = self.degree_net(torch.cat((current, incoming), dim=-1))
        eligible = valid.bool() & (valid.bool().long().cumsum(1) > 1)
        return degree_choice(scores, distribution, eligible)


class S271135(S271134):
    def __init__(self, core, prior, *, task="classification", seed=2021):
        super().__init__(core, prior, k=prior.size(0)-1, task=task, seed=seed)
        self.router = DegreeRouter(prior.cpu(), seed)

    def get_extra_state(self):
        return {"variant": "S271-135", "task": self.task, "n": self.router.rho.size(0)}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Incompatible 135 variant, task or variable count")
