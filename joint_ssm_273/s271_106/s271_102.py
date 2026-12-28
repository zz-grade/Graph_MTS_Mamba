"""Opt-in S271-102. The default S271-91 core, ports and objective stay unchanged."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .parents import D, R, prefix
from .parents import EdgeInput, S27191
from .parents import T24 as _T24, mlp


class PartnerMemory(nn.Module):
    """For each receiver, store a 4 x 8 state. Rows are shared between partners."""

    def __init__(self, count, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.source = nn.Parameter(torch.randn(count, 4))
            self.receiver = nn.Parameter(torch.randn(count, 4))
            self.scores = nn.Linear(2 * R + 16, 2)
            self.value = nn.Linear(R, 8, bias=False)
            self.output = nn.Linear(8, D, bias=False)
            nn.init.zeros_(self.output.weight)

    def addresses(self, src, j):
        # First normalize over rows for each sender, then over senders per row.
        # Work in log space so even a little-used row gets well-defined weights.
        log_p = F.log_softmax(self.source.index_select(0, src) * self.receiver[j], -1)
        return log_p.exp(), log_p.softmax(0)

    @staticmethod
    def read_previous(p, c, scores, values, valid):
        """B,T,neighbors,2 scores -> B,T,8 reads from strictly earlier writes."""
        put, request = scores.unbind(-1)
        # The extra zero logit declines the read. It does not cancel a write.
        alpha = F.pad(request, (0, 1)).softmax(-1)[..., :-1]
        query = alpha @ p
        w = put.sigmoid() * valid.unsqueeze(-1)
        keep = 1 - w @ c
        # Sum over sources *after* pairing each value with its own write strength.
        drive = c.T @ (w.unsqueeze(-1) * values)
        # prefix is inclusive. Shift its output to read S[t-1] at time t.
        state = prefix(keep.unsqueeze(-1), drive)
        old = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), 1)
        return (query.unsqueeze(-1) * old).sum(-2) * valid.unsqueeze(-1)

    def forward(self, src, j, incoming, reverse, receiver_feature, valid):
        p, c = self.addresses(src, j)
        # The same 80 -> 2 map as concatenation, without repeating the receiver.
        wi, wr, wx = self.scores.weight.split((R, R, 16), dim=1)
        scores = (F.linear(incoming, wi) + F.linear(reverse, wr)
                  + F.linear(receiver_feature, wx, self.scores.bias).unsqueeze(2))
        old = self.read_previous(p, c, scores, self.value(incoming), valid)
        return self.output(old)


class _GraphView:
    """Expose the 16-D input of the original field projection for this call only.

    The archived 91 computes it once and does not return it. This local view
    reuses that tensor without a second convolution, hooks or module caches.
    """

    def __init__(self, graph):
        self.graph = graph

    def fields(self, features):
        self.features = features
        return self.graph.fields(features)

    def __getattr__(self, name):
        return getattr(self.graph, name)


class _MemberInputs(NamedTuple):
    past: torch.Tensor
    features: torch.Tensor
    valid: torch.Tensor


class _AddressedInput(EdgeInput):
    """Extend only the information passed from 91's states() to its short()."""

    def __init__(self, net, seed):
        super().__init__(net)
        self.memory = PartnerMemory(len(self.ids), seed).to(self.sender)

    def get_extra_state(self):
        return dict(variant="S271-102", ids=self.ids, groups=self.layout)

    def states(self, graph, x, valid, conv):
        view = _GraphView(graph)
        groups, past, key = super().states(view, x, valid, conv)
        return groups, _MemberInputs(past, view.features, valid), key

    def short(self, inputs, key, j):
        past, features, valid = inputs
        src = getattr(self, f"src_{j}")
        incoming = past.index_select(2, src) * key[:, :, j:j+1]
        reverse = key.index_select(2, src) * past[:, :, j:j+1]
        weights = self.sender.index_select(0, src).transpose(0, 1).flatten(1)
        current = F.linear(incoming.flatten(2), weights)
        history = self.memory(src, j, incoming, reverse, features[:, :, j], valid)
        return current + history


class S271102(S27191):
    """Use the same core interface as 91. Construct on CPU before the optimizer."""

    def __init__(self, core, members, *, task="classification", seed=2021, frozen=False):
        super().__init__(core, members, task=task, seed=seed, frozen=frozen)
        self.graph.edge_input = _AddressedInput(self, seed)


class T24(_T24):
    """Use 102 on the formal view and the original group-only second view."""

    def __init__(self, core, members, k, *, seed=2021):
        nn.Module.__init__(self)
        self.net = S271102(core, members, task="reconstruction", seed=seed)
        self.net.native.requires_grad_(False).eval()
        self.net.embedding.requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.fh = mlp(640, k)
            self.fr = mlp(160 * len(self.net.graph.sizes), k)
        self.train()
