"""Opt-in S271-105. Separate shallow directed histories, then use 102's read.

Each receiver stores one eight-vector per distinct allowed sender. The zero
time-bias arm separates histories without learning a per-pair time scale.
No state is carried across samples, and high-level group updates are unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .s271_102 import PartnerMemory, _AddressedInput, _T24, mlp
from .parents import R, prefix
from .parents import S27191


def edge_states(put, values, valid, time_bias, scan=prefix):
    """Inclusive [B,T,E,8] states. No reductions over E during storage.

    put: [B,T,E] original 102 write logits. A positive offset slows replacement.
    Invalid steps are identity updates. Scores and values on padding are ignored.
    """
    live = valid.bool().unsqueeze(-1)
    replace = torch.where(live, (put - time_bias).sigmoid(), 0.)
    drive = replace.unsqueeze(-1) * torch.where(live.unsqueeze(-1), values, 0.)
    return scan((1. - replace).unsqueeze(-1), drive)


def partner_weights(request, p, c):
    """102's empty option and four-address read, factorized without an E by E matrix."""
    alpha = F.pad(request, (0, 1)).softmax(-1)[..., :-1]
    query = (alpha.unsqueeze(-2) @ p)
    return (query @ c.transpose(-1, -2)).squeeze(-2)


def read_previous(weights, states, valid):
    """Read pre-update states. Shared for a single receiver and packed receivers."""
    past = (weights[:, 1:].unsqueeze(-1) * states[:, :-1]).sum(-2)
    history = F.pad(past, (0, 0) * (past.ndim - 2) + (1, 0))
    mask = valid.reshape(*valid.shape, *([1] * (history.ndim - 2)))
    return history * mask


class PartnerMemory105(PartnerMemory):
    """Clock offsets follow receiver order, then the original unique sender order."""

    def __init__(self, old, counts, learn_time):
        nn.Module.__init__(self)
        if not isinstance(learn_time, bool):
            raise TypeError("learn_time must be True or False")
        # Reuse even the initial draws from 102. No new random initialization.
        self.source, self.receiver = old.source, old.receiver
        self.scores, self.value, self.output = old.scores, old.value, old.output
        if len(counts) != self.receiver.size(0) or any(d < 1 for d in counts):
            raise ValueError("Every represented receiver needs at least one partner")
        self.offsets = [0]
        for degree in counts:
            self.offsets.append(self.offsets[-1] + degree)
        self.learn_time = learn_time
        bias = self.source.new_zeros(self.offsets[-1])
        if learn_time:
            self.time_bias = nn.Parameter(bias)
        else:
            self.register_buffer("time_bias", bias, persistent=False)

    @staticmethod
    def read_previous(p, c, scores, values, valid, time_bias):
        put, request = scores.unbind(-1)
        states = edge_states(put, values, valid, time_bias)
        return read_previous(partner_weights(request, p, c), states, valid)

    def forward(self, src, j, incoming, reverse, receiver_feature, valid):
        p, c = self.addresses(src, j)
        wi, wr, wx = self.scores.weight.split((R, R, 16), dim=1)
        scores = (F.linear(incoming, wi) + F.linear(reverse, wr)
                  + F.linear(receiver_feature, wx, self.scores.bias).unsqueeze(2))
        bias = self.time_bias[self.offsets[j]:self.offsets[j+1]]
        old = self.read_previous(p, c, scores, self.value(incoming), valid, bias)
        return self.output(old)


class Input105(_AddressedInput):
    def __init__(self, net, seed, learn_time):
        super().__init__(net, seed)
        counts = [getattr(self, f"src_{j}").numel() for j in range(len(self.ids))]
        self.memory = PartnerMemory105(self.memory, counts, learn_time)

    def get_extra_state(self):
        return dict(variant="S271-105", learn_time=self.memory.learn_time,
                    ids=self.ids, groups=self.layout)


class S271105(S27191):
    """Same constructor and tasks as S271102. Construct on CPU before the optimizer."""

    def __init__(self, core, members, *, task="classification", seed=2021,
                 frozen=False, learn_time=True):
        super().__init__(core, members, task=task, seed=seed, frozen=frozen)
        self.graph.edge_input = Input105(self, seed, learn_time)


class T24(_T24):
    """Optional original T24 interface. The second view still sees group states only."""

    def __init__(self, core, members, k, *, seed=2021, learn_time=True):
        nn.Module.__init__(self)
        self.net = S271105(core, members, task="reconstruction", seed=seed,
                           learn_time=learn_time)
        self.net.native.requires_grad_(False).eval()
        self.net.embedding.requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.fh = mlp(640, k)
            self.fr = mlp(160 * len(self.net.graph.sizes), k)
        self.train()
