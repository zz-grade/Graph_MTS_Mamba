"""S271-106. Read independent S271-105 histories without the four-address map.

A node is a distinct directed edge i -> j. Its neighbors are the other
edges into j. One message pass changes the read logits, never the writes.
The 'direct' arm reads the exact same histories without any graph messages.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .parents import R
from .parents import S27191
from .parents import T24 as _T24, mlp
from .s271_105 import Input105, edge_states

WIDTH = 8
DIRECT = "direct"
GNN = "gnn"


def neighbor_logits(node, active=None):
    """Dot each query with the mean of the OTHER incident messages.

    node: [B,T,(receivers),partners,16]. active: optional [receivers,partners].
    All directed pairs here have already been deduplicated. No E x E tensor.
    """
    query, msg = node.chunk(2, dim=-1)
    if active is None:
        denom = max(msg.size(-2) - 1, 1)
    else:
        msg = msg.masked_fill(~active.unsqueeze(-1), 0.)
        denom = (active.sum(-1, keepdim=True) - 1).clamp_min(1).unsqueeze(-1)
    other = (msg.sum(dim=-2, keepdim=True) - msg) / denom
    delta = (query * other).sum(-1) / math.sqrt(WIDTH)
    return delta if active is None else delta.masked_fill(~active, 0.)


def aggregate(request, old, node=None, active=None):
    """Read the original eight-vectors. A zero-logit empty option is retained."""
    if node is not None:
        request = request + neighbor_logits(node, active)
    if active is not None:
        request = request.masked_fill(~active, -torch.inf)
    weights = F.pad(request, (0, 1)).softmax(-1)[..., :-1]
    return (weights.unsqueeze(-1) * old).sum(-2)


def restore_time(read, valid):
    """Align reads of states 0..T-2 with output steps 1..T-1."""
    result = F.pad(read, (0, 0) * (read.ndim - 2) + (1, 0))
    return result * valid.reshape(*valid.shape, *([1] * (result.ndim - 2)))


class EdgeRead106(nn.Module):
    """Reuse 105's score, value, timing and output tensors, without its addresses."""

    def __init__(self, old, seed, read_mode):
        super().__init__()
        if read_mode not in (DIRECT, GNN):
            raise ValueError("read_mode must be 'direct' or 'gnn'")
        self.read_mode = read_mode
        self.scores, self.value, self.output = old.scores, old.value, old.output
        self.offsets, self.learn_time = old.offsets, old.learn_time
        if self.learn_time:
            self.time_bias = old.time_bias
        else:
            self.register_buffer("time_bias", old.time_bias, persistent=False)
        self.node = None
        if read_mode == GNN:
            # Two different maps Q and M. Sharing them would make a two-edge
            # dot product symmetric. Neither map changes the stored values.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.node = nn.Linear(R + WIDTH, 2 * WIDTH, bias=False).to(self.value.weight)

    def forward(self, src, j, incoming, reverse, receiver_feature, valid):
        # src is the inherited sorted layout. No address embedding is consulted.
        begin, end = self.offsets[j:j+2]
        if src.numel() != end - begin:
            raise ValueError("Unexpected number of partners")
        wi, wr, wx = self.scores.weight.split((R, R, 16), dim=1)
        scores = (F.linear(incoming, wi) + F.linear(reverse, wr)
                  + F.linear(receiver_feature, wx, self.scores.bias).unsqueeze(2))
        put, request = scores.unbind(-1)
        states = edge_states(put, self.value(incoming), valid, self.time_bias[begin:end])
        old = states[:, :-1]
        node = None
        if self.node is not None:
            node = self.node(torch.cat((incoming[:, 1:], old), dim=-1))
        read = aggregate(request[:, 1:], old, node)
        return self.output(restore_time(read, valid))


class Input106(Input105):
    def __init__(self, net, seed, learn_time, read_mode):
        super().__init__(net, seed, learn_time)
        self.memory = EdgeRead106(self.memory, seed, read_mode)

    def get_extra_state(self):
        return dict(variant="S271-106", read_mode=self.memory.read_mode,
                    learn_time=self.memory.learn_time, ids=self.ids, groups=self.layout)


class S271106(S27191):
    """Use the 105 task ports. Build on CPU before constructing the optimizer."""

    def __init__(self, core, members, *, task="classification", seed=2021,
                 frozen=False, learn_time=True, read_mode=GNN):
        super().__init__(core, members, task=task, seed=seed, frozen=frozen)
        self.graph.edge_input = Input106(self, seed, learn_time, read_mode)


class T24(_T24):
    """Original T24 objective. Only the formal view uses the shallow read."""

    def __init__(self, core, members, k, *, seed=2021, learn_time=True, read_mode=GNN):
        nn.Module.__init__(self)
        self.net = S271106(core, members, task="reconstruction", seed=seed,
                           learn_time=learn_time, read_mode=read_mode)
        self.net.native.requires_grad_(False).eval()
        self.net.embedding.requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.fh = mlp(640, k)
            self.fr = mlp(160 * len(self.net.graph.sizes), k)
        self.train()
