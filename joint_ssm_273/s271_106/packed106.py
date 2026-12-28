"""Batched S271-106 reconstruction, sharing Packed105's scan and high path."""
import torch
from torch.nn import functional as F

from .s271_105 import edge_states
from .block import (
    GNN, R, WIDTH, Input106, aggregate, restore_time,
)
from .packed105 import Packed105


class Packed106(Packed105):
    """Use .reference=True to check against the per-receiver implementation."""

    def __init__(self, core, members, *, seed=2021, learn_time=True, read_mode=GNN):
        super().__init__(core, members, seed=seed, learn_time=learn_time)
        self.graph.edge_input = Input106(self, seed, learn_time, read_mode)
        self.register_buffer("receiver_ids", self.real // self.width, persistent=False)

    def _low(self, edge, fields, valid):
        a = self.graph.edge_input
        m = a.memory
        b, t = edge.shape[:2]
        n, width = self.n, self.width
        wi, wr, wx = m.scores.weight.split((R, R, 16), 1)
        parts = [wi, wr, m.value.weight]
        if m.node is not None:
            parts.append(m.node.weight[:, :R])
        # Project each real edge once. Do not duplicate the input for the reverse edge.
        proj = F.linear(edge.index_select(2, self.real), torch.cat(parts, 0))
        score = proj[..., :2] + proj[..., 2:4].index_select(2, self.back)
        ctx = F.linear(fields, wx, m.scores.bias)
        score = score + ctx.index_select(2, self.receiver_ids)
        put, request = score.unbind(-1)
        val = proj[..., 4:4+WIDTH]
        states = edge_states(put, val, valid, m.time_bias, scan=self.scan)

        # The write at t itself is never a read input at t. Only the read
        # reductions use padding, which aggregate excludes from both the
        # message denominator and the softmax.
        old = states[:, :-1]
        node = None
        if m.node is not None:
            features = proj[:, 1:, :, 4+WIDTH:] + F.linear(old, m.node.weight[:, R:])
            node = features.index_select(2, self.inverse).view(b, t-1, n, width, 2*WIDTH)
        padded = old.index_select(2, self.inverse).view(b, t-1, n, width, WIDTH)
        req = request[:, 1:].index_select(2, self.inverse).view(b, t-1, n, width)
        read = aggregate(req, padded, node, self.active)
        history = m.output(restore_time(read, valid))

        # Preserve Packed102's current shallow path. The inherited code applies
        # the two level gates, member increments and SSM after this call.
        send = a.sender.index_select(0, self.src).view(n, width, 128, R)
        ports = send.masked_fill(~self.active[:, :, None, None], 0).transpose(1, 2).flatten(2)
        current = torch.bmm(edge.view(b*t, n, -1).transpose(0, 1), ports.transpose(1, 2))
        return (current.transpose(0, 1).reshape(b, t, n, 128) + history) * valid[:, :, None, None]
