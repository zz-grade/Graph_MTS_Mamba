"""Optional batched S271-105 reconstruction adapter, same frozen ports as Packed102.

Only the low path changes. Recurrence runs on distinct real edges, in exactly
the same receiver/sender order as the reference. No dataset-specific rules.
"""
import torch
from torch.nn import functional as F

from .s271_105 import Input105, edge_states, read_previous
from .packed import Packed102


def tree_scan(keep, drive):
    """Inclusive affine scan. Pair adjacent steps, then fill in the even positions.

    Total work over time is linear (T + T/2 + ...), with logarithmic depth.
    The shared per-receiver reference uses the project's original prefix.
    """
    t = drive.size(1)
    if t < 2:
        return drive
    pairs = t // 2
    right = keep[:, 1::2]
    before = slice(0, 2 * pairs, 2)
    odd = tree_scan(right * keep[:, before],
                    drive[:, 1::2] + right * drive[:, before])
    even = drive[:, 2::2] + keep[:, 2::2] * odd[:, :(t - 1) // 2]
    even = torch.cat((drive[:, :1], even), dim=1)
    union = torch.stack((even[:, :pairs], odd), dim=2).flatten(1, 2)
    return torch.cat((union, even[:, -1:]), dim=1) if t % 2 else union


class Packed105(Packed102):
    def __init__(self, core, members, *, seed=2021, learn_time=True):
        super().__init__(core, members, seed=seed)
        self.graph.edge_input = Input105(self, seed, learn_time)
        real = self.active.flatten().nonzero().flatten()
        inverse = torch.zeros_like(self.src)
        inverse[real] = torch.arange(real.numel())
        back = inverse[self.rev[real]]
        if not torch.equal(real[back], self.rev[real]):
            raise ValueError("Inconsistent directed-pair mapping")
        for name, value in (("real", real), ("inverse", inverse), ("back", back)):
            self.register_buffer(name, value, persistent=False)
        self.scan = tree_scan

    def _low(self, edge, fields, valid):
        a = self.graph.edge_input
        m = a.memory
        b, t = edge.shape[:2]
        n, width = self.n, self.width
        absent = ~self.active.unsqueeze(-1)
        source = m.source.index_select(0, self.src).view(n, width, 4)
        logp = F.log_softmax(source * m.receiver[:, None], -1).masked_fill(absent, -torch.inf)
        p, c = logp.exp(), logp.softmax(1)
        wi, wr, wx = m.scores.weight.split((32, 32, 16), 1)
        both = torch.cat((wi, wr, m.value.weight), 0)
        inc, rev, val = F.linear(edge.index_select(2, self.real), both).split((2, 2, 8), -1)
        score = inc + rev.index_select(2, self.back)
        context = F.linear(fields, wx, m.scores.bias)
        score = score + context.index_select(2, self.real // width)
        put, request = score.unbind(-1)
        states = edge_states(put, val, valid, m.time_bias, scan=self.scan)

        # Only pad for the two per-receiver reductions. Padded addresses are zero.
        req = request.index_select(2, self.inverse).view(b, t, n, width)
        req = req.masked_fill(~self.active, -torch.inf)
        alpha = F.pad(req, (0, 1)).softmax(-1)[..., :-1]
        alpha = alpha.view(b*t, n, width).transpose(0, 1)
        weights = torch.bmm(torch.bmm(alpha, p), c.transpose(1, 2))
        weights = weights.transpose(0, 1).reshape(b, t, n, width)
        padded = states.index_select(2, self.inverse).view(b, t, n, width, 8)
        history = m.output(read_previous(weights, padded, valid))

        # Keep the original current term, level gate, high path and writeback.
        send = a.sender.index_select(0, self.src).view(n, width, 128, 32)
        ports = send.masked_fill(absent.unsqueeze(-1), 0).transpose(1, 2).flatten(2)
        current = torch.bmm(edge.view(b*t, n, -1).transpose(0, 1), ports.transpose(1, 2))
        return (current.transpose(0, 1).reshape(b, t, n, 128) + history) * valid[:, :, None, None]
