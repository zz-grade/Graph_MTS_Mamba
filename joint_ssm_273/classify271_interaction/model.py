"""Complete interaction (variant ②) in the frozen 271 graph-memory scan."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .scan import Scan
from .signals import revised_signals


class InteractionWrite(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(32, 8, bias=False)
        self.evidence = nn.Linear(32, 8, bias=False)
        self.revision = nn.Linear(8, 32, bias=False)
        nn.init.zeros_(self.revision.weight)

    def forward(self, current, keep):
        batch, length, groups, width = current.shape

        def pack(x):
            return x.transpose(1, 2).reshape(batch * groups, length, -1).contiguous()

        drive = self.evidence(F.rms_norm(current, (width,), eps=1e-5))
        state = Scan.apply(pack(current), pack(keep), pack(drive),
                           self.query.weight, self.revision.weight, True, False)
        return state.reshape(batch, groups, length, width).transpose(1, 2)


def install(net):
    """Call after frozen271.model271.attach and before constructing optimizers."""
    graph = net.graph
    if graph.mode != "no_feedback" or graph.width != 32 or hasattr(graph, "inner_write"):
        raise ValueError("Expected an unmodified 32-channel no_feedback graph from 271")
    # The measured eight channels inherited the CPU initialization of the additive arm.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2021)
        graph.inner_write = InteractionWrite().to(graph.fields.weight)
    graph.signals = MethodType(revised_signals, graph)
    return net
