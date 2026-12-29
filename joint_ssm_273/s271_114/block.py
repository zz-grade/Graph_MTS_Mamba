"""271-114. Use 113A's local projection at the member port and 102 inside memory."""
from typing import NamedTuple
import torch
from torch.nn import functional as F
from .parents import _AddressedInput, S271102
from .reference113 import LocalPair


class _Current(NamedTuple):
    evidence: torch.Tensor
    past: torch.Tensor
    features: torch.Tensor
    valid: torch.Tensor


class SplitInput(_AddressedInput):
    """Same unique, receiver-major edge order as 113A, without its reverse R cache."""
    def __init__(self, net, seed):
        super().__init__(net, seed)
        self.local = LocalPair(seed).to(self.sender)
        sources, targets, self.spans = [], [], []
        for j in range(len(self.ids)):
            start = len(sources)
            neighbors = getattr(self, f"src_{j}").tolist()
            sources.extend(neighbors)
            targets.extend([j] * len(neighbors))
            self.spans.append((start, len(sources)))
        for name, values in (("source", sources), ("target", targets)):
            self.register_buffer(name, torch.tensor(values, dtype=torch.long), persistent=False)

    def get_extra_state(self):
        return dict(variant="S271-114", ids=self.ids, groups=self.layout,
                    current="113A", memory="102", taps=(0,1,2))

    def states(self, graph, x, valid, conv):
        # Original group computation, original member past, key and receiver features.
        groups, inputs, key = super().states(graph, x, valid, conv)
        local = self.local(x.index_select(2, graph.ids), valid, self.source, self.target)
        return groups, _Current(local, inputs.past, inputs.features, valid), key

    def short(self, inputs, key, j):
        local, past, features, valid = inputs
        src = getattr(self, f"src_{j}")
        first, last = self.spans[j]
        weights = self.sender.index_select(0, src).transpose(0, 1).flatten(1)
        current = F.linear(local[:, :, first:last].flatten(2), weights)
        # Score writes and requests and construct values exactly as in 102.
        incoming = past.index_select(2, src) * key[:, :, j:j+1]
        reverse = key.index_select(2, src) * past[:, :, j:j+1]
        history = self.memory(src, j, incoming, reverse, features[:, :, j], valid)
        return current + history


class S271114(S271102):
    def __init__(self, core, members, *, task="classification", seed=2021, frozen=False):
        super().__init__(core, members, task=task, seed=seed, frozen=frozen)
        self.graph.edge_input = SplitInput(self, seed)


def frozen_forecaster(core, members, *, seed=2021):
    """Wrap the selected CPU Pure model exactly as in the 114 forecast run.

    This shares and freezes the supplied core in place. The inherited frozen=True
    constructor is specific to classification, so freeze after construction.
    Train the formal path with MSE, keeping autograd through the frozen SSM.
    """
    if any(p.device.type != "cpu" for p in core.parameters()):
        raise ValueError("Build on CPU before moving the wrapper to its device")
    core.eval().requires_grad_(False)
    net = S271114(core, members, task="forecast", seed=seed)
    net.embedding.requires_grad_(False)
    net.native.requires_grad_(False)
    net.frozen = True
    return net.train()
