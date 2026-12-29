"""S271-115. Only local 3 x 3 evidence at the shallow port. The group scan is intact."""
import torch
from torch.nn import functional as F
if "." in __package__:
    from ..s271_91.block import EdgeInput, S27191
    from ..s271_114.reference113 import LocalPair
else:
    from s271_91.block import EdgeInput, S27191
    from s271_114.reference113 import LocalPair


class LocalInput115(EdgeInput):
    """Use the same receiver-major edge list and sender parameters as 114."""
    def __init__(self, net, seed):
        super().__init__(net)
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
        return dict(variant="S271-115", ids=self.ids, groups=self.layout,
                    current="113A", memory=None, taps=(0,1,2))

    def states(self, graph, x, valid, conv):
        groups, _, _ = super().states(graph, x, valid, conv)
        local = self.local(x.index_select(2, graph.ids), valid, self.source, self.target)
        # Keep the parent interface. No partner scores, row scan or history read.
        return groups, local, None

    def short(self, local, unused_key, j):
        src = getattr(self, f"src_{j}")
        first, last = self.spans[j]
        weights = self.sender.index_select(0, src).transpose(0, 1).flatten(1)
        return F.linear(local[:, :, first:last].flatten(2), weights)


class S271115(S27191):
    def __init__(self, core, members, *, task="classification", seed=2021, frozen=False):
        super().__init__(core, members, task=task, seed=seed, frozen=frozen)
        self.graph.edge_input = LocalInput115(self, seed)


def frozen_forecaster(core, members, *, seed=2021):
    """Wrap the selected CPU Pure model exactly as in the 115 forecast run.

    This shares and freezes the supplied core in place. The inherited frozen=True
    constructor is specific to classification, so freeze after construction.
    Train the formal path with MSE, keeping autograd through the frozen SSM.
    """
    if any(p.device.type != "cpu" for p in core.parameters()):
        raise ValueError("Build on CPU before moving the wrapper to its device")
    core.eval().requires_grad_(False)
    net = S271115(core, members, task="forecast", seed=seed)
    net.embedding.requires_grad_(False)
    net.native.requires_grad_(False)
    net.frozen = True
    return net.train()
