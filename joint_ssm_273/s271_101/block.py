"""Wire the single-group S271-101 prototype into S271-91 without duplicating its scan."""
import torch
from torch import nn

from .episode_read import EpisodeIncrement

if "." in __package__:
    from ..s271_91 import S27191
else:
    from s271_91 import S27191


class GroupEpisodes(nn.Module):
    """Share parameters across groups. Histories remain local to each group and sample."""

    def __init__(self, incidence, width):
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")
        self.read = EpisodeIncrement(dim=32, width=width)
        self.count = len(incidence)
        for g, row in enumerate(incidence):
            ids = row.nonzero().flatten()
            if len(ids) < 2:
                raise ValueError("Expected at least two members in each fixed group")
            self.register_buffer(f"members_{g}", ids, persistent=False)

    def forward(self, past, key, valid):
        increments = []
        for g in range(self.count):
            ids = getattr(self, f"members_{g}")
            increments.append(self.read(past.index_select(2, ids),
                                        key.index_select(2, ids), valid))
        return torch.stack(increments, dim=2)


def attach_episodes(net, *, width=32, seed=2021):
    """Install once on a 91 model, including T24.net, before optimizer construction."""
    if not isinstance(net, S27191):
        raise TypeError("Expected S27191 or T24.net")
    edge = net.graph.edge_input
    if hasattr(edge, "episode"):
        raise ValueError("An episode module is already installed")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        module = GroupEpisodes(net.graph.incidence, width)
    edge.episode = module.to(edge.sender).train(net.training)
    return net


class S271101(S27191):
    """The 91 interface with the 100 + 101 increment enabled on the high path only."""

    def __init__(self, core, members, *, task="classification", seed=2021,
                 frozen=False, width=32):
        super().__init__(core, members, task=task, seed=seed, frozen=frozen)
        attach_episodes(self, width=width, seed=seed)
