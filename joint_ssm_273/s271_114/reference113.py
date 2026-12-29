"""271-113A/B on 102. Construct on CPU before moving to the chosen device."""
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from .parents import EdgeInput, S271102, _AddressedInput, _GraphView


class LocalPair(nn.Module):
    """One learned bilinear form per channel, shared by every ordered pair."""
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 113)
            self.proj = nn.Linear(9, 32, bias=False)

    def forward(self, x, valid, source, target):
        # [batch, time, nodes, 3] in order t,t-1,t-2. No window wraps.
        x = x.masked_fill(~valid.bool().unsqueeze(-1), 0.)
        window = F.pad(x, (0, 0, 2, 0)).unfold(1, 3, 1).flip(-1)
        left = window.index_select(2, source)
        right = window.index_select(2, target)
        pair = left.unsqueeze(-1) * right.unsqueeze(-2)
        # Mask the whole current slot as well as individual padded taps.
        pair = pair.flatten(-2) * valid[:, :, None, None].to(x)
        return self.proj(pair)


def local_change(module, e, r, eligible, source, target, reverse, n):
    """77B with only the two differences feeding M derived from r. G still sees e."""
    dr = r.diff(dim=1)
    changes = torch.cat([dr[:, :-1], dr[:, 1:]], -1)
    d = F.silu(module.time(changes)) * eligible[:, :, None, None]
    out = d.unflatten(2, (n, n-1)).mean(3)
    inc = d.index_select(2, reverse).unflatten(2, (n, n-1)).mean(3)
    member = F.silu(module.node(torch.cat([out, inc], -1)))
    context = torch.cat([d, member.index_select(2, source), member.index_select(2, target)], -1)
    product = module.g(e[:, 2:]) * module.m(context)
    return F.pad(module.out(product.mean(2)), (0, 0, 2, 0))


class _LocalChangeView(_GraphView):
    """Short-lived view for the single ordered group pass in EdgeInput.states."""
    def __init__(self, graph, adapter, relations):
        super().__init__(graph)
        self.adapter, self.relations, self.at = adapter, relations, 0

    def change(self, e, eligible, source, target, reverse, n, mode):
        if mode != "real" or n != self.graph.sizes[self.at]:
            raise ValueError("Unexpected group traversal for 271-113B")
        ids = getattr(self.adapter, f"group_edges_{self.at}")
        self.at += 1
        local = self.relations.index_select(2, ids)
        return local_change(self.graph.change, e, local, eligible, source, target, reverse, n)


class _LocalInputs(NamedTuple):
    pairs: torch.Tensor
    features: torch.Tensor
    valid: torch.Tensor


class LocalInput(_AddressedInput):
    def __init__(self, net, seed, variant):
        super().__init__(net, seed)
        if variant not in ("A", "B"):
            raise ValueError("Use A (shallow) or B (shallow and M)")
        self.variant = variant
        self.local = LocalPair(seed).to(self.sender)
        # Deduplicate only the shallow ordered edges, in receiver-major order.
        pairs, self.spans = [], []
        for j in range(len(self.ids)):
            start = len(pairs)
            pairs.extend((i, j) for i in getattr(self, f"src_{j}").tolist())
            self.spans.append((start, len(pairs)))
        index = {p:k for k,p in enumerate(pairs)}
        if len(index) != len(pairs) or any(i == j for i, j in pairs):
            raise ValueError("Malformed shallow layout")
        for name, items in (("source", [i for i,j in pairs]),
                            ("target", [j for i,j in pairs]),
                            ("reverse", [index[j,i] for i,j in pairs])):
            self.register_buffer(name, torch.tensor(items, dtype=torch.long), persistent=False)
        # Group indices are compact graph indices, not original dataset column numbers.
        for k in range(len(net.graph.sizes)):
            s, d = getattr(net.graph, f"indices{k}")[:2].tolist()
            lookup = torch.tensor([index[i,j] for i,j in zip(s,d)], dtype=torch.long)
            self.register_buffer(f"group_edges_{k}", lookup, persistent=False)

    def get_extra_state(self):
        return dict(variant="S271-113"+self.variant, ids=self.ids, groups=self.layout, taps=(0,1,2))

    def states(self, graph, x, valid, conv):
        local = self.local(x.index_select(2, graph.ids), valid, self.source, self.target)
        view = _LocalChangeView(graph, self, local) if self.variant == "B" else _GraphView(graph)
        groups, _, _ = EdgeInput.states(self, view, x, valid, conv)
        if self.variant == "B" and x.shape[1] >= 4 and view.at != len(graph.sizes):
            raise ValueError("Incomplete M update")
        return groups, _LocalInputs(local, view.features, valid), local.index_select(2, self.reverse)

    def short(self, inputs, reverse, j):
        pairs, features, valid = inputs
        src = getattr(self, f"src_{j}")
        start, stop = self.spans[j]
        incoming, outgoing = pairs[:, :, start:stop], reverse[:, :, start:stop]
        weights = self.sender.index_select(0, src).transpose(0, 1).flatten(1)
        current = F.linear(incoming.flatten(2), weights)
        history = self.memory(src, j, incoming, outgoing, features[:, :, j], valid)
        return current + history


class S271113(S271102):
    """A and B have identical parameters and differ only in the source of M's changes."""
    def __init__(self, core, members, *, variant, task="classification", seed=2021, frozen=False):
        super().__init__(core, members, task=task, seed=seed, frozen=frozen)
        self.graph.edge_input = LocalInput(self, seed, variant)
