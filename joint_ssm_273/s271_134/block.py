"""271-134. One dynamic directed support before all three 102 paths.

Small-graph reference implementation. Matrices are indexed [..., receiver,
source]. Edges retain their variable indices when the top-k order changes.
The forward pass is sparse in value, not in allocated activation storage.
"""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

if "." in __package__:
    from ..s271_76_base.block import D, R, prefix
    from ..s271_106.s271_102 import S271102
else:
    from s271_76_base.block import D, R, prefix
    from s271_106.s271_102 import S271102


class Selection(NamedTuple):
    logits: torch.Tensor       # last entry is the zero-message option
    weights: torch.Tensor      # only actual edges
    unused: torch.Tensor       # null probability, also 1 for ineligible steps


def sparse_choice(logits, k, eligible):
    """Exact sparsemax over the best k real logits plus the always available null.

    Use the dense softmax Jacobian only in backward. The diagonal is already
    masked in logits. Never gather only the k messages in the surrogate.
    """
    with torch.no_grad():
        top, idx = logits[..., :-1].topk(k, dim=-1)
        candidates = torch.cat((top, logits[..., -1:]), -1)
        candidates = candidates - candidates.amax(-1, keepdim=True)
        z = candidates.sort(dim=-1, descending=True).values
        ranks = torch.arange(1, k + 2, device=z.device, dtype=z.dtype)
        offsets = z.cumsum(-1) - 1
        count = (ranks * z > offsets).sum(-1, keepdim=True).clamp_min(1)
        tau = offsets.gather(-1, count - 1) / count
        chosen = (candidates - tau).clamp_min(0)
        hard = torch.zeros_like(logits[..., :-1]).scatter(-1, idx, chosen[..., :-1])
    if torch.is_grad_enabled() and logits.requires_grad:
        prob = logits.softmax(-1)[..., :-1]
        hard = hard + (prob - prob.detach())
    w = hard * eligible[..., None, None]
    return Selection(logits, w, (1 - w.sum(-1)).clamp(0, 1))


class ReceiverRouter(nn.Module):
    def __init__(self, prior, k, seed):
        super().__init__()
        n = prior.size(0)
        if not isinstance(k, int) or isinstance(k, bool) or not 0 < k < n:
            raise ValueError("expected 1 <= k < number of variables")
        if not torch.isfinite(prior).all() or prior.abs().max() > 1.000001:
            raise ValueError("invalid DCCA coefficients")
        self.k = k
        self.register_buffer("rho", prior.detach().clone().float())
        self.register_buffer("diagonal", torch.eye(n, dtype=torch.bool), persistent=False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 134)
            self.query = nn.Linear(R, 16, bias=False)
            self.key = nn.Linear(R, 16, bias=False)
            self.null = nn.Linear(R, 1)
            nn.init.zeros_(self.null.bias)
        self.prior_scale = nn.Parameter(torch.tensor([0.5, 0.]))

    def forward(self, past, current, valid):
        # Sender at t-1, receiver at t. TRAIN statistics are constant buffers.
        scores = (self.query(current) @ self.key(past).transpose(-2, -1)) / math.sqrt(16)
        scores = scores + self.prior_scale[0] * self.rho.abs() + self.prior_scale[1] * self.rho
        scores = scores.masked_fill(self.diagonal, -torch.inf)
        logits = torch.cat((scores, self.null(current)), -1)
        eligible = valid.bool() & (valid.bool().long().cumsum(1) > 1)
        return sparse_choice(logits, self.k, eligible)


class Branches(NamedTuple):
    current: torch.Tensor
    recall: torch.Tensor
    high: torch.Tensor
    partner_state: torch.Tensor
    group_state: torch.Tensor


class S271134(S271102):
    """Opt-in 102 variant. One persistent incoming star per receiver.

    The parent supplies the all-pair parameter bank and one 32-D read port
    per member. The stars are built in branches(), never by expanding a
    member list into a clique. Construct on CPU before moving to the device.
    """
    def __init__(self, core, prior, *, k=2, task="forecast", seed=2021):
        n = core.embedding.value_embedding.tokenConv.in_channels
        if prior.shape != (n, n) or not prior.is_floating_point():
            raise ValueError("DCCA matrix must follow the N input columns")
        super().__init__(core, [list(range(n))], task=task, seed=seed)
        self.router = ReceiverRouter(prior.cpu(), k, seed)

    def get_extra_state(self):
        return {"variant": "S271-134", "k": self.router.k, "task": self.task}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Incompatible 134 variant, k or task")

    def encode(self, x, valid):
        """Causal variable features and previous member states from 91/102."""
        conv = self.embedding.value_embedding.tokenConv
        kernels = torch.einsum("cd,dvk->vck", self.graph.node_weight, conv.weight)
        raw = (x * valid[..., None]).transpose(1, 2)
        value = F.conv1d(F.pad(raw, (kernels.size(-1)-1, 0), mode="replicate"),
                         kernels.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        value = value.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
        features = F.layer_norm(value, (16,))
        v, key, a, _, beta = self.graph.fields(features).chunk(5, -1)
        write = valid[..., None, None] * (1 - a.sigmoid())
        states = prefix(1 - write, write * v.tanh())
        past = F.pad(states[:, :-1], (0, 0, 0, 0, 1, 0))
        return features, past, key.tanh(), beta.sigmoid()

    def _partners(self, features, e, w):
        """Keep 102's four shared rows per receiver and strictly past reads."""
        mem = self.graph.edge_input.memory
        addr = (mem.receiver[:, None] * mem.source[None, :]).log_softmax(-1)
        p = addr.exp()
        c = addr.masked_fill(self.router.diagonal[..., None], -torch.inf).softmax(1)
        wi, wr, wx = mem.scores.weight.split((R, R, 16), 1)
        # A rejected reverse edge must not remain in the score of an admitted one.
        reverse = (e * w[..., None]).transpose(2, 3)
        scores = (F.linear(e, wi) + F.linear(reverse, wr) +
                  F.linear(features, wx, mem.scores.bias).unsqueeze(3))
        put, request = scores.unbind(-1)
        strength = w * put.sigmoid()
        keep = 1 - torch.einsum("btij,ijr->btir", strength, c)
        drive = torch.einsum("btijv,ijr->btirv", mem.value(e) * strength[..., None], c)
        state = prefix(keep[..., None], drive)
        old = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), 1)
        # Weighted query, with the original extra null of unit unnormalized mass.
        # Rejected candidates affect neither the numerator nor the denominator.
        exp_request = request.float() if request.element_size() < 4 else request
        q = w * exp_request.clamp(max=40).exp()
        q = (q / (1 + q.sum(-1, keepdim=True))).to(e.dtype)
        query = torch.einsum("btij,ijr->btir", q, p)
        return mem.output((query[..., None] * old).sum(-2)), state

    def _change(self, e, w):
        """77B change on receiver stars. Do not difference two ranked slots."""
        if e.size(1) < 3:
            return torch.zeros_like(e[..., 0, :])
        change = self.graph.change
        live = w.detach() > 0
        continuous = live[:, 2:] & live[:, 1:-1] & live[:, :-2]
        diff = e.diff(dim=1)
        d = F.silu(change.time(torch.cat((diff[:, :-1], diff[:, 1:]), -1)))
        d = d * continuous[..., None]
        # In each directed star a sender only sends, the root only receives.
        # Use separate halves of the original 32 -> 32 endpoint projection.
        weight = w[:, 2:, :, :, None]
        outgoing, incoming = change.node.weight.chunk(2, 1)
        leaf = F.silu(F.linear(d, outgoing))
        root = F.silu(F.linear((weight * d).sum(3), incoming))
        context = torch.cat((d, leaf, root.unsqueeze(3).expand_as(leaf)), -1)
        product = change.g(e[:, 2:]) * change.m(context)
        msg = (product * continuous[..., None] * weight).sum(3)
        return F.pad(change.out(msg), (0, 0, 0, 0, 2, 0))

    def branches(self, features, e, beta, w):
        """Apply one admission matrix everywhere, before mixing messages."""
        weighted = w[..., None] * e
        current = torch.einsum("btijr,jdr->btid", weighted, self.graph.edge_input.sender)
        recall, partner = self._partners(features, e, w)
        mass = w.sum(-1, keepdim=True)
        update = weighted.sum(3) + self._change(e, w)
        # No admitted edge => hold both states and return no graph message.
        group = prefix(1 - (1 - beta) * mass, (1 - beta) * update)
        high = mass * F.layer_norm(group, (R,))
        return Branches(current, recall, high, partner, group)

    def inspect_graph(self, x, valid=None):
        valid = self._valid(x, valid)
        features, past, key, beta = self.encode(x, valid)
        sel = self.router(past, key, valid)
        e = key.unsqueeze(3) * past.unsqueeze(2)
        return sel, self.branches(features, e, beta, sel.weights)

    def relation_states(self, x, valid=None):
        return self.inspect_graph(x, valid)[1].high

    def tokens(self, x, valid=None):
        _, paths = self.inspect_graph(x, valid)
        conv = self.embedding.value_embedding.tokenConv
        wt, wg = self.read_pair.weight.split(D, dim=1)
        # Same two linear maps as 102, composed once per call before applying
        # to each time step. Keep the main embedding's original padding.
        kernels = torch.einsum("hd,dik->ihk", wt, conv.weight)
        padded = F.pad(x.transpose(1, 2), conv._reversed_padding_repeated_twice,
                       mode="replicate")
        ref = F.conv1d(padded, kernels.flatten(0, 1).unsqueeze(1), groups=x.size(-1))
        ref = ref.unflatten(1, (-1, D)).permute(0, 3, 1, 2)
        ports = torch.stack([self.outputs[str(i)].weight for i in range(x.size(-1))])
        high = torch.einsum("btir,idr->btid", paths.high, wg @ ports)
        update = self.graph.edge_input.levels(ref, high, paths.current + paths.recall)
        delta = (F.silu(ref + update) - F.silu(ref)).sum(2)
        base = self.embedding.value_embedding(x)
        return self.embedding.dropout(base + self.embedding.position_embedding(x) + delta)
