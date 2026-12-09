"""Two source roles per destination member. The only arm switch changes their observations."""
import torch
from torch import nn
from torch.nn import functional as F

from classify291.bridge import ClassificationBridge, sequential
from impute288.affine import Affine
from impute288.bridge import previous


class SlotMemory(ClassificationBridge):
    def __init__(self, native, members, arm):
        super().__init__(native, members, "real")
        if arm not in ("split", "duplicate"):
            raise ValueError(arm)
        self.arm = arm
        group, variable = self.inc.nonzero(as_tuple=True)
        self.register_buffer("group", group)
        self.register_buffer("variable", variable)
        self.register_buffer("membership", F.one_hot(group, len(members)).T.float())
        port_index = torch.full_like(self.inc, -1, dtype=torch.long)
        port_index[group, variable] = torch.arange(group.numel())
        self.register_buffer("source_port", port_index.flatten()[self.real_source])
        self.register_buffer("dest_port", port_index.flatten()[self.dest])
        assert min(self.source_port.min(), self.dest_port.min()) >= 0
        gen = torch.Generator().manual_seed(2922021)
        self.role_logit = nn.Parameter(torch.randn(group.numel(), generator=gen) * .1)
        self.keep_bias = nn.Parameter(torch.zeros(self.r))
        self.read_direction = nn.Parameter(torch.zeros(self.r))

    def signals(self, x, valid, conv, reference=False):
        affine = sequential if reference else Affine.apply
        mask = valid[:, :, None, None]
        raw = (x * valid.unsqueeze(-1)).index_select(-1, self.ids).transpose(1, 2)
        kernels = torch.einsum("cd,dvk->vck", self.node.weight, conv.weight.index_select(1, self.ids))
        values = F.conv1d(F.pad(raw, (kernels.size(-1)-1, 0), mode="replicate"),
                          kernels.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        values = values.unflatten(1, (-1, self.e)).permute(0, 3, 1, 2)
        v, k, a, _, rate = self.fields(F.layer_norm(values, (self.e,))).chunk(5, -1)
        a = 1 - mask * (1 - a.sigmoid())
        h = previous(affine(a, (1-a) * v.tanh())).index_select(2, self.variable)
        k = k.tanh().index_select(2, self.variable)
        group_size = self.membership.sum(1)
        others = (group_size[self.group] - 1)[:, None]
        rate = torch.einsum("btvc,gv->btgc", rate, self.inc / group_size[:, None])
        port_rate = rate.index_select(2, self.group)

        def sum_at_group(z):
            return torch.einsum("btpc,gp->btgc", z, self.membership)

        def other_sum(z):
            return sum_at_group(z).index_select(2, self.group) - z

        role = self.role_logit.sigmoid()
        weights = torch.stack((role, 1-role), -1)
        mass = (self.membership @ weights).index_select(0, self.group) - weights
        prior = mass.clamp_min(1e-7).log()
        log_odds = (prior[:, 0] - prior[:, 1]).view(1, 1, -1, 1)
        mean_source = other_sum(h) / others if self.arm == "duplicate" else None
        memories = []
        for r, bias in enumerate((self.keep_bias, -self.keep_bias)):
            if self.arm == "split":
                source = other_sum(h * weights[:, r, None]) / mass[:, r, None].clamp_min(1e-7)
            else:
                source = mean_source
            keep = 1 - mask * (1 - (port_rate + bias).sigmoid())
            memories.append(affine(keep, (1-keep) * (source*k)))
        first, second = memories
        local_weight = (log_odds + F.linear(k, self.read_direction[None])).sigmoid()
        local = sum_at_group(torch.lerp(second, first, local_weight)) / group_size[:, None]

        outgoing = h * (other_sum(k) / others)
        query = self.query(F.layer_norm(outgoing.index_select(2, self.dest_port), (self.r,))).tanh()
        route_weight = (log_odds.index_select(2, self.source_port)
                        + F.linear(query, self.read_direction[None])).sigmoid()
        past_first, past_second = [previous(m.index_select(2, self.source_port)) for m in memories]
        matched = query * torch.lerp(past_second, past_first, route_weight)
        cross = self.transfer(torch.einsum("btlc,gl->btgc", matched, self.route_mean))
        rho = 1 - mask * (1 - rate.sigmoid())
        return F.layer_norm(local + affine(rho, (1-rho)*cross), (self.r,)) * mask
