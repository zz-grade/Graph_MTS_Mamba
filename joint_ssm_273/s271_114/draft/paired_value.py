"""A readout equation for one receiver, separate from all training code."""
import torch
from torch import nn
from torch.nn import functional as F


class PartnerValue(nn.Module):
    """Use the original address, request and state. No new write or selection."""
    def __init__(self):
        super().__init__()
        self.local = nn.Linear(32, 8, bias=False)
        self.group = nn.Linear(32, 8, bias=False)
        self.content = nn.Linear(8, 8, bias=False)

    def background(self, local, groups, incidence):
        # incidence[i,g] is 1 if group g contains the receiver and sender i.
        count = incidence.sum(-1, keepdim=True)
        group_context = (incidence / count) @ self.group(groups)
        return self.local(local) + group_context

    def value(self, history, context):
        return history + (F.silu(context + self.content(history)) - F.silu(context))

    def forward(self, local, groups, incidence, old, address, alpha):
        # local: B x T x partners x 32, groups: B x T x groups x 32
        # old: B x T x 4 x 8, address: partners x 4, alpha excludes blank mass
        h = address @ old
        context = self.background(local, groups, incidence)
        return (alpha.unsqueeze(-1) * self.value(h, context)).sum(-2)
