"""Keep the 274 relation encoder, read it through the signed forecast head."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model import Joint
from relational_scan_266 import Coupled, reference


def weight_delta(scores, weight):
    """Zero score gives an exact zero correction, including all-zero weight rows."""
    mass = weight.abs()
    row_mass = mass.sum(-1, keepdim=True)
    pi = torch.where(row_mass > 0, mass / row_mass.clamp_min(1e-30),
                     torch.full_like(weight, 1 / weight.size(-1)))
    # The maximum is a common shift and cancels in the normalised ratio.
    shifted = scores - scores.amax(-1, keepdim=True).detach()
    change = shifted.expm1()
    mean_change = (change * pi).sum(-1, keepdim=True)
    denominator = (shifted.exp() * pi).sum(-1, keepdim=True).clamp_min(1e-30)
    return weight * ((change - mean_change) / denominator)


class HorizonRead(nn.Module):
    def __init__(self, native, groups, carry):
        super().__init__()
        # Get precisely the original initial node encoder, fields and group ordering.
        source = Joint(native, groups, (16, 32, 128))
        self.native = native
        self.node, self.fields = source.node, source.fields
        self.register_buffer("ids", source.ids)
        self.register_buffer("inc", source.inc)
        num_vars, hidden = native.out.weight.shape
        membership = torch.zeros(num_vars, len(groups))
        membership[self.ids] = self.inc.T
        self.register_buffer("access", membership / membership.sum(1, keepdim=True).clamp_min(1))
        self.query = nn.Linear(hidden + native.time.in_features, 32)
        self.key = nn.Linear(32, 32, bias=False)
        nn.init.zeros_(self.key.weight)
        self.carry = carry

    def relations(self, x, use_reference=False):
        conv = self.native.embedding.value_embedding.tokenConv
        raw = x.index_select(-1, self.ids).transpose(1, 2)
        kernels = torch.einsum("cd,dvk->vck", self.node.weight, conv.weight.index_select(1, self.ids))
        padded = F.pad(raw, (kernels.size(2) - 1, 0), mode="replicate")
        values = F.conv1d(padded, kernels.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        values = values.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
        v, k, a, _, keep = self.fields(F.layer_norm(values, (16,))).chunk(5, -1)
        keep = torch.einsum("btvc,gv->btgc", keep, self.inc / self.inc.sum(1, keepdim=True)).sigmoid()
        if not self.carry:
            keep = torch.zeros_like(keep)
        batch, steps = x.shape[:2]

        def pack(tensor):
            return tensor.permute(0, 3, 1, 2).reshape(batch * 32, steps, -1).contiguous()

        scan = reference if use_reference else Coupled.apply
        r = scan(pack(v.tanh()), pack(k.tanh()), pack(a.sigmoid()), pack(torch.zeros_like(v)),
                 pack(keep), self.inc)
        return F.layer_norm(r.reshape(batch, 32, steps, -1).permute(0, 2, 3, 1), (32,))

    def forecast(self, x, diagnostics=False):
        main = self.native
        z = main.out(main.seq(main.embedding(x))).transpose(1, 2)
        base_forecast = main.time(z)
        states = self.relations(x)
        keys = torch.einsum("ig,btgd->bitd", self.access, self.key(states))
        var = F.layer_norm(main.out.weight, (main.out.in_features,))
        horizon = F.layer_norm(main.time.weight, (main.time.in_features,))
        queries = torch.cat((var[:, None].expand(-1, len(horizon), -1),
                             horizon[None].expand(len(var), -1, -1)), -1)
        queries = F.silu(self.query(queries))
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(keys.size(-1))
        delta = weight_delta(scores, main.time.weight)
        change = torch.matmul(delta, z.unsqueeze(-1)).squeeze(-1)
        result = (base_forecast + change).transpose(1, 2)
        if diagnostics:
            return result, base_forecast.transpose(1, 2), delta
        return result

    def forward(self, x):
        return self.forecast(x)
