"""Graph observation and validity mask from the measured 271 classifier."""
import torch
from torch.nn import functional as F

from relational_scan_266 import Coupled


def revised_signals(graph, x, valid):
    # The member-state scan and directed observation are identical to the archived
    # no-feedback cell. A zero *group* carry exposes that scan's instantaneous observation.
    mask = valid[:, :, None, None]
    raw = (x*valid.unsqueeze(-1)).index_select(-1, graph.ids).transpose(1, 2)
    weights = torch.einsum("cd,dvk->vck", graph.node_weight, graph.kernels)
    value = F.conv1d(F.pad(raw, (weights.size(-1)-1, 0), mode="replicate"),
                     weights.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
    value = value.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
    v, k, a, _, rate = graph.fields(F.layer_norm(value, (16,))).chunk(5, -1)
    inc = graph.incidence
    rho = torch.einsum("btvc,gv->btgc", rate, inc/inc.sum(1, keepdim=True)).sigmoid()
    keep = 1-mask*(1-rho)
    batch, length = x.shape[:2]

    def field(y):
        return y.permute(0, 3, 1, 2).reshape(batch*graph.width, length, -1).contiguous()

    obs = Coupled.apply(field(v.tanh()), field(k.tanh()), field(1-mask*(1-a.sigmoid())),
                        field(torch.zeros_like(v)), field(torch.zeros_like(rho)), inc)
    obs = obs.reshape(batch, graph.width, length, -1).permute(0, 2, 3, 1)
    state = graph.inner_write((1-keep)*obs, keep)
    return F.layer_norm(state, (graph.width,))*mask
