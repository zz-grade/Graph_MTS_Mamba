"""Full native backbone with a parallel, fixed-subgraph relation memory."""
import torch
from torch import nn
from torch.nn import functional as F

from forecast282 import data
from forecast285.models import backbone
from model import Joint
from relational_scan_266 import Coupled


class ParallelForecast(nn.Module):
    def __init__(self, kind, groups, carry):
        super().__init__()
        data.seed()
        native = data.Regressor(7, "forecast", kind) if kind == "mamba2" else backbone(kind)
        self.native = native.cuda()
        source = Joint(self.native, groups, (16, 32, 128))
        self.node, self.fields = source.node, source.fields
        self.register_buffer("ids", source.ids)
        self.register_buffer("inc", source.inc)
        self.carry = carry
        self.read = nn.Linear(32 * len(groups), 128, bias=False)
        nn.init.zeros_(self.read.weight)

    def relation(self, x, carry):
        conv = self.native.embedding.value_embedding.tokenConv
        raw = x.index_select(-1, self.ids).transpose(1, 2)
        kernels = torch.einsum("cd,dvk->vck", self.node.weight, conv.weight.index_select(1, self.ids))
        padded = F.pad(raw, (kernels.size(2)-1, 0), mode="replicate")
        rows = F.conv1d(padded, kernels.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        rows = rows.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
        value, key, retain, _, rate = self.fields(F.layer_norm(rows, (16,))).chunk(5, -1)
        rho = torch.einsum("btvc,gv->btgc", rate, self.inc / self.inc.sum(1, keepdim=True)).sigmoid()
        batch, steps = x.shape[:2]

        def pack(tensor):
            return tensor.permute(0, 3, 1, 2).reshape(batch*32, steps, -1).contiguous()

        states = Coupled.apply(pack(value.tanh()), pack(key.tanh()), pack(retain.sigmoid()),
                               pack(torch.zeros_like(value)), pack(rho if carry else torch.zeros_like(rho)), self.inc)
        states = states.reshape(batch, 32, steps, -1).permute(0, 2, 3, 1)
        return (states if carry else (1-rho)*states), rho

    def forward(self, x, drop):
        emb = self.native.embedding
        u = (emb.value_embedding(x) + emb.position_embedding(x)) * drop
        y = self.native.seq[0](u)
        relation, _ = self.relation(x, self.carry)
        y = y + self.read(relation.flatten(2))
        out = self.native.out(self.native.seq[2](self.native.seq[1](y)))
        return self.native.time(out.transpose(1, 2)).transpose(1, 2)
