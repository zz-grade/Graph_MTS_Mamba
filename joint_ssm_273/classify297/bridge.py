"""291 aggregation over the selected edge list, including shared-variable ports."""
import torch
from torch.nn import functional as F

from classify291.bridge import ClassificationBridge, previous, sequential
from impute288.affine import Affine
from .graphs import members


class EdgeBridge(ClassificationBridge):
    def __init__(self, native, graphs):
        super().__init__(native, [members(g) for g in graphs], "real")
        ids = self.ids.tolist()
        adjacency = torch.zeros(len(graphs), len(ids), len(ids))
        self.local_edges = []
        for g, edges in enumerate(graphs):
            pairs = [(ids.index(i), ids.index(j)) for i, j in edges]
            assert len(set(pairs)) == len(pairs) and all(i < j for i,j in pairs)
            for i, j in pairs:
                adjacency[g,i,j] = adjacency[g,j,i] = 1
            self.local_edges.append(pairs)
        degree = adjacency.sum(-1)
        assert torch.equal((degree > 0).float(), self.inc)
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("degree", degree)

    def neighbor_sums(self, value, reference):
        if not reference:
            return torch.einsum("gij,btjc->btgic", self.adjacency, value)
        # Independent reference that visits only listed edges, in both directions.
        result = []
        for pairs in self.local_edges:
            slots = [[] for _ in range(value.shape[2])]
            for i,j in pairs:
                slots[i].append(value[:,:,j])
                slots[j].append(value[:,:,i])
            result.append(torch.stack([torch.stack(s).sum(0) if s else torch.zeros_like(value[:,:,0])
                                       for s in slots], dim=2))
        return torch.stack(result, dim=2)

    def signals(self, x, valid, conv, reference=False):
        raw = (x * valid.unsqueeze(-1)).index_select(-1, self.ids).transpose(1,2)
        kernels = torch.einsum("cd,dvk->vck", self.node.weight, conv.weight.index_select(1,self.ids))
        values = F.conv1d(F.pad(raw, (kernels.size(-1)-1,0), mode="replicate"),
                          kernels.flatten(0,1).unsqueeze(1), groups=raw.size(1))
        values = values.unflatten(1,(-1,self.e)).permute(0,3,1,2)
        v, k, a, _, rate = self.fields(F.layer_norm(values,(self.e,))).chunk(5,-1)
        mask = valid[:,:,None,None]
        a = 1-mask*(1-a.sigmoid())
        rho = torch.einsum("btvc,gv->btgc",rate,self.inc/self.inc.sum(1,keepdim=True)).sigmoid()
        rho = 1-mask*(1-rho)
        scan = sequential if reference else Affine.apply
        h = previous(scan(a,(1-a)*v.tanh()))
        k = k.tanh()
        incoming = self.neighbor_sums(h,reference) * k.unsqueeze(2)
        outgoing = self.neighbor_sums(k,reference) * h.unsqueeze(2)
        group_input = incoming.sum(3) / self.degree.sum(1)[None,None,:,None]
        base = scan(rho, (1-rho)*group_input)
        degree = self.degree.clamp_min(1)[None,None,:,:,None]
        keep = rho.unsqueeze(3).expand_as(incoming)
        ports = previous(scan(keep, (1-keep)*(incoming/degree))).flatten(2,3)
        history = ports.index_select(2,self.real_source)
        query = (outgoing/degree).flatten(2,3).index_select(2,self.dest)
        matched = self.query(F.layer_norm(query,(self.r,))).tanh()*history
        cross = self.transfer(torch.einsum("btlc,gl->btgc",matched,self.route_mean))
        return F.layer_norm(base+scan(rho,(1-rho)*cross),(self.r,))*mask
