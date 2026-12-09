"""Recipient-aware source evidence on the fixed, real routes of batch 288."""
import torch
from torch import nn
from torch.nn import functional as F

from impute288.affine import Affine
from impute288.bridge import Bridge, previous, routes
from relational_scan_266 import Coupled


class RecipientBridge(Bridge):
    def __init__(self, kind, groups):
        super().__init__(kind, groups, "real")
        self.beta = nn.Parameter(torch.zeros(()))
        ids = self.ids.tolist()
        incoming = routes(groups)
        src, dst, shared = zip(*[(s, d, i) for d, s, i, _ in incoming])
        masks = torch.tensor([[v in groups[s] and v not in groups[d] for v in ids]
                              for s, d in zip(src, dst)], dtype=torch.float32)
        outside = masks.sum(1)
        inside = torch.tensor([len(groups[s])-1 for s in src]) - outside
        # Deterministic functions of the frozen graph, rebuilt from the manifest.
        for name, tensor in dict(src=torch.tensor(src), shared=torch.tensor(shared),
                                 outside=outside, inside=inside,
                                 outside_mean=masks/outside.clamp_min(1)[:,None]).items():
            self.register_buffer(name, tensor, persistent=False)

    def weight_history(self, past, h, k, rho):
        # Linear scan with the same source retention commutes with averaging over j.
        # past is the exact old port. Compute only the extra mean over j outside D.
        h_out = torch.einsum("btvc,lv->btlc", h, self.outside_mean)
        incoming = h_out * k.index_select(2, self.shared)
        retention = rho.index_select(2, self.src)
        outside_past = previous(Affine.apply(retention, (1-retention)*incoming))
        offset = self.beta.detach().clamp_min(0)
        up, down = (self.beta-offset).exp(), (-offset).exp()
        denom = self.outside*up + self.inside*down
        mixed = (self.inside>0) & (self.outside>0)
        weight = torch.where(mixed, self.outside*(up-down)/torch.where(mixed,denom,1.), 0.)
        return past + weight[None,None,:,None]*(outside_past-past)

    def relation(self, x, carry):
        assert carry and self.mode=="real"
        conv = self.native.embedding.value_embedding.tokenConv
        raw = x.index_select(-1,self.ids).transpose(1,2)
        kernels = torch.einsum("cd,dvk->vck",self.node.weight,conv.weight.index_select(1,self.ids))
        padded = F.pad(raw,(kernels.size(2)-1,0),mode="replicate")
        rows = F.conv1d(padded,kernels.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        rows = rows.unflatten(1,(-1,16)).permute(0,3,1,2)
        v,k,a,_,rate = self.fields(F.layer_norm(rows,(16,))).chunk(5,-1)
        v,k,a = v.tanh(),k.tanh(),a.sigmoid()
        sizes = self.inc.sum(1,keepdim=True)
        rho = torch.einsum("btvc,gv->btgc",rate,self.inc/sizes).sigmoid()
        b,t = x.shape[:2]

        def pack(z):
            return z.permute(0,3,1,2).reshape(b*32,t,-1).contiguous()

        def excluding(z):
            total = torch.einsum("btvc,gv->btgc",z,self.inc)
            return (total.unsqueeze(3)-z.unsqueeze(2))/(sizes-1).clamp_min(1)[None,None,:,:,None]

        base = Coupled.apply(pack(v),pack(k),pack(a),pack(torch.zeros_like(v)),pack(rho),self.inc)
        base = base.reshape(b,32,t,-1).permute(0,2,3,1)
        h = previous(Affine.apply(a,(1-a)*v))
        incoming, outgoing = excluding(h)*k.unsqueeze(2), excluding(k)*h.unsqueeze(2)
        keep = rho.unsqueeze(3).expand_as(incoming)
        ports = previous(Affine.apply(keep,(1-keep)*incoming))
        past = ports.flatten(2,3).index_select(2,self.true_slot)
        past = self.weight_history(past,h,k,rho)
        now = outgoing.flatten(2,3).index_select(2,self.dest_slot)
        matched = self.query(F.layer_norm(now,(32,))).tanh()*past
        cross = self.transfer(torch.einsum("btlc,gl->btgc",matched,self.route_mean))
        return base+Affine.apply(rho,(1-rho)*cross),rho
