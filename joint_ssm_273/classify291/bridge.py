"""273/ref with 288's equal-weight shared-variable bridge before group normalization."""
import torch
from torch import nn
from torch.nn import functional as F

from impute288.affine import Affine
from impute288.bridge import previous, routes
from model import Joint
import relational_scan_266 as scan_ops


def sequential(retain, write):
    state = torch.zeros_like(write[:, 0])
    seq = []
    for a, u in zip(retain.unbind(1), write.unbind(1)):
        state = a * state + u
        seq.append(state)
    return torch.stack(seq, 1)


class ClassificationBridge(Joint):
    def __init__(self, native, members, arm):
        super().__init__(native, members, (16,32,128))
        self.arm = arm
        self.query = nn.Linear(self.r,self.r,bias=False)
        self.transfer = nn.Linear(self.r,self.r,bias=False)
        nn.init.zeros_(self.transfer.weight)
        d,s,i,p = torch.tensor(routes(members),dtype=torch.long).T
        assert d.numel() and (i!=p).all()
        n = len(self.ids)
        self.register_buffer("dest",d*n+i)
        self.register_buffer("real_source",s*n+i)
        self.register_buffer("sham_source",s*n+p)
        receives = F.one_hot(d,num_classes=len(members)).T.float()
        self.register_buffer("route_mean",receives/receives.sum(1,keepdim=True).clamp_min(1))

    def signals(self,x,valid,conv,reference=False):
        b,t = x.shape[:2]
        raw = (x*valid.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
        kernels = torch.einsum("cd,dvk->vck",self.node.weight,conv.weight.index_select(1,self.ids))
        values = F.conv1d(F.pad(raw,(kernels.size(-1)-1,0),mode="replicate"),
                          kernels.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        values = values.unflatten(1,(-1,self.e)).permute(0,3,1,2)
        v,k,a,_,rate = self.fields(F.layer_norm(values,(self.e,))).chunk(5,-1)
        v,k = v.tanh(),k.tanh()
        mask = valid[:,:,None,None]
        a = 1-mask*(1-a.sigmoid())
        sizes = self.inc.sum(1,keepdim=True)
        rho = torch.einsum("btvc,gv->btgc",rate,self.inc/sizes).sigmoid()
        rho = 1-mask*(1-rho)

        def pack(z):
            return z.permute(0,3,1,2).reshape(b*self.r,t,-1).contiguous()

        scan = scan_ops.reference if reference else scan_ops.Coupled.apply
        affine = sequential if reference else Affine.apply
        base = scan(pack(v),pack(k),pack(a),pack(torch.zeros_like(v)),pack(rho),self.inc)
        base = base.reshape(b,self.r,t,-1).permute(0,2,3,1)
        if self.arm=="off":
            return F.layer_norm(base,(self.r,))*mask
        h = previous(affine(a,(1-a)*v))

        def other_members(z):
            group_sum = torch.einsum("btvc,gv->btgc",z,self.inc)
            return (group_sum.unsqueeze(3)-z.unsqueeze(2))/(sizes-1)[None,None,:,:,None]

        incoming = other_members(h)*k.unsqueeze(2)
        outgoing = other_members(k)*h.unsqueeze(2)
        keep = rho.unsqueeze(3).expand_as(incoming)
        ports = previous(affine(keep,(1-keep)*incoming)).flatten(2,3)
        history = ports.index_select(2,self.real_source if self.arm=="real" else self.sham_source)
        query = outgoing.flatten(2,3).index_select(2,self.dest)
        matched = self.query(F.layer_norm(query,(self.r,))).tanh()*history
        cross = self.transfer(torch.einsum("btlc,gl->btgc",matched,self.route_mean))
        return F.layer_norm(base+affine(rho,(1-rho)*cross),(self.r,))*mask
