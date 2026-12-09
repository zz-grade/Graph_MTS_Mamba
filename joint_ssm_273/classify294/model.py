import torch
from torch import nn
from torch.nn import functional as F

from classify291.bridge import ClassificationBridge, sequential
from impute288.affine import Affine
from impute288.bridge import previous, routes
import relational_scan_266 as scan_ops


class IdentityMemory(ClassificationBridge):
    def __init__(self,native,members,learn):
        super().__init__(native,members,"real")
        if learn:
            self.bias=nn.Parameter(torch.zeros(()))
        else:
            self.register_buffer("bias",torch.zeros(()))
        pairs=[(d,s) for d,s,_,_ in routes(members)]
        index={pair:i for i,pair in enumerate(sorted(set(pairs)))}
        ids=torch.tensor([index[pair] for pair in pairs])
        incidence=F.one_hot(ids,len(index)).T.float()
        self.register_buffer("pair_ids",ids)
        self.register_buffer("pair_mean",incidence/incidence.sum(1,keepdim=True))

    def compute(self,x,valid,conv,reference=False):
        b,t=x.shape[:2]
        raw=(x*valid.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
        kernels=torch.einsum("cd,dvk->vck",self.node.weight,conv.weight.index_select(1,self.ids))
        values=F.conv1d(F.pad(raw,(kernels.size(-1)-1,0),mode="replicate"),
                        kernels.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        values=values.unflatten(1,(-1,self.e)).permute(0,3,1,2)
        v,k,a,_,rate=self.fields(F.layer_norm(values,(self.e,))).chunk(5,-1)
        v,k=v.tanh(),k.tanh()
        mask=valid[:,:,None,None]
        a=1-mask*(1-a.sigmoid())
        sizes=self.inc.sum(1,keepdim=True)
        log_rate=torch.einsum("btvc,gv->btgc",rate,self.inc/sizes)
        rho=1-mask*(1-log_rate.sigmoid())
        rho_j=1-mask*(1-(log_rate+self.bias).sigmoid())
        def pack(z):
            return z.permute(0,3,1,2).reshape(b*self.r,t,-1).contiguous()
        scan=scan_ops.reference if reference else scan_ops.Coupled.apply
        affine=sequential if reference else Affine.apply
        local=scan(pack(v),pack(k),pack(a),pack(torch.zeros_like(v)),pack(rho),self.inc)
        local=local.reshape(b,self.r,t,-1).permute(0,2,3,1)
        h=previous(affine(a,(1-a)*v))
        def others(z):
            summed=torch.einsum("btvc,gv->btgc",z,self.inc)
            return (summed.unsqueeze(3)-z.unsqueeze(2))/(sizes-1)[None,None,:,:,None]
        incoming=others(h)*k.unsqueeze(2)
        outgoing=others(k)*h.unsqueeze(2)
        keep=rho.unsqueeze(3).expand_as(incoming)
        ports=previous(affine(keep,(1-keep)*incoming)).flatten(2,3)
        p=ports.index_select(2,self.real_source)
        q=self.query(F.layer_norm(outgoing.flatten(2,3).index_select(2,self.dest),(self.r,))).tanh()
        def pair_avg(z):
            return torch.einsum("btlc,pl->btpc",z,self.pair_mean).index_select(2,self.pair_ids)
        def project(z):
            return self.transfer(torch.einsum("btlc,gl->btgc",z,self.route_mean))
        qbar,pbar=pair_avg(q),pair_avg(p)
        identity=project((q-qbar)*(p-pbar))
        if reference:
            common=project(qbar*pbar)
            state=local+affine(rho,(1-rho)*common)+affine(rho_j,(1-rho_j)*identity)
        else:
            # Keep 291's numerics. D = EMA_new(J)-EMA_old(J) satisfies this exact recurrence.
            full=project(q*p)
            old=affine(rho,(1-rho)*full)
            old_j=affine(rho,(1-rho)*identity)
            diff=affine(rho_j,(rho_j-rho)*(previous(old_j)-identity))
            state=local+old+diff
        return F.layer_norm(state,(self.r,))*mask,rho,rho_j

    def signals(self,x,valid,conv,reference=False):
        return self.compute(x,valid,conv,reference)[0]
