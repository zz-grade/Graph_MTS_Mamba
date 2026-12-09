"""Read previous incoming evidence at a shared variable into a recipient group's current write."""
import random

import torch
from torch import nn
from torch.nn import functional as F

from forecast286.model import ParallelForecast
from relational_scan_266 import Coupled
from .affine import Affine


def routes(groups):
    ids=sorted(set().union(*groups))
    rows=[]
    for dest, members in enumerate(groups):
        for src, source in enumerate(groups):
            if src==dest:
                continue
            common=sorted(set(members)&set(source))
            perm=common.copy()
            rng=random.Random(2021+1009*dest+37*src)
            # A fixed derangement of shared IDs for this ordered pair of groups.
            for j in range(len(perm)-1,0,-1):
                k=rng.randrange(j)
                perm[j],perm[k]=perm[k],perm[j]
            for i,p in zip(common,perm):
                rows.append((dest,src,ids.index(i),ids.index(p)))
    return rows


def previous(s):
    return torch.cat((torch.zeros_like(s[:,:1]),s[:,:-1]),dim=1)


class Bridge(ParallelForecast):
    def __init__(self,kind,groups,mode):
        super().__init__(kind,groups,True)
        self.native.time=nn.Identity()
        self.mode=mode
        width=self.read.in_features//len(groups)
        self.query=nn.Linear(width,width,bias=False)
        self.transfer=nn.Linear(width,width,bias=False)
        nn.init.zeros_(self.transfer.weight)
        rs=routes(groups)
        assert rs
        n=len(self.ids)
        d,s,i,p=torch.tensor(rs,dtype=torch.long).T
        for name,values in (("dest_slot",d*n+i),("true_slot",s*n+i),("sham_slot",s*n+p)):
            self.register_buffer(name,values)
        incidence=F.one_hot(d,len(groups)).T.float()
        self.register_buffer("route_mean",incidence/incidence.sum(1,keepdim=True).clamp_min(1))

    def relation(self,x,carry):
        assert carry
        conv=self.native.embedding.value_embedding.tokenConv
        raw=x.index_select(-1,self.ids).transpose(1,2)
        kernels=torch.einsum("cd,dvk->vck",self.node.weight,conv.weight.index_select(1,self.ids))
        padded=F.pad(raw,(kernels.size(2)-1,0),mode="replicate")
        rows=F.conv1d(padded,kernels.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        rows=rows.unflatten(1,(-1,16)).permute(0,3,1,2)
        v,k,a,_,rate=self.fields(F.layer_norm(rows,(16,))).chunk(5,-1)
        v,k,a=v.tanh(),k.tanh(),a.sigmoid()
        sizes=self.inc.sum(1,keepdim=True)
        rho=torch.einsum("btvc,gv->btgc",rate,self.inc/sizes).sigmoid()
        b,t=x.shape[:2]
        def pack(z):
            return z.permute(0,3,1,2).reshape(b*32,t,-1).contiguous()
        base=Coupled.apply(pack(v),pack(k),pack(a),pack(torch.zeros_like(v)),pack(rho),self.inc)
        base=base.reshape(b,32,t,-1).permute(0,2,3,1)
        if self.mode=="off":
            return base,rho

        h=previous(Affine.apply(a,(1-a)*v))
        # At member i: incoming j_past -> i_now and outgoing i_past -> j_now.
        def excluding(z):
            summed=torch.einsum("btvc,gv->btgc",z,self.inc)
            return (summed.unsqueeze(3)-z.unsqueeze(2))/(sizes-1).clamp_min(1)[None,None,:,:,None]
        incoming=excluding(h)*k.unsqueeze(2)
        outgoing=excluding(k)*h.unsqueeze(2)
        port_rho=rho.unsqueeze(3).expand_as(incoming)
        ports=previous(Affine.apply(port_rho,(1-port_rho)*incoming))
        source_slots=self.true_slot if self.mode=="real" else self.sham_slot
        past=ports.flatten(2,3).index_select(2,source_slots)
        now=outgoing.flatten(2,3).index_select(2,self.dest_slot)
        match=self.query(F.layer_norm(now,(32,))).tanh()*past
        cross=self.transfer(torch.einsum("btlc,gl->btgc",match,self.route_mean))
        # By linearity this equals writing local evidence + cross into one group state.
        return base+Affine.apply(rho,(1-rho)*cross),rho
