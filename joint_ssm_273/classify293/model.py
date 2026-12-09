import math
import torch
from torch import nn
from torch.nn import functional as F
from impute288.affine import Affine
from impute288.bridge import previous,routes
from model import Joint
from .gates import GateScan,serial


def scale_from_train(dataset):
    x,n,_,_=dataset.tensors
    valid=torch.arange(1,x.size(1))[None,:]<n[:,None]
    return x.diff(dim=1)[valid].std(0,unbiased=False).clamp_min(1e-5)


class HistoryUse(Joint):
    def __init__(self,native,members,arm,scale):
        super().__init__(native,members,(16,32,128))
        self.mode,self.source=arm.split("_")
        assert self.mode in ("expect","gate") and self.source in ("joint","individual")
        d,s,i,_=torch.tensor(routes(members)).T
        self.register_buffer("dst",d)
        self.register_buffer("src",s)
        self.register_buffer("anchor",i)
        self.register_buffer("delta_scale",scale.index_select(0,self.ids))
        route_group=F.one_hot(d,len(members)).T.float()
        self.register_buffer("route_mean",route_group/route_group.sum(1,keepdim=True).clamp_min(1))
        target=self.inc[d].clone()
        target[torch.arange(len(d)),i]=0
        self.register_buffer("targets",target/target.sum(1,keepdim=True))
        self.q=nn.Linear(self.r,self.r,bias=False)
        self.cut=None
        if self.mode=="expect":
            self.target_query=nn.Linear(self.r,self.r,bias=False)
            self.local_pred=nn.Linear(self.r,1)
            self.hist_key=nn.Linear(self.r,self.r,bias=False)
            self.evidence=nn.Linear(4,self.r,bias=False)
            nn.init.zeros_(self.evidence.weight)
        else:
            self.cross_gate=nn.Linear(self.r,2*self.r,bias=False)
            nn.init.zeros_(self.cross_gate.weight)
            self.state_gate=nn.Parameter(torch.zeros(2,self.r))
            self.content_gate=nn.Parameter(torch.zeros(2,self.r))

    def compute(self,x,valid,conv,cut=None,reference=False):
        raw=(x*valid.unsqueeze(-1)).index_select(-1,self.ids)
        kernels=torch.einsum("cd,dvk->vck",self.node.weight,conv.weight.index_select(1,self.ids))
        v=F.conv1d(F.pad(raw.transpose(1,2),(kernels.size(-1)-1,0),mode="replicate"),
                   kernels.flatten(0,1).unsqueeze(1),groups=len(self.ids))
        v=v.unflatten(1,(-1,self.e)).permute(0,3,1,2)
        val,key,a,_,rate=self.fields(F.layer_norm(v,(self.e,))).chunk(5,-1)
        mask=valid[:,:,None,None]
        a=1-mask*(1-a.sigmoid())
        h=previous(Affine.apply(a,(1-a)*val.tanh()))
        k=key.tanh()
        size=self.inc.sum(1,keepdim=True)
        rate_group=torch.einsum("btvc,gv->btgc",rate,self.inc/size)
        rho=1-mask*(1-rate_group.sigmoid())

        def others(z):
            total=torch.einsum("btvc,gv->btgc",z,self.inc)
            return (total.unsqueeze(3)-z.unsqueeze(2))/(size-1)[None,None,:,:,None]

        incoming=others(h)*k.unsqueeze(2)
        local=torch.einsum("btgvc,gv->btgc",incoming,self.inc/size)
        if self.source=="joint":
            port=incoming[:,:,self.src,self.anchor]
            keep=rho.index_select(2,self.src)
            history=previous(Affine.apply(keep,(1-keep)*port))
        else:
            # Each trace sees a single variable before pooling. 16 peer and 16 anchor channels.
            univ_keep=1-mask*(1-rate.sigmoid())
            trace=previous(Affine.apply(univ_keep,(1-univ_keep)*torch.cat(
                (h[...,:self.r//2],k[...,self.r//2:]),-1)))
            peer=others(trace[...,:self.r//2])[:,:,self.src,self.anchor]
            history=torch.cat((peer,trace[:,:,self.anchor,self.r//2:]),-1)
        history=F.layer_norm(history,(self.r,))
        if cut is not None:
            history=history*cut[None,:,None,None]
        def collect(z):
            return torch.einsum("btlc,gl->btgc",z,self.route_mean)
        aux={}
        if self.mode=="expect":
            # D's past is strictly local. All predictors see only current B and past D/C.
            past=previous(Affine.apply(rho,(1-rho)*local))
            route_q=self.q(F.layer_norm(past[:,:,self.dst]+k[:,:,self.anchor],(self.r,))).tanh()
            target_q=self.target_query(F.layer_norm(h,(self.r,))).tanh()
            pred0=(self.local_pred(route_q)+F.linear(target_q,self.local_pred.weight).transpose(2,3))
            memory=self.hist_key(history)
            delta=((memory*route_q).sum(-1,keepdim=True)+
                   torch.einsum("btlc,btvc->btlv",memory,target_q))/math.sqrt(self.r)
            pred1=pred0+delta
            actual=(raw-previous(raw))/self.delta_scale
            err0=(actual.unsqueeze(2)-pred0).square()
            err1=(actual.unsqueeze(2)-pred1).square()
            gain=err0-err1
            valid_pair=valid*previous(valid)
            evid=torch.stack([((z*self.targets).sum(-1)) for z in
                              (delta,gain,delta.abs(),gain.abs())],-1)
            extra=self.evidence(collect(evid))*valid_pair[:,:,None,None]
            state=Affine.apply(rho,(1-rho)*(local+extra))
            # Equal weight per destination group, its routes, and the non-anchor members.
            weights=self.targets*self.route_mean.mean(0)[:,None]
            sums=[((e*weights).sum((-1,-2))*valid_pair).sum() for e in (err0,err1)]
            count=valid_pair.sum()
            aux=dict(loss=(sums[0]+sums[1])/(2*count.clamp_min(1)),
                     error0=sums[0],error1=sums[1],count=count,pred1=pred1,pred0=pred0)
        else:
            query=self.q(F.layer_norm(local[:,:,self.dst]+k[:,:,self.anchor],(self.r,))).tanh()
            cross_f,cross_u=self.cross_gate(collect(query*history)).chunk(2,-1)
            f=rate_group+cross_f+self.content_gate[0]*local
            u=-rate_group+cross_u+self.content_gate[1]*local
            scan=serial if reference else GateScan.apply
            state=scan(f,u,local,self.state_gate,valid)
        return state,aux

    def signals(self,x,valid,conv,reference=False):
        state,aux=self.compute(x,valid,conv,self.cut,reference)
        self.aux_loss=aux.get("loss",0.)
        return F.layer_norm(state,(self.r,))*valid[:,:,None,None]
