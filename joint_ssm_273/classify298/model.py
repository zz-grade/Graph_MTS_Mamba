import torch
from torch import nn
from torch.nn import functional as F

from classify291.bridge import ClassificationBridge, previous, sequential
from impute288.affine import Affine


class RoutedMemory(ClassificationBridge):
    def __init__(self, native, groups, mode):
        if mode not in ("hard","static","learned"):
            raise ValueError(mode)
        ids = sorted({v for group in groups for pair in group for v in pair})
        count = len(groups)
        # Each variable now has K available return slots. The same return-layer
        # size is used for all controls; its inputs are masked by participation.
        super().__init__(native, [ids for _ in groups], "real")
        self.mode = mode
        self.slots0 = torch.arange(len(ids)*count)
        membership = torch.zeros(count,len(ids),len(ids))
        for g, group in enumerate(groups):
            for i,j in group:
                a,b = ids.index(i),ids.index(j)
                membership[g,a,b] = membership[g,b,a] = 1
        support = membership.sum(0)
        hard = membership/support.clamp_min(1)
        self.register_buffer("support", support>0)
        self.register_buffer("hard_route", hard)
        self.register_buffer("start", .5*(hard.sum(2).T.contiguous()+.5).log())
        if mode=="learned":
            self.variable_score = nn.Parameter(self.start.clone())

    def routing(self):
        if self.mode=="hard":
            return self.hard_route
        score = self.variable_score if self.mode=="learned" else self.start
        logits = (score[:,None,:]+score[None,:,:]).permute(2,0,1)
        return logits.softmax(0)*self.support

    def signals(self,x,valid,conv,reference=False):
        raw = (x*valid.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
        kernels = torch.einsum("cd,dvk->vck",self.node.weight,conv.weight.index_select(1,self.ids))
        z = F.conv1d(F.pad(raw,(kernels.size(-1)-1,0),mode="replicate"),
                     kernels.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        z = z.unflatten(1,(-1,self.e)).permute(0,3,1,2)
        v,k,a,_,rate = self.fields(F.layer_norm(z,(self.e,))).chunk(5,-1)
        mask = valid[:,:,None,None]
        a = 1-mask*(1-a.sigmoid())
        scan = sequential if reference else Affine.apply
        h = previous(scan(a,(1-a)*v.tanh()))
        k = k.tanh()
        route = self.routing()
        degree = route.sum(2)
        mass = degree.sum(1,keepdim=True).clamp_min(1e-8)
        rho = torch.einsum("btvc,gv->btgc",rate,degree/mass).sigmoid()
        rho = 1-mask*(1-rho)
        incoming = torch.einsum("gij,btjc->btgic",route,h)*k.unsqueeze(2)
        outgoing = torch.einsum("gij,btjc->btgic",route,k)*h.unsqueeze(2)
        group_input = incoming.sum(3)/mass[None,None,:,:]
        state = scan(rho,(1-rho)*group_input)
        divisor = degree.clamp_min(1e-8)[None,None,:,:,None]
        keep = rho.unsqueeze(3).expand_as(incoming)
        ports = previous(scan(keep,(1-keep)*incoming/divisor)).flatten(2,3)
        history = ports.index_select(2,self.real_source)
        query = (outgoing/divisor).flatten(2,3).index_select(2,self.dest)
        match = self.query(F.layer_norm(query,(self.r,))).tanh()*history
        share = degree/degree.sum(0,keepdim=True).clamp_min(1e-8)
        flat = share.flatten()
        weights = self.route_mean * (flat[self.dest]*flat[self.real_source])[None,:]
        weights = weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
        cross = self.transfer(torch.einsum("btlc,gl->btgc",match,weights))
        state = F.layer_norm(state+scan(rho,(1-rho)*cross),(self.r,))*mask
        return (state.unsqueeze(2)*share.T[None,None,:,:,None]).flatten(2,3)
