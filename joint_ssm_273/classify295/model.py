"""Per-target read of the previous group state, with exact leave-self-out feedback."""
import torch
from torch import nn
from torch.nn import functional as F

from classify291.bridge import sequential
from impute288.affine import Affine
from impute288.bridge import previous
from model import Joint


class RoleMemory(Joint):
    def __init__(self, native, groups):
        members = [sorted({v for edge in g["write"]+g["read"] for v in edge}) for g in groups]
        super().__init__(native, members, (16, 32, 128))
        edges = sorted({tuple(e) for g in groups for e in g["write"]+g["read"]})
        self.register_buffer("edge_ends", torch.tensor([[self.ids.tolist().index(i) for i in e] for e in edges]))
        writes, feedbacks, readers, owners = [], [], [], []
        for k, group in enumerate(groups):
            writers, targets = [[edges.index(tuple(e)) for e in group[key]] for key in ("write","read")]
            for f in targets:
                # Remove the excluded edge from the entire trajectory, even its
                # contribution to the write feedback at all earlier timesteps.
                overlap = f in writers
                writes.append([e for e in writers if e != f])
                feedbacks.append([e for e in targets if not (overlap and e == f)])
                readers.append(f)
                owners.append(k)
        def weights(lists):
            m=torch.zeros(len(lists),len(edges))
            for i,indices in enumerate(lists):
                if indices:
                    m[i,indices]=1/len(indices)
            return m
        self.register_buffer("write_map",weights(writes))
        self.register_buffer("feedback_map",weights(feedbacks))
        self.register_buffer("read_ids",torch.tensor(readers))
        self.register_buffer("owner",torch.tensor(owners))
        group_mean=F.one_hot(self.owner,len(groups)).T.float()
        self.register_buffer("group_mean",group_mean/group_mean.sum(1,keepdim=True))
        self.p=nn.Parameter(torch.ones(self.r))
        self.v_feedback=nn.Parameter(torch.zeros(self.r))

    def edge_messages(self,x,valid,conv,reference):
        raw=(x*valid.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
        kernels=torch.einsum("cd,dvk->vck",self.node.weight,conv.weight.index_select(1,self.ids))
        values=F.conv1d(F.pad(raw,(kernels.size(-1)-1,0),mode="replicate"),
                        kernels.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        values=values.unflatten(1,(-1,self.e)).permute(0,3,1,2)
        v,k,a,_,keep=self.fields(F.layer_norm(values,(self.e,))).chunk(5,-1)
        mask=valid[:,:,None,None]
        a=1-mask*(1-a.sigmoid())
        history=previous((sequential if reference else Affine.apply)(a,(1-a)*v.tanh()))
        i,j=self.edge_ends.T
        edge=history.index_select(2,i)*k.tanh().index_select(2,j)
        retain=torch.einsum("btvc,gv->btgc",keep,self.inc/self.inc.sum(1,keepdim=True)).sigmoid()
        return edge,1-mask*(1-retain.index_select(2,self.owner))

    def read_edges(self,edge,retain,reference=False):
        src=torch.einsum("btec,re->btrc",edge,self.write_map)
        feedback=torch.einsum("btec,re->btrc",edge,self.feedback_map)
        target=edge.index_select(2,self.read_ids)
        p,v=self.p.tanh(),self.v_feedback.tanh()
        if reference:
            state=torch.zeros_like(src[:,0])
            reads=[]
            for a,b,c,r in zip(src.unbind(1),feedback.unbind(1),target.unbind(1),retain.unbind(1)):
                reads.append(c*p*state)
                state=r*state+(1-r)*(a+v*b*p*state)
            return torch.stack(reads,1)
        coef=retain+(1-retain)*v*feedback*p
        state=Affine.apply(coef,(1-retain)*src)
        return target*p*previous(state)

    def signals(self,x,valid,conv,reference=False):
        edge,retain=self.edge_messages(x,valid,conv,reference)
        reads=self.read_edges(edge,retain,reference)
        state=torch.einsum("btrc,gr->btgc",reads,self.group_mean)
        return F.layer_norm(state,(self.r,))*valid[:,:,None,None]
