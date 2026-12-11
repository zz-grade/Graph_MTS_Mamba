"""Per-group observation, causal backbone query and recurrent write."""
import torch
from torch.nn import functional as F

from .scan import fields, QueriedScan


def group_query(net,x,valid):
    conv=net.embedding.value_embedding.tokenConv
    graph=net.graph
    k=conv.kernel_size[0]
    left=conv._reversed_padding_repeated_twice[0]
    # At time t use the frozen convolution as applied to a prefix ending at t:
    # its missing right-hand samples replicate the endpoint; the native path is untouched.
    assert conv.stride==(1,) and conv.dilation==(1,) and conv.padding_mode=='replicate'
    member_x=(x*valid[:,:,None]).index_select(-1,graph.ids).transpose(1,2)
    windows=F.pad(member_x,(left,0),mode='replicate').unfold(-1,left+1,1)
    idx=torch.arange(k,device=x.device).clamp_max(left)
    members=torch.einsum('bvtk,dvk->btvd',windows.index_select(-1,idx),graph.kernels)
    weights=graph.incidence/graph.incidence.sum(1,keepdim=True)
    return torch.einsum('btvd,gv->btgd',members,weights)*valid[:,:,None,None]


def trace(net,x,valid):
    graph=net.graph
    cell,rd=graph.inner_write,graph.delayed_read
    _,past,keys,keep=fields(graph,x,valid)
    membership=graph.incidence
    size=membership.sum(1)
    def group(v):
        return torch.einsum('btvd,gv->btgd',v,membership)
    obs=(group(past)*group(keys)-group(past*keys))/(size*(size-1))[None,None,:,None]
    current=(1-keep)*obs
    query=group_query(net,x,valid)
    e=cell.evidence(F.rms_norm(current,(32,),eps=1e-5))
    demand=rd.main(query)
    def pack(v):
        return v.transpose(1,2).flatten(0,1).contiguous()
    raw=QueriedScan.apply(pack(current),pack(keep),pack(e),pack(demand),
                                   cell.query.weight,cell.revision.weight)
    raw=raw.reshape(x.size(0),len(graph.slots),x.size(1),32).transpose(1,2)
    return raw,current,keep,query,e,demand
