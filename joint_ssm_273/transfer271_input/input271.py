"""271's per-variable residual is added before positional embedding and the SSM."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from forecast282 import data
from frozen271 import model271
from helpers import state_hash
from relational_scan_266 import Coupled


class RegressionTail(nn.Module):
    """Adapt the original 271 token interface to an existing regression head."""
    def __init__(self,native,task):
        super().__init__()
        self.embedding=native.embedding
        self.seq=native.seq
        self.out=native.out
        self.time=native.time
        self.task=task

    def forward(self,tokens,valid,*_):
        y=self.out(self.seq(tokens))
        if self.task=="impute":
            return y
        return self.time(y.transpose(1,2)).transpose(1,2)


def instant_signals(graph,x,valid):
    # Same 271 variable histories and relation observation; read only this step's
    # write (1-rho)*observation. No feedback and no accumulated group history.
    mask=valid[:,:,None,None]
    raw=(x*valid.unsqueeze(-1)).index_select(-1,graph.ids).transpose(1,2)
    weights=torch.einsum("cd,dvk->vck",graph.node_weight,graph.kernels)
    value=F.conv1d(F.pad(raw,(weights.size(-1)-1,0),mode="replicate"),
                   weights.flatten(0,1).unsqueeze(1),groups=raw.size(1))
    value=value.unflatten(1,(-1,16)).permute(0,3,1,2)
    v,k,a,_,rate=graph.fields(F.layer_norm(value,(16,))).chunk(5,-1)
    inc=graph.incidence
    rho=torch.einsum("btvc,gv->btgc",rate,inc/inc.sum(1,keepdim=True)).sigmoid()
    b,t=x.shape[:2]
    def pack(z):
        return z.permute(0,3,1,2).reshape(b*graph.width,t,-1).contiguous()
    immediate=Coupled.apply(pack(v.tanh()),pack(k.tanh()),pack(1-mask*(1-a.sigmoid())),
                            pack(torch.zeros_like(v)),pack(torch.zeros_like(rho)),inc)
    immediate=immediate.reshape(b,graph.width,t,-1).permute(0,2,3,1)
    return F.layer_norm((1-rho)*immediate,(graph.width,))*mask


class Input271(nn.Module):
    def __init__(self,pure,task,kind,groups,arm):
        super().__init__()
        self.carry=arm=="memory"
        assert groups and arm in ("instant","memory")
        assert all(len(set(g))==len(g)>=2 for g in groups)
        tail=RegressionTail(pure.native,task)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(2021)
            self.graph_model=model271.attach(tail,groups,dict(source=271,kind=kind,seed=2021,branch=None))
        if not self.carry:
            from types import MethodType
            self.graph_model.graph.signals=MethodType(instant_signals,self.graph_model.graph)

    def forward(self,x,drop):
        # 271 keeps the pretrained embedding and backbone in eval mode at stage 2.
        valid=x.new_ones(x.shape[:2])
        return self.graph_model(x,valid)


@torch.no_grad()
def check_entry(net,pure,x):
    seen=[]
    def capture(_module,args):
        seen.append(args[0].detach().clone())
    hook=pure.native.seq[0].register_forward_pre_hook(capture)
    g=net.graph_model
    part=g.read_pair.weight[:,g.member_width:]
    original=part.clone()
    assert original.count_nonzero()==0
    ones=x.new_ones(*x.shape[:2],128)
    net.eval();pure.eval()
    try:
        expected=pure(x,ones)
        actual=net(x,ones)
        torch.testing.assert_close(seen[0],seen[1],rtol=0,atol=0)
        torch.testing.assert_close(expected,actual,rtol=0,atol=0)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(271)
            part.normal_(std=.02)
        changed=net(x,ones)
        token_change=(seen[2]-seen[0]).abs().max().item()
        assert token_change>0 and torch.isfinite(changed).all()
        # The entire downstream output must be reproduced from these SSM inputs.
        tail=g.native(seen[2],None,None,None)
        torch.testing.assert_close(changed,tail,rtol=0,atol=0)
    finally:
        part.copy_(original)
        hook.remove()
    return dict(zero_read_exact=True,ssm_input_max_change=token_change,tail_replay_exact=True)


def fit(pure,kind,task,arm,groups,windows,case,epoch):
    parent=case.parent/"pure"/kind/"pure"
    prior=data.read(parent/"result.json")
    assert data.read(case.parent/"pure/verified.json")["sha"]==prior["sha"]==data.sha(parent/"best.pt")
    pure.load_state_dict(torch.load(parent/"best.pt",weights_only=True,map_location="cpu"))
    pure.requires_grad_(False).eval()
    frozen=state_hash(pure.native.state_dict())
    net=Input271(pure,task,kind,groups,arm).cuda()
    trainable=[p for p in net.parameters() if p.requires_grad]
    blocks=model271.blocks(net.graph_model)
    assert {id(p) for block in blocks for p in block.parameters()}=={id(p) for p in trainable}
    assert not any(p.requires_grad for p in pure.parameters())
    assert state_hash(pure.native.state_dict())==frozen
    example=next(data.batches(windows[0][:4],task,0))[0]
    entry=check_entry(net,pure,example)
    initial=state_hash(model271.trainable(net.graph_model))
    if arm=="instant":
        memory=Input271(pure,task,kind,groups,"memory").cuda()
        assert state_hash(model271.trainable(memory.graph_model))==initial
        entry["paired_memory"]=check_entry(memory,pure,example)
        del memory
    ones=example.new_ones(*example.shape[:2],128)
    read_grad,=torch.autograd.grad(net(example,ones).square().mean(),net.graph_model.read_pair.weight)
    grad_norm=read_grad[:,net.graph_model.member_width:].norm().item()
    assert 0<grad_norm<float("inf") and all(p.grad is None for p in pure.parameters())
    entry["initial_graph_read_gradient"]=grad_norm
    folder=case/kind/arm
    folder.mkdir(parents=True,exist_ok=True)
    identity=dict(version="271-input-transfer-v1",arm=arm,parent=prior["sha"],native=frozen,branch_init=initial,
                  groups=groups,task=task,source=data.sha(Path(model271.__file__)),adapter=data.sha(Path(__file__)),
                  trainable=sum(p.numel() for p in trainable))
    data.fix(folder/"identity.json",identity)
    data.put(folder/"entry_audit.json",entry)
    print("271 input write verified",kind,task,arm,entry,flush=True)
    opt=torch.optim.AdamW(trainable,lr=.001,weight_decay=.01)
    bestfile=folder/"best.pt"; last=folder/"resume.pt"
    history=[];best=float("inf");at=0
    if last.exists():
        ck=torch.load(last,weights_only=True,map_location="cpu")
        model271.restore(net.graph_model,ck["branch"])
        opt.load_state_dict(ck["opt"])
        history,best,at=ck["history"],ck["best"],ck["at"]
        data.save(bestfile,ck["best_branch"])
    for ep in range(len(history)+1,31):
        if ep-1-at>=10:break
        torch.manual_seed(2021+ep)
        tr=epoch(net,windows[0],0,ep,opt)
        with torch.no_grad():val=epoch(net,windows[1],1)
        if val["mse"]<=best:
            best,at=val["mse"],ep
            data.save(bestfile,model271.trainable(net.graph_model))
        history.append(dict(epoch=ep,train=tr,val=val))
        data.save(last,dict(branch=model271.trainable(net.graph_model),opt=opt.state_dict(),history=history,best=best,at=at,
                            best_branch=torch.load(bestfile,weights_only=True,map_location="cpu")))
        data.put(folder/"history.json",history)
        if ep==1 or ep%5==0:print(kind,task,arm,ep,best,flush=True)
    assert state_hash(pure.native.state_dict())==frozen
    model271.restore(net.graph_model,torch.load(bestfile,weights_only=True,map_location="cpu"))
    if task=="forecast":
        original_history=data.read(parent/"history.json")
        for row,other in zip(history,original_history):
            assert all(row["train"][k]==other[k] for k in ("order","first"))
    with torch.no_grad():test=epoch(net,windows[2],2)
    result=dict(epoch=at,epochs=len(history),val=history[at-1]["val"],test=test,sha=data.sha(bestfile),
                parent_sha=prior["sha"],frozen_hash=frozen,branch_init=initial,entry_audit=entry)
    data.put(folder/"result.json",result)
    return result
