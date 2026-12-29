"""Run python -B -m s271_114.example from joint_ssm_273. No datasets or fitting."""
from copy import deepcopy
import torch as t
from .block import S271114, frozen_forecaster
from .parents import S271102
from .reference113 import S271113
if "." in __package__:
    from ..s271_106 import test_s271_102 as fixture
else:
    from s271_106 import test_s271_102 as fixture


def exact(x,y):
    t.testing.assert_close(x,y,atol=0,rtol=0)


def capture(net,x,v):
    adapter=net.graph.edge_input
    h,u,k=adapter.states(net.graph,x,v,net.embedding.value_embedding.tokenConv)
    history=[]
    def tap(module,args,out):
        history.append((args,out))
    handle=adapter.memory.register_forward_hook(tap)
    try:
        total=t.stack([adapter.short(u,k,j) for j in range(len(adapter.ids))],dim=2)
    finally:
        handle.remove()
    return h,u,total,history,t.stack([row[1] for row in history],dim=2)


def run():
    t.manual_seed(2021)
    t.set_num_threads(1)
    groups=[[4,0,2],[3,2,0]]
    core=fixture.core()
    old=S271102(deepcopy(core),groups).double().eval()
    local=S271113(deepcopy(core),groups,variant="A").double().eval()
    split=S271114(deepcopy(core),groups).double().eval()
    edge=split.graph.edge_input
    params=dict(split.named_parameters())
    assert set(params)==set(dict(local.named_parameters()))
    for ref in (old,local):
        for name,p in ref.named_parameters():
            exact(params[name],p)
    assert len(edge.source)==10 and edge.spans==local.graph.edge_input.spans
    exact(edge.source,local.graph.edge_input.source)
    exact(edge.target,local.graph.edge_input.target)
    x=t.randn(3,17,5,dtype=t.float64)
    v=t.ones_like(x[:,:,0])
    v[1,2]=0
    v[1,-3:]=0
    v[2,-2:]=0
    # Excite all three originally zero ports, without an optimizer.
    with t.no_grad():
        for p in (edge.memory.output.weight,edge.sender,split.read_pair.weight[:,128:]):
            p.normal_(0,.01)
        for ref in (old,local):
            for name,p in ref.named_parameters():
                p.copy_(params[name])
    h,u,z,mem,history=capture(split,x,v)
    h0,u0,z0,mem0,history0=capture(old,x,v)
    ha,ua,za,mema,historya=capture(local,x,v)
    exact(h,h0)
    exact(h,ha)
    exact(u.evidence,ua.pairs)
    exact(u.past,u0.past)
    exact(history,history0)
    assert history.norm()>0 and (history-historya).abs().max()>1e-7
    assert (z-history).norm()>0
    for (args,_),(args0,_) in zip(mem,mem0):
        for i,j in zip(args,args0):
            if isinstance(i,t.Tensor): exact(i,j)
            else: assert i==j
    t.testing.assert_close(z-history,za-historya,atol=2e-15,rtol=1e-13)
    assert (z-z0).abs().max()>1e-6
    W=edge.local.proj.weight
    assert t.autograd.grad(history.square().sum(),W,allow_unused=True,retain_graph=True)[0] is None
    assert t.autograd.grad(h.square().sum(),W,allow_unused=True,retain_graph=True)[0] is None
    grad=t.autograd.grad(z.square().sum(),W,retain_graph=True)[0]
    assert grad.norm()>0 and grad.isfinite().all()
    prior=t.autograd.grad(history[0,10].square().sum(),mem[0][0][2],retain_graph=True)[0]
    assert prior[0,:10].abs().sum()>0 and not prior[:,11:].count_nonzero()
    # A real perturbation of the shared local projection must not touch old history.
    with t.no_grad():
        W.neg_()
        h2,_,z2,_,history2=capture(split,x,v)
        exact(h,h2)
        exact(history,history2)
        assert (z-z2).abs().max()>1e-5
        t.testing.assert_close(z2+z,2*history,atol=2.e-15,rtol=1.e-13)
        W.neg_()
        edge.sender.zero_()
        old.graph.edge_input.sender.zero_()
        exact(split.tokens(x,v),old.tokens(x,v))
    print("114: 113A current, 102 history and groups, +288 weights over 102")
    assert W.numel() == 288
    # Same Pure parameters, zero initial increments, gradients through frozen core.
    base = fixture.core()
    base.time = t.nn.Linear(96, 96)
    net = frozen_forecaster(base, groups)
    assert net.embedding is base.embedding and net.native.seq is base.seq
    assert net.native.out is base.out and net.native.time is base.time
    assert net.graph.training and not net.embedding.training and not net.native.training
    assert not any(p.requires_grad for p in base.parameters())
    obs = t.randn(2, 96, 5)
    with t.no_grad():
        pure = base.time(base.out(base.seq(base.embedding(obs))).transpose(1, 2)).transpose(1, 2)
    formal = net(obs)
    exact(formal, pure)
    assert formal.shape == (2, 96, 5)
    formal.square().mean().backward()
    assert net.graph.edge_input.sender.grad.norm() > 0
    assert not any(p.grad is not None for p in base.parameters())
    with t.no_grad():
        net.graph.edge_input.sender.normal_(0., .01)
    net.zero_grad(set_to_none=True)
    net(obs).square().mean().backward()
    assert net.graph.edge_input.local.proj.weight.grad.norm() > 0
    assert not any(p.grad is not None for p in base.parameters())
    print("114: frozen forecast 96 -> 96 and graph gradients OK")
    for task in ("classification", "reconstruction"):
        model = S271114(fixture.core(), groups, task=task).eval()
        with t.no_grad():
            small = obs[:, :11]
            exact(model(small), model.direct(small))
    print("114: classification and reconstruction ports OK")


if __name__ == "__main__":
    run()
