"""Synthetic equivalence, masking, temporal support and forecast checks. No training."""
from copy import deepcopy
import torch as t
from .block import S271115, frozen_forecaster
if "." in __package__:
    from ..s271_114 import S271114
    from ..s271_106 import test_s271_102 as fixture
else:
    from s271_114 import S271114
    from s271_106 import test_s271_102 as fixture


def exact(x,y):
    t.testing.assert_close(x,y,atol=0,rtol=0)


def run():
    t.set_num_threads(1)
    t.manual_seed(2021)
    core=fixture.core()
    groups=[[4,0,2],[3,2,0]]
    old=S271114(deepcopy(core),groups).double().eval()
    net=S271115(deepcopy(core),groups).double().eval()
    a,b=net.graph.edge_input,old.graph.edge_input
    assert not hasattr(a,'memory') and a.spans==b.spans
    for k in ['source','target']:exact(getattr(a,k),getattr(b,k))
    params,prev=dict(net.named_parameters()),dict(old.named_parameters())
    diff=set(prev)-set(params)
    assert diff and all(k.startswith('graph.edge_input.memory.') for k in diff)
    for name,p in params.items():exact(p,prev[name])
    assert sum(prev[k].numel() for k in diff)==1442+8*len(a.ids)
    with t.no_grad():
        for p in (a.sender, net.read_pair.weight[:,128:],a.levels.gates):p.normal_(0,.02)
        for name,p in params.items():prev[name].copy_(p)
        b.memory.output.weight.normal_(0,.05)
    x=t.randn(3,17,5,dtype=t.float64)
    valid=t.ones_like(x[:,:,0])
    valid[1,2]=0
    valid[2,-3:]=0
    def extract(model,obs):
        z=model.graph.edge_input
        high,d,k=z.states(model.graph,obs,valid,model.embedding.value_embedding.tokenConv)
        low=t.stack([z.short(d,k,j) for j in range(len(z.ids))],2)
        return high,low
    h,r=extract(net,x)
    h0,r0=extract(old,x)
    exact(h,h0)
    assert r.norm()>0 and (r0-r).norm()>0
    with t.no_grad():
        before=float((net.tokens(x,valid)-old.tokens(x,valid)).abs().max())
        assert before>1e-6
        b.memory.output.weight.zero_()
        exact(extract(old,x)[1],r)
        exact(net.tokens(x,valid),old.tokens(x,valid))
        exact(net(x,valid),old(x,valid))
        # Perturb all observations before the last three time slots.
        point=12
        xp=x.clone()
        xp[:,:point-2]+=t.randn_like(xp[:,:point-2])
        hp,rp=extract(net,xp)
        exact(rp[:,point:],r[:,point:])
        changed=float((hp[:,point]-h[:,point]).abs().max())
        assert changed>1e-7
        xp=x.clone()
        xp[:,point+1:]+=t.randn_like(xp[:,point+1:])
        hf,rf=extract(net,xp)
        exact(hf[:,:point+1],h[:,:point+1])
        exact(rf[:,:point+1],r[:,:point+1])
    loss=(net.tokens(x,valid)*t.randn(3,17,128,dtype=t.float64)).mean()
    grad=t.autograd.grad(loss,(a.local.proj.weight,net.graph.change.time.weight,a.levels.gates))
    assert all(g.isfinite().all() and g.norm()>0 for g in grad)
    assert (grad[-1].norm(dim=1)>0).all()
    print("115: same high path, same output as 114 with zero partner readout")
    print("115: three-step shallow path, group history, masking and gradients OK")
    # Same Pure parameters, zero initial increments, gradients through frozen core.
    base = fixture.core()
    base.time = t.nn.Linear(96, 96)
    net = frozen_forecaster(base, groups)
    assert net.embedding is base.embedding and net.native.seq is base.seq
    assert net.native.out is base.out and net.native.time is base.time
    assert all(p.requires_grad == k.startswith(("graph.", "outputs.", "read_pair."))
               for k,p in net.named_parameters())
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
    print("115: frozen forecast 96 -> 96 and graph gradients OK")
    for task in ("classification", "reconstruction"):
        model = S271115(fixture.core(), groups, task=task).eval()
        with t.no_grad():
            small = obs[:, :11]
            exact(model(small), model.direct(small))
    print("115: classification and reconstruction ports OK")


if __name__ == "__main__":
    run()
