"""Check which effects can reach one receiver in the 114 topology. Synthetic only."""
import torch as t
from torch.nn import functional as F
from .synthetic import sample, paired, ranks, verify
from .paired_value import PartnerValue


def norm(v):
    return float(v.detach().norm())


def check():
    d = sample(export=True)
    eq = PartnerValue().double()
    assert sum(x.numel() for x in eq.parameters()) == 576
    x, u, raw_group = d["time"], d["group"], d["states"]
    r, a, m, s, p, alpha = (d[k] for k in ("local","adapter","mem","old","p","alpha"))
    valid = d["valid"].unsqueeze(-1)
    incidence = d["net"].graph.incidence.bool()
    pairs = (incidence[:,d["src"]] & incidence[:,d["receiver"]:d["receiver"]+1]).T.to(x)
    assert sorted(pairs.sum(1).tolist()) == [1,1,2]
    assert (pairs.sum(-1)>0).all()
    h = p @ s
    z = eq.background(r,raw_group,pairs)
    original_read = ((alpha@p).unsqueeze(-1)*s).sum(-2)
    def aggregate(h_i, ctx):
        return (alpha.unsqueeze(-1)*eq.value(h_i,ctx)).sum(-2)
    y = eq(r,raw_group,pairs,s,p,alpha)
    verify(y,aggregate(h,z))
    # Swapping the *binding inside the new nonlinear operation only*
    # leaves original current projections, addresses, query and high read alone.
    z_unmatched = z.flip(2)
    y_unmatched = aggregate(h,z_unmatched)
    y_joint_reorder = eq(r.flip(2),raw_group,pairs.flip(0),s,p.flip(0),alpha.flip(2))
    verify(y_joint_reorder,y)
    verify(aggregate(t.zeros_like(h),z), t.zeros_like(y))
    verify(y[:,0], t.zeros_like(y[:,0]))
    verify(y_unmatched[:,0],y[:,0])
    # One learned, unmodified alpha for each partner, including probability of no read.
    assert bool((alpha.sum(-1)<1).all())
    proj = d["member_local"].sum(-2)
    def member(y_i, scale=1., omap=None):
        if omap is None:
            omap = m.output.weight
        low = scale*(proj + F.linear(y_i,omap)*valid)
        high = scale*u
        return F.silu(x+a.levels(x,high,low))-F.silu(x)
    ref = F.silu(x+a.levels(x,u,d["low_ref"]))-F.silu(x)
    verify(member(original_read),ref)
    out = member(y)
    verify(out[:,0],ref[:,0])
    verify(out[valid.squeeze(-1)==0],ref[valid.squeeze(-1)==0])
    with t.no_grad():
        weight = eq.content.weight.detach().clone()
        try:
            eq.content.weight.zero_()
            zero_out = member(eq(r,raw_group,pairs,s,p,alpha))
            verify(zero_out,ref)
        finally:
            eq.content.weight.copy_(weight)
    # Recompute after the zero-projection identity check.
    y = eq(r,raw_group,pairs,s,p,alpha)
    out = member(y)
    idx=11
    target = t.randn(128)
    def loss(o): return (o[0,idx]-target).square().mean()
    def grad(o,*v): return t.autograd.grad(loss(o),v,retain_graph=True)
    vals = list(eq.parameters())
    # At zero output projections, gradients reach the output map first.
    wo0 = t.zeros_like(m.output.weight,requires_grad=True)
    pure = F.silu(x+a.levels(x,0*u,F.linear(y,wo0)*valid))-F.silu(x)
    verify(pure,t.zeros_like(pure))
    m_grad,*joint0 = grad(pure,wo0,*vals)
    assert norm(m_grad)>0 and all(norm(g)==0 for g in joint0)
    # A single read with the original 114 gate, including the derivative of that gate.
    base_grad, = grad(member(original_read),s)
    ds,dv,dw,*joint = grad(out,s,d["values"],d["put"],*vals)
    assert ranks(base_grad[0,idx])==1
    assert 1<ranks(ds[0,idx])<=min(4,len(d["src"]))
    assert all(g.isfinite().all() and norm(g)>0 for g in (dv[0,:idx], dw[0,:idx], *joint))
    assert dv[:,idx:].count_nonzero()==0 and dw[:,idx:].count_nonzero()==0
    # Independent inputs at the interface isolate the proposed path.
    rr = r.detach().clone().requires_grad_()
    gg = raw_group.detach().clone().requires_grad_()
    only = eq(rr,gg,pairs,s,p,alpha)
    dr,dg = grad(member(only),rr,gg)
    assert norm(dr[0,idx])>0 and norm(dg[0,idx])>0
    # A matched permutation must leave the readout unchanged. An unpaired
    # permutation before the final, linear sum must also be invisible to 114.
    gaps=[]
    for scale in (1.,.1,.01):
        b = scale*d["high"]
        c = scale*d["cur"]
        history = scale*d["hist"]
        post = paired(x,b,c,history)
        post_unmatched = paired(x,b,c.flip(2),history)
        pre = member(y,scale)
        pre_unmatched = member(y_unmatched,scale)
        gaps.append(dict(projection_scale=scale,post_binding_gap=norm(post-post_unmatched),
                         pre_binding_gap=norm(pre-pre_unmatched)))
    # Finite-difference check for the history-value path at one time only.
    direction = t.randn_like(s)
    direction = direction / direction.norm()
    def f(shift):
        return loss(member(eq(r,raw_group,pairs,s+shift*direction,p,alpha)))
    eps=1e-4
    numerical=(f(eps)-f(-eps))/(2*eps)
    analytic=(ds*direction).sum()
    t.testing.assert_close(numerical,analytic,rtol=1e-5,atol=5e-11)
    return dict(scope="synthetic float64, one receiver, no training or data",additional_parameters=576,
                original_reproduction_max_abs=float((ref-zero_out).detach().abs().max()),
                original_rank=ranks(base_grad[0,idx]),joint_value_rank=ranks(ds[0,idx]),
                history_derivative_error=float((numerical-analytic).detach().abs()),
                init=dict(history_output_gradient=norm(m_grad),proposal_grads=[norm(z) for z in joint0]),
                active=dict(parameter_gradients=[norm(z) for z in joint],earlier_content=norm(dv[0,:idx]),
                            earlier_write=norm(dw[0,:idx]),current_or_later_content=norm(dv[:,idx:]),
                            current_or_later_write=norm(dw[:,idx:]),local_new_path=norm(dr),group_new_path=norm(dg)),
                binding_gaps=gaps)


if __name__=="__main__":
    t.set_default_dtype(t.float64)
    t.set_num_threads(1)
    t.manual_seed(2021)
    record=check()
    print(record)
