"""Synthetic readout identities only. No task data, model fitting or checkpoint replay."""
from copy import deepcopy
import torch as t
import torch.nn.functional as F

from ..example import S271114, fixture


def verify(x, y):
    t.testing.assert_close(x, y, rtol=1e-11, atol=1e-12)


def original(time, group, currents, histories, f=F.silu):
    return f(time + group + (currents + histories).sum(-2)) - f(time)


def paired(time, group, currents, histories, f=F.silu):
    # Inputs already include the two original gains and the old query weights.
    base = time + group
    direct = f(base + currents.sum(-2)) - f(time)
    x = base.unsqueeze(-2) + currents
    return direct + (f(x + histories) - f(x)).sum(-2)


def ranks(x):
    return int(t.linalg.matrix_rank(x.detach(), atol=1e-12, rtol=1e-9))


def two_partner_example():
    # One earlier write, two sources, four shared rows, two active channels.
    # Exchange the values of the earlier writes, keeping the current read fixed.
    p = t.tensor([[.7,.1,.1,.1], [.1,.7,.1,.1]])
    c = p / p.sum(0)
    a = t.tensor([1/3, 1/3])  # same request logits, plus an empty read
    v = t.eye(2)
    time, group = t.tensor([.1, -.15]), t.tensor([.2, .05])
    local = t.tensor([[1.,0.],[0.,1.]])
    def evaluate(val, loc=local, bg=group):
        state = (c.T @ (.5 * val)).requires_grad_()
        h = a[:, None] * (p @ state)
        y = original(time, bg, loc, h)
        z = paired(time, bg, loc, h)
        signs = t.tensor([1.,-1.])
        dy = t.autograd.grad(y @ signs, state, retain_graph=True)[0]
        dz = t.autograd.grad(z @ signs, state)[0]
        return h.detach(), y.detach(), z.detach(), ranks(dy), ranks(dz)
    normal, swapped = evaluate(v), evaluate(v.flip(0))
    verify(normal[0].sum(0), swapped[0].sum(0))
    verify(normal[1], swapped[1])
    assert (normal[2] - swapped[2]).abs().max() > 1e-4
    assert normal[3:] == (1,2)
    # Counterexamples where this pairing by itself adds no information.
    repeat = local.mean(0).expand_as(local)
    verify(evaluate(v, repeat)[2], evaluate(v.flip(0), repeat)[2])
    verify(evaluate(v, local.flip(0))[2], swapped[2])
    diff = normal[2] - swapped[2]
    no_bg = evaluate(v, bg=0*group)[2] - evaluate(v.flip(0), bg=0*group)[2]
    assert (diff - no_bg).abs().max() > 1e-5
    return dict(old_sum=normal[0].sum(0).tolist(), old=normal[1].tolist(),
                old_exchanged=swapped[1].tolist(), proposed=normal[2].tolist(),
                proposed_exchanged=swapped[2].tolist(),
                exchange_delta_with_group=diff.tolist(), exchange_delta_without_group=no_bg.tolist(),
                original_read_gradient_rank=normal[3], proposed_read_gradient_rank=normal[4])


def sample(export=False):
    net = S271114(deepcopy(fixture.core()), [[4,0,2],[3,2,0]]).double().eval()
    a = net.graph.edge_input
    m = a.memory
    # Exercise nonzero output maps and the original two gains without training.
    with t.no_grad():
        for w in (a.sender, m.output.weight, net.read_pair.weight[:,128:]):
            w.normal_(0.,.05)
        a.levels.gates.normal_(0.,.025)
    x = t.randn(2,17,5)
    valid = t.ones_like(x[...,0])
    valid[1,3] = 0
    valid[1,-2:] = 0
    j = a.ids.index(0)
    src = getattr(a, f"src_{j}")
    assert len(src)==3 and len(net.memberships[0])==2
    conv = net.embedding.value_embedding.tokenConv
    states, data, key = a.states(net.graph,x,valid,conv)
    raw = F.pad(x[...,0:1].transpose(1,2),conv._reversed_padding_repeated_twice,mode="replicate")
    temporal = F.conv1d(raw,conv.weight[:,0:1]).transpose(1,2)
    wt,wg = net.read_pair.weight.chunk(2,dim=1)
    time = F.linear(temporal,wt)
    u = F.linear(net.outputs["0"](states[:,:,net.memberships[0],:].flatten(2)),wg)
    start,stop = a.spans[j]
    r = data.evidence[:,:,start:stop]
    local = t.einsum("btic,idc->btid",r,a.sender.index_select(0,src))
    e = data.past.index_select(2,src)*key[:,:,j:j+1]
    rev = key.index_select(2,src)*data.past[:,:,j:j+1]
    rec = data.features[:,:,j:j+1].expand(-1,-1,len(src),-1)
    put, req = m.scores(t.cat((e,rev,rec),-1)).unbind(-1)
    p,c = m.addresses(src,j)
    alpha = F.pad(req,(0,1)).softmax(-1)[...,:-1]
    write = put.sigmoid()*valid.unsqueeze(-1)
    values = m.value(e)
    # Serial reference only. Production 102 keeps the existing parallel prefix.
    state = values.new_zeros((x.size(0),4,8))
    before = []
    for k in range(x.size(1)):
        before.append(state)
        w = write[:,k]
        state = (1-w@c).unsqueeze(-1)*state + c.T@(w.unsqueeze(-1)*values[:,k])
    old = t.stack(before,1)
    h = alpha.unsqueeze(-1)*m.output(p@old)*valid[:,:,None,None]
    lo = (local+h).sum(-2)
    low_ref = a.short(data,key,j)
    verify(lo,low_ref)
    high_gain, low_gain = a.levels.gates
    def gain(w, y):
        return 2*t.sigmoid(t.cat((time,y),dim=-1)@w[:-1] + w[-1]).unsqueeze(-1)
    high = gain(high_gain,u)*u
    g = gain(low_gain,lo).unsqueeze(-1)
    cur, hist = g*local, g*h
    if export:
        return dict(net=net, adapter=a, mem=m, src=src, receiver=j, states=states,
                    old=old, p=p, alpha=alpha, put=put, values=values, local=r,
                    member_local=local, time=time, group=u, valid=valid, gains=g,
                    high=high, cur=cur, hist=hist, low_ref=low_ref)
    ref = F.silu(time+a.levels(time,u,low_ref))-F.silu(time)
    baseline = original(time,high,cur,hist)
    verify(baseline,ref)
    new = paired(time,high,cur,hist)
    verify(new[:,0], baseline[:,0])
    verify(new[valid==0], t.zeros_like(new[valid==0]))
    verify(original(time,high,cur,hist*0),paired(time,high,cur,hist*0))
    verify(original(time,high,cur[:,:,:1],hist[:,:,:1]),paired(time,high,cur[:,:,:1],hist[:,:,:1]))
    verify(original(time,high,cur,hist,lambda z:z), paired(time,high,cur,hist,lambda z:z))
    verify(new,paired(time,high,cur.flip(2),hist.flip(2)))
    swapped = hist.flip(2)
    verify(baseline,original(time,high,cur,swapped))
    assert float((new - paired(time,high,cur,swapped)).detach().abs().max())>1e-6
    assert (new-baseline).detach().abs().max()>1e-6
    k = 11
    y = t.randn(128)
    def loss(out):
        return (out[0,k]-y).square().mean()
    # The low gate here depends on the full low vector. Include that dependence.
    # Differentiate via the actual pooled node, with both the direct low
    # contribution and the scalar gate consuming the same autograd tensor.
    pooled = F.silu(time+a.levels(time,u,lo))-F.silu(time)
    verify(baseline,pooled)
    d0,dl = t.autograd.grad(loss(pooled),(old,lo),retain_graph=True)
    separate_d0, = t.autograd.grad(loss(baseline), (old,), retain_graph=True)
    verify(d0, separate_d0)
    expected = (alpha[0,k]@p)[:,None]*(m.output.weight.T@dl[0,k])[None,:]
    verify(d0[0,k],expected)
    ds, dv, dw, dr, du = t.autograd.grad(loss(new),(old,values,put,r,u),retain_graph=True)
    assert ranks(d0[0,k])==1
    assert 1<ranks(ds[0,k])<=min(len(src),4)
    assert dv[:,k:].count_nonzero()==0 and dw[:,k:].count_nonzero()==0
    for g1 in (dv[0,:k], dw[0,:k], dr[0,k], du[0,k]):
        assert t.isfinite(g1).all() and g1.norm()>0
    # The extra sensitivity is second order when local and memory
    # projections start close to zero. This is a scale check, not a score.
    gaps=[]
    for scale in (1.,.1,.01):
        aa,hh = cur*scale,hist*scale
        gap = paired(time,high,aa,hh)-original(time,high,aa,hh)
        gaps.append(dict(scale=scale, norm=float(gap.detach().norm())))
    return dict(scope="one receiver with three partners and two subgraphs, synthetic float64",
                max_original_port_error=float((ref-baseline).detach().abs().max()),
                gradient_rank_114=ranks(d0[0,k]), gradient_rank_paired=ranks(ds[0,k]),
                formula_gradient_max_error=float((d0[0,k]-expected).detach().abs().max()),
                previous_value_gradient_norm=float(dv[0,:k].norm()),
                previous_write_logit_gradient_norm=float(dw[0,:k].norm()),
                local_gradient_norm=float(dr[0,k].norm()), group_gradient_norm=float(du[0,k].norm()),
                scale_check=gaps)
