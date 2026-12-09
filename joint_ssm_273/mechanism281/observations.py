"""Alternative observations of the same causal variable state, with explicit gradient checks."""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl


@triton.jit
def _past(V,A,H,G,DV,DA,T:tl.constexpr,W:tl.constexpr,BLOCK:tl.constexpr,REVERSE:tl.constexpr):
    i = tl.program_id(1)*BLOCK + tl.arange(0,BLOCK)
    start = tl.program_id(0)*T*W+i
    acc = tl.full((BLOCK,),0,tl.float32)
    for step in range(T):
        t = T-1-step if REVERSE else step
        pos = start+t*W
        value = tl.load(V+pos,i<W,0.)
        decay = tl.load(A+pos,i<W,0.)
        if REVERSE:
            old = tl.load(H+pos,i<W,0.)
            tl.store(DV+pos,acc*(1.-decay),i<W)
            tl.store(DA+pos,acc*(old-value),i<W)
            acc = acc*decay + tl.load(G+pos,i<W,0.)
        else:
            tl.store(H+pos,acc,i<W)
            acc = decay*acc + (1.-decay)*value


class Past(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, decay):
        v,a = value.contiguous(),decay.contiguous()
        b,t,n,d = v.shape
        h = torch.empty_like(v)
        _past[(b,triton.cdiv(n*d,64))](v,a,h,h,h,h,t,n*d,64,False)
        ctx.save_for_backward(v,a,h)
        return h

    @staticmethod
    def backward(ctx, grad):
        v,a,h = ctx.saved_tensors
        b,t,n,d = v.shape
        dv,da = torch.empty_like(v),torch.empty_like(a)
        _past[(b,triton.cdiv(n*d,64))](v,a,h,grad.contiguous(),dv,da,t,n*d,64,True)
        return dv,da


def observe(h, key, mode, incidence, weights=None):
    if mode == "self_variable":
        return h*key
    if mode == "self_group":
        return torch.einsum("btic,gi->btgc",h*key,incidence/incidence.sum(1,keepdim=True))
    neighbor = torch.einsum("btjc,gij->btgic",key,weights)
    return torch.einsum("btic,btgic->btgc",h,neighbor)


def signals(self,x,valid):
    raw = (x*valid.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
    weights = torch.einsum("cd,dvk->vck",self.node_weight,self.kernels)
    raw = F.pad(raw,(weights.size(-1)-1,0),mode="replicate")
    value = F.conv1d(raw,weights.flatten(0,1).unsqueeze(1),groups=raw.size(1))
    value = value.unflatten(1,(-1,16)).permute(0,3,1,2)
    v,k,a,_,_ = self.fields(F.layer_norm(value,(16,),eps=1e-5)).chunk(5,-1)
    mask = valid[:,:,None,None]
    h = Past.apply(v.tanh(),1-mask*(1-a.sigmoid()))
    r = observe(h,k.tanh(),self.observation,self.incidence,getattr(self,"pair_weights",None))
    return F.layer_norm(r,(self.width,),eps=1e-5)*mask


def install_observation(net, plan):
    graph = net.graph
    mode = plan["mode"]
    ids = graph.ids.tolist()
    if mode == "full":
        if plan["groups"] != plan["readers"]:
            assert all(g==ids for g in plan["groups"])
            graph.incidence.fill_(1.)
        return net
    if mode == "masked":
        weights = graph.incidence.new_zeros(len(plan["edges"]),len(ids),len(ids))
        for g,pairs in enumerate(plan["edges"]):
            for i,j in pairs:
                assert i!=j and {i,j} <= set(plan["groups"][g])
                weights[g,ids.index(i),ids.index(j)] = 1/len(pairs)
        graph.register_buffer("pair_weights",weights,persistent=False)
    if mode == "self_variable":
        # Preserve each owner's projection shape. Every input port reads only that owner.
        net.memberships = [[ids.index(i)]*len(slots) if slots else []
                           for i,slots in enumerate(net.memberships)]
        if hasattr(net,"fanins"):
            from model271 import enable
            enable(net)
    graph.observation = mode
    graph.signals = signals.__get__(graph)
    return net


def check():
    with torch.random.fork_rng():
        torch.manual_seed(2021)
        v,k,a = [torch.randn(2,9,4,3,device="cuda",requires_grad=True) for _ in range(3)]
        a = a.sigmoid()
        h = Past.apply(v,a)
        s = torch.zeros_like(v[:,0])
        rows = []
        for t in range(v.size(1)):
            rows.append(s)
            s = a[:,t]*s + (1-a[:,t])*v[:,t]
        ref = torch.stack(rows,1)
        inc = v.new_tensor([[1,1,1,0],[0,0,1,1]])
        edges = [[(0,1),(2,0)],[(2,3)]]
        w = v.new_zeros(2,4,4)
        for g,group in enumerate(edges):
            for i,j in group:
                w[g,i,j] = 1/len(group)
        for mode in ("self_variable","self_group","masked"):
            actual = observe(h,k,mode,inc,w)
            if mode=="self_variable":
                target = ref*k
            else:
                pairs = edges if mode=="masked" else [[(i,i) for i in (0,1,2)],[(2,2),(3,3)]]
                target = torch.stack([torch.stack([ref[:,:,i]*k[:,:,j] for i,j in group]).mean(0)
                                      for group in pairs],2)
            torch.testing.assert_close(actual,target,rtol=2e-5,atol=3e-6)
            g = torch.randn_like(actual)
            ga = torch.autograd.grad(actual,(v,k,a),g,retain_graph=True)
            gb = torch.autograd.grad(target,(v,k,a),g,retain_graph=True)
            for u,t in zip(ga,gb):
                torch.testing.assert_close(u,t,rtol=2e-5,atol=3e-6)
    print("CHECK: time index, own-only ports, masked pairs and gradients",flush=True)
