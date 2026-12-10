"""Coupled variable and relation states, with a differentiable reference and a fused CUDA scan."""
import torch
import triton
import triton.language as tl


def reference(v, k, a, f, b, incidence):
    # All fields have shape (batch*width, time, variables/groups).
    size = incidence.sum(1)
    access = incidence / incidence.sum(0).clamp_min(1)
    h, r = torch.zeros_like(v[:, 0]), torch.zeros_like(b[:, 0])
    rows = []
    for t in range(v.shape[1]):
        key = k[:, t]
        pairs = (h @ incidence.T)*(key @ incidence.T) - (h*key) @ incidence.T
        signal = pairs / (size*(size-1))
        r = b[:, t]*r + (1-b[:, t])*signal
        h = a[:, t]*h + (1-a[:, t])*(v[:, t] + f[:, t]*(r @ access))
        rows.append(r)
    return torch.stack(rows,1)


@triton.jit
def _step(V,K,A,F,B,M,H,R,DR,DV,DK,DA,DF,DB,
          T, N:tl.constexpr, G:tl.constexpr, NV:tl.constexpr, NG:tl.constexpr,
          REVERSE:tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0,NV)
    j = tl.arange(0,NG)
    m = tl.load(M+j[:,None]*N+i[None,:], (j[:,None]<G)&(i[None,:]<N), 0.)
    size = tl.sum(m,1)
    count = tl.maximum(size*(size-1.),1.)
    deg = tl.maximum(tl.sum(m,0),1.)
    h = tl.full((NV,),0.,tl.float32)
    r = tl.full((NG,),0.,tl.float32)
    dh = tl.full((NV,),0.,tl.float32)
    dr = tl.full((NG,),0.,tl.float32)
    for s in range(T):
        t = T-1-s if REVERSE else s
        x = (row*T+t)*N+i
        y = (row*T+t)*G+j
        v = tl.load(V+x,i<N,0.)
        k = tl.load(K+x,i<N,0.)
        a = tl.load(A+x,i<N,0.)
        f = tl.load(F+x,i<N,0.)
        b = tl.load(B+y,j<G,0.)
        if REVERSE:
            h = tl.load(H+x-N,(i<N)&(t>0),0.)
            r = tl.load(R+y-G,(j<G)&(t>0),0.)
        sh = tl.sum(m*h[None,:],1)
        sk = tl.sum(m*k[None,:],1)
        joint = (sh*sk - tl.sum(m*(h*k)[None,:],1))/count
        now = b*r + (1.-b)*joint
        back = tl.sum(m*now[:,None],0)/deg
        drive = v + f*back
        if REVERSE:
            dv = dh*(1.-a)
            tl.store(DV+x,dv,i<N)
            tl.store(DA+x,dh*(h-drive),i<N)
            tl.store(DF+x,dv*back,i<N)
            dr = dr + tl.load(DR+y,j<G,0.) + tl.sum(m*(dv*f/deg)[None,:],1)
            tl.store(DB+y,dr*(r-joint),j<G)
            ds = dr*(1.-b)/count
            pair = m*ds[:,None]
            tl.store(DK+x,tl.sum(pair*(sh[:,None]-h[None,:]),0),i<N)
            dh = a*dh + tl.sum(pair*(sk[:,None]-k[None,:]),0)
            dr = b*dr
        else:
            r = now
            h = a*h + (1.-a)*drive
            tl.store(H+x,h,i<N)
            tl.store(R+y,r,j<G)


class Coupled(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, k, a, f, b, m):
        h, r = torch.empty_like(v), torch.empty_like(b)
        rows, t, n = v.shape
        g = m.shape[0]
        ctx.shape = (t,n,g,max(2,triton.next_power_of_2(n)),max(2,triton.next_power_of_2(g)))
        _step[(rows,)](v,k,a,f,b,m,h,r,None,None,None,None,None,None,*ctx.shape,False,num_warps=1)
        ctx.save_for_backward(v,k,a,f,b,m,h,r)
        return r

    @staticmethod
    def backward(ctx, dr):
        fields = ctx.saved_tensors
        grads = [torch.empty_like(p) for p in fields[:5]]
        _step[(dr.shape[0],)](*fields,dr.contiguous(),*grads,*ctx.shape,True,num_warps=1)
        return *grads, None


def check():
    results = []
    with torch.random.fork_rng():
        torch.manual_seed(2021)
        for n,g in [(2,1),(3,1),(6,2),(21,3),(52,7)]:
            m = (torch.rand(g,n,device='cuda')>.45).float()
            m[:,:2] = 1
            x = [torch.rand(7,21,d,device='cuda') for d in (n,n,n,n,g)]
            x[2][:,6] = x[4][:,6] = 1.
            x[2][:,-2:] = x[4][:,-2:] = 1.
            for p in x:
                p.requires_grad_()
            y = reference(*x,m)
            out = Coupled.apply(*x,m)
            torch.testing.assert_close(out,y,atol=3e-6,rtol=2e-5)
            d = torch.randn_like(y)
            err = []
            for u,w in zip(torch.autograd.grad(y,x,d),torch.autograd.grad(out,x,d)):
                torch.testing.assert_close(u,w,atol=5e-6,rtol=3e-5)
                err.append((u-w).abs().max().item())
            results.append(dict(shape=[n,g],forward=(y-out).abs().max().item(),backward=max(err)))
        # A -> B at the next step, unconnected C excluded; no self-pair.
        v = torch.zeros(1,4,3,device='cuda')
        v[0,0,0] = 1
        z = torch.zeros_like(v)
        m = v.new_tensor([[1.,1.,0.],[0.,1.,1.]])
        b = v.new_full((1,4,2),.5)
        k = v.clone()
        k[0,1,0] = k[0,1,2] = 1.
        assert not Coupled.apply(v,k,z,z,b,m).count_nonzero()
        k[0,1,1] = k[0,2,2] = 1.
        without = Coupled.apply(v,k,z,z,b,m)
        with_fb = Coupled.apply(v,k,z,z+1,b,m)
        assert without[0,1,0]==.25 and without[0,2,0]==.125 and without[0,:,1].sum()==0
        assert with_fb[0,1,1]==0 and with_fb[0,2,1]>0
    return results


if __name__=='__main__':
    print(check())
