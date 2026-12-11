"""Complete interaction ② with an additive main-input query inside its tanh."""
import torch
import triton
import triton.language as tl


from torch.nn import functional as F


@triton.jit
def _member(V, A, P, DY, DV, DA, T, N: tl.constexpr, K: tl.constexpr, BWD: tl.constexpr):
    row=tl.program_id(0)
    j=tl.program_id(1)*K+tl.arange(0,K)
    h=tl.full((K,),0.,tl.float32)
    for s in range(T):
        t=T-1-s if BWD else s
        idx=(row*T+t)*N+j
        v,a=tl.load(V+idx,j<N,0.),tl.load(A+idx,j<N,0.)
        if BWD:
            prev=tl.load(P+idx,j<N,0.)
            tl.store(DV+idx,(1.-a)*h,j<N)
            tl.store(DA+idx,(prev-v)*h,j<N)
            h=h*a+tl.load(DY+idx,j<N,0.)
        else:
            tl.store(P+idx,h,j<N)
            h=a*h+(1.-a)*v


class MemberPast(torch.autograd.Function):
    @staticmethod
    def forward(ctx,v,a):
        v,a=v.contiguous(),a.contiguous()
        b,t,m,d=v.shape
        prev=torch.empty_like(v)
        grid=(b,triton.cdiv(m*d,128))
        _member[grid](v,a,prev,None,None,None,t,m*d,128,False)
        ctx.save_for_backward(v,a,prev)
        return prev

    @staticmethod
    def backward(ctx,grad):
        v,a,prev=ctx.saved_tensors
        b,t,m,d=v.shape
        dv,da=torch.empty_like(v),torch.empty_like(a)
        _member[(b,triton.cdiv(m*d,128))](v,a,prev,grad.contiguous(),dv,da,t,m*d,128,True)
        return dv,da


def fields(graph,x,valid):
    mask=valid[:,:,None,None]
    raw=(x*valid.unsqueeze(-1)).index_select(-1,graph.ids).transpose(1,2)
    w=torch.einsum('cd,dvk->vck',graph.node_weight,graph.kernels)
    val=F.conv1d(F.pad(raw,(w.size(-1)-1,0),mode='replicate'),w.flatten(0,1).unsqueeze(1),groups=raw.size(1))
    feat=F.layer_norm(val.unflatten(1,(-1,16)).permute(0,3,1,2),(16,))
    v,k,a,_,rate=graph.fields(feat).chunk(5,-1)
    past=MemberPast.apply(v.tanh(),1-mask*(1-a.sigmoid()))
    inc=graph.incidence
    size=inc.sum(1)
    rho=torch.einsum('btvc,gv->btgc',rate,inc/size[:,None]).sigmoid()
    keep=1-mask*(1-rho)
    return feat,past,k.tanh(),keep


@triton.jit
def _scan(U, K, E, X, Q, O, H, GH, DU, DK, DE, DX, DQ, DO, T, REVERSE:tl.constexpr):
    row=tl.program_id(0)
    d,k=tl.arange(0,32),tl.arange(0,8)
    qidx=k[:,None]*32+d[None,:]
    oidx=d[:,None]*8+k[None,:]
    query,out=tl.load(Q+qidx),tl.load(O+oidx)
    last=tl.full((32,),0.,tl.float32)
    grad=tl.full((32,),0.,tl.float32)
    gq=tl.full((8,32),0.,tl.float32)
    go=tl.full((32,8),0.,tl.float32)
    for step in range(T):
        t=T-1-step if REVERSE else step
        i=(row*T+t)*32+d
        j=(row*T+t)*8+k
        u,keep,e,x=tl.load(U+i),tl.load(K+i),tl.load(E+j),tl.load(X+j)
        if REVERSE:
            last=tl.load(H+i-32,t>0,0.)
        pre=keep*last+u
        inv=tl.rsqrt(tl.sum(pre*pre,0)/32.+1e-5)
        norm=pre*inv
        r=2.*tl.sigmoid(2.*tl.sum(query*norm[None,:],1))-1.
        joint=2.*tl.sigmoid(2.*(e+r+e*r+x))-1.
        write=tl.sum(out*joint[None,:],1)
        if REVERSE:
            grad+=tl.load(GH+i)
            gw=(1.-keep)*grad
            go+=gw[:,None]*joint[None,:]
            gj=tl.sum(out*gw[:,None],0)*(1.-joint*joint)
            tl.store(DX+j,gj)
            tl.store(DE+j,gj*(1.+r))
            gr=gj*(1.+e)*(1.-r*r)
            gq+=gr[:,None]*norm[None,:]
            gn=tl.sum(query*gr[:,None],0)
            gp=grad+inv*(gn-norm*tl.sum(gn*norm,0)/32.)
            tl.store(DU+i,gp)
            tl.store(DK+i,gp*last-grad*write)
            grad=gp*keep
        else:
            last=pre+(1.-keep)*write
            tl.store(H+i,last)
    if REVERSE:
        tl.store(DQ+row*256+qidx,gq)
        tl.store(DO+row*256+oidx,go)


class QueriedScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,u,keep,e,x,q,out):
        assert u.shape==keep.shape and e.shape==x.shape==(*u.shape[:2],8)
        assert u.shape[-1]==32 and q.shape==(8,32) and out.shape==(32,8)
        assert all(v.dtype==torch.float32 and v.is_contiguous() for v in (u,keep,e,x,q,out))
        h=torch.empty_like(u)
        _scan[(u.size(0),)](u,keep,e,x,q,out,h,None,None,None,None,None,None,None,u.size(1),False,num_warps=1)
        ctx.save_for_backward(u,keep,e,x,q,out,h)
        return h

    @staticmethod
    def backward(ctx,grad):
        u,keep,e,x,q,out,h=ctx.saved_tensors
        n,t,_=u.shape
        du,dk,de,dx=[torch.empty_like(v) for v in (u,keep,e,x)]
        dq,do=q.new_empty(n,8,32),out.new_empty(n,32,8)
        _scan[(n,)](u,keep,e,x,q,out,h,grad.contiguous(),du,dk,de,dx,dq,do,t,True,num_warps=1)
        return du,dk,de,dx,dq.sum(0),do.sum(0)
