"""Diagonal, state-dependent keep/write gates; channels run in parallel."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import tanh
from impute288.affine import Affine
from impute288.bridge import previous


@triton.jit
def _run(F,U,R,P,V,Y,T:tl.constexpr,N:tl.constexpr,W:tl.constexpr,K:tl.constexpr):
    b=tl.program_id(0)
    i=tl.program_id(1)*K+tl.arange(0,K)
    pf=tl.load(P+i%W)
    pu=tl.load(P+W+i%W)
    state=tl.full((K,),0,tl.float32)
    for t in range(T):
        j=(b*T+t)*N+i
        prev=tanh(state)
        f=tl.sigmoid(tl.load(F+j,i<N,0.)+pf*prev)
        u=tl.sigmoid(tl.load(U+j,i<N,0.)+pu*prev)
        state=tl.where(tl.load(V+b*T+t)>0,f*state+u*tl.load(R+j,i<N,0.),state)
        tl.store(Y+j,state,i<N)


class GateScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,f,u,r,p,valid):
        f,u,r,p,valid=[z.contiguous() for z in (f,u,r,p,valid)]
        b,t,g,w=f.shape
        state=torch.empty_like(f)
        _run[(b,triton.cdiv(g*w,64))](f,u,r,p,valid,state,t,g*w,w,64)
        ctx.save_for_backward(f,u,r,p,valid,state)
        return state

    @staticmethod
    def backward(ctx,grad):
        f,u,r,p,valid,state=ctx.saved_tensors
        prev=previous(state)
        q=prev.tanh()
        f=(f+p[0]*q).sigmoid()
        u=(u+p[1]*q).sigmoid()
        mask=valid[:,:,None,None]
        df=prev*f*(1-f)*mask
        du=r*u*(1-u)*mask
        jac=1-mask+mask*f+(1-q.square())*(p[0]*df+p[1]*du)
        later=torch.cat((jac[:,1:],torch.zeros_like(jac[:,:1])),1)
        adj=Affine.apply(later.flip(1),grad.flip(1)).flip(1)
        df,du=adj*df,adj*du
        dp=torch.stack([(q*d).sum((0,1,2)) for d in (df,du)])
        return df,du,adj*mask*u,dp,None


def serial(f,u,r,p,valid):
    state=torch.zeros_like(r[:,0])
    states=[]
    for t in range(r.size(1)):
        q=state.tanh()
        nxt=(f[:,t]+p[0]*q).sigmoid()*state+(u[:,t]+p[1]*q).sigmoid()*r[:,t]
        state=torch.where(valid[:,t,None,None].bool(),nxt,state)
        states.append(state)
    return torch.stack(states,1)
