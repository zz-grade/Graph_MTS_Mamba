"""Differentiable time scan s[t] = a[t] * s[t-1] + u[t], with a zero initial state."""
import torch
import triton
import triton.language as tl


@triton.jit
def _compose(a_left, u_left, a_right, u_right):
    return a_right*a_left, a_right*u_left+u_right


@triton.jit
def _scan(A, U, S, D, DA, DU, T:tl.constexpr, N:tl.constexpr, L:tl.constexpr,
          C:tl.constexpr, BACK:tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)*C + tl.arange(0,C)[None,:]
    j = tl.arange(0,L)[:,None]
    t = T-1-j if BACK else j
    idx = (b*T+t)*N+c
    valid = (j<T)&(c<N)
    if BACK:
        a = tl.load(A+idx+N, valid&(t<T-1), 0.)
        dy = tl.load(D+idx, valid, 0.)
        _, grad = tl.associative_scan((a,dy),0,_compose)
        prev = tl.load(S+idx-N,valid&(t>0),0.)
        tl.store(DA+idx,grad*prev,valid)
        tl.store(DU+idx,grad,valid)
    else:
        a = tl.load(A+idx,valid,0.)
        u = tl.load(U+idx,valid,0.)
        _, s = tl.associative_scan((a,u),0,_compose)
        tl.store(S+idx,s,valid)


class Affine(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,u):
        a,u=a.contiguous(),u.contiguous()
        assert a.shape==u.shape and a.is_cuda and a.dtype==torch.float32
        b,t=a.shape[:2]
        n=a[0,0].numel()
        s=torch.empty_like(u)
        meta=(t,n,triton.next_power_of_2(t),16)
        grid=(b,triton.cdiv(n,16))
        _scan[grid](a,u,s,None,None,None,*meta,False)
        ctx.save_for_backward(a,s)
        ctx.config=grid,meta
        return s

    @staticmethod
    def backward(ctx,grad):
        a,s=ctx.saved_tensors
        da,du=torch.empty_like(a),torch.empty_like(a)
        grid,meta=ctx.config
        _scan[grid](a,None,s,grad.contiguous(),da,du,*meta,True)
        return da,du
