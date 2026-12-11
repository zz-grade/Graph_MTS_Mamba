"""Triton scan used for the seven-dataset frozen 271 classification comparison."""
import torch
import triton
import triton.language as tl


@triton.jit
def _scan(U, B, L, Q, O, R, DY, DU, DB, DL, DQ, DO,
          T: tl.constexpr, D: tl.constexpr, K: tl.constexpr, PRODUCT: tl.constexpr,
          RELAX: tl.constexpr, REVERSE: tl.constexpr):
    row = tl.program_id(0)
    i, j = tl.arange(0, D), tl.arange(0, K)
    qi = j[:, None]*D+i[None, :]
    oi = i[None, :]*K+j[:, None]
    q, out = tl.load(Q+qi), tl.load(O+oi)
    last = tl.full((D,), 0., tl.float32)
    gradient = tl.full((D,), 0., tl.float32)
    grad_q = tl.full((K, D), 0., tl.float32)
    grad_out = tl.full((K, D), 0., tl.float32)
    for step in range(T):
        t = T-1-step if REVERSE else step
        a, b = (row*T+t)*D+i, (row*T+t)*K+j
        current, keep, drive = tl.load(U+a), tl.load(B+a), tl.load(L+b)
        if REVERSE:
            last = tl.load(R+a-D,t>0,other=0.)
        pre = keep*last+current
        inv = tl.rsqrt(tl.sum(pre*pre,0)/D+1.e-5)
        normalized = pre*inv
        read = 2.*tl.sigmoid(2.*tl.sum(q*normalized[None, :],1))-1.
        combined = drive+read
        if PRODUCT:
            combined += drive*read
        vec = 2.*tl.sigmoid(2.*combined)-1.
        change = tl.sum(out*vec[:,None],0)
        gate = 1.-keep
        if RELAX:
            root = tl.sqrt(tl.maximum(1.-keep,1.e-12))
            gate = tl.where(keep < 1., root, 0.)
        if REVERSE:
            gradient += tl.load(DY+a)
            grad_out += vec[:,None]*(gate*gradient)[None,:]
            gv = tl.sum(out*(gate*gradient)[None,:],1)*(1.-vec*vec)
            if PRODUCT:
                tl.store(DL+b,gv*(1.+read))
                gq = gv*(1.+drive)*(1.-read*read)
            else:
                tl.store(DL+b,gv)
                gq = gv*(1.-read*read)
            grad_q += gq[:,None]*normalized[None,:]
            gn = tl.sum(q*gq[:,None],0)
            gp = gradient + inv*(gn-normalized*(tl.sum(gn*normalized,0)/D))
            if RELAX:
                dg = tl.where(1.-keep > 1.e-12, -.5/root, 0.)
                tl.store(DB+a,gp*last+gradient*change*dg)
            else:
                tl.store(DB+a,gp*last-gradient*change)
            tl.store(DU+a,gp)
            gradient = keep*gp
        else:
            last = pre+gate*change
            tl.store(R+a,last)
    if REVERSE:
        tl.store(DQ+row*K*D+qi,grad_q)
        tl.store(DO+row*K*D+oi,grad_out)


class Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,u,keep,drive,q,out,product,relax):
        n,t,d = u.shape
        k = drive.size(-1)
        assert d == 32 and k in (8,16)
        assert all(x.is_contiguous() and x.dtype == torch.float32 for x in (u,keep,drive,q,out))
        state = torch.empty_like(u)
        _scan[(n,)](u,keep,drive,q,out,state,None,None,None,None,None,None,
                    t,d,k,product,relax,False,num_warps=1)
        ctx.save_for_backward(u,keep,drive,q,out,state)
        ctx.flags = (product,relax)
        return state

    @staticmethod
    def backward(ctx,grad):
        u,keep,drive,q,out,state = ctx.saved_tensors
        n,t,d = u.shape
        k = drive.size(-1)
        du,db,dl = [torch.empty_like(x) for x in (u,keep,drive)]
        dq,do = q.new_empty(n,k,d),out.new_empty(n,d,k)
        _scan[(n,)](u,keep,drive,q,out,state,grad.contiguous(),du,db,dl,dq,do,
                    t,d,k,*ctx.flags,True,num_warps=1)
        return du,db,dl,dq.sum(0),do.sum(0),None,None
