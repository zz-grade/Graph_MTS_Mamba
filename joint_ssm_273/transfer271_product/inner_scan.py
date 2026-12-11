"""Multiplicative evidence/history interaction inside the grouped recurrent rewrite, with an eager reference for gradient checks."""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl


def reference(u, keep, drive, q, out, use_state):
    last = torch.zeros_like(u[:, 0])
    states = []
    for current, rho, local in zip(u.unbind(1), keep.unbind(1), drive.unbind(1)):
        pre = rho * last + current
        source = pre if use_state else current
        read = F.linear(F.rms_norm(source, (source.size(-1),), eps=1e-5), q).tanh()
        change = F.linear((local * read).tanh(), out)
        last = pre + (1-rho)*change
        states.append(last)
    return torch.stack(states, 1)


@triton.jit
def _scan(U, B, L, Q, O, R, DY, DU, DB, DL, DQ, DO,
          T:tl.constexpr, D:tl.constexpr, K:tl.constexpr, USE_STATE:tl.constexpr,
          REVERSE:tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, D)
    j = tl.arange(0, K)
    mat = j[:, None]*D + i[None, :]
    q = tl.load(Q+mat)
    # O is [D,K], handled as [K,D] in registers.
    out_index = i[None, :]*K+j[:, None]
    out = tl.load(O+out_index)
    last = tl.full((D,), 0., tl.float32)
    gradient = tl.full((D,), 0., tl.float32)
    grad_q = tl.full((K,D), 0., tl.float32)
    grad_out = tl.full((K,D), 0., tl.float32)
    for step in range(T):
        t = T-1-step if REVERSE else step
        a = (row*T+t)*D + i
        b = (row*T+t)*K + j
        current, keep = tl.load(U+a), tl.load(B+a)
        drive = tl.load(L+b)
        if REVERSE:
            last = tl.load(R+a-D, t>0, other=0.)
        pre = keep*last+current
        source = pre if USE_STATE else current
        inv = tl.rsqrt(tl.sum(source*source,0)/D + 1.e-5)
        normalized = source*inv
        read = 2.*tl.sigmoid(2.*tl.sum(q*normalized[None,:],1))-1.
        vec = 2.*tl.sigmoid(2.*(drive*read))-1.
        change = tl.sum(out*vec[:,None],0)
        if REVERSE:
            gradient += tl.load(DY+a)
            gc = (1.-keep)*gradient
            grad_out += vec[:,None]*gc[None,:]
            gv = tl.sum(out*gc[None,:],1)*(1.-vec*vec)
            tl.store(DL+b,gv*read)
            gq = gv*drive*(1.-read*read)
            grad_q += gq[:,None]*normalized[None,:]
            gnorm = tl.sum(q*gq[:,None],0)
            gs = inv*(gnorm-normalized*(tl.sum(gnorm*normalized,0)/D))
            gp = gradient+gs if USE_STATE else gradient
            tl.store(DB+a,gp*last-gradient*change)
            tl.store(DU+a,gp if USE_STATE else gp+gs)
            gradient = keep*gp
        else:
            last = pre+(1.-keep)*change
            tl.store(R+a,last)
    if REVERSE:
        tl.store(DQ+row*K*D+mat,grad_q)
        tl.store(DO+row*K*D+out_index,grad_out)


class Rewrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, keep, drive, q, out, use_state):
        n,t,d = u.shape
        k = drive.size(-1)
        assert d==32 and k==8 and all(v.is_contiguous() and v.dtype==torch.float32
                                      for v in (u,keep,drive,q,out))
        r = torch.empty_like(u)
        _scan[(n,)](u,keep,drive,q,out,r,None,None,None,None,None,None,t,d,k,use_state,False,num_warps=1)
        ctx.save_for_backward(u,keep,drive,q,out,r)
        ctx.use_state = use_state
        return r

    @staticmethod
    def backward(ctx, grad):
        u,keep,drive,q,out,r = ctx.saved_tensors
        n,t,d = u.shape
        k = drive.size(-1)
        du,db,dl = (torch.empty_like(v) for v in (u,keep,drive))
        dq = q.new_empty(n,k,d)
        do = out.new_empty(n,d,k)
        _scan[(n,)](u,keep,drive,q,out,r,grad.contiguous(),du,db,dl,dq,do,
                    t,d,k,ctx.use_state,True,num_warps=1)
        return du,db,dl,dq.sum(0),do.sum(0),None


def check_kernel():
    checks = {}
    with torch.random.fork_rng():
        torch.manual_seed(2021)
        values = [torch.randn(s,device='cuda') for s in
                  [(3,13,32),(3,13,32),(3,13,8),(8,32),(32,8)]]
        values[1] = values[1].sigmoid()
        values[3] *= .1
        values[4] *= .1
        values = [v.requires_grad_() for v in values]
        # With no history read, the product cannot produce a correction even when O is nonzero.
        with torch.no_grad():
            no_read = Rewrite.apply(*values[:3], torch.zeros_like(values[3]), values[4], True)
            no_revision = Rewrite.apply(*values[:4], torch.zeros_like(values[4]), True)
            torch.testing.assert_close(no_read,no_revision,atol=0,rtol=0)
        for flag in (False,True):
            a = reference(*values,flag)
            b = Rewrite.apply(*values,flag)
            torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-6)
            grad = torch.randn_like(a)
            left = torch.autograd.grad(a,values,grad)
            right = torch.autograd.grad(b,values,grad)
            for x,y in zip(left,right):
                torch.testing.assert_close(x,y,rtol=4e-4,atol=5e-5)
            checks[str(flag)] = {'forward_max_abs':(a-b).abs().max().item(),
                                 'gradient_max_abs':max((x-y).abs().max().item() for x,y in zip(left,right))}
    return checks
