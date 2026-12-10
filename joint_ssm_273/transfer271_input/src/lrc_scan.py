"""FP32 Euler scan for the authors' real diagonal LRCU cell. One lane per state."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import tanh


@triton.jit
def _forward(F,Z,P,H,T,W:tl.constexpr,BLOCK:tl.constexpr):
    batch=tl.program_id(0)
    i=tl.arange(0,BLOCK)
    valid=i<W
    mu=tl.load(P+i,valid,0)
    slope=tl.load(P+W+i,valid,0)
    wf=tl.load(P+2*W+i,valid,0)
    wz=tl.load(P+3*W+i,valid,0)
    leak=tl.load(P+4*W+i,valid,0)
    vel=tl.load(P+5*W+i,valid,0)
    cap=tl.load(P+6*W+i,valid,0)
    bias=tl.load(P+7*W+i,valid,0)
    h=tl.full((BLOCK,),0,tl.float32)
    for t in range(T):
        j=(batch*T+t)*W+i
        syn=tl.sigmoid(slope*(h-mu))
        f=tl.sigmoid(tl.load(F+j,valid,0)+leak+wf*syn)
        z=tanh(tl.load(Z+j,valid,0)+leak+wz*syn)
        e=tl.sigmoid(cap*h+W*bias)
        h=h+e*(vel*z-h*f)
        tl.store(H+j,h,valid)


@triton.jit
def _reverse(G,J,O,T,W:tl.constexpr,BLOCK:tl.constexpr):
    batch=tl.program_id(0)
    i=tl.arange(0,BLOCK)
    a=tl.full((BLOCK,),0,tl.float32)
    for k in range(T):
        j=(batch*T+T-1-k)*W+i
        a=tl.load(G+j,i<W,0)+a
        tl.store(O+j,a,i<W)
        a=a*tl.load(J+j,i<W,0)


class LrcScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,f,z,params):
        f,z,params=f.contiguous(),z.contiguous(),params.contiguous()
        assert f.dtype==z.dtype==params.dtype==torch.float32
        b,t,w=f.shape
        h=torch.empty_like(f)
        _forward[(b,)](f,z,params,h,t,w,triton.next_power_of_2(w))
        ctx.save_for_backward(f,z,params,h)
        return h

    @staticmethod
    def backward(ctx,upstream):
        f,z,p,states=ctx.saved_tensors
        b,t,w=f.shape
        prev=torch.cat((torch.zeros_like(states[:,:1]),states[:,:-1]),1)
        mu,slope,wf,wz,leak,vel,cap,bias=p.unbind()
        syn=(slope*(prev-mu)).sigmoid()
        forget=(f+leak+wf*syn).sigmoid()
        update=(z+leak+wz*syn).tanh()
        elast=(cap*prev+w*bias).sigmoid()
        v=vel*update-prev*forget
        df=-elast*prev*forget*(1-forget)
        dz=elast*vel*(1-update.square())
        ds=(df*wf+dz*wz)*syn*(1-syn)
        de=v*elast*(1-elast)
        jac=(1+de*cap-elast*forget+ds*slope).contiguous()
        adj=torch.empty_like(f)
        _reverse[(b,)](upstream.contiguous(),jac,adj,t,w,triton.next_power_of_2(w))
        local=(-ds*slope,ds*(prev-mu),df*syn,dz*syn,df+dz,elast*update,de*prev,de*w)
        dp=torch.stack([(adj*d).sum(dim=(0,1)) for d in local])
        return adj*df,adj*dz,dp
