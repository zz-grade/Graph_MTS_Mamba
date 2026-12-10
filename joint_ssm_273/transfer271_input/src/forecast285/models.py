"""Allocate existing native state channels to one free bank and three fixed groups."""
import torch
from torch import nn
from torch.nn import functional as F

from forecast282 import data
from forecast282.readout import HorizonRead
from lrc_scan import LrcScan
from model import Extended, Joint


def backbone(kind):
    if kind == "lru":
        return data.Regressor(7, "forecast", kind)
    cfg = dict(enc_in=7, num_kernels=3, seq_len=96, dropout=.1, num_class=7)
    model = Extended(cfg,kind)
    net = nn.Module()
    net.embedding,net.seq = model.embedding,model.seq
    net.out = nn.Linear(128,7)
    net.time = nn.Linear(96,96)
    return net


def rows_by_bank(views, weight):
    """The last three eighths of the output rows see their respective group."""
    width = weight.size(0)//8
    assert 8*width == weight.size(0)
    pieces = weight.split((5*width,width,width,width))
    return torch.cat([F.linear(x,w) for x,w in zip(views,pieces)],-1)


def lru_states(core,views):
    real = rows_by_bank(views,core.B[0])
    imag = rows_by_bank(views,core.B[1])
    drive = torch.complex(real,imag) * core.gamma.exp()
    t = drive.size(1)
    n = 1 << (2*t-2).bit_length()
    poles = torch.complex(-core.nu.exp(),core.theta.exp())
    filt = (torch.arange(t,device=drive.device)[:,None] * poles).exp()
    states = torch.fft.ifft(torch.fft.fft(drive,n=n,dim=1)*torch.fft.fft(filt,n=n,dim=0),dim=1)[:,:t]
    out = F.linear(states.real,core.C[0])-F.linear(states.imag,core.C[1])+views[0]*core.D
    return out,torch.view_as_real(states[:,:,80:]).reshape(*states.shape[:2],3,32)


def linoss_states(core,views):
    force = rows_by_bank(views,core.force.weight)
    omega,step = core.log_omega.exp(),core.step_logit.sigmoid()
    t = force.size(1)
    n = 1 << (2*t-2).bit_length()
    lag = torch.arange(1,t+1,device=force.device)[:,None]
    kernel = ((-lag*torch.log(1+1j*step*omega)).exp()*(1j*step/omega)).real
    filt = torch.fft.rfft(kernel.T.contiguous(),n=n)
    signal = torch.fft.rfft(force.transpose(1,2).contiguous(),n=n)
    p = torch.fft.irfft(signal*filt,n=n)[...,:t].transpose(1,2)
    local_p = p[:,:,40:]
    v = torch.diff(local_p,dim=1,prepend=torch.zeros_like(local_p[:,:1])) / step[40:]
    local = torch.stack((local_p,v),-1).reshape(*p.shape[:2],3,16)
    return core.read(p)+core.skip*views[0],local


def lrc_states(core,views):
    mu,slope = core.sensory
    sensed = [(slope*(x-mu)).sigmoid() for x in views]
    f,z = [rows_by_bank(sensed,w) for w in core.w.chunk(2,dim=0)]
    states = LrcScan.apply(f,z,core.params)
    return states,states[:,:,80:].reshape(*states.shape[:2],3,16)


def mamba3_states(core,views,allow_local_skip=False):
    from mamba_ssm.modules.mamba3 import heavy_tail_activation
    from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined
    assert (core.nheads,core.num_bc_heads,core.mimo_rank,core.is_outproj_norm)==(8,1,1,False)
    z,x,b,c,dt,a,trap,angle = core.in_proj.weight.split(
        (256,256,64,64,8,8,8,core.num_rope_angles))
    def shared_rows(w):
        free = F.linear(views[0],w).unsqueeze(2).expand(-1,-1,5,-1)
        local = torch.stack([F.linear(v,w) for v in views[1:]],dim=2)
        return torch.cat((free,local),dim=2).contiguous()
    step = F.softplus(rows_by_bank(views,dt)+core.dt_bias)
    a = (-heavy_tail_activation(rows_by_bank(views,a).float())).clamp(max=-core.A_floor)
    skip = core.D if allow_local_skip else torch.cat((core.D[:5],torch.zeros_like(core.D[5:])))
    y,_,state,_,_ = mamba3_siso_combined(
        Q=core.C_norm(shared_rows(c)), K=core.B_norm(shared_rows(b)),
        V=rows_by_bank(views,x).unflatten(-1,(8,32)), ADT=(a*step).transpose(1,2),
        DT=step.transpose(1,2),Trap=rows_by_bank(views,trap).transpose(1,2),
        Q_bias=core.C_bias.squeeze(1), K_bias=core.B_bias.squeeze(1), Angles=shared_rows(angle).float(),
        D=skip,Z=rows_by_bank(views,z).unflatten(-1,(8,32)),chunk_size=core.chunk_size,return_final_states=True)
    return core.out_proj(y.flatten(2).to(views[0].dtype)),state[:,5:]


class Forecast(nn.Module):
    relations = HorizonRead.relations

    def __init__(self,kind,groups,graph):
        super().__init__()
        data.seed()
        self.kind,self.graph = kind,graph
        self.native = backbone(kind).cuda()
        membership = torch.zeros(3,7)
        for g,members in enumerate(groups):
            membership[g,members] = 1
        self.register_buffer("membership",membership)
        if not graph:
            return
        init = Joint(self.native,groups,(16,32,128))
        self.node,self.fields = init.node,init.fields
        self.register_buffer("ids",init.ids)
        self.register_buffer("inc",init.inc)
        self.carry = False
        self.lift = nn.Linear(32,128,bias=False)
        width = 32 if kind in ("mamba3","lru") else 16
        if kind == "mamba3":
            self.aux_direction = nn.Parameter(torch.randn(3,2,64)/8)
        self.aux_target = nn.Parameter(torch.zeros(3,7,2,width))

    def states(self,views,check_native=False):
        core = self.native.seq[0]
        if self.kind == "mamba3":
            return mamba3_states(core.block,views,check_native)
        if self.kind == "lru":
            return lru_states(core,views)
        if self.kind == "linoss_im":
            return linoss_states(core.block,views)
        assert self.kind == "lrc_real"
        return lrc_states(core.block,views)

    def forward(self,x,donor,shuffled,drop):
        assert not shuffled
        emb = self.native.embedding
        u = (emb.value_embedding(x)+emb.position_embedding(x))*drop
        if self.graph:
            views = (u,*self.lift(self.relations(x)).unbind(2))
            y,local = self.states(views)
            if self.kind == "mamba3":
                features = torch.einsum("bgpn,ghn->bghp",local,self.aux_direction)
            else:
                features = local[:,-1].unsqueeze(2).expand(-1,-1,2,-1)
            aux = torch.einsum("bghp,gjhp->bgjh",features,self.aux_target)
        else:
            y = self.native.seq[0](u)
            # Constant residual baseline; its MSE adds no gradient in the shared 283 loop.
            aux = u.new_zeros(len(x),3,7,2)
        y = self.native.out(self.native.seq[2](self.native.seq[1](y)))
        return self.native.time(y.transpose(1,2)).transpose(1,2),aux
