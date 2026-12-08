"""Separate traces of the same backbone writes. No graph perturbation of the native tokens."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'frozen271')]
import run
import model271
import relational_scan_266 as scan
from helpers import state_hash


class Relations(nn.Module):
    def __init__(self, node, fields, ids, incidence):
        super().__init__()
        self.node=node
        self.fields=fields
        self.register_buffer('ids',ids)
        self.register_buffer('inc',incidence)

    def forward(self,x,mask,conv):
        b,t=x.shape[:2]
        raw=(x*mask.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
        w=torch.einsum('cd,dvk->vck',self.node,conv.weight.index_select(1,self.ids))
        h=F.conv1d(F.pad(raw,(w.size(-1)-1,0),mode='replicate'),
                   w.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        h=F.layer_norm(h.unflatten(1,(-1,16)).permute(0,3,1,2),(16,))
        v,k,a,_,keep=self.fields(h).chunk(5,-1)
        mat=self.inc/self.inc.sum(1,keepdim=True)
        keep=torch.einsum('btvc,gv->btgc',keep,mat).sigmoid()
        valid=mask[:,:,None,None]
        def pack(y):
            return y.permute(0,3,1,2).reshape(b*32,t,-1).contiguous()
        r=scan.Coupled.apply(pack(v.tanh()),pack(k.tanh()),pack(1-valid*(1-a.sigmoid())),
                             pack(torch.zeros_like(v)),pack(1-valid*(1-keep)),self.inc)
        r=F.layer_norm(r.reshape(b,32,t,-1).permute(0,2,3,1),(32,))*valid
        return torch.einsum('btvc,gv->btgc',h,mat)*valid,r


class Controls(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.alpha=nn.Parameter(torch.zeros(()))
        self.query=nn.Linear(16,32,bias=False)
        def head():
            return nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Linear(32,n),nn.Sigmoid())
        self.write=head()
        self.read=head()

    def forward(self,member,r,mask):
        e=self.query(member)
        prev=F.pad(r[:,:-1],(0,0,0,0,1,0))
        def gate(head,h):
            return head(torch.cat([e,h,e*h],-1))*mask[:,:,None,None]
        return gate(self.write,prev),gate(self.read,r)


def lru(core,u,w,q,alpha,trace):
    # The native branch is called unchanged. Each gate acts on a complex mode.
    base=core(u)
    t=u.size(1)
    log_lam=torch.complex(-core.nu.exp(),core.theta.exp())
    x=torch.complex(F.linear(u,core.B[0]),F.linear(u,core.B[1]))*core.gamma.exp()
    n=1<<(2*t-2).bit_length()
    kernel=(torch.arange(t,device=u.device)[:,None]*log_lam).exp()
    h=torch.fft.ifft(torch.fft.fft(x.unsqueeze(2)*w,n=n,dim=1)*
                     torch.fft.fft(kernel,n=n,dim=0)[None,:,None,:],n=n,dim=1)[:,:t]
    m=(q*h).mean(2)
    extra=F.linear(m.real,core.C[0])-F.linear(m.imag,core.C[1])
    if trace is not None:
        trace.update(base=base,extra=extra)
    return base+alpha*extra


def mamba(core,u,w,q,alpha,trace):
    from mamba_ssm.modules.mamba2 import mamba_chunk_scan_combined, causal_conv1d_fn
    # Pinned classification configuration only. Keep native B,C,dt,z and D exactly once.
    assert core.d_inner==core.d_ssm and core.rmsnorm and not core.D_has_hdim
    assert core.ngroups==1 and core.dt_limit==(0.,float('inf')) and not core.use_mem_eff_path
    b,t,g,h=w.shape
    d,n=core.d_ssm,core.d_state
    z,xbc,dt=core.in_proj(u).split([d,d+2*n,h],-1)
    if causal_conv1d_fn is None:
        xbc=core.act(core.conv1d(xbc.transpose(1,2)).transpose(1,2)[:,:t])
    else:
        xbc=causal_conv1d_fn(xbc.transpose(1,2),core.conv1d.weight.squeeze(1),
                             bias=core.conv1d.bias,activation=core.activation).transpose(1,2)
    x,B,C=xbc.split([d,n,n],-1)
    x=x.unflatten(-1,(h,core.headdim))
    B,C=B.unsqueeze(2),C.unsqueeze(2)
    A=-core.A_log.float().exp()
    def call(v,delta,key,read,skip):
        return mamba_chunk_scan_combined(v,delta,A,key,read,chunk_size=core.chunk_size,
            D=skip,z=None,dt_bias=core.dt_bias,dt_softplus=True)
    base=call(x,dt,B,C,core.D)
    def repeat(v):
        return v.repeat_interleave(g,dim=0)
    drive=(x[:,:,None]*w[...,None]).transpose(1,2).reshape(b*g,t,h,core.headdim)
    # Per-head gates commute with input and output state contractions.
    values=call(drive,repeat(dt),repeat(B),repeat(C),torch.zeros_like(core.D))
    values=values.reshape(b,g,t,h,core.headdim).transpose(1,2)
    extra=(q[...,None]*values).mean(2)
    if trace is not None:
        trace.update(base=base,extra=extra)
    return core.out_proj(core.norm((base+alpha*extra).flatten(2),z))


class Conditional(nn.Module):
    def __init__(self,native,graph,kind,frozen):
        super().__init__()
        self.native=native
        self.graph=graph
        self.frozen=frozen
        self.kind=kind
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2021)
            self.controls=Controls(128 if kind=='lru' else native.seq[0].nheads).cuda()
        self.train(True)

    def train(self,mode=True):
        super().train(mode)
        if self.frozen:
            self.native.eval()
        return self

    def forward(self,x,mask,blank=False,trace=None):
        net=self.native
        u=net.embedding(x)
        member,r=self.graph(x,mask,net.embedding.value_embedding.tokenConv)
        if blank:
            r=torch.zeros_like(r)
        w,q=self.controls(member,r,mask)
        if trace is not None:
            trace.update(w=w,q=q,r=r,u=u)
        fn=lru if self.kind=='lru' else mamba
        y=fn(net.seq[0],u,w,q,self.controls.alpha,trace)
        z=net.seq[2](net.seq[1](y))
        return (net.pool(z)*net.readout(z)*mask.unsqueeze(2)).sum(1)


def build(cfg,kind,mode,basepath,ref):
    if mode=='frozen':
        native=model271.backbone(cfg,kind)
        model271.restore(native,torch.load(basepath,map_location='cpu',weights_only=True))
        assert state_hash(native.state_dict())==ref['baseline']
        spec=run.read(ROOT/'frozen271/archive.json')[cfg['dataset']+'/'+kind]
        donor=model271.attach(native,cfg['members'],spec)
        assert state_hash(model271.trainable(donor))==ref['branch']
        d=donor.graph
        graph=Relations(d.node_weight,d.fields,d.ids,d.incidence)
        native.embedding=donor.embedding
        assert state_hash(native.state_dict())==ref['baseline']
    else:
        donor,init=run.build(cfg,kind,'ref')
        assert init==ref['initial'] and state_hash(donor.state_dict())==ref['whole_init']
        native=donor.native
        graph=Relations(donor.node.weight,donor.fields,donor.ids,donor.inc)
    return Conditional(native,graph,kind,mode=='frozen'),donor
