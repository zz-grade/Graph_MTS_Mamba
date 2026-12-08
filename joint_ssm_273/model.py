import math
import torch
from torch import nn
from torch.nn import functional as F
import relational_scan_266 as scan_ops
from lrc_scan import LrcScan
from helpers import digest, reset
WIDTH=128
class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]

class TokenEmbedding_cls(nn.Module):  # original TokenEmbedding in tslib use fixed d_kernel(=3). Since we want to experiment with different kernel sizes for H1 assumption, we modify the class here.
    def __init__(self, c_in, d_model, d_kernel=3):
        super().__init__()
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=d_kernel, padding='same', padding_mode='replicate', bias=False)
        
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class DataEmbedding_cls(nn.Module):  # original DataEmbedding in tslib use fixed max_len(=5000). This gets warning for EigenWorms dataset (seq_len=17984). To avoid the warning and keep consistency comparing with other models, we set max_len=max(5000, seq_len). 
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1, d_kernel=3, seq_len=5000):
        super(DataEmbedding_cls, self).__init__()
        self.value_embedding = TokenEmbedding_cls(c_in=c_in, d_model=d_model, d_kernel=d_kernel)
        self.position_embedding = PositionalEmbedding(d_model=d_model, max_len=max(5000, seq_len))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)

class LRU(nn.Module):
    """Orvieto et al. 2023, Appendix A. Evaluate the diagonal scan by causal FFT."""
    def __init__(self, d):
        super().__init__()
        r2 = torch.rand(d).clamp_min(1e-7)
        self.nu = nn.Parameter((-.5*r2.log()).log())
        self.theta = nn.Parameter((2*math.pi*torch.rand(d).clamp_min(1e-7)).log())
        self.gamma = nn.Parameter(.5*torch.log1p(-r2))
        self.B = nn.Parameter(torch.randn(2,d,d)/math.sqrt(2*d))
        self.C = nn.Parameter(torch.randn(2,d,d)/math.sqrt(d))
        self.D = nn.Parameter(torch.randn(d))

    def forward(self, u, serial=False):
        length = u.shape[1]
        log_lam = torch.complex(-self.nu.exp(),self.theta.exp())
        x = torch.complex(F.linear(u,self.B[0]),F.linear(u,self.B[1])) * self.gamma.exp()
        if serial:
            state = torch.zeros_like(x[:,0])
            states = []
            for xt in x.unbind(1):
                state = log_lam.exp()*state + xt
                states.append(state)
            h = torch.stack(states,1)
        else:
            n = 1 << (2*length-2).bit_length()
            kernel = (torch.arange(length,device=u.device)[:,None]*log_lam).exp()
            h = torch.fft.ifft(torch.fft.fft(x,n=n,dim=1)*torch.fft.fft(kernel,n=n,dim=0),dim=1)[:,:length]
        return F.linear(h.real,self.C[0])-F.linear(h.imag,self.C[1])+u*self.D


class Classifier(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        self.embedding = DataEmbedding_cls(cfg['enc_in'],WIDTH,dropout=cfg['dropout'],
                          d_kernel=cfg['num_kernels'],seq_len=cfg['seq_len'])
        self.readout = nn.Sequential(nn.Dropout(cfg['dropout']),nn.Linear(WIDTH,cfg['num_class'],bias=False))
        nn.init.xavier_uniform_(self.readout[1].weight)
        self.pool = nn.Sequential(nn.Linear(WIDTH,8),nn.AdaptiveMaxPool1d(1),nn.Softmax(dim=1))
        if kind=='mamba2':
            from mamba_ssm.modules.mamba2 import Mamba2
            core = Mamba2(d_model=WIDTH,d_state=64,expand=2,headdim=32,chunk_size=64,use_mem_eff_path=False)
        else:
            assert kind=='lru'
            core = LRU(WIDTH)
        self.seq = nn.Sequential(core, nn.LayerNorm(WIDTH), nn.SiLU())

    def forward(self,x,mask,*_):
        z = self.seq(self.embedding(x))
        return (self.pool(z)*self.readout(z)*mask.unsqueeze(2)).sum(1)

class LinOSSImplicit(nn.Module):
    """Implicit Euler on p'=v, v'=-omega**2*p+B*u, eight real oscillator pairs."""
    def __init__(self,width=16):
        super().__init__()
        count=width//2
        self.force=nn.Linear(width,count,bias=False)
        self.read=nn.Linear(count,width,bias=False)
        self.skip=nn.Parameter(torch.ones(width))
        self.log_omega=nn.Parameter(torch.empty(count).uniform_(-1,1))
        self.step_logit=nn.Parameter(torch.linspace(-3.,0.,count))

    def reference(self,x):
        omega,step=self.log_omega.exp(),self.step_logit.sigmoid()
        force=self.force(x)
        p=v=torch.zeros_like(force[:,0])
        out=[]
        for u in force.unbind(dim=1):
            v=(v+step*(u-omega.square()*p))/(1+(step*omega).square())
            p=p+step*v
            out.append(p)
        return self.read(torch.stack(out,1))+self.skip*x

    def forward(self,x):
        omega,step=self.log_omega.exp(),self.step_logit.sigmoid()
        t=x.size(1)
        # Complex diagonalization of each real 2x2 block, followed by a zero-padded causal convolution.
        pole_log=-torch.log(1+1j*step*omega)
        lag=torch.arange(1,t+1,device=x.device)[:,None]
        kernel=((lag*pole_log).exp()*(1j*step/omega)).real
        length=1<<(2*t-2).bit_length()
        filt=torch.fft.rfft(kernel.T.contiguous(),n=length)
        drive=torch.fft.rfft(self.force(x).transpose(1,2).contiguous(),n=length)
        p=torch.fft.irfft(drive*filt,n=length)[...,:t].transpose(1,2)
        return self.read(p)+self.skip*x,None


class RealDiagonalLrc(nn.Module):
    """Authors' real LRC_diagmat cell, nonsymmetric elastance and dt=1."""
    def __init__(self,width=16):
        super().__init__()
        self.sensory=nn.Parameter(torch.empty(2,width))
        self.w=nn.Parameter(torch.empty(2*width,width))
        self.params=nn.Parameter(torch.empty(8,width))
        for p in self.parameters():
            nn.init.uniform_(p,-1/math.sqrt(width),1/math.sqrt(width))

    def drives(self,x):
        mu,slope=self.sensory.unbind()
        return F.linear((slope*(x-mu)).sigmoid(),self.w).chunk(2,dim=-1)

    def reference(self,x):
        f,z=self.drives(x)
        mu,slope,wf,wz,leak,vel,cap,bias=self.params.unbind()
        h=torch.zeros_like(f[:,0])
        out=[]
        for a,b in zip(f.unbind(1),z.unbind(1)):
            syn=((h-mu)*slope).sigmoid()
            decay=(a+leak+wf*syn).sigmoid()
            drive=vel*(b+leak+wz*syn).tanh()
            elast=(cap*h+h.size(-1)*bias).sigmoid()
            h=h+elast*(drive-decay*h)
            out.append(h)
        return torch.stack(out,1)

    def forward(self,x):
        return LrcScan.apply(*self.drives(x),self.params),None


class TensorCore(nn.Module):
    def __init__(self, kind):
        super().__init__()
        assert kind in ('linoss_im','lrc_real','mamba3')
        if kind=='mamba3':
            from mamba_ssm.modules.mamba3 import Mamba3
            self.block = Mamba3(d_model=128, d_state=64, expand=2, headdim=32,
                                is_mimo=False, chunk_size=64)
        else:
            cls = LinOSSImplicit if kind=='linoss_im' else RealDiagonalLrc
            self.block = cls(128)

    def forward(self, x):
        y = self.block(x)
        return y if torch.is_tensor(y) else y[0]


class Extended(Classifier):
    def __init__(self, cfg, kind):
        # Reuse 267's embedding, pooling, normalization, activation and head.
        super().__init__(cfg,'lru')
        self.seq[0] = TensorCore(kind)



ARMS={'ref':(16,32,128),'enc8':(8,32,128),'enc32':(32,32,128),
      'state16':(16,16,128),'state64':(16,64,128),'read32':(16,32,32),'read64':(16,32,64)}
D=128

class Joint(nn.Module):
    def __init__(self,native,members,dims):
        super().__init__()
        self.native=native
        self.e,self.r,self.f=dims
        ids=sorted(set().union(*members))
        assert all(len(g)==len(set(g))>=2 for g in members)
        self.register_buffer('ids',torch.tensor(ids))
        self.register_buffer('inc',torch.tensor([[float(i in g) for i in ids] for g in members]))
        self.node=nn.Linear(D,self.e,bias=False)
        self.fields=nn.Linear(self.e,self.r*5,bias=False)
        self.ports=nn.ModuleDict()
        self.blocks=[]
        by_count={}
        for i in ids:
            slots=[s for s,g in enumerate(members) if i in g]
            self.ports[str(i)]=nn.Linear(len(slots)*self.r,self.f,bias=False)
            by_count.setdefault(len(slots),[]).append((i,slots))
        for j,items in enumerate(by_count.values()):
            a,b=zip(*items)
            self.register_buffer('idx'+str(j),torch.tensor(a))
            self.register_buffer('slots'+str(j),torch.tensor(b).flatten())
            self.blocks.append(a)
        self.time_read=nn.Linear(D,D,bias=False)
        self.graph_read=nn.Linear(self.f,D,bias=False)
        # Identical starting tensors for all unchanged layers independent of construction order.
        with torch.no_grad():
            for k,layer in [('node',self.node),('fields',self.fields),('time',self.time_read),*self.ports.items()]:
                gen=torch.Generator().manual_seed(2021+int(digest(k)[:8],16))
                bound=(2*D if k=='time' else layer.in_features)**-.5
                layer.weight.uniform_(-bound,bound,generator=gen)
            self.graph_read.weight.zero_()

    def signals(self,x,valid,conv,reference=False):
        # Unlike the frozen implementation, use the live convolution slice on every call.
        b,t=x.shape[:2]
        raw=(x*valid.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
        w=torch.einsum('cd,dvk->vck',self.node.weight,conv.weight.index_select(1,self.ids))
        value=F.conv1d(F.pad(raw,(w.size(-1)-1,0),mode='replicate'),
                       w.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        value=value.unflatten(1,(-1,self.e)).permute(0,3,1,2)
        v,k,a,_,keep=self.fields(F.layer_norm(value,(self.e,))).chunk(5,-1)
        m=self.inc
        keep=torch.einsum('btvc,gv->btgc',keep,m/m.sum(1,keepdim=True)).sigmoid()
        mask=valid[:,:,None,None]
        def pack(y): return y.permute(0,3,1,2).reshape(b*self.r,t,-1).contiguous()
        scan=scan_ops.reference if reference else scan_ops.Coupled.apply
        state=scan(pack(v.tanh()),pack(k.tanh()),pack(1-mask*(1-a.sigmoid())),
                   pack(torch.zeros_like(v)),pack(1-mask*(1-keep)),m)
        return F.layer_norm(state.reshape(b,self.r,t,-1).permute(0,2,3,1),(self.r,))*mask

    def tokens(self,x,valid,reference=False):
        emb=self.native.embedding
        conv=emb.value_embedding.tokenConv
        assert conv.padding=='same' and conv.padding_mode=='replicate' and conv.bias is None
        states=self.signals(x,valid,conv,reference)
        b,t=x.shape[:2]
        val=emb.value_embedding(x)
        padded=F.pad(x.transpose(1,2),conv._reversed_padding_repeated_twice,mode='replicate')
        patches=padded.unfold(2,conv.kernel_size[0],1)
        for j,ids in enumerate(self.blocks):
            idx=getattr(self,'idx'+str(j))
            slots=getattr(self,'slots'+str(j))
            if reference:
                for i,s in zip(ids,slots.view(len(ids),-1)):
                    own=states.index_select(2,s).flatten(2)
                    tm=F.conv1d(padded[:,i:i+1],conv.weight[:,i:i+1]).transpose(1,2)
                    u=self.time_read(tm)
                    val=val+(F.silu(u+self.graph_read(self.ports[str(i)](own)))-F.silu(u))
                continue
            times=patches.index_select(1,idx).transpose(0,1).reshape(len(ids),b*t,-1)
            kernels=conv.weight.index_select(1,idx).permute(1,2,0)
            u=self.time_read(torch.bmm(times,kernels))
            own=states.index_select(2,slots).reshape(b*t,len(ids),-1).transpose(0,1)
            ports=torch.stack([self.ports[str(i)].weight for i in ids])
            q=self.graph_read(torch.bmm(own,ports.transpose(1,2)))
            val=val+(F.silu(u+q)-F.silu(u)).sum(0).reshape(b,t,D)
        return emb.dropout(val+emb.position_embedding(x))

    def forward(self,x,valid,*_):
        z=self.native.seq(self.tokens(x,valid))
        return (self.native.pool(z)*self.native.readout(z)*valid.unsqueeze(2)).sum(1)

def check(net,data,arm):
    x,n,*_=next(iter(torch.utils.data.DataLoader(data[0],batch_size=3)))
    x=x.cuda().float()
    m=(torch.arange(x.shape[1])[None,:]<n[:,None]).cuda().float()
    net.train()
    for module in (net.native,net.native.embedding,net.native.seq,net.native.readout):
        assert module.training
    reset()
    with torch.no_grad(): expected=net.native(x,m)
    reset()
    with torch.no_grad(): got=net(x,m)
    torch.testing.assert_close(got,expected,atol=0,rtol=0)
    net.eval()
    x=x[:,:13].contiguous()
    m=m[:,:13].contiguous()
    m[-1,-2:]=0
    with torch.no_grad(): net.graph_read.weight.uniform_(-.02,.02)
    a=net.tokens(x,m)
    b=net.tokens(x,m,True)
    torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-4)
    rand=torch.randn_like(a)
    ps=[net.node.weight,net.fields.weight,net.native.embedding.value_embedding.tokenConv.weight,
        net.graph_read.weight,*net.ports.parameters()]
    g1=torch.autograd.grad(a,ps,rand)
    g2=torch.autograd.grad(b,ps,rand)
    for p,q in zip(g1,g2):
        torch.testing.assert_close(p,q,atol=6e-4,rtol=3e-3)
        assert torch.isfinite(p).all() and p.norm()>0
    assert not g1[1].view(5,-1)[3].count_nonzero()
    with torch.no_grad(): net.graph_read.weight.zero_()
    return dict(dropout_identity=True,token_error=float((a-b).abs().max().detach()),
                grad_error=max(float((p-q).abs().max()) for p,q in zip(g1,g2)))
