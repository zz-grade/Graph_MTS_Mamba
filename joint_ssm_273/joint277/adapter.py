"""Batch 277 as a trainable 273/ref extension. Never cache or detach the live input convolution."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'relation277')]
import run
from model import Joint, ARMS as DIMS
from relation import ARMS, RelationGraph, RelationSSM
from helpers import state_hash


class Joint277(Joint):
    width=32

    def __init__(self, native, members, arm, replay=False):
        super().__init__(native,members,DIMS['ref'])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2021)
            self.control=RelationSSM(arm,self.width)
        self.cache=ScanReplay() if replay else None

    @property
    def kernels(self):
        return self.native.embedding.value_embedding.tokenConv.weight.index_select(1,self.ids)

    @property
    def node_weight(self):
        return self.node.weight

    @property
    def incidence(self):
        return self.inc

    observations=RelationGraph.observations
    inspect=RelationGraph.inspect

    def signals(self,x,valid,conv,reference=False):
        assert conv is self.native.embedding.value_embedding.tokenConv
        s,ell=self.observations(x,valid,reference)
        if self.cache is None or reference:
            raw=self.control(s,ell,valid)
        else:
            raw=self.cache(self.control,s,ell,valid)
        return F.layer_norm(raw,(self.width,))*valid[:,:,None,None]


class ScanReplay:
    """Capture the deterministic controller only. No optimizer, dropout or loader in CUDA graphs."""
    def __init__(self):
        self.entries={}

    def __call__(self,control,*inputs):
        grad=torch.is_grad_enabled()
        key=(grad,tuple((v.shape,v.dtype,v.stride(),v.requires_grad) for v in inputs))
        if key not in self.entries:
            if grad:
                # The wrapper has its own forward. The parameter objects remain shared.
                class Body(nn.Module):
                    def __init__(self,ctrl):
                        super().__init__()
                        self.ctrl=ctrl
                    def forward(self,x,e,m):
                        return self.ctrl(x,e,m)
                args=tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in inputs)
                self.entries[key]=torch.cuda.make_graphed_callables(Body(control),args,num_warmup_iters=2)
            else:
                static=tuple(v.detach().clone() for v in inputs)
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        control(*static)
                torch.cuda.current_stream().wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    output=control(*static)
                def replay(*xs):
                    for target,src in zip(static,xs):
                        target.copy_(src)
                    graph.replay()
                    return output.clone()
                self.entries[key]=replay
        return self.entries[key](*inputs)


def build(cfg,kind,arm,replay=False):
    if arm=='ref':
        return run.build(cfg,kind,arm)
    base,init=run.build(cfg,kind,'pure')
    net=Joint277(base,cfg['members'],arm,replay).cuda()
    assert all(p.requires_grad for p in net.parameters())
    return net,init


def check(cfg,kind,arm,data,replay):
    net,_=build(cfg,kind,arm,replay)
    ref,_=build(cfg,kind,'ref')
    shared={k:v for k,v in net.state_dict().items() if not k.startswith('control.')}
    assert state_hash(shared)==state_hash(ref.state_dict())
    x,lengths,*_=data[0].tensors
    x=x[:3,:17].cuda().contiguous()
    m=(torch.arange(x.size(1))[None,:]<lengths[:3,None]).float().cuda()
    m[2,-2:]=0
    x=x*m[:,:,None]
    net.train()
    ref.train()
    run.reset()
    with torch.no_grad(): z=net(x,m)
    run.reset()
    with torch.no_grad(): zr=ref(x,m)
    torch.testing.assert_close(z,zr,atol=0,rtol=0)
    conv=net.native.embedding.value_embedding.tokenConv
    with torch.no_grad():
        net.graph_read.weight.copy_(torch.eye(128,device=x.device)*.25)
        ref.graph_read.weight.copy_(net.graph_read.weight)
        net.eval()
        ref.eval()
        torch.testing.assert_close(net.tokens(x,m),ref.tokens(x,m),atol=3e-5,rtol=3e-5)
        for p in (net.control.step_head,net.control.write_head):
            if p is not None: p.weight.uniform_(-.1,.1)
        for xx in [x,x*.8]:
            v=net.signals(xx,m,conv)
            s,e=net.observations(xx,m)
            u=F.layer_norm(net.control(s,e,m),(32,))*m[:,:,None,None]
            torch.testing.assert_close(v,u,rtol=0,atol=0)
    net.train()
    for xx in [x,x*1.1]:
        signal,ell=net.observations(xx,m)
        pred=net.signals(xx,m,conv)
        expected=F.layer_norm(net.control(signal,ell,m),(32,))*m[:,:,None,None]
        torch.testing.assert_close(pred,expected,rtol=0,atol=0)
        params=[conv.weight,net.node.weight,net.fields.weight,*net.control.parameters()]
        grad=torch.randn_like(pred)
        a=torch.autograd.grad(pred,params,grad)
        b=torch.autograd.grad(expected,params,grad)
        for u,v in zip(a,b,strict=True):
            assert u.norm()>0 and u.isfinite().all()
            torch.testing.assert_close(u,v,rtol=3e-5,atol=5e-6)
    assert net.native.training and net.native.embedding.training
    F.cross_entropy(net(x,m),data[0].tensors[2][:3].cuda()).backward()
    assert net.native.readout[1].weight.grad.norm()>0 and net.control.step_head.weight.grad.norm()>0
    print('PASS',cfg['dataset'],kind,arm,'replay',replay,flush=True)
