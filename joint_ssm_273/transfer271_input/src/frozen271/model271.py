"""Batch 271: original no-feedback module and parameter names, isolated from archived runners."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

import relational_scan_266 as scan
from helpers import reset, state_hash
from model import Classifier, Extended

WIDTH = 128


class DualState(nn.Module):
    width = 32

    def __init__(self, donor, conv):
        super().__init__()
        self.groups, self.slots = donor.groups, donor.slots
        groups = [self.groups[s]['nodes'] for s in self.slots]
        ids = sorted(set().union(*groups))
        assert all(len(g)==len(set(g))>=2 for g in groups)
        self.register_buffer('ids',torch.tensor(ids,device=conv.weight.device))
        self.register_buffer('incidence',conv.weight.new_tensor([[float(i in group) for i in ids] for group in groups]))
        self.register_buffer('kernels',conv.weight.detach().index_select(1,self.ids),persistent=False)
        self.node_weight = donor.encoder.node_map.weight
        self.fields = nn.Linear(16,5*self.width,bias=False).to(conv.weight)
        self.mode = 'full'
        self.d = int(conv.out_channels)

    def microbatch(self, length):
        # Long high-width backbone activations dominate the backward pass.
        return max(1,min(32,4_000_000//(length*self.d)))

    def signals(self, x, valid):
        bs,t = x.shape[:2]
        mask = valid[:,:,None,None]
        raw = (x*valid.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
        weights = torch.einsum('cd,dvk->vck',self.node_weight,self.kernels)
        padded = F.pad(raw,(weights.size(-1)-1,0),mode='replicate')
        value = F.conv1d(padded,weights.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        value = value.unflatten(1,(-1,16)).permute(0,3,1,2)
        # No constant signal for a missing member. Each channel has its own decay.
        value = F.layer_norm(value,(16,),eps=1e-5)
        v,k,a,f,b = self.fields(value).chunk(5,-1)
        m = self.incidence
        b = torch.einsum('btvc,gv->btgc',b,m/m.sum(1,keepdim=True))
        b = b.sigmoid() if self.mode!='instant' else torch.zeros_like(b)
        f = f.sigmoid() if self.mode!='no_feedback' else torch.zeros_like(f)
        def pack(u):
            return u.permute(0,3,1,2).reshape(bs*self.width,t,-1).contiguous()
        r = scan.Coupled.apply(pack(v.tanh()),pack(k.tanh()),pack(1-mask*(1-a.sigmoid())),
                               pack(f),pack(1-mask*(1-b)),m)
        r = r.reshape(bs,self.width,t,-1).permute(0,2,3,1)
        return F.layer_norm(r,(self.width,),eps=1e-5)*mask

def fast_read(net,x,valid,states):
    # Each owner still has exactly its own matrix and its original ordered slots.
    # Group equal fan-in into batched matrix products. No pooling across owners.
    b,t,_ = x.shape
    conv = net.embedding.value_embedding.tokenConv
    base = net.embedding.value_embedding(x)
    padded = net.pad_source(x).unfold(2,conv.kernel_size[0],1)
    wt,wg = net.read_pair.weight.chunk(2,1)
    for ids,idx,slots in net.fanins:
        times = padded.index_select(1,idx).transpose(0,1).reshape(len(ids),b*t,-1)
        kernels = conv.weight.index_select(1,idx).permute(1,2,0)
        baseline = F.linear(torch.bmm(times,kernels),wt)
        own = states.index_select(2,slots).reshape(b*t,len(ids),-1).transpose(0,1)
        ports = torch.stack([net.outputs[str(i)].weight for i in ids])
        graph = F.linear(torch.bmm(own,ports.transpose(1,2)),wg)
        delta = (F.silu(baseline+graph)-F.silu(baseline)).sum(0)
        base = base + delta.reshape(b,t,-1)
    tokens = net.embedding.dropout(base+net.embedding.position_embedding(x))
    return net.native(tokens,valid,None,None)

def enable(net):
    fanins = {}
    for v,slots in enumerate(net.memberships):
        if slots:
            fanins.setdefault(len(slots),[]).append(v)
    net.fanins = [(ids,torch.tensor(ids,device='cuda'),
                   torch.tensor([net.memberships[i] for i in ids],device='cuda').flatten())
                  for ids in fanins.values()]
    net.main_logits = fast_read.__get__(net)

class Frozen271(nn.Module):
    """Flatten the 266/239/238 inheritance chain without changing its parameter creation order."""
    def __init__(self, native, graph):
        super().__init__()
        self.embedding = native.embedding
        self.native = native
        native.embedding = nn.Identity()
        conv = self.embedding.value_embedding.tokenConv
        assert conv.groups == 1 and conv.padding == 'same' and conv.padding_mode == 'replicate'
        self.member_width, self.graph_width = conv.out_channels, graph.width
        self.memberships = [[] for _ in range(conv.in_channels)]
        for slot, index in enumerate(graph.slots):
            for variable in graph.groups[index]['nodes']:
                self.memberships[variable].append(slot)
        self.install_readout(conv)
        with torch.random.fork_rng(devices=[]):
            self.graph = DualState(graph, conv)
        self.graph.mode = 'no_feedback'
        self.train(False)

    def train(self, mode=True):
        nn.Module.train(self, mode)
        self.embedding.eval()
        self.native.eval()
        return self

    def pad_source(self, x):
        conv = self.embedding.value_embedding.tokenConv
        return F.pad(x.transpose(1, 2), conv._reversed_padding_repeated_twice, mode=conv.padding_mode)

    def member_feature(self, padded, variable):
        conv = self.embedding.value_embedding.tokenConv
        return F.conv1d(padded[:, variable:variable+1], conv.weight[:, variable:variable+1],
                        stride=conv.stride, dilation=conv.dilation).transpose(1, 2)

    def install_readout(self, conv):
        self.outputs = nn.ModuleDict()
        for variable, slots in enumerate(self.memberships):
            if slots:
                self.outputs[str(variable)] = nn.Linear(len(slots) * self.graph_width, self.member_width,
                                                        bias=False).to(conv.weight)
        # One main-branch read of the same 2D layout for every owner.
        self.read_pair = nn.Linear(2 * self.member_width, self.member_width, bias=False).to(conv.weight)
        with torch.no_grad():
            self.read_pair.weight[:, self.member_width:].zero_()

    def packet(self, padded, variable, states):
        temporal = self.member_feature(padded, variable)
        slots = self.memberships[variable]
        if slots:
            ordered = states[:, :, slots, :].flatten(2)
            graph_part = self.outputs[str(variable)](ordered)
        else:
            graph_part = torch.zeros_like(temporal)
        return torch.cat((temporal, graph_part), dim=-1)

    def member_delta(self, packet, variable):
        temporal, graph_part = packet.split(self.member_width, dim=-1)
        # Evaluate the joint linear read in blocks so a zero graph cancels exactly.
        w_time, w_graph = self.read_pair.weight.split(self.member_width, dim=1)
        baseline = F.linear(temporal, w_time)
        joint = baseline + F.linear(graph_part, w_graph)
        return F.silu(joint) - F.silu(baseline)

    def main_logits(self,x,valid,states):
        # Batch 241 per-owner readout, this time the classification gradient reaches both states.
        value = self.embedding.value_embedding(x)
        padded = self.pad_source(x)
        for key in self.outputs:
            i = int(key)
            value = value + self.member_delta(self.packet(padded,i,states),i)
        tokens = self.embedding.dropout(value+self.embedding.position_embedding(x))
        return self.native(tokens,valid,None,None)

    def forward(self,x,valid,*args):
        return self.main_logits(x,valid,self.graph.signals(x,valid))

def trainable(net):
    return {k:p.detach().cpu() for k,p in net.named_parameters() if p.requires_grad}

def restore(net,state):
    assert state.keys()=={k for k,p in net.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for k,p in net.named_parameters():
            if p.requires_grad:
                p.copy_(state[k])


def backbone(cfg, kind):
    reset(cfg['train']['seed'])
    cls = Classifier if kind in ('lru', 'mamba2') else Extended
    net = cls(cfg['model'], kind).cuda()
    if state_hash(net.state_dict()) != cfg['initial'][kind]:
        raise RuntimeError('Pure initialization differs from archive: check CUDA, PyTorch and model revision')
    return net


def attach(native, members, spec):
    # Call immediately after backbone() and restoring pure weights, without consuming RNG.
    if not members:
        raise ValueError('Empty member list: use the pure checkpoint directly')
    if spec['source'] == 270 or (spec['source'] == 271 and spec['kind'] != 'lru'):
        reset(spec.get('seed',2021))
    donor = SimpleNamespace(groups=[dict(nodes=g) for g in members], slots=list(range(len(members))),
                            width=32, encoder=SimpleNamespace(node_map=nn.Linear(WIDTH,16,bias=False).cuda()))
    native.zero_grad(set_to_none=True)
    net = Frozen271(native.eval().requires_grad_(False), donor)
    if spec['source'] != 267 and net.graph.ids.numel() >= 7:
        enable(net)
    if spec['branch'] is not None and state_hash(trainable(net)) != spec['branch']:
        raise RuntimeError('Branch initialization differs from archive: check group slots and RNG order')
    return net


def blocks(net):
    if isinstance(net, Frozen271):
        return [net.graph, nn.ModuleList([net.outputs, net.read_pair])]
    return [net]
