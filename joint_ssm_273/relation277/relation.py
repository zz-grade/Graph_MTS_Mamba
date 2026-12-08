"""History-conditioned diagonal relation dynamics for the 271 no-feedback classifier."""
import torch
from torch import nn
from torch.nn import functional as F

import relational_scan_266 as scan

ARMS = ('coupled', 'independent')


class RelationSSM(nn.Module):
    """One shared operator, one state per sample, group and channel."""
    def __init__(self, arm, width=32):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.width = width
        self.log_rate = nn.Parameter(torch.zeros(width))
        self.current = nn.Linear(width, width, bias=False)
        self.history = nn.Linear(width, width, bias=False)
        self.mix = nn.Linear(3 * width, width)
        self.step_head = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.step_head.weight)
        self.write_head = None
        if arm == 'independent':
            self.write_head = nn.Linear(width, width, bias=False)
            nn.init.zeros_(self.write_head.weight)

    def gates(self, q, prev, ell, rate):
        p = self.history(F.layer_norm(prev, (self.width,)))
        z = F.silu(self.mix(torch.cat((q, p, q*p), dim=-1)))
        # ell is the original pre-sigmoid member mean. exp(-softplus(-ell)) = sigmoid(ell).
        step = F.softplus(-ell + self.step_head(z))
        log_retention = -rate * step
        keep = log_retention.exp()
        write = (-torch.expm1(log_retention) if self.write_head is None
                 else torch.sigmoid(-ell + self.write_head(z)))
        return keep, write, step

    def forward(self, signal, ell, valid, diagnostics=False):
        # signal and ell: [batch, time, groups, width]. Never normalize the carry.
        q = self.current(F.layer_norm(signal, (self.width,)))
        rate = self.log_rate.exp()
        state = torch.zeros_like(signal[:, 0])
        rows, trace = [], []
        for t in range(signal.size(1)):
            keep, write, step = self.gates(q[:, t], state, ell[:, t], rate)
            live = valid[:, t, None, None].bool()
            if diagnostics:
                # Counterfactual gate only: preserve actual q, ell and the unmodified recurrence.
                with torch.no_grad():
                    blank, _, _ = self.gates(q[:, t], torch.zeros_like(state), ell[:, t], rate)
                    trace.append(torch.stack((keep.detach(), write.detach(), step.detach(), blank)))
            state = torch.where(live, keep * state + write * signal[:, t], state)
            rows.append(state)
        raw = torch.stack(rows, 1)
        if diagnostics:
            keep, write, step, blank = torch.stack(trace, 2).unbind(0)
            return raw, dict(keep=keep, write=write, step=step, blank_keep=blank)
        return raw


class RelationGraph(nn.Module):
    """Preserve trained 271 encoder/field tensors. Replace only the relation transition."""
    width = 32
    mode = 'no_feedback'

    def __init__(self, base, arm):
        super().__init__()
        if base.mode != self.mode or base.width != self.width:
            raise ValueError('Expected the 271 no_feedback adapter')
        self.groups, self.slots = base.groups, base.slots
        self.node_weight = base.node_weight
        self.fields = base.fields
        for key in ('ids', 'incidence', 'kernels'):
            self.register_buffer(key, getattr(base, key), persistent=(key != 'kernels'))
        # Preserve both the baseline tensors and the training RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2021)
            self.control = RelationSSM(arm, self.width).to(base.node_weight)
        self.train(base.training)

    def observations(self, x, valid, reference=False):
        b,t = x.shape[:2]
        raw = (x*valid.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
        weights = torch.einsum('cd,dvk->vck',self.node_weight,self.kernels)
        value = F.conv1d(F.pad(raw,(weights.size(-1)-1,0),mode='replicate'),
                         weights.flatten(0,1).unsqueeze(1),groups=raw.size(1))
        value = value.unflatten(1,(-1,16)).permute(0,3,1,2)
        v,k,a,_,logit = self.fields(F.layer_norm(value,(16,))).chunk(5,-1)
        m = self.incidence
        ell = torch.einsum('btvc,gv->btgc',logit,m/m.sum(1,keepdim=True))
        mask = valid[:,:,None,None]

        def pack(y):
            return y.permute(0,3,1,2).reshape(b*self.width,t,-1).contiguous()

        # With feedback off, h is independent of r. Setting the temporary group keep
        # to zero yields the instantaneous cross-member signal directly from 266.
        # Padding holds h here and holds r separately in RelationSSM.forward.
        op = scan.reference if reference else scan.Coupled.apply
        s = op(pack(v.tanh()), pack(k.tanh()), pack(1-mask*(1-a.sigmoid())),
               pack(torch.zeros_like(v)), pack(torch.zeros_like(ell)), m)
        signal = s.reshape(b,self.width,t,-1).permute(0,2,3,1)
        return signal*mask, ell

    def signals(self, x, valid):
        s, ell = self.observations(x, valid)
        raw = self.control(s, ell, valid)
        return F.layer_norm(raw,(self.width,))*valid[:,:,None,None]

    @torch.no_grad()
    def inspect(self, x, valid):
        s, ell = self.observations(x, valid)
        raw, trace = self.control(s, ell, valid, diagnostics=True)
        active = valid.bool()
        # A first observation carries zero history; exclude it from intervention statistics.
        history = active & (active.long().cumsum(1)>1)
        f, w = trace['keep'], trace['write']
        return dict(history_gate_mae=float((f-trace['blank_keep']).abs()[history].mean())
                    if history.any() else None,
                    write_gap=float((w+f-1).abs()[active].mean()),
                    keep_mean=float(f[active].mean()),
                    raw_rms=float(raw[active].square().mean().sqrt()),
                    raw_abs_max=float(raw[active].abs().max()))


def upgrade(net, arm):
    if isinstance(net.graph, RelationGraph):
        raise ValueError('Pass a fresh 271 model for each comparison')
    net.graph = RelationGraph(net.graph, arm)
    return net
