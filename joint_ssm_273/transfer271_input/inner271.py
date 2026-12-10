"""Optional internal write correction for the frozen input271 adapter."""
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import input271
from forecast282 import data
from frozen271 import model271
from helpers import state_hash
from inner_scan import Rewrite, check_kernel
from relational_scan_266 import Coupled


class WriteCorrection(nn.Module):
    def __init__(self, width, use_history):
        super().__init__()
        self.query = nn.Linear(width, 8, bias=False)
        self.evidence = nn.Linear(width, 8, bias=False)
        self.revision = nn.Linear(8, width, bias=False)
        nn.init.zeros_(self.revision.weight)
        self.use_history = use_history
        self.read_enabled = True
        self.view = "final"

    def forward(self, current, keep):
        batch, length, groups, width = current.shape

        def pack(y):
            return y.transpose(1, 2).reshape(batch*groups, length, -1).contiguous()

        drive = self.evidence(F.rms_norm(current, (width,), eps=1e-5))
        history = self.use_history and self.view != "current_source"
        # The query has no bias. A zero matrix makes q exactly zero and
        # disconnects its parameters, while the evidence-to-write path trains normally.
        query = self.query.weight
        if not self.read_enabled or self.view == "read_blocked":
            query = torch.zeros_like(query)
        revision = self.revision.weight
        if self.view == "revision_blocked":
            revision = torch.zeros_like(revision)
        state = Rewrite.apply(pack(current), pack(keep), pack(drive), query, revision, history)
        state = state.reshape(batch, groups, length, width).transpose(1, 2)
        if self.view == "preliminary":
            prior = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), 1)
            return keep*prior + current
        return state


def revised_signals(graph, x, valid):
    # The member-state scan and directed observation are identical to the archived
    # no-feedback cell. A zero *group* carry exposes that scan's instantaneous observation.
    mask = valid[:, :, None, None]
    raw = (x*valid.unsqueeze(-1)).index_select(-1, graph.ids).transpose(1, 2)
    weights = torch.einsum("cd,dvk->vck", graph.node_weight, graph.kernels)
    value = F.conv1d(F.pad(raw, (weights.size(-1)-1, 0), mode="replicate"),
                     weights.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
    value = value.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
    v, k, a, _, rate = graph.fields(F.layer_norm(value, (16,))).chunk(5, -1)
    inc = graph.incidence
    rho = torch.einsum("btvc,gv->btgc", rate, inc/inc.sum(1, keepdim=True)).sigmoid()
    keep = 1-mask*(1-rho)
    batch, length = x.shape[:2]

    def field(y):
        return y.permute(0, 3, 1, 2).reshape(batch*graph.width, length, -1).contiguous()

    obs = Coupled.apply(field(v.tanh()), field(k.tanh()), field(1-mask*(1-a.sigmoid())),
                        field(torch.zeros_like(v)), field(torch.zeros_like(rho)), inc)
    obs = obs.reshape(batch, graph.width, length, -1).permute(0, 2, 3, 1)
    state = graph.inner_write((1-keep)*obs, keep)
    return F.layer_norm(state, (graph.width,))*mask


class InnerInput271(input271.Input271):
    def __init__(self, pure, task, kind, groups, arm):
        assert arm in ("write_from_current", "write_from_history", "write_without_read")
        super().__init__(pure, task, kind, groups, "memory")
        graph = self.graph_model.graph
        assert graph.mode == "no_feedback"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2021)
            graph.inner_write = WriteCorrection(graph.width, arm != "write_from_current").to(graph.fields.weight)
            graph.inner_write.read_enabled = arm != "write_without_read"
        graph.signals = MethodType(revised_signals, graph)


@torch.no_grad()
def audit(net, windows, case, kind):
    g = net.graph_model
    graph = g.graph
    x = windows[0][:4, :96].contiguous()
    valid = x.new_ones(x.shape[:2])
    valid[-1,-2:] = 0
    expected = model271.DualState.signals(graph, x, valid)
    observed = graph.signals(x, valid)
    torch.testing.assert_close(observed, expected, atol=3e-5, rtol=1e-4)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(271)
        old = g.read_pair.weight.clone()
        try:
            g.read_pair.weight[:,g.member_width:].normal_(std=.04)
            diff = (g.main_logits(x,valid,observed)-g.main_logits(x,valid,expected)).abs().max().item()
            assert diff < 1e-5
        finally:
            g.read_pair.weight.copy_(old)
    weights = model271.trainable(g)
    common = {k:v for k,v in weights.items() if not k.startswith("graph.inner_write.")}
    signature = dict(common=state_hash(common), full=state_hash(weights))
    data.fix(case.parent/"inner_write_init.json", signature)
    identity = case.parent/"memory"/kind/"memory/identity.json"
    if identity.exists():
        assert signature["common"] == data.read(identity)["branch_init"]
    return dict(**signature, zero_write_state_error=(observed-expected).abs().max().item(),
                active_port_output_error=diff, additional_parameters=sum(p.numel() for p in graph.inner_write.parameters()))


@torch.inference_mode()
def replay(net, windows, task, split):
    net.eval()
    model = net.graph_model
    write = model.graph.inner_write
    names = ("off", "preliminary", "final", "current_source", "read_blocked", "revision_blocked")
    sums = torch.zeros(len(names), device=windows.device, dtype=torch.float64)
    counts = torch.zeros(9, device=windows.device, dtype=torch.long)
    try:
        for x,y,mask,_ in data.batches(windows, task, split):
            valid = x.new_ones(x.shape[:2])
            predictions = [torch.cat([model.native(model.embedding(xp),vp,None,None)
                                      for xp,vp in zip(x.split(24),valid.split(24))])]
            # Each intervention starts its own scan at the beginning of the window.
            for view in names[1:]:
                write.view = view
                predictions.append(torch.cat([model(xp,vp) for xp,vp in zip(x.split(24),valid.split(24))]))
            errors = [(p-y).double().abs() for p in predictions]
            off,pre,final,_,blocked,_ = errors
            sums += torch.stack([e[mask].square().sum() for e in errors])
            bad, good = (pre>off)&mask, (pre<off)&mask
            bad_blocked, good_blocked = (blocked>off)&mask, (blocked<off)&mask
            counts += torch.stack([bad.sum(),good.sum(),(bad & (final<off)).sum(),
                                   (good & (final>off)).sum(),mask.sum(),bad_blocked.sum(),
                                   good_blocked.sum(),(bad_blocked & (final<off)).sum(),
                                   (good_blocked & (final>off)).sum()])
    finally:
        write.view = "final"
    bad,good,rescued,harmed,n,blocked_bad,blocked_good,read_rescued,read_harmed = counts.tolist()
    mse = dict(zip(names,(sums/n).tolist()))
    if not write.read_enabled:
        assert mse["read_blocked"] == mse["final"]
    return dict(mse=mse,bad=bad,good=good,rescued=rescued,harmed=harmed,count=n,
                read_intervention=dict(bad=blocked_bad,good=blocked_good,rescued=read_rescued,harmed=read_harmed))


def fit(pure,kind,task,arm,groups,windows,case,epoch):
    folder = case/kind/arm
    directory = Path(__file__).resolve().parent
    source_files = ("inner271.py","inner_scan.py","input271.py","src/frozen271/model271.py")
    data.fix(folder/"inner_sources.json", {s:data.sha(directory/s) for s in source_files})
    created = []

    def build(*args):
        net = InnerInput271(*args).cuda()
        created.append(net)
        data.put(folder/"inner_checks.json", dict(**audit(net,windows,case,kind), kernel=check_kernel()))
        return net

    # The archived fit owns optimization, selection, freezing, resume and evaluation.
    # Substitute only its model constructor during this single worker process.
    with patch.object(input271,"Input271",build):
        result = input271.fit(pure,kind,task,arm,groups,windows,case,epoch)
    net, = created
    write = net.graph_model.graph.inner_write
    assert write.revision.weight.count_nonzero()
    x,y,mask,_ = next(data.batches(windows[0][:4],task,0))
    x,y,mask = x[:4],y[:4],mask[:4]
    errors = net(x,x.new_ones(*x.shape[:2],128))-y
    grads = torch.autograd.grad(errors[mask].square().mean(),
                                (write.query.weight,write.evidence.weight,write.revision.weight),
                                allow_unused=True)
    assert (grads[0] is None) == (not write.read_enabled)
    norms = [None if g is None else g.norm().item() for g in grads]
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    data.put(folder/"read_gradients.json",dict(query=norms[0],evidence=norms[1],revision=norms[2]))
    if task == "forecast":
        for row in data.read(folder/"history.json"):
            data.fix(case.parent/"inner_orders"/(str(row["epoch"])+".json"),
                     {key:row["train"][key] for key in ("first","order")})
    checks = {name:replay(net,windows[j],task,j) for j,name in ((1,"val"),(2,"test"))}
    for name,c in checks.items():
        assert abs(c["mse"]["final"]-result[name]["mse"])<1e-5
    data.put(folder/"inner_replay.json",checks)
    return result
