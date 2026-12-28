"""Synthetic verification on saved *layout metadata only*. Never launches training.

Run from joint_ssm_273 with the original layout metadata, via
python -B -m s271_106.check105 --profile --root /path/to/layout-root
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics

import torch
from torch import nn

from .packed import Packed102
from .packed105 import Packed105
from .s271_102 import PartnerMemory
from .s271_105 import PartnerMemory105, edge_states


class Embed(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.value_embedding = Value(n)
        self.dropout = nn.Identity()

    def position_embedding(self, x):
        return x.new_zeros(1, x.size(1), 128)

    def forward(self, x):
        return self.value_embedding(x)


class Value(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.tokenConv = nn.Conv1d(n, 128, 3, padding="same", padding_mode="replicate",
                                   bias=False)

    def forward(self, x):
        return self.tokenConv(x.transpose(1, 2)).transpose(1, 2)


def mock(n):
    core = nn.Module()
    core.embedding = Embed(n)
    core.seq = nn.Sequential(nn.Linear(128, 128), nn.Tanh())
    core.out = nn.Linear(128, n)
    return core


def isolate():
    p = torch.tensor([[.4, .4, .1, .1], [.1, .1, .4, .4]], dtype=torch.double)
    c = p / p.sum(0)
    s = p.new_zeros(2, 3, 2, 2)
    s[:, 1, 1, 0] = torch.logit(p.new_tensor([.1, .9]))
    s[:, 2, :, 1] = p.new_tensor([.75/.10, .15/.10]).log()
    s.requires_grad_()
    v = p.new_zeros(2, 3, 2, 8)
    v[:, 0, 0, 0] = 1.
    valid = p.new_ones(2, 3)
    result = {}
    for code, mem, args in (("102", PartnerMemory, ()),
                            ("105", PartnerMemory105, (p.new_zeros(2),))):
        a = mem.read_previous(p, c, s, v, valid, *args)[:, 2, 0]
        grad = torch.autograd.grad(a.sum(), s)[0][:, 1, 1, 0]
        result[code] = dict(a_read=a.tolist(), derivative_wrt_c_logit=grad.tolist())
    v = p.new_zeros(1, 9, 2, 8)
    v[:, 0, :, 0] = 1.
    z = edge_states(p.new_zeros(1, 9, 2), v, p.new_ones(1, 9), p.new_tensor([1., 9.]).log())
    result["manual_retention_after_8"] = (z[0, -1, :, 0] / z[0, 0, :, 0]).tolist()
    return result


def sample(n, b, t, device):
    target = torch.randn(b, t, n, device=device)
    mask = torch.rand_like(target) < .25
    valid = torch.ones(b, t, device=device)
    if b < 4:
        valid[0, 5] = 0.
        valid[1, -2:] = 0.
    mask = mask & valid.bool().unsqueeze(-1)
    return target.masked_fill(mask, 0.), target, mask, valid


def step(net, sample):
    x, target, mask, valid = sample
    net.zero_grad(set_to_none=True)
    y = net(x, valid)
    loss = ((y - target).square() * mask).sum() / mask.sum()
    loss.backward()
    return y.detach()


def grads(net):
    return {k: v.grad.detach().clone() for k, v in net.named_parameters()
            if v.requires_grad}


def gpu_cost(nets, data):
    # Alternate order, synchronize kernel timings, omit setup / input generation.
    result = {k: [] for k in nets}
    peaks = {}
    for turn in range(7):
        for key in (list(nets) if turn % 2 == 0 else list(nets)[::-1]):
            net = nets[key]
            net.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            step(net, data)
            end.record()
            end.synchronize()
            if turn >= 2:
                result[key].append(start.elapsed_time(end))
                peaks[key] = max(peaks.get(key, 0), torch.cuda.max_memory_allocated() - baseline)
            net.zero_grad(set_to_none=True)
    return {k: dict(ms=statistics.median(v), incremental_MiB=peaks[k]/2**20, timings_ms=v)
            for k, v in result.items()}


def verify(design, device, profile, batch):
    n = design["vars"]
    members = design["graph"]["members"]
    core = mock(n)
    old = Packed102(deepcopy(core), members).to(device).eval()
    net = Packed105(deepcopy(core), members).to(device).eval()
    mem = net.graph.edge_input.memory
    m = mem.time_bias.numel()
    assert m == net.unique_edges
    assert all(torch.equal(v, net.get_parameter(k)) for k, v in old.named_parameters())
    data = sample(n, 2, 12, device)
    with torch.no_grad():
        x, _, _, valid = data
        torch.testing.assert_close(net(x, valid), net.direct(x, valid), rtol=0., atol=0.)
        old.graph.edge_input.sender.normal_(0., .01)
        old.graph.edge_input.memory.output.weight.normal_(0., .1)
        old.graph.edge_input.levels.gates.normal_(0., .01)
        old.read_pair.weight[:, 128:].normal_(0., .01)
        for k, v in old.named_parameters():
            net.get_parameter(k).copy_(v)
        mem.time_bias.normal_(0., .5)
    net.reference = True
    y1 = step(net, data)
    g1 = grads(net)
    net.reference = False
    y2 = step(net, data)
    g2 = grads(net)
    assert all(v.grad is None for v in net.native.parameters())
    assert mem.time_bias.grad.norm() > 0
    diff = (y1-y2).abs().max().item()
    vec = lambda g: torch.cat([g[k].flatten() for k in sorted(g)])
    grad_diff = ((vec(g1)-vec(g2)).norm()/vec(g1).norm()).item()
    bias_key = "graph.edge_input.memory.time_bias"
    bias_diff = ((g1[bias_key]-g2[bias_key]).norm()/g1[bias_key].norm()).item()
    assert diff < 2.e-5 and grad_diff < 2.e-5 and bias_diff < 2.e-5, (diff, grad_diff, bias_diff)
    net.zero_grad(set_to_none=True)
    result = dict(receivers=net.n, real_edges=m, padded_edges=net.src.numel(),
                  state102=32*net.n, state105=8*m, max_abs_output=diff,
                  rel_grad=grad_diff, rel_time_grad=bias_diff,
                  clock_grad_nonzero=int(g2[bias_key].count_nonzero()))
    if profile:
        for obj in (net, old):
            obj.tile = batch
        result["profile"] = gpu_cost({"102": old, "105": net}, sample(n, batch, 100, device))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = "cuda" if args.profile else "cpu"
    torch.manual_seed(2021)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = dict(protocol="Synthetic inputs, mock core. No updates, labels or time series.",
                  version=torch.__version__, device=torch.cuda.get_device_name(0) if args.profile else "cpu",
                  probe=isolate(), batch=args.batch if args.profile else None, datasets={})
    for ds in ("SWaT", "SMD", "PSM", "MSL", "SMAP"):
        path = args.root / "experiment_archive" / "271_reconstruction_ad" / ds / "design.json"
        layout = json.loads(path.read_text(encoding="utf-8-sig"))
        result["datasets"][ds] = verify(layout, device, args.profile, args.batch)
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
