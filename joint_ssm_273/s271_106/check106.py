"""Non-training checks of the read on the five original fixed layouts.

Run from joint_ssm_273 with the original layout metadata:
python -B -m s271_106.check106 --profile --root /path/to/layout-root
"""
import argparse
from copy import deepcopy
import hashlib
import json
from math import sqrt
from pathlib import Path

import torch

from .s271_105 import partner_weights
from .block import (
    DIRECT, GNN, S271106, aggregate, neighbor_logits,
)
from .check105 import gpu_cost, grads, mock, sample, step
from .packed105 import Packed105
from .packed106 import Packed106


def probe():
    """Keep A's stored value and all base logits fixed. Only C's current edge differs."""
    p = torch.full((2, 4), .25, dtype=torch.double)
    req = p.new_tensor([7.5, 1.5]).log()
    z = p.new_zeros(2, 2, 8)
    z[0, 0, 0] = z[1, 1, 0] = .5
    before = z[..., 0] @ partner_weights(req, p, p / p.sum(0))
    after = aggregate(req, z)[..., 0]
    result = {"swapped_105": before.tolist(), "swapped_direct": after.tolist()}
    for mode in (DIRECT, GNN):
        m = S271106(mock(3), [[0, 1, 2]], task="reconstruction",
                    read_mode=mode).double().graph.edge_input.memory
        with torch.no_grad():
            for par in m.parameters():
                par.zero_()
            m.value.weight[0, 2] = 1.
            m.output.weight[0, 0] = 1.
            if mode == GNN:
                m.node.weight[0, 0] = 1.
                m.node.weight[8, 1] = sqrt(8.)
        cur = z.new_zeros(2, 3, 2, 32)
        cur[:, 0, 0, 2] = 1.
        cur[:, 1, 0, 0] = 1.
        cur[:, 1, 1, 1] = z.new_tensor([-1., 1.])
        cur.requires_grad_()
        out = m(torch.tensor([0, 2]), 1, cur, torch.zeros_like(cur),
                z.new_zeros(2, 3, 16), z.new_ones(2, 3))[:, :, 0]
        grad = torch.autograd.grad(out[:, 1].sum(), cur)[0]
        old = z.new_zeros(2, 2, 8)
        old[:, 0, 0] = .5
        delta = (neighbor_logits(m.node(torch.cat((cur[:, 1], old), -1)))[:, 0]
                 if mode == GNN else z.new_zeros(2))
        result[mode] = dict(a_logit=delta.tolist(), read=out[:, 1].tolist(),
                            next_read=out[:, 2].tolist(), grad_from_c=grad[:, 1, 1, 1].tolist())
        assert out[0, 2] == out[1, 2]
        assert bool(out[0, 1] != out[1, 1]) == (mode == GNN)
    return result


def relative(a, b):
    return ((a-b).norm()/a.norm().clamp_min(1.e-20)).item()


def verify(design, device, profile, batch):
    n = design["vars"]
    group = design["graph"]["members"]
    proto = mock(n)
    old = Packed105(deepcopy(proto), group).to(device).eval()
    nets = {"105": old}
    data = sample(n, 2, 12, device)
    result = dict(represented=old.n, pairs=old.unique_edges,
                  max_indegree=old.width, padded=old.src.numel())
    with torch.no_grad():
        old.graph.edge_input.sender.normal_(0., .01)
        old.graph.edge_input.memory.output.weight.normal_(0., .1)
        old.graph.edge_input.memory.time_bias.normal_(0., .5)
        old.graph.edge_input.levels.gates.normal_(0., .01)
        old.read_pair.weight[:, 128:].normal_(0., .01)
    for mode in (DIRECT, GNN):
        net = Packed106(deepcopy(proto), group, read_mode=mode).to(device).eval()
        nets[mode] = net
        with torch.no_grad():
            x, _, _, valid = data
            torch.testing.assert_close(net(x, valid), net.direct(x, valid), rtol=0., atol=0.)
            for name, par in net.named_parameters():
                if name != "graph.edge_input.memory.node.weight":
                    par.copy_(old.get_parameter(name))
        net.reference = True
        a = step(net, data)
        ga = grads(net)
        net.reference = False
        b = step(net, data)
        gb = grads(net)
        assert all(p.grad is None for p in net.native.parameters())
        assert all(p.grad is None for p in net.embedding.parameters())
        def vec(d):
            return torch.cat([d[k].flatten() for k in sorted(d)])
        err = (a-b).abs().max().item()
        dg = relative(vec(ga), vec(gb))
        clock = "graph.edge_input.memory.time_bias"
        dc = relative(ga[clock], gb[clock])
        assert gb[clock].norm() > 0
        item = dict(max_abs_output=err, relative_gradient=dg, relative_clock=dc)
        assert max(err, dg, dc) < 2.e-5 and torch.isfinite(vec(gb)).all(), item
        if mode == GNN:
            key = "graph.edge_input.memory.node.weight"
            item["relative_gnn"] = relative(ga[key], gb[key])
            item["grad_query"], item["grad_message"] = [v.norm().item() for v in gb[key].chunk(2)]
            assert item["relative_gnn"] < 2.e-5 and min(item["grad_query"], item["grad_message"]) > 0
        result[mode] = item
        net.zero_grad(set_to_none=True)
    if profile:
        for net in nets.values():
            net.tile = batch
        result["profile"] = gpu_cost(nets, sample(n, batch, 100, device))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", action="store_true")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--output", type=Path)
    opts = p.parse_args()
    torch.manual_seed(2021)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if opts.profile else "cpu"
    data = dict(protocol="Only synthetic values, mock temporal core and saved layouts. No optimization.",
                version=torch.__version__, device=torch.cuda.get_device_name(0) if opts.profile else device,
                profile_batch=opts.batch if opts.profile else None, example=probe(), layouts={})
    for name in ("SWaT", "SMD", "PSM", "MSL", "SMAP"):
        raw = (opts.root / "experiment_archive/271_reconstruction_ad" / name / "design.json").read_bytes()
        layout = json.loads(raw.decode("utf-8-sig"))
        row = verify(layout, device, opts.profile, opts.batch)
        row["design_sha256"] = hashlib.sha256(raw).hexdigest()
        data["layouts"][name] = row
    text = json.dumps(data, indent=2, allow_nan=False)
    if opts.output:
        opts.output.write_text(text+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
