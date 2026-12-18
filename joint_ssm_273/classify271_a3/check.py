"""CPU structural tests. No UEA files, CUDA kernels or weights required."""
from pathlib import Path
import sys
import copy
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify271_ab.relation import Relation
from classify271_a3.writeback import ARMS, features, install, residual

GROUPS = [[0, 1, 2], [1, 3]]
MEMBERS = [[0], [1, 3], [2], [4], []]


def fixture():
    first = nn.Module()
    first.mode = "no_feedback"
    first.width = 32
    first.groups = [dict(nodes=g) for g in GROUPS]
    first.slots = [0, 1]
    first.ids = torch.arange(4)
    first.incidence = torch.tensor([[1., 1., 1., 0.], [0., 1., 0., 1.]])
    first.node_weight = nn.Parameter(torch.randn(16, 128))
    first.fields = nn.Linear(16, 160, bias=False)
    net = nn.Module()
    net.graph = Relation(first, GROUPS, "raw")
    net.member_width = 128
    net.memberships = MEMBERS
    net.outputs = nn.ModuleDict({str(i): nn.Linear(len(m)*64, 128, bias=False)
                                 for i, m in enumerate(MEMBERS) if m})
    net.read_pair = nn.Linear(256, 128, bias=False)
    nn.init.zeros_(net.read_pair.weight[:, 128:])
    return net


def reference(net, z1, r2):
    # Independently enumerate the variable slots and the *unique* groups.
    g, r = net.graph, net.read_pair
    left, right = r.weight.chunk(2, 1)
    z2 = g.project2(r2)
    split = net.arm == "w4_split"
    entries = []
    for i, slots in enumerate(MEMBERS):
        if not slots:
            continue
        pieces = []
        for s in slots:
            pieces.append(z1[:, :, s])
            if not split:
                pieces.append(z2[:, :, g.rows[s][0]])
        entries.append(F.linear(net.outputs[str(i)](torch.cat(pieces, -1)), left if split else right))
    q = sum(entries)
    if split:
        q2 = sum(F.linear(z2[:, :, j], w) for j,w in enumerate(r.groups.weight.split(32, 1)))
        return r.alpha*q + r.beta*F.linear(q2, right)
    if net.arm == "w2_scale":
        return r.alpha*q
    if net.arm == "w3_gate":
        return torch.sigmoid(r.gate(q))*q
    return q


def main():
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    base = fixture()
    x = torch.randn(3, 13, 5)
    mask = torch.ones(3, 13)
    mask[0, -3:] = 0
    conv = nn.Conv1d(5, 128, 3, bias=False)
    for arm in ARMS:
        net = copy.deepcopy(base)
        rng = torch.get_rng_state()
        install(net, arm, GROUPS)
        assert torch.equal(rng, torch.get_rng_state())
        z1, r2 = features(net.graph, x, mask, conv)
        assert z1.shape == (3, 13, 5, 32) and r2.shape == (3, 13, 2, 32)
        assert not r2[0,-3:].count_nonzero()
        if arm == "a_r2":
            z2 = net.graph.project2(r2.index_select(2, net.graph.which_group))
            torch.testing.assert_close(z2, net.graph.project2(r2).index_select(2, net.graph.which_group))
            assert not torch.equal(z1[:,:,0], z1[:,:,2])
            print(arm, "member and shared reads OK")
            continue
        assert not residual(net,z1,r2).count_nonzero()
        with torch.no_grad():
            net.read_pair.weight.normal_(std=.05)
            if hasattr(net.read_pair, "alpha"):
                net.read_pair.alpha.normal_()
        want = reference(net,z1,r2)
        torch.testing.assert_close(residual(net,z1,r2), want)
        net.fanins = [([0,2,3],None,torch.tensor([0,2,4])), ([1],None,torch.tensor([1,3]))]
        actual = residual(net,z1,r2)
        torch.testing.assert_close(actual, want)
        actual.square().mean().backward()
        for k,p in net.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()>0, (arm,k)
        print(arm, "zero, formula, grouped projection and gradients OK")


if __name__ == "__main__":
    main()
