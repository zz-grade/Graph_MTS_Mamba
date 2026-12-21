"""CPU checks against A3 and the literal read-before-write recurrence."""
from pathlib import Path
import sys
import copy

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify271_a3.check import fixture
from classify271_a3.writeback import features
from classify271_32.memory import PacedRelation, scan


def scan_reference():
    # Asymmetric P distinguishes sender and receiver, and makes order observable.
    a = torch.tensor([[1., 2.], [2., 0.], [1., 1.], [0., 5.]])
    obs = a.reshape(1, 4, 2, 1)
    eta = torch.tensor([.5, .1, .9, .3]).reshape(1, 4, 1, 1).expand_as(obs)
    p = torch.tensor([[.8, .2], [.6, .4]]).expand(1, 4, 2, 2)
    h = torch.zeros_like(obs[:, 0])
    old, last = scan(obs, eta, p, h)
    assert old[:, 0].count_nonzero() == 0
    for j in range(4):
        r = p[:, j] @ h
        e = eta[:, j]
        torch.testing.assert_close(old[:, j], r)
        h = (1-e).square()*h + e*(1-e)*r + e*obs[:, j]
    torch.testing.assert_close(h, last)
    prefix, carry = scan(obs[:, :2], eta[:, :2], p[:, :2], torch.zeros_like(h))
    suffix, end = scan(obs[:, 2:], eta[:, 2:], p[:, 2:], carry)
    torch.testing.assert_close(old, torch.cat((prefix, suffix), 1))
    torch.testing.assert_close(last, end)
    # With no cross-member transport there is only one EMA of the observations.
    local, _ = scan(obs, eta, torch.eye(2).expand_as(p), torch.zeros_like(h))
    torch.testing.assert_close(local[:, 1], eta[:, 0] * obs[:, 0])
    assert (old - local).abs().max() > .05


def main():
    if not __debug__:
        raise RuntimeError("Use standard Python for checks")
    torch.manual_seed(2021)
    torch.set_num_threads(1)
    scan_reference()
    first = fixture().graph
    first.first.incidence = first.first.incidence.double()
    rng = torch.get_rng_state()
    net = PacedRelation(copy.deepcopy(first), 11)
    assert torch.equal(rng, torch.get_rng_state())
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(net) - n(first) == 5184
    # Nonzero score matrix verifies the learned term, not just a uniform graph.
    with torch.no_grad():
        net.edge_map.normal_(0, .07)
        first.edge_map.copy_(net.edge_map)
    net, first = net.double(), first.double()
    conv = nn.Conv1d(5, 128, 3, bias=False).double()
    x = torch.randn(3, 11, 5, dtype=torch.float64)
    m = torch.ones_like(x[:, :, 0])
    m[0, -3:], m[1, 4:6] = 0, 0
    y = net(x, m, conv)
    direct = copy.deepcopy(net)
    with torch.no_grad():
        direct.out30.weight.zero_()
        a, r2 = features(first, x, m, conv)
        b = first.project2(r2.index_select(2, first.which_group))
        parent = torch.cat((a, b), -1)
        torch.testing.assert_close(direct(x, m, conv), parent, rtol=1.e-10, atol=1.e-11)
        torch.testing.assert_close(y[:, :3], net(x[:, :3], m[:, :3], conv))
        assert torch.count_nonzero(y[m == 0]) == 0
        assert (y[:, :, :, 32:] - b).abs().max() > .001
        # Variable 1 occurs in both groups, but their receiver states stay separate.
        assert net.rows[1][1] == net.rows[3][1] == 1
        assert not torch.allclose(y[..., 1, 32:] - b[..., 1, :], y[..., 3, 32:] - b[..., 3, :])
        changed = x.clone()
        changed[:, :, 3] += .7
        y2 = net(changed, m, conv)
        torch.testing.assert_close(y[:, :, :3], y2[:, :, :3])
        assert (y2[:, :, 3:] - y[:, :, 3:]).abs().max() > .001
    for budget in (18, 9):
        tiled = copy.deepcopy(net)
        tiled.score_budget = budget
        z = tiled(x, m, conv)
        torch.testing.assert_close(y, z, rtol=1.e-10, atol=1.e-11)
        y_grad = torch.autograd.grad(y.square().sum(), list(net.parameters()) + [conv.weight],
                                     retain_graph=True)
        z_grad = torch.autograd.grad(z.square().sum(), list(tiled.parameters()) + [conv.weight])
        for a, b in zip(y_grad, z_grad):
            assert torch.isfinite(b).all() and b.abs().sum() > 0
            torch.testing.assert_close(a, b, rtol=1.e-8, atol=1.e-9)
    print("271-32 OK: read before write, identity, A3 reduction, +5184, RNG, "
          "overlap, group boundaries, masks, prefix, time/batch tiling and gradients.")


if __name__ == "__main__":
    main()
