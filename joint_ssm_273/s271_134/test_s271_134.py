"""Structural checks only. No optimizer, target-derived edge labels or datasets."""
from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from .block import S271134, sparse_choice
if "." in __package__:
    from ..s271_106.test_s271_102 import core, reproducible  # noqa: F401
else:
    from s271_106.test_s271_102 import core, reproducible  # noqa: F401


def model(task="forecast"):
    x = torch.tensor([-.8, .7, .3, -.5, .1])
    rho = torch.outer(x, x).fill_diagonal_(1.)
    return S271134(core(), rho, task=task).double().eval()


@torch.no_grad()
def probe(net):
    # Only exercise blocked paths. Do not take any optimizer steps.
    net.read_pair.weight[:, 128:].normal_(0, .04)
    net.graph.edge_input.sender.normal_(0, .04)
    net.graph.edge_input.memory.output.weight.normal_(0, .04)


def test_topk_null_and_surrogate():
    s = torch.tensor([[[[1., .9, .8, 0.], [3., .1, .2, 0.], [0., .1, .2, 3.]]]],
                     dtype=torch.double, requires_grad=True)
    sel = sparse_choice(s, 2, torch.ones(1, 1))
    torch.testing.assert_close(sel.weights, s.new_tensor([[[[.55, .45, 0.], [1., 0., 0.],
                                                          [0., 0., 0.]]]]))
    assert sel.unused[0, 0, 2] == 1
    a = torch.tensor([1., -2., 3.])
    g = torch.autograd.grad((sel.weights * a).sum(), s)[0]
    ref = torch.autograd.grad((s.softmax(-1)[..., :-1] * a).sum(), s)[0]
    torch.testing.assert_close(g, ref)
    assert (g[..., :-1][sel.weights == 0] != 0).all()


def test_signed_prior_can_change_routing_at_fixed_member_features():
    r = model().router
    zeros = torch.zeros(1, 4, 5, 32, dtype=torch.double)
    valid = zeros.new_ones(1, 4)
    negative_prior = r(zeros, zeros, valid)
    assert negative_prior.weights[0, 1, 0, 1] > 0
    with torch.no_grad():
        r.prior_scale.copy_(torch.tensor([0., 1.]))
    signed = r(zeros, zeros, valid)
    assert signed.weights[0, 1, 0, 1] == 0
    assert signed.weights[0, 1, 0, 3] > 0
    assert not r.rho.requires_grad


def test_hold_masked_perturbation_and_recall():
    net = model()
    probe(net)
    x = torch.randn(2, 8, 5, dtype=torch.double)
    f, past, key, beta = net.encode(x, x.new_ones(2, 8))
    e = key.unsqueeze(3) * past.unsqueeze(2)
    w = torch.zeros_like(e[..., 0])
    w[:, 1:, 0, 2] = .7
    w[:, 2:, 2, 0] = .8
    w[:, 1:4, 0, 3] = .2
    w[:, 4, :, :] = 0
    a = net.branches(f, e, beta, w)
    b = net.branches(f, e.masked_fill((w == 0)[..., None], 10.), beta, w)
    for actual, expected in zip(a, b):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for z in (a.partner_state, a.group_state):
        assert z[:, 3].abs().max() > 0
        torch.testing.assert_close(z[:, 4], z[:, 3])
    for z in (a.current, a.recall, a.high):
        assert not z[:, 4].count_nonzero()
    assert not a.recall[:, 1].count_nonzero()
    assert a.recall[:, 5].abs().max() > 0
    # Same current evidence and member history, change one earlier admission.
    w2 = w.clone()
    w2[:, 3, 0] = 0
    c = net.branches(f, e, beta, w2)
    torch.testing.assert_close(a.current[:, 5], c.current[:, 5])
    assert (a.recall[:, 5] - c.recall[:, 5]).abs().max() > 0
    assert (a.high[:, 5] - c.high[:, 5]).abs().max() > 0


def test_no_rank_substitution_and_early_credit():
    net = model()
    probe(net)
    x = torch.randn(1, 7, 5, dtype=torch.double)
    f, past, key, beta = net.encode(x, x.new_ones(1, 7))
    e = key.unsqueeze(3) * past.unsqueeze(2)
    w = torch.zeros_like(e[..., 0])
    w[:, 1:3, 0, 2] = .8
    w[:, 3:, 0, 3] = .8
    w.requires_grad_()
    change = net._change(e, w)
    assert not change[:, :5].count_nonzero()
    assert change[:, 5:, 0].abs().max() > 0
    out = net.branches(f, e, beta, w)
    for path in (out.recall, out.high):
        grad = torch.autograd.grad(path[:, -1, 0, 0].sum(), w, retain_graph=True)[0]
        assert grad[:, 1, 0, 2].abs().min() > 0


def test_graph_prefix_padding_and_no_self_edges():
    net = model()
    probe(net)
    x = torch.randn(2, 11, 5, dtype=torch.double)
    valid = torch.ones(2, 11, dtype=torch.bool)
    valid[0, :2] = False
    valid[:, 8] = False
    sel, a = net.inspect_graph(x, valid)
    w = sel.weights
    assert not w.diagonal(dim1=2, dim2=3).count_nonzero()
    assert (w > 0).sum(-1).max() <= 2
    assert not w[0, :3].count_nonzero()
    assert not w[:, 8].count_nonzero()
    x[:, 7:] += 100
    again, b = net.inspect_graph(x, valid)
    torch.testing.assert_close(w[:, :7], again.weights[:, :7])
    for before, after in zip(a, b):
        torch.testing.assert_close(before[:, :7], after[:, :7])
    assert net.tokens(x[:, :1]).shape == (2, 1, 128)


def test_composed_projections_equal_explicit_ports():
    net = model()
    probe(net)
    x = torch.randn(2, 11, 5, dtype=torch.double)
    _, a = net.inspect_graph(x)
    ref = net.embedding(x)
    for i in range(5):
        conv = net.embedding.value_embedding.tokenConv
        temporal = F.conv1d(F.pad(x[..., i:i+1].transpose(1, 2), (1, 1), mode="replicate"),
                            conv.weight[:, i:i+1]).transpose(1, 2)
        time = F.linear(temporal, net.read_pair.weight[:, :128])
        high = F.linear(net.outputs[str(i)](a.high[:, :, i]), net.read_pair.weight[:, 128:])
        msg = net.graph.edge_input.levels(time, high, (a.recall + a.current)[:, :, i])
        ref = ref + (F.silu(time + msg) - F.silu(time))
    actual = net.tokens(x)
    torch.testing.assert_close(actual, ref, rtol=1e-10, atol=1e-11)
    params = [net.read_pair.weight, conv.weight, net.outputs["1"].weight]
    for g, h in zip(torch.autograd.grad(actual.square().mean(), params, retain_graph=True),
                    torch.autograd.grad(ref.square().mean(), params)):
        torch.testing.assert_close(g, h, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("task", ["forecast", "classification", "reconstruction"])
def test_interfaces_and_nonzero_probes(task):
    net = model(task)
    x = torch.randn(2, 11, 5, dtype=torch.double)
    torch.testing.assert_close(net(x), net.direct(x), atol=0, rtol=0)
    opened = deepcopy(net)
    probe(opened)
    y = opened(x)
    assert (y - opened.direct(x)).abs().max() > 0
    y.square().mean().backward()
    for p in (opened.router.prior_scale, opened.graph.change.time.weight,
              opened.graph.edge_input.memory.scores.weight, opened.router.query.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert opened.router.query.weight.grad.norm() > 0
    assert opened.router.prior_scale.grad.abs().min() > 0
    clone = model(task)
    clone.load_state_dict(opened.state_dict())
    torch.testing.assert_close(clone(x), y)
    with torch.no_grad():
        opened.router.null.bias.fill_(100)
    torch.testing.assert_close(opened(x), opened.direct(x), atol=0, rtol=0)


def test_bad_k_and_misaligned_prior():
    with pytest.raises(ValueError):
        S271134(core(), torch.eye(5), k=5)
    with pytest.raises(ValueError):
        S271134(core(), torch.eye(7))
    with pytest.raises(ValueError):
        S271134(core(), torch.full((5, 5), float("nan")))
