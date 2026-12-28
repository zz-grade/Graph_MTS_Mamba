"""S271-105 checks. Synthetic data and derivatives only, no optimizer steps."""
from copy import deepcopy
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from . import parents as relation_memory
from .s271_102 import PartnerMemory, S271102
from .s271_105 import (
    PartnerMemory105, S271105, T24, edge_states, partner_weights, read_previous,
)
from .packed105 import Packed105, tree_scan
from .test_s271_102 import core, GROUPS


@pytest.fixture(autouse=True)
def repeatable():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2021)
            yield
    finally:
        torch.set_num_threads(threads)


def test_equal_address_limit_and_direct_edge_read_example():
    # Algebraic control, not a new trained readout. Swap only A's/C's old values.
    shared = torch.full((2, 4), .25, dtype=torch.double)
    state = shared.new_tensor([[.5, 0.], [0., .5]])
    req = shared.new_tensor([7.5, 1.5]).log()
    weights = partner_weights(req, shared, shared / shared.sum(0))
    alpha = F.pad(req, (0, 1)).softmax(-1)[:-1]
    torch.testing.assert_close(state @ weights, shared.new_tensor([.225, .225]))
    torch.testing.assert_close(state @ alpha, shared.new_tensor([.375, .075]))
    # With a symmetric query, direct access alone cannot break the symmetry.
    torch.testing.assert_close(state @ shared.new_tensor([.45, .45]), state @ weights)


def test_unrelated_write_no_longer_erases_an_old_value():
    # t=0 only A contributes a nonzero value. At t=1 C writes zero weakly or
    # strongly. All current requests and other values remain identical at t=2.
    p = torch.tensor([[.4, .4, .1, .1], [.1, .1, .4, .4]], dtype=torch.double)
    c = p / p.sum(0)
    scores = p.new_zeros(2, 3, 2, 2)
    scores[:, 1, 1, 0] = torch.logit(p.new_tensor([.1, .9]))
    scores[:, 2, :, 1] = p.new_tensor([.75/.10, .15/.10]).log()
    scores.requires_grad_()
    values = p.new_zeros(2, 3, 2, 8)
    values[:, 0, 0, 0] = 1.
    valid = p.new_ones(2, 3)
    old = PartnerMemory.read_previous(p, c, scores, values, valid)[:, 2, 0]
    new = PartnerMemory105.read_previous(p, c, scores, values, valid, p.new_zeros(2))[:, 2, 0]
    assert old[0] > old[1]
    assert new[0] == new[1] and new[0] > 0
    g102 = torch.autograd.grad(old.sum(), scores)[0]
    g105 = torch.autograd.grad(new.sum(), scores)[0]
    assert (g102[:, 1, 1, 0] < 0).all()
    assert g105[:, 1, 1, 0].count_nonzero() == 0
    assert (g105[:, 1, 0, 0] < 0).all()
    # C can still contribute its OWN content to the unchanged read.
    values[:, 1, 1, 0] = 1.
    with_c = PartnerMemory105.read_previous(p, c, scores, values, valid, p.new_zeros(2))
    assert with_c[1, 2, 0] > with_c[0, 2, 0]


def test_time_offsets_and_validity_control_retention():
    # Same logits, with manually specified offsets solely for a capacity check.
    values = torch.zeros(1, 10, 2, 8, dtype=torch.double)
    values[:, 0, :, 0] = 1.
    valid = values.new_ones(1, 10)
    valid[:, 4] = 0.
    scores = values.new_zeros(1, 10, 2)
    offsets = values.new_tensor([0., math.log(9.)], requires_grad=True)
    z = edge_states(scores, values, valid, offsets)
    torch.testing.assert_close(z[:, 4], z[:, 3], rtol=0., atol=0.)
    relative = z[0, -1, :, 0] / z[0, 0, :, 0]
    torch.testing.assert_close(relative, values.new_tensor([.5**8, .9**8]))
    jac = torch.stack([torch.autograd.grad(relative[i], offsets, retain_graph=True)[0]
                       for i in range(2)])
    assert torch.all(jac.diag() > 0) and torch.count_nonzero(jac) == 2


@pytest.mark.parametrize("degree", [1, 2, 7])
def test_shared_rates_reduce_to_102_even_with_nonuniform_addresses(degree):
    p = torch.randn(degree, 4, dtype=torch.double).softmax(-1)
    c = p / p.sum(0)
    scores = torch.randn(3, 11, degree, 2, dtype=torch.double)
    scores[..., 0] = torch.randn(3, 11, 1, dtype=torch.double)
    valid = p.new_ones(3, 11)
    valid[1, [1, 3]] = 0.
    values = torch.randn(3, 11, degree, 8, dtype=torch.double)
    old = PartnerMemory.read_previous(p, c, scores, values, valid)
    new = PartnerMemory105.read_previous(p, c, scores, values, valid, p.new_zeros(degree))
    torch.testing.assert_close(old, new, atol=1e-12, rtol=1e-12)


def test_read_is_strictly_past_and_can_still_confuse_identical_addresses():
    p = torch.tensor([[.4, .4, .1, .1], [.1, .1, .4, .4]], dtype=torch.double)
    valid = p.new_ones(2, 6)
    valid[:, 2] = 0.
    put = p.new_zeros(2, 6, 2, requires_grad=True)
    req = p.new_tensor([1., -1.]).expand(2, 6, 2).clone().requires_grad_()
    val = p.new_zeros(2, 6, 2, 8)
    val[0, 0, 0, 0] = val[1, 0, 1, 0] = 1.
    val.requires_grad_()
    z = edge_states(put, val, valid, p.new_zeros(2))
    h = read_previous(partner_weights(req, p, p / p.sum(0)), z, valid)
    assert h[:, [0, 2]].count_nonzero() == 0
    assert h[0, 4, 0] > h[1, 4, 0] > 0
    h[:, 4, 0].sum().backward()
    assert val.grad[:, [0, 1, 3], :, 0].abs().min() > 0
    assert val.grad[:, [2, 4, 5]].count_nonzero() == 0
    assert put.grad[:, [2, 4, 5]].count_nonzero() == 0
    assert req.grad[:, 4].norm() > 0 and req.grad[:, :4].count_nonzero() == 0
    same = torch.full_like(p, .25)
    mix = read_previous(partner_weights(req, same, same / same.sum(0)), z, valid)
    torch.testing.assert_close(mix[0], mix[1], rtol=0., atol=0.)


@pytest.mark.parametrize("t", [1, 2, 3, 4, 7, 8, 11, 99, 100, 127, 128])
def test_tree_matches_serial_state_and_gradients(t):
    put = torch.randn(2, t, 5, dtype=torch.double, requires_grad=True)
    val = torch.randn(2, t, 5, 8, dtype=torch.double, requires_grad=True)
    offsets = torch.randn(5, dtype=torch.double, requires_grad=True)
    valid = torch.rand(2, t) > .2
    got = edge_states(put, val, valid, offsets, tree_scan)
    prev = val.new_zeros(2, 5, 8)
    states = []
    for u in range(t):
        w = (put[:, u] - offsets).sigmoid().unsqueeze(-1)
        prev = torch.where(valid[:, u, None, None], prev + w * (val[:, u] - prev), prev)
        states.append(prev)
    want = torch.stack(states, 1)
    torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-12)
    v = torch.randn_like(got)
    args = (put, val, offsets)
    torch.testing.assert_close(torch.autograd.grad(got, args, v),
                               torch.autograd.grad(want, args, v), rtol=1e-10, atol=1e-11)


def test_graph_layout_and_checkpoint_isolation():
    assert relation_memory.CURRENT_STRUCTURE == "S271-91"
    base = core()
    old = S271102(deepcopy(base), GROUPS)
    refs = torch.random.get_rng_state()
    model = S271105(deepcopy(base), GROUPS)
    control = S271105(deepcopy(base), GROUPS, learn_time=False)
    assert torch.equal(refs, torch.random.get_rng_state())
    edge = model.graph.edge_input
    assert edge.ids == (0, 1, 2, 4)
    assert edge.src_1.tolist() == [0, 2, 3]
    assert edge.memory.offsets == [0, 2, 5, 8, 10]
    assert edge.memory.time_bias.numel() == 10
    assert set(dict(model.named_parameters())) - set(dict(old.named_parameters())) == {
        "graph.edge_input.memory.time_bias"}
    for key, v in old.named_parameters():
        torch.testing.assert_close(v, model.get_parameter(key), atol=0., rtol=0.)
    assert not control.graph.edge_input.memory.time_bias.requires_grad
    clone = S271105(deepcopy(base), GROUPS)
    clone.load_state_dict(model.state_dict(), strict=True)
    for other in (control, old, S271105(deepcopy(base), [[0, 1, 4], [1, 2, 4]])):
        with pytest.raises((ValueError, RuntimeError)):
            other.load_state_dict(model.state_dict(), strict=False)


@pytest.mark.parametrize("task", ["classification", "reconstruction", "forecast"])
def test_task_gradients_and_independence_of_original_paths(task):
    base = core()
    net = S271105(deepcopy(base), GROUPS, task=task).eval()
    old = S271102(deepcopy(base), GROUPS, task=task).eval()
    control = S271105(deepcopy(base), GROUPS, task=task, learn_time=False).eval()
    mem = net.graph.edge_input.memory
    x = torch.randn(4, 11, 5)
    target = {"classification": torch.tensor([0, 1, 2, 0]),
              "reconstruction": torch.rand_like(x) < .3,
              "forecast": torch.randn(4, 3, 5)}[task]
    total, formal, direct = net.objective(x, target)
    torch.testing.assert_close(formal, direct, atol=0., rtol=0.)
    total.backward()
    assert mem.output.weight.grad.norm() > 0
    assert mem.time_bias.grad.count_nonzero() == 0
    with torch.no_grad():
        mem.output.weight.normal_(0., .1)
        control.graph.edge_input.memory.output.weight.copy_(mem.output.weight)
        torch.testing.assert_close(net.tokens(x), control.tokens(x), rtol=0., atol=0.)
        mem.time_bias.normal_()
        assert not torch.equal(net.tokens(x), control.tokens(x))
        torch.testing.assert_close(net.direct(x), old.direct(x), rtol=0., atol=0.)
        torch.testing.assert_close(net.relation_states(x), old.relation_states(x), rtol=0., atol=0.)
        assert net.tokens(x[:, :1]).shape == (4, 1, 128)
        first = net.tokens(x)
        net.tokens(x.flip(1))
        torch.testing.assert_close(first, net.tokens(x), rtol=0., atol=0.)
    net.zero_grad(set_to_none=True)
    net.objective(x, target)[0].backward()
    for param in mem.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0
    assert mem.time_bias.grad.count_nonzero() == mem.time_bias.numel()


def test_t24_second_view_keeps_group_path():
    model = T24(core(), GROUPS, k=3).eval()
    m = model.net.graph.edge_input.memory
    x = torch.randn(4, 11, 5)
    with torch.no_grad():
        m.output.weight.normal_(0., .1)
    total, formal, direct, contrast = model.objective(x, torch.rand_like(x) < .3,
                                                    torch.rand_like(x) < .25)
    assert model(x).shape == (4, 640)
    assert torch.autograd.grad(direct, m.time_bias, allow_unused=True)[0] is None
    for term in (formal, contrast):
        assert torch.autograd.grad(term, m.time_bias, retain_graph=True)[0].norm() > 0
    total.backward()
    assert all(q.grad is None for q in model.net.native.parameters())


@pytest.mark.parametrize("learn_time", [False, True])
def test_packed_equivalence_with_irregular_degrees_and_overlap(learn_time):
    b = core()
    b.embedding.value_embedding.tokenConv = nn.Conv1d(
        10, 128, 3, padding="same", padding_mode="replicate", bias=False)
    b.out = nn.Linear(128, 10)
    g = [[0, 1, 2, 3], [2, 3, 4], [3, 5], [6, 7, 8]]
    packed = Packed105(deepcopy(b), g, learn_time=learn_time).double().eval()
    ref = S271105(deepcopy(b), g, task="reconstruction", learn_time=learn_time).double().eval()
    packed.tile = 2
    x = torch.randn(3, 11, 10, dtype=torch.double)
    valid = torch.ones(3, 11, dtype=torch.double)
    valid[0, 3] = 0.
    valid[1, -2:] = 0.
    torch.testing.assert_close(packed(x, valid), packed.direct(x, valid), rtol=0., atol=0.)
    with torch.no_grad():
        a = packed.graph.edge_input
        a.sender.normal_(0., .01)
        a.levels.gates.normal_(0., .03)
        a.memory.output.weight.normal_(0., .2)
        packed.read_pair.weight[:, 128:].normal_(0., .02)
        if learn_time:
            a.memory.time_bias.normal_()
    ref.load_state_dict(packed.state_dict(), strict=True)
    y = packed(x, valid)
    target = ref(x, valid)
    torch.testing.assert_close(y, target, atol=1e-11, rtol=1e-9)
    assert not torch.equal(y, packed.direct(x, valid))
    g = torch.randn_like(y)
    y.backward(g)
    target.backward(g)
    for name, param in packed.named_parameters():
        if not param.requires_grad:
            assert param.grad is None
        else:
            expected = ref.get_parameter(name).grad
            if name.startswith("graph.edge_input.memory."):
                torch.testing.assert_close(param.grad, expected, atol=1e-10, rtol=1e-8)
            else:
                # Packed102 constructs group fractions like 1/3 in fp32 before .double().
                # Bound the whole gradient's relative norm, including near-zero elements.
                diff = (param.grad - expected).norm()
                assert diff <= 1e-11 + 1e-7 * expected.norm(), (name, diff, expected.norm())


def test_low_path_alone_full_precision_including_sender_and_gate_inputs():
    # Bypass the inherited float32 group coefficients and compare every low derivative.
    b = core()
    b.embedding.value_embedding.tokenConv = nn.Conv1d(
        9, 128, 3, padding="same", padding_mode="replicate", bias=False)
    b.out = nn.Linear(128, 9)
    groups = [[0, 1, 2, 3], [2, 3, 4], [3, 5], [6, 7, 8]]
    net = Packed105(b, groups).double().eval()
    a = net.graph.edge_input
    with torch.no_grad():
        a.memory.output.weight.normal_(0., .1)
        a.memory.time_bias.normal_()
        a.sender.normal_(0., .02)
    prev = torch.randn(2, 12, 9, 32, dtype=torch.double, requires_grad=True)
    keys = torch.randn_like(prev, requires_grad=True)
    xi = torch.randn(2, 12, 9, 16, dtype=torch.double, requires_grad=True)
    mask = torch.ones(2, 12, dtype=torch.double)
    mask[1, [0, 5]] = 0.
    edges = prev.index_select(2, net.src).view(2, 12, 9, net.width, 32) * keys.unsqueeze(3)
    y = net._low(edges.flatten(2, 3), xi, mask)
    serial = torch.stack([a.short((prev, xi, mask), keys, j) for j in range(9)], 2)
    serial = serial * mask[:, :, None, None]
    torch.testing.assert_close(y, serial, atol=1e-12, rtol=1e-11)
    args = (prev, keys, xi, a.sender, *a.memory.parameters())
    g = torch.randn_like(y)
    torch.testing.assert_close(torch.autograd.grad(y, args, g),
                               torch.autograd.grad(serial, args, g), atol=1e-11, rtol=1e-10)
