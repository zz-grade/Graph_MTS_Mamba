"""S271-106. Synthetic values only, without optimizer, benchmark samples or labels."""
from copy import deepcopy
from math import sqrt

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from . import parents as relation_memory
from .s271_105 import S271105, edge_states, partner_weights
from .block import (
    DIRECT, GNN, S271106, T24, aggregate, neighbor_logits,
)
from .packed106 import Packed106
from .test_s271_102 import core, GROUPS


@pytest.fixture(autouse=True)
def repeatable():
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2021)
            yield
    finally:
        torch.set_num_threads(n)


def exact(a, b):
    torch.testing.assert_close(a, b, rtol=0., atol=0.)


def test_equal_addresses_and_swapped_records():
    p = torch.full((2, 4), .25, dtype=torch.double)
    req = p.new_tensor([7.5, 1.5]).log()
    z = p.new_zeros(2, 2, 8)
    z[0, 0, 0] = z[1, 1, 0] = .5
    original = z[..., 0] @ partner_weights(req, p, p / p.sum(0))
    now = aggregate(req, z)[..., 0]
    torch.testing.assert_close(original, p.new_tensor([.225, .225]))
    torch.testing.assert_close(now, p.new_tensor([.375, .075]))
    # When requests are also equal, direct access alone breaks no symmetry.
    equal = aggregate(torch.zeros_like(req), z)
    exact(equal[0], equal[1])


@pytest.mark.parametrize("degree", [1, 2, 5])
def test_one_layer_equals_explicit_other_edge_messages_including_gradients(degree):
    node = torch.randn(2, 4, degree, 16, dtype=torch.double, requires_grad=True)
    q, m = node.chunk(2, -1)
    expected = []
    for i in range(degree):
        other = [m[:, :, j] for j in range(degree) if i != j]
        context = torch.stack(other, 0).mean(0) if other else torch.zeros_like(q[:, :, i])
        expected.append((q[:, :, i] * context).sum(-1) / sqrt(8.))
    expected = torch.stack(expected, -1)
    actual = neighbor_logits(node)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    v = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, node, v),
                               torch.autograd.grad(expected, node, v), rtol=1e-12, atol=1e-12)
    if degree == 1:
        exact(actual, torch.zeros_like(actual))


def test_only_real_peers_of_same_receiver_affect_logit_before_softmax():
    active = torch.tensor([[True, True, False], [True, True, True], [True, False, False]])
    node = torch.randn(2, 3, 3, 3, 16, dtype=torch.double, requires_grad=True)
    score = neighbor_logits(node, active)
    g, = torch.autograd.grad(score[0, 1, 0, 0], node)
    assert g[0, 1, 0, 1, 8:].norm() > 0
    assert g[0, 1, 0, 0, 8:].count_nonzero() == 0  # no self-loop in messages
    assert g[0, 1, 0, 2:].count_nonzero() == 0
    assert g[:, :, 1:].count_nonzero() == 0
    assert g[:, [0, 2]].count_nonzero() == 0 and g[1].count_nonzero() == 0
    z = torch.randn(2, 3, 3, 3, 8, dtype=torch.double)
    req = torch.randn(2, 3, 3, 3, dtype=torch.double)
    out = aggregate(req, z, node, active)
    for j in range(3):
        idx = active[j]
        torch.testing.assert_close(out[:, :, j], aggregate(
            req[:, :, j, idx], z[:, :, j, idx], node[:, :, j, idx]))
    exact(out[:, :, 2], aggregate(req, z, None, active)[:, :, 2])


@pytest.mark.parametrize("mode", [DIRECT, GNN])
def test_neighbor_changes_only_the_read_at_fixed_independent_writes(mode):
    # At t=1 the only nonzero value in storage is A's 0.5. C changes its
    # current evidence, but all original request logits and writes are fixed.
    m = S271106(core(), [[0, 1, 2]], read_mode=mode).double().graph.edge_input.memory
    with torch.no_grad():
        for param in m.parameters():
            param.zero_()
        m.value.weight[0, 2] = 1.
        m.output.weight[0, 0] = 1.
        if mode == GNN:
            m.node.weight[0, 0] = 1.
            m.node.weight[8, 1] = sqrt(8.)
    x = torch.zeros(2, 3, 2, 32, dtype=torch.double)
    x[:, 0, 0, 2] = 1.
    x[:, 1, 0, 0] = 1.
    x[:, 1, 1, 1] = x.new_tensor([-1., 1.])
    x.requires_grad_()
    y = m(torch.tensor([0, 2]), 1, x, torch.zeros_like(x), x.new_zeros(2, 3, 16),
          x.new_ones(2, 3))[:, :, 0]
    expected = .5 * (x.new_tensor([-1., 1.]) if mode == GNN else x.new_zeros(2)).exp()
    torch.testing.assert_close(y[:, 1], expected / (2. + 2. * expected))
    exact(y[0, 2], y[1, 2])  # the read message has not entered the next state
    grad = torch.autograd.grad(y[:, 1].sum(), x)[0]
    assert (grad[:, 0, 0, 2] > 0).all()
    assert grad[:, 1:, :, 2].count_nonzero() == 0
    assert bool(grad[:, 1, 1, 1].norm() > 0) == (mode == GNN)


def test_other_edge_history_changes_a_weight_even_when_current_edges_match():
    # C has no value in A's first coordinate. Changing C's past can change
    # coordinate 0 only through the read weights. Both current inputs match.
    net = S271106(core(), [[0, 1, 2]]).double()
    m = net.graph.edge_input.memory
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.output.weight[0, 0] = 1.
        m.value.weight[0, 2] = m.value.weight[1, 3] = 1.
        m.node.weight[0, 0] = 1.
        m.node.weight[8, 33] = 2.*sqrt(8.)
    x = torch.zeros(2, 2, 2, 32, dtype=torch.double)
    x[:, 0, 0, 2] = 1.
    x[:, 0, 1, 3] = x.new_tensor([-1., 1.])
    x[:, 1, 0, 0] = 1.
    exact(x[0, 1], x[1, 1])
    x.requires_grad_()
    read = m(torch.tensor([0, 2]), 1, x, torch.zeros_like(x),
             x.new_zeros(2, 2, 16), x.new_ones(2, 2))[:, 1, 0]
    assert read[1] > read[0]
    grad = torch.autograd.grad(read.sum(), x)[0]
    assert grad[:, 0, 1, 3].min() > 0
    assert grad[:, 1, 1, 3].count_nonzero() == 0


def test_read_is_invariant_to_a_consistent_permutation_of_the_incident_edges():
    n = torch.randn(3, 4, 5, 16, dtype=torch.double)
    req = torch.randn(3, 4, 5, dtype=torch.double)
    z = torch.randn(3, 4, 5, 8, dtype=torch.double)
    perm = torch.tensor([3, 0, 1, 4, 2])
    torch.testing.assert_close(aggregate(req, z, n), aggregate(
        req[:, :, perm], z[:, :, perm], n[:, :, perm]), atol=1e-12, rtol=1e-12)
    n[..., 8:] = 0.
    exact(aggregate(req, z, n), aggregate(req, z))


def test_no_same_step_write_or_future_leak_at_the_shallow_read():
    m = S271106(core(), GROUPS).double().graph.edge_input.memory
    with torch.no_grad():
        m.output.weight.normal_(0., .1)
        m.time_bias.normal_()
    src = torch.tensor([0, 2, 3])
    inc, rev = torch.randn(2, 2, 9, 3, 32, dtype=torch.double)
    x = torch.randn(2, 9, 16, dtype=torch.double)
    valid = inc.new_ones(2, 9)
    valid[:, 3] = 0.
    got = m(src, 1, inc, rev, x, valid)
    assert got[:, [0, 3]].count_nonzero() == 0
    # Compute an independent serial oracle: read first, then write.
    z = inc.new_zeros(2, 3, 8)
    outputs = []
    for t in range(9):
        parts = torch.cat((inc[:, t], rev[:, t], x[:, t, None].expand(-1, 3, -1)), -1)
        put, req = m.scores(parts).unbind(-1)
        q, msg = m.node(torch.cat((inc[:, t], z), -1)).chunk(2, -1)
        peers = torch.stack([(msg[:, (j+1)%3] + msg[:, (j+2)%3]) / 2. for j in range(3)], 1)
        logits = req + (q * peers).sum(-1) / sqrt(8.)
        alpha = F.pad(logits, (0, 1)).softmax(-1)[:, :-1]
        outputs.append(m.output((alpha[..., None]*z).sum(1)) * valid[:, t:t+1])
        u = (put - m.time_bias[2:5]).sigmoid() * valid[:, t:t+1]
        z = z + u[..., None] * (m.value(inc[:, t])-z)
    serial = torch.stack(outputs, 1)
    torch.testing.assert_close(got, serial, rtol=1e-11, atol=1e-12)
    args = tuple(m.parameters())
    w = torch.randn_like(got)
    torch.testing.assert_close(torch.autograd.grad(got, args, w),
                               torch.autograd.grad(serial, args, w), rtol=1e-10, atol=1e-11)
    changed = inc.clone()
    changed[:, [3, 7, 8]] += 15.
    exact(got[:, :7], m(src, 1, changed, rev, x, valid)[:, :7])


def test_common_initialization_no_address_parameters_and_checkpoint_guards():
    assert relation_memory.CURRENT_STRUCTURE == "S271-91"
    base = core()
    old = S271105(deepcopy(base), GROUPS).eval()
    rng = torch.random.get_rng_state()
    direct = S271106(deepcopy(base), GROUPS, read_mode=DIRECT).eval()
    net = S271106(deepcopy(base), GROUPS).eval()
    exact(rng, torch.random.get_rng_state())
    before, mid, now = (dict(m.named_parameters()) for m in (old, direct, net))
    prefix = "graph.edge_input.memory."
    assert set(before) - set(mid) == {prefix+"source", prefix+"receiver"}
    assert set(mid) <= set(before)
    assert set(now) - set(mid) == {prefix+"node.weight"}
    assert now[prefix+"node.weight"].numel() == 640
    assert net.graph.edge_input.memory.offsets == [0, 2, 5, 8, 10]
    assert net.graph.edge_input.src_1.tolist() == [0, 2, 3]
    for name in mid:
        exact(now[name], before[name])
        exact(mid[name], before[name])
    with pytest.raises(ValueError):
        S271106(deepcopy(base), GROUPS, read_mode="unknown")
    for model in (old, direct, S271106(deepcopy(base), GROUPS, learn_time=False)):
        with pytest.raises((ValueError, RuntimeError)):
            model.load_state_dict(net.state_dict(), strict=False)
    clone = S271106(deepcopy(base), GROUPS)
    clone.load_state_dict(net.state_dict(), strict=True)


@pytest.mark.parametrize("task", ["classification", "reconstruction", "forecast"])
def test_task_gradient_startup_and_unmodified_high_path(task):
    b = core()
    old = S271105(deepcopy(b), GROUPS, task=task).eval()
    net = S271106(deepcopy(b), GROUPS, task=task).eval()
    m = net.graph.edge_input.memory
    x = torch.randn(4, 11, 5)
    target = {"classification": torch.tensor([0, 1, 2, 0]),
              "reconstruction": torch.rand_like(x) < .25,
              "forecast": torch.randn(4, 3, 5)}[task]
    total, formal, bypass = net.objective(x, target)
    exact(formal, bypass)
    total.backward()
    assert m.output.weight.grad.norm() > 0
    assert m.node.weight.grad.count_nonzero() == m.time_bias.grad.count_nonzero() == 0
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        m.output.weight.normal_(0., .1)
        exact(net.relation_states(x), old.relation_states(x))
        exact(net.direct(x), old.direct(x))
        assert net.tokens(x[:, :1]).shape == (4, 1, 128)
        assert not torch.equal(net.tokens(x), old.tokens(x))
        first = net.tokens(x)
        net.tokens(x.flip(1))
        exact(first, net.tokens(x))
    net.objective(x, target)[0].backward()
    for p in m.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    for block in m.node.weight.grad.chunk(2, 0):
        assert block[:, :32].norm() > 0 and block[:, 32:].norm() > 0


def test_t24_only_the_formal_view_uses_the_new_read():
    t = T24(core(), GROUPS, k=3).eval()
    mem = t.net.graph.edge_input.memory
    with torch.no_grad():
        mem.output.weight.normal_(0., .1)
    x = torch.randn(4, 11, 5)
    total, formal, direct, aux = t.objective(x, torch.rand_like(x)<.25, torch.rand_like(x)<.25)
    assert t(x).shape == (4, 640)
    assert torch.autograd.grad(direct, mem.node.weight, allow_unused=True)[0] is None
    for term in (formal, aux):
        g = torch.autograd.grad(term, mem.node.weight, retain_graph=True)[0]
        assert torch.isfinite(g).all() and g.norm() > 0
    total.backward()
    assert all(p.grad is None for p in t.net.native.parameters())


@pytest.mark.parametrize("mode", [DIRECT, GNN])
@pytest.mark.parametrize("clock", [False, True])
def test_batch_mode_matches_reference_with_unequal_degrees_and_overlap(mode, clock):
    b = core()
    b.embedding.value_embedding.tokenConv = nn.Conv1d(
        10, 128, 3, padding="same", padding_mode="replicate", bias=False)
    b.out = nn.Linear(128, 10)
    groups = [[0, 1, 2, 3], [2, 3, 4], [3, 5], [6, 7, 8]]
    packed = Packed106(deepcopy(b), groups, read_mode=mode, learn_time=clock).double().eval()
    ref = S271106(deepcopy(b), groups, task="reconstruction",
                  read_mode=mode, learn_time=clock).double().eval()
    # The same frozen ports ensure the same convolution/linear execution path.
    ref.embedding.requires_grad_(False)
    ref.native.requires_grad_(False)
    x = torch.randn(3, 11, 10, dtype=torch.double)
    valid = x.new_ones(3, 11)
    valid[0, 3] = 0.
    valid[1, -2:] = 0.
    packed.tile = 2
    exact(packed(x, valid), packed.direct(x, valid))
    with torch.no_grad():
        a = packed.graph.edge_input
        a.sender.normal_(0., .02)
        a.memory.output.weight.normal_(0., .15)
        a.levels.gates.normal_(0., .01)
        packed.read_pair.weight[:, 128:].normal_(0., .02)
        if clock:
            a.memory.time_bias.normal_()
    ref.load_state_dict(packed.state_dict(), strict=True)
    y, target = packed(x, valid), ref(x, valid)
    torch.testing.assert_close(y, target, rtol=1e-9, atol=1.e-10)
    g = torch.randn_like(y)
    y.backward(g)
    target.backward(g)
    for name, p in packed.named_parameters():
        if not p.requires_grad:
            assert p.grad is None
        else:
            expected = ref.get_parameter(name).grad
            if name.startswith("graph.edge_input.memory."):
                torch.testing.assert_close(p.grad, expected, atol=1e-10, rtol=1e-8)
            else:
                # Packed102 builds the group averaging coefficients in fp32.
                assert (p.grad-expected).norm() <= 1.e-11 + 1.e-7*expected.norm(), name
    for length in (1, 2, 3):
        exact(packed(x[:, :length]), ref(x[:, :length]))
