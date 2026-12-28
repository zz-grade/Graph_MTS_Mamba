"""S271-102 only. CPU, synthetic inputs, no optimizer, checkpoint or dataset."""
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from . import parents as relation_memory
from .s271_102 import PartnerMemory, S271102, T24


@pytest.fixture(autouse=True)
def reproducible():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2021)
            yield
    finally:
        torch.set_num_threads(old)


class _Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenConv = nn.Conv1d(5, 128, 3, padding="same", padding_mode="replicate",
                                   bias=False)

    def forward(self, x):
        return self.tokenConv(x.transpose(1, 2)).transpose(1, 2)


class _Embedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.value_embedding = _Value()
        self.dropout = nn.Dropout(.1)

    def position_embedding(self, x):
        return x.new_zeros(1, x.size(1), 128)

    def forward(self, x):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


class _TestScan(nn.Module):
    """Minimal recurrent core used only to check the port and task gradients."""
    def __init__(self):
        super().__init__()
        self.map = nn.Linear(128, 128)

    def forward(self, x):
        h = torch.zeros_like(x[:, 0])
        out = []
        for v in self.map(x).unbind(1):
            h = .75 * h + v
            out.append(h)
        return torch.stack(out, dim=1)


def core():
    net = nn.Module()
    net.embedding = _Embedding()
    net.seq = _TestScan()
    net.out = nn.Linear(128, 5)
    net.time = nn.Linear(11, 3)
    net.pool = nn.Sequential(nn.Linear(128, 1), nn.Softmax(dim=1))
    net.readout = nn.Linear(128, 3)
    return net


GROUPS = [[0, 1, 2], [1, 2, 4]]  # Overlap on 1,2. Variable 3 only enters the core.


@torch.no_grad()
def test_same_current_features_recall_different_past_partners():
    # Repeat each of the design note's two rows twice to use the actual 4x8 state.
    # At step 2 either A or C supplies the same value. At step 3, for each
    # choice of query, both samples receive exactly the same current features.
    mem = PartnerMemory(3, 2021).double()
    src = torch.tensor([0, 2])
    mem.receiver[1].fill_(1.)
    mem.source[0].copy_(torch.tensor([.4, .4, .1, .1], dtype=torch.double).log())
    mem.source[2].copy_(mem.source[0].flip(0))
    mem.scores.weight.zero_()
    mem.scores.bias.zero_()
    mem.scores.weight[1, 32] = 4.
    mem.value.weight.zero_()
    mem.value.weight[0, 0] = 2.
    mem.output.weight[0, 0] = 1.
    inc = torch.zeros(2, 3, 2, 32, dtype=torch.double)
    inc[0, 1, 0, 0] = inc[1, 1, 1, 0] = .5
    rev = torch.zeros_like(inc)
    features = inc.new_zeros(2, 3, 16)
    valid = inc.new_ones(2, 3)
    for mass, expected in (([.75, .15], [.279, .171]),
                           ([.15, .75], [.171, .279]),
                           ([.45, .45], [.225, .225])):
        rev[:, 2, :, 0] = (inc.new_tensor(mass) / .1).log() / 4.
        out = mem(src, 1, inc, rev, features, valid)
        assert out[:, :2].count_nonzero() == 0
        torch.testing.assert_close(out[:, 2, 0], inc.new_tensor(expected),
                                   atol=1e-12, rtol=1e-12)


def test_scan_and_gradients_match_serial_definition():
    mem = PartnerMemory(4, 2021).double()
    src = torch.tensor([0, 2, 3])
    inc, rev = torch.randn(2, 2, 9, 3, 32, dtype=torch.double)
    fields = torch.randn(2, 9, 16, dtype=torch.double)
    mask = torch.ones(2, 9, dtype=torch.double)
    mask[0, [2, 3, 7]] = 0
    mask[1, 6:] = 0
    with torch.no_grad():
        mem.output.weight.normal_(0, .08)
    actual = mem(src, 1, inc, rev, fields, mask)
    # Reference computes the whole 80-D projection and reads BEFORE updating.
    p = (mem.source[src] * mem.receiver[1]).softmax(-1)
    c = p / p.sum(0)
    state = p.new_zeros(2, 4, 8)
    out = []
    for t in range(9):
        data = torch.cat((inc[:, t], rev[:, t], fields[:, t, None].expand(-1, 3, -1)), -1)
        put, request = mem.scores(data).unbind(-1)
        alpha = F.pad(request, (0, 1)).softmax(-1)[:, :-1]
        q = alpha @ p
        read = torch.einsum("bk,bkd->bd", q, state)
        out.append(mem.output(read) * mask[:, t:t+1])
        weight = c * put.sigmoid()[:, :, None] * mask[:, t, None, None]
        state = (1 - weight.sum(1))[..., None] * state + (
            weight.transpose(1, 2) @ mem.value(inc[:, t]))
    expected = torch.stack(out, 1)
    torch.testing.assert_close(actual, expected, atol=1.e-12, rtol=1.e-10)
    g = torch.randn_like(actual)
    params = tuple(mem.parameters())
    for a, b in zip(torch.autograd.grad(actual, params, g),
                    torch.autograd.grad(expected, params, g)):
        torch.testing.assert_close(a, b, atol=1.e-11, rtol=1.e-9)


def test_first_read_is_empty_and_late_loss_reaches_only_past_writes():
    mem = PartnerMemory(3, 2021)
    p, c = mem.addresses(torch.tensor([0, 2]), 1)
    scores = torch.randn(1, 6, 2, 2, requires_grad=True)
    values = torch.randn(1, 6, 2, 8, requires_grad=True)
    valid = torch.tensor([[1., 1., 0., 1., 1., 1.]])
    h = mem.read_previous(p, c, scores, values, valid)
    assert h[:, [0, 2]].count_nonzero() == 0
    h[0, 4].square().sum().backward()
    assert values.grad[0, [0, 1, 3]].abs().sum(-1).min() > 0
    assert values.grad[0, [2, 4, 5]].count_nonzero() == 0
    assert scores.grad[0, 4, :, 0].count_nonzero() == 0
    assert scores.grad[0, 4, :, 1].abs().sum() > 0
    assert scores.grad[0, :2, :, 0].abs().sum() > 0


def test_91_unchanged_and_only_the_new_read_moves_the_core_input():
    assert relation_memory.CURRENT_STRUCTURE == "S271-91"
    base = core()
    a = relation_memory.RelationMemory(deepcopy(base), GROUPS).eval()
    b = S271102(deepcopy(base), GROUPS).eval()
    x = torch.randn(3, 11, 5)
    valid = torch.ones(3, 11)
    valid[0, -2:] = 0
    adapter = b.graph.edge_input
    assert adapter.ids == (0, 1, 2, 4)
    assert adapter.src_1.tolist() == [0, 2, 3]
    nparam = lambda m: sum(p.numel() for p in m.parameters())
    assert nparam(b) - nparam(a) == 8 * 4 + 1442
    with torch.no_grad():
        # Exercise nontrivial 91 paths, not just the zero graph initialization.
        a.graph.edge_input.sender.normal_(0, .02)
        a.graph.edge_input.levels.gates.normal_(0, .02)
        a.read_pair.weight[:, 128:].normal_(0, .025)
        for key, val in a.named_parameters():
            b.get_parameter(key).copy_(val)
        prev = a.tokens(x, valid)
        assert not torch.equal(prev, a.embedding(x))
        torch.testing.assert_close(b.tokens(x, valid), prev, atol=0, rtol=0)
        torch.testing.assert_close(b(x, valid), a(x, valid), atol=0, rtol=0)
        adapter.memory.output.weight.normal_(0, .1)
        after = b.tokens(x, valid)
        torch.testing.assert_close(a.relation_states(x, valid), b.relation_states(x, valid),
                                   atol=0, rtol=0)
        torch.testing.assert_close(a.direct(x, valid), b.direct(x, valid), atol=0, rtol=0)
        torch.testing.assert_close(after[:, :2], prev[:, :2], atol=0, rtol=0)
        torch.testing.assert_close(after[valid == 0], prev[valid == 0], atol=0, rtol=0)
        assert (after - prev).abs().max() > 1e-5
        assert (b(x, valid) - a(x, valid)).abs().max() > 1e-6
        # A second call must start empty, with no history shared across samples.
        b(x.flip(1), valid)
        torch.testing.assert_close(b.tokens(x, valid), after, atol=0, rtol=0)
        clone = S271102(core(), GROUPS).eval()
        clone.load_state_dict(b.state_dict(), strict=True)
        torch.testing.assert_close(clone.tokens(x, valid), after, atol=0, rtol=0)
        clone.serial_ports = True
        torch.testing.assert_close(clone.tokens(x, valid), after, atol=2e-6, rtol=1e-4)


def test_t24_routes_and_gradient_startup():
    base = core()
    a = relation_memory.T24(deepcopy(base), GROUPS, k=3).eval()
    b = T24(deepcopy(base), GROUPS, k=3).eval()
    x = torch.randn(4, 11, 5)
    mask, other = torch.rand_like(x) < .2, torch.rand_like(x) < .3
    mem = b.net.graph.edge_input.memory
    assert not any(p.requires_grad for p in b.net.native.parameters())
    assert all(p.requires_grad for p in b.net.embedding.parameters())
    total, f, direct, contrast = b.objective(x, mask, other)
    torch.testing.assert_close((total, f, direct, contrast),
                               a.objective(x, mask, other), atol=0, rtol=0)
    assert b(x).shape == (4, 640)
    total.backward()
    assert mem.output.weight.grad.norm() > 0
    assert mem.value.weight.grad.count_nonzero() == 0
    # A deliberate probe, no gradient updates and no optimizer.
    with torch.no_grad():
        mem.output.weight.normal_(0, .1)
    b.zero_grad(set_to_none=True)
    total, f, direct, contrast = b.objective(x, mask, other)
    assert torch.autograd.grad(direct, mem.output.weight, allow_unused=True)[0] is None
    for term in (f, contrast):
        g = torch.autograd.grad(term, mem.output.weight, retain_graph=True)[0]
        assert torch.isfinite(g).all() and g.norm() > 0
    total.backward()
    for p in mem.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    assert all(p.grad is None for p in b.net.native.parameters())
    assert (mem.scores.weight.grad.norm(dim=1) > 0).all()


@pytest.mark.parametrize("task", ["classification", "reconstruction", "forecast"])
def test_shared_task_interface(task):
    net = S271102(core(), GROUPS, task=task)
    x = torch.randn(4, 11, 5)
    target = {"classification": torch.tensor([0, 1, 2, 0]),
              "reconstruction": torch.rand_like(x) < .3,
              "forecast": torch.randn(4, 3, 5)}[task]
    total, formal, direct = net.objective(x, target)
    torch.testing.assert_close(formal, direct, atol=0, rtol=0)
    total.backward()
    assert net.graph.edge_input.memory.output.weight.grad.norm() > 0
    assert net.tokens(x[:, :1]).shape == (4, 1, 128)
