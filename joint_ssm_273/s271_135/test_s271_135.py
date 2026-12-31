"""CPU checks for learned receiver degrees. No optimizer or UEA data."""
import pytest
import torch

from .block import S271135, degree_choice
if "." in __package__:
    from ..s271_134 import S271134
    from ..s271_106.test_s271_102 import core, reproducible  # noqa: F401
    from ..s271_134.test_s271_134 import probe
else:
    from s271_134 import S271134
    from s271_106.test_s271_102 import core, reproducible  # noqa: F401
    from s271_134.test_s271_134 import probe


def model():
    v = torch.tensor([-.8, .7, .3, -.5, .1])
    return S271135(core(), torch.outer(v, v).fill_diagonal_(1.)).double().eval()


def test_receiver_specific_degree_and_both_surrogate_gradients():
    score = torch.randn(1, 3, 5, 5, dtype=torch.double)
    score.diagonal(dim1=-2, dim2=-1).fill_(-torch.inf)
    score.requires_grad_()
    d = torch.tensor([[[4, 4, 4, 4, 4], [0, 1, 2, 3, 4], [3, 2, 1, 4, 0]]])
    logits = torch.nn.functional.one_hot(d, 5).double().requires_grad_()
    active = torch.tensor([[False, True, True]])
    sel = degree_choice(score, logits, active)
    desired = d * active[..., None]
    assert torch.equal(sel.degree, desired)
    assert torch.equal((sel.weights > 0).sum(-1), desired)
    assert torch.equal(sel.unused.bool(), desired == 0)
    assert not sel.weights.diagonal(dim1=-2, dim2=-1).count_nonzero()

    # Independent small reference: enumerate all choices including zero.
    candidates = [torch.zeros_like(score)]
    for k in range(1, 5):
        value, index = score.detach().topk(k, dim=-1)
        candidates.append(torch.zeros_like(score).scatter(-1, index, value.softmax(-1)))
    weights = torch.stack(candidates, -2)
    chosen = torch.nn.functional.one_hot(desired, 5).double()
    torch.testing.assert_close(sel.weights, (weights * chosen[..., None]).sum(-2))
    mix = (logits.softmax(-1)[..., None] * weights).sum(-2)
    signal = torch.randn_like(score)
    ref = ((mix + score.softmax(-1)) * signal * active[..., None, None]).sum()
    expected = torch.autograd.grad(ref, (logits, score))
    actual = torch.autograd.grad((sel.weights * signal).sum(), (logits, score))
    for g, target in zip(actual, expected):
        torch.testing.assert_close(g, target, atol=1e-12, rtol=1e-11)
        assert not g[:, 0].count_nonzero()
        assert g[0, 1, 0].abs().sum() > 0  # eligible receiver chose zero


def test_degree_inputs_and_train_eval_selection_agree():
    router = model().router
    assert not hasattr(router, "null")
    current = torch.randn(2, 7, 5, 32, dtype=torch.double)
    past = torch.randn_like(current)
    valid = torch.ones(2, 7, dtype=torch.bool)
    valid[0, :2] = False
    valid[:, 4] = False
    incoming = torch.stack([
        (current[:, :, i:i+1] * past[:, :, torch.arange(5) != i]).mean(2)
        for i in range(5)
    ], 2)
    expected = router.degree_net(torch.cat((current, incoming), dim=-1))
    train = router.train()(past, current, valid)
    with torch.no_grad():
        test = router.eval()(past, current, valid)
    torch.testing.assert_close(train.degree_logits, expected)
    allowed = valid & (valid.long().cumsum(1) > 1)
    assert torch.equal(train.degree, expected.argmax(-1) * allowed[..., None])
    assert torch.equal(train.weights, test.weights)
    assert torch.equal(train.degree, test.degree)


def test_graph_prefix_and_hold_at_empty_step():
    net = model()
    probe(net)
    x = torch.randn(2, 11, 5, dtype=torch.double)
    valid = torch.ones(2, 11, dtype=torch.bool)
    valid[:, 5] = False
    with torch.no_grad():
        net.router.degree_net[-1].bias[3] = 100
    sel, paths = net.inspect_graph(x, valid)
    assert not sel.degree[:, [0, 5]].count_nonzero()
    assert (sel.degree[:, 1:5] == 3).all()
    for state in (paths.partner_state, paths.group_state):
        assert state[:, 4].abs().max() > 0
        torch.testing.assert_close(state[:, 4], state[:, 5])
    for message in (paths.current, paths.recall, paths.high):
        assert not message[:, 5].count_nonzero()
    future = x.clone()
    future[:, 7:] += 100
    again, altered = net.inspect_graph(future, valid)
    for a, b in zip((*sel, *paths), (*again, *altered)):
        torch.testing.assert_close(a[:, :7], b[:, :7])
    with torch.no_grad():
        net.router.degree_net[-1].bias[0] = 200
    assert not net.inspect_graph(x)[0].degree.count_nonzero()
    torch.testing.assert_close(net(x), net.direct(x), atol=0, rtol=0)


def test_classification_credit_and_restore(tmp_path):
    net = model()
    x = torch.randn(3, 11, 5, dtype=torch.double)
    y = torch.tensor([0, 1, 2])
    torch.testing.assert_close(net(x), net.direct(x), atol=0, rtol=0)
    net.objective(x, y)[0].backward()
    assert net.read_pair.weight.grad.norm() > 0
    for p in net.router.degree_net.parameters():
        assert p.grad is not None and not p.grad.count_nonzero()
    net.zero_grad(set_to_none=True)
    probe(net)
    net.objective(x, y)[0].backward()
    for p in (*net.router.degree_net.parameters(), net.router.query.weight,
              net.router.key.weight, net.router.prior_scale):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
    path = tmp_path / "model.pt"
    torch.save(net.state_dict(), path)
    restored = S271135(core(), torch.eye(5)).double().eval()
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    torch.testing.assert_close(restored(x), net(x), atol=0, rtol=0)
    old = S271134(core(), torch.eye(5), task="classification")
    with pytest.raises(ValueError):
        restored.load_state_dict(old.state_dict(), strict=False)
