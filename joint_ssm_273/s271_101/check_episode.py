"""Synthetic CPU checks only. Run python -B s271_101/check_episode.py"""
import json
import torch

from episode_read import EpisodeIncrement, extend, observed
from selective_read import roles


def gap(a, b):
    torch.testing.assert_close(a, b, rtol=0., atol=2e-12)
    return (a - b).detach().abs().max().item()


def same_input(p, k):
    """All 14 per-member coordinates, all valid old/new pairs, before any weights."""
    a, b = p.transpose(-2, -1), k.transpose(-2, -1)
    z = roles(a[:, :, None], b[:, :, None], a[:, None], b[:, None])
    paired = z[:, torch.ones(p.size(1), p.size(1), dtype=torch.bool).triu(1)]
    return gap(paired[0], paired[1])


def forget_pair(m):
    """Keep every row sum and column sum, remove their interaction. Diagnostic only."""
    v = m.mean((2, 3), keepdim=True)
    result = m.mean(2, keepdim=True) + m.mean(3, keepdim=True) - v
    for i in [2, 3]:
        gap(m.sum(i), result.sum(i))
    return result


def witness():
    # Each letter here denotes a block of members with balanced signed features.
    # Index 0 is warmup, 1..3 complete one experience, 4 supplies an identical cue.
    p = torch.zeros(2, 5, 8, 1)
    k = torch.zeros_like(p)
    a = torch.tensor([.5, -.5])
    b = torch.tensor([.5, .5, -.5, -.5])
    p[:, 1, :2, 0], k[:, 1, 2:6, 0] = a, b
    p[0, 2, 2:6, 0], p[1, 2, 2:6, 0] = b, b[[0, 2, 1, 3]]
    k[:, 2, 6:, 0] = a
    p[:, 3, 6:, 0], k[:, 3, :2, 0] = a, a
    p[:, 4, 0] = k[:, 4, 1] = .5
    valid = torch.ones(2, 5, dtype=torch.bool)
    e = observed(p, k)
    for i in (2, 3):
        gap(e[0].sort(i-1).values, e[1].sort(i-1).values)
    model = EpisodeIncrement(1, 4)
    # An existence proof. Unit linear maps and equal episodic weights in this
    # example only. The actual operator uses independently trainable maps.
    with torch.no_grad():
        model.base.project.weight.fill_(1.)
        for w, r, project in zip(model.combine, model.reader, model.out):
            w.weight.fill_(1.)
            r.left.weight.copy_(torch.tensor([[1., 0.]]))
            r.right.weight.copy_(torch.tensor([[0., 1.]]))
            r.scores.weight.zero_()
            project.weight.fill_(1.)
    base = model.base(p, k, valid)
    gap(base[0], base[1])
    both, tr = model(p, k, valid, details=True)
    gap(both[0, :4], both[1, :4])
    gap(tr[2]["summary"][:, 4], torch.zeros_like(tr[2]["summary"][:, 4]))
    full = tr[3]["summary"][:, 4, 0]
    assert full[0].abs() > 1e-10 and full[1].abs() < 1e-15
    assert (both[0, 4] - both[1, 4]).abs().max() > 1e-10
    incoming = tr[3]["record"]
    index = torch.arange(p.size(1))
    allowed = ((index[:, None] < index[None, :]) & (index[:, None] >= 2))[None, :, :, None]
    cue = torch.cat([p, k], -1)
    erased = forget_pair(incoming)
    read = model.reader[1]
    separated, _ = read(erased, cue, allowed)
    gap(separated[0, 4], separated[1, 4])
    # One fixed memory, only change the query. A different starting member flips
    # the sign. No regeneration of any past evidence or re-fitting is involved.
    other = cue.clone()
    other[:, 4, [0, 1]] = cue[:, 4, [1, 0]]
    other[:, 4, :, 1] = cue[:, 4, :, 1]
    query, _ = read(incoming, other, allowed)
    gap(query[:, 4, 0], -full)
    # With equal past weights this one signed example can be computed by hand.
    # Verify attenuation without touching the model's projections.
    gap(full, torch.tensor([-1. / (3528 * 768), 0.]))
    scaled = {}
    for label, hist, qry in [('history', .5, 1.), ('cue', 1., .5), ('both', .5, .5)]:
        factor = torch.tensor([hist]*4 + [qry])[None, :, None, None]
        _, probe = model(factor * p, factor * k, valid, details=True)
        values = probe[3]["summary"][:, 4, 0]
        measured = (values[0] - values[1]) / (full[0] - full[1])
        gap(measured, torch.tensor(hist**6 * qry**2))
        scaled[label] = measured.item()
    return dict(old_input_max_gap=same_input(p, k), base_gap=gap(base[0], base[1]),
                all_outputs_before_cue_gap=gap(both[0, :4], both[1, :4]),
                two_step_record_peak=tr[2]["record"][:, 2].abs().amax((1,2,3)).tolist(),
                three_step_record_peak=incoming[:, 3].abs().amax((1,2,3)).tolist(),
                two_step_read=tr[2]["summary"][:, 4, 0].tolist(),
                three_step_read=full.tolist(),
                three_step_read_if_only_margins=separated[:, 4, 0].tolist(),
                same_record_different_query=query[:, 4, 0].tolist(),
                ratio_after_halving_factors=scaled)


def verify_extend():
    p, k = [torch.randn(2, 4, 3, 2, requires_grad=True) for _ in range(2)]
    h = torch.randn(2, 4, 3, 3, 2, requires_grad=True)
    w = torch.nn.Linear(2, 2, bias=False)
    alpha = torch.randn(2, 4, 4, 3, requires_grad=True)
    edges = observed(p, k)
    full = torch.einsum("bsijh,bstj,btjcd,dh->bticd", h, alpha, edges, w.weight) / 2
    fast = extend(h, alpha, p, k, w)
    v = torch.randn_like(fast)
    def derivative(z):
        return torch.autograd.grad((z * v).sum(), (p, k, h, alpha, w.weight))
    return dict(forward=gap(full, fast),
                grad=max(gap(a, b) for a,b in zip(derivative(full), derivative(fast))))


def check_paths():
    model = EpisodeIncrement(3, 4)
    p, k = [torch.randn(2, 8, 4, 3, requires_grad=True) for _ in range(2)]
    valid = torch.tensor([[1,1,1,1,1,1,1,1],[0,1,1,0,1,1,1,0]]).bool()
    # The first step must match an existing (nonzero-output) 100 exactly.
    with torch.no_grad():
        model.base.project.weight.normal_()
    actual = model(p, k, valid)
    same = gap(actual, model.base(p, k, valid))
    seed = torch.randn_like(actual)
    gs = torch.autograd.grad((seed * actual).sum(), (model.out[0].weight, model.out[1].weight,
                                                    model.combine[0].weight, model.combine[1].weight))
    assert gs[0].norm() > 0 and gs[1].norm() > 0
    assert not gs[2].any() and not gs[3].any()
    with torch.no_grad():
        for projection in model.out:
            projection.weight.normal_()
    y, tr = model(p, k, valid, details=True)
    assert not y[~valid].any()
    # Hold earlier outputs and the old records fixed when only the future changes.
    p2 = p.detach().clone()
    p2[:, 5:] += 1.
    k2 = k.detach().clone()
    k2[:, 5:] -= 1.
    y2, tr2 = model(p2, k2, valid, details=True)
    future = gap(y[:, :5], y2[:, :5])
    for j in (2, 3):
        future = max(future, gap(tr[j]["record"][:, :5], tr2[j]["record"][:, :5]))
        w = tr[j]["weights"]
        assert not w[:, torch.ones(8, 8, dtype=torch.bool).tril()].any()
        assert not w[~valid].any()
        assert not w.transpose(1, 2)[~valid].any()
    pad = gap(y, model(p.masked_fill(~valid[...,None,None], 30.),
                       k.masked_fill(~valid[...,None,None], -60.), valid))
    assert not model(p, k, torch.zeros_like(valid)).any()
    order = [3, 2, 0, 1]
    new, nt = model(p[:, :, order], k[:, :, order], valid, details=True)
    rename = gap(new, y)
    for j in (2, 3):
        rename = max(rename, gap(tr[j]["record"][:, :, order][:, :, :, order], nt[j]["record"]))
    # Only a later read of the three-step record receives upstream feedback.
    loss = (model.out[1](tr[3]["summary"][0, -1]) * seed[0, -1]).sum()
    params = (p, k, *[tr[j]["record"] for j in (2, 3)],
              *[m.weight for m in model.combine], model.base.decisions.weight,
              *[m.scores.weight for m in model.reader])
    back = torch.autograd.grad(loss, params)
    assert all(torch.isfinite(z).all() and z.norm() > 0 for z in back)
    assert back[0][0, 0].norm() > 0 and back[1][0, 0].norm() > 0
    assert all((z.norm(dim=1) > 0).all() for z in back[-3:])
    return dict(initial_gap=same, projection_grad_positive=True, initial_combine_grad_zero=True,
                later_read_reaches_both_compositions_and_all_decisions=True,
                future_gap=future, padding_gap=pad, rename_gap=rename)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(2021)
    print(json.dumps(dict(scope="CPU synthetic float64; no training, datasets, or checkpoints",
                          example=witness(), contraction=verify_extend(),
                          paths=check_paths()), allow_nan=False, indent=2))
