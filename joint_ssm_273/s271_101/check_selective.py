"""CPU / artificial factors only. Run python -B s271_101/check_selective.py."""
import json
import math
from itertools import permutations

import torch

from pair_factors import compressed
from selective_read import SelectiveRead, roles, select


def gap(u, v):
    torch.testing.assert_close(u, v, atol=1e-10, rtol=0)
    return float((u - v).detach().abs().max())


def explicit(a, b, c, d):
    n = a.shape[-1]
    results = a.new_zeros(*a.shape[:-2], n, 14, a.shape[-2])
    edges = list(permutations(range(n), 2))
    for i, j in edges:
        for u, v in edges:
            if (i, j) == (u, v):
                r = 0
            elif (i, j) == (v, u):
                r = 1
            elif i == u:
                r = 2
            elif j == v:
                r = 3
            elif j == u:
                r = 4
            elif i == v:
                r = 5
            else:
                r = 6
            value = a[..., i] * b[..., j] * c[..., u] * d[..., v]
            results[..., i, r, :] += value
            results[..., j, r + 7, :] += value
    return results


def identities(n):
    x = [torch.randn(2, 3, n, requires_grad=True) for _ in range(4)]
    reference = explicit(*x)
    fast = roles(*x)
    w = torch.randn_like(fast)
    def grad(z):
        return torch.autograd.grad((z * w).sum(), x)
    recovered = compressed(*x).transpose(-2, -1)
    merge = max(gap(fast[..., start:start + 7, :].sum(-3), recovered)
                for start in (0, 7))
    return dict(n=n, forward=gap(fast, reference), group=merge,
                grad=max(gap(u, v) for u, v in zip(grad(fast), grad(reference))))


def train_path():
    p, k = [torch.randn(2, 7, 4, 3, requires_grad=True) for _ in range(2)]
    valid = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 0, 1, 1, 0]]).bool()
    model = SelectiveRead(3, 5)
    first = model(p, k, valid)
    gap(first, torch.zeros_like(first))
    upstream = torch.randn_like(first)
    # Simulated upstream derivative, no fitted parameters, optimizer or dataset.
    g0 = torch.autograd.grad((first * upstream).sum(), [model.project.weight,
                             model.decisions.weight, model.compare.weight, model.lag])
    assert g0[0].norm() > 0 and all(x.norm() == 0 for x in g0[1:])
    with torch.no_grad():
        model.project.weight.normal_()
        model.lag.normal_()
    output, aux = model(p, k, valid, details=True)
    z, scores, d, mask, h, alpha = aux
    grads = torch.autograd.grad((output * upstream).sum(), [scores, d, h, p, k,
                                model.compare.weight, model.decisions.weight, model.lag])
    dr, dd, dh, dp, dk, dc, dw, dl = grads
    ref_dr = alpha * ((z - h[:, None]) * dh[:, None]).sum(-1)
    ref_dd = torch.zeros_like(d)
    for u in range(d.shape[2]):
        ref_dd[:, :, u] = -ref_dr[:, :, u+1:].sum(2)
    ref_dd = ref_dd.masked_fill(~mask, 0)
    assert all(x.norm() > 0 for x in (dc, dw[0], dw[1], dp[:, 1], dk[:, 1], dl))
    assert dd[:, :, -1].abs().max() == 0 and dd.norm() > 0
    assert not alpha.masked_select(~mask).any()
    with torch.no_grad():
        new = p.clone()
        new[:, 4:] += 5
        causality = gap(model(new, k, valid)[:, :4], output[:, :4])
        pads = gap(model(p.masked_fill(~valid[..., None, None], 8.),
                         k.masked_fill(~valid[..., None, None], -9.), valid), output)
        order = [2, 3, 1, 0]
        rename = gap(model(p[:, :, order], k[:, :, order], valid), output)
        empty = model(p, k, torch.zeros_like(valid))
        assert not empty.any() and not output[:, 0].any() and not output[~valid].any()
        assert not model(p[:, :1], k[:, :1], valid[:, :1]).any()
    return dict(init_output_max=float(first.detach().abs().max()),
                init_projection_grad_norm=float(g0[0].norm()),
                init_internal_grad_norm=0., read_grad_gap=gap(dr, ref_dr),
                later_penalty_grad_gap=gap(dd, ref_dd), last_penalty_grad=0.,
                nonzero_projection_both_heads_receive_grad=True,
                renamed_gap=rename, future_gap=causality, padding_gap=pads)


@torch.no_grad()
def two_pairs():
    # Two channels allow A->B and C->D to be active simultaneously without cross terms.
    # Warm-up, two pairs, return to A, both return. No data or fitted weights.
    p = torch.zeros(1, 4, 4, 2)
    k = torch.zeros_like(p)
    def pair(t, i, j, ch):
        p[0, t, i, ch] = k[0, t, j, ch] = .5
    pair(1, 0, 1, 0)
    pair(1, 2, 3, 1)
    pair(2, 1, 0, 0)
    pair(3, 1, 0, 0)
    pair(3, 3, 2, 1)
    valid = torch.ones(1, 4, dtype=torch.bool)
    model = SelectiveRead(2, 1)
    # Existence example. These values are used only for this test, never as a prior.
    model.compare.weight.zero_()
    model.compare.weight.view(14, 2)[7 + 1] = 48.
    model.decisions.weight.zero_()
    model.decisions.weight[1] = math.log(2) * (1 + math.exp(-1))
    model.project.weight.fill_(1)
    y, (z, r, d, allowed, by_member, a) = model(p, k, valid, details=True)
    h0, a0 = select(z, r, torch.zeros_like(d), allowed)
    original = model.project(h0.mean(-2))
    gap(y[:, :3], original[:, :3])
    gap(a[0, 1, 3, [1, 3]], torch.tensor([1/7, 1/4]))
    gap(a0[0, 1, 3, [1, 3]], torch.tensor([1/4, 1/4]))
    assert (y[:, 3] - original[:, 3]).abs().min() > 0
    other = k.clone()
    other[:, 1] = k[:, 1, [0, 3, 2, 1]]
    swapped, trace = model(p, other, valid, details=True)
    assert trace[2][0, 1, 2, 1] == 0 and y[0, 2, 0] != swapped[0, 2, 0]
    # Fix the old and final factors and vary only who returned in the middle.
    # At the last step only B returns. Up to that point group outputs agree.
    pp, kk = p.repeat(2, 1, 1, 1), k.repeat(2, 1, 1, 1)
    pp[:, 3, 3, 1] = kk[:, 3, 2, 1] = 0.
    pp[1, 2], kk[1, 2] = 0., 0.
    pp[1, 2, 3, 1] = kk[1, 2, 2, 1] = .5
    two, (v2, r2, d2, mask2, _, a2) = model(pp, kk, valid.expand(2, -1), details=True)
    gap(two[0, :3], two[1, :3])
    gap(v2[0, 1, 3], v2[1, 1, 3])
    assert two[0, 3, 0] != two[1, 3, 0]
    common = d2.mean(-1, keepdim=True).expand_as(d2)
    tied = model.project(select(v2, r2, common, mask2)[0].mean(-2))
    gap(tied[0], tied[1])
    odds = a2[:, 1, 3] / (1 - a2[:, :, 3].sum(1))
    gap(odds[:, [1, 3]], torch.tensor([[.5, 1.], [1., .5]]))
    return dict(before_penalty_change=gap(y[:, :3], original[:, :3]),
                changed_middle_final_increment=two[:, 3, 0].tolist(),
                shared_penalty_final_increment=tied[:, 3, 0].tolist(),
                old_B_D_odds_against_null=odds[:, [1, 3]].tolist(),
                B_D_next_read_without_suppression=a0[0, 1, 3, [1, 3]].tolist(),
                B_D_next_read_with_suppression=a[0, 1, 3, [1, 3]].tolist(),
                following_group_increment=[float(original[0, 3, 0]), float(y[0, 3, 0])],
                current_group_increment_original_then_swapped=[float(y[0, 2, 0]),
                                                               float(swapped[0, 2, 0])])


def blocks():
    p, k = [torch.randn(3, 7, 4, 3, requires_grad=True) for _ in range(2)]
    valid = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 0, 1, 1, 0], [0] * 7]).bool()
    model = SelectiveRead(3, 5)
    with torch.no_grad():
        model.project.weight.normal_()
        model.decisions.weight.normal_(std=4.)
        model.lag.normal_()
    target = model(p, k, valid)
    dx = torch.randn_like(target)
    def derivative(result):
        return torch.autograd.grad((dx * result).sum(), (p, k, *model.parameters()))
    ref = derivative(target)
    rows = []
    for b in (1, 3, 10):
        out = model.blocked(p, k, valid, b)
        grads = derivative(out)
        with torch.no_grad():
            x = model.blocked(p, k, valid, b)
        rows.append(dict(block=b, output=max(gap(target, out), gap(target, x)),
                         gradients=max(gap(j, g) for j, g in zip(ref, grads))))
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(2021)
    print(json.dumps(dict(scope="synthetic CPU float64, no training or checkpoints",
                          sizes=[identities(n) for n in (2, 3, 4, 6)],
                          derivatives=train_path(), example=two_pairs(), blocks=blocks()),
                     indent=2, allow_nan=False))
