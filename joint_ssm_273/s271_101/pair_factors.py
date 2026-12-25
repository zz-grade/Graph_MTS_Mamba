"""Algebra check for two raw 271 edge snapshots. No datasets or fitting.

Run with Python + PyTorch: python -B s271_101/pair_factors.py
Inputs have shape (..., members), e.g. (batch, channels, members).
Output sums follow the seven ordered endpoint roles in README.md. No division by edge count.
"""
import json
from itertools import permutations

import torch


DTYPE = torch.float64
TOL = 1e-10


def compressed(a, b, c, d):
    """X_ij = a_i b_j, Y_ij = c_i d_j, diagonal excluded in both."""
    def total(x):
        return x.sum(dim=-1, keepdim=True)

    def dot(x, y):
        return (x * y).sum(dim=-1)

    ox, ix = a * (total(b) - b), b * (total(a) - a)
    oy, iy = c * (total(d) - d), d * (total(c) - c)
    diag = (a * b * c * d).sum(dim=-1)
    same = dot(a, c) * dot(b, d) - diag
    reverse = dot(b, c) * dot(a, d) - diag
    shared = [same, reverse, dot(ox, oy) - same, dot(ix, iy) - same,
              dot(ix, oy) - reverse, dot(ox, iy) - reverse]
    disjoint = ox.sum(-1) * oy.sum(-1) - sum(shared)
    return torch.stack([*shared, disjoint], -1)


def explicit(a, b, c, d):
    """Reference only. Enumerate old and present directed edges independently."""
    s, t = torch.tensor(list(permutations(range(a.shape[-1]), 2))).T
    x = a[..., s] * b[..., t]
    y = c[..., s] * d[..., t]
    i, j = s[:, None], t[:, None]
    u, v = s[None, :], t[None, :]
    masks = torch.stack([
        (i == u) & (j == v), (i == v) & (j == u),
        (i == u) & (j != v), (j == v) & (i != u),
        (i == v) & (j != u), (j == u) & (i != v),
        (i != u) & (i != v) & (j != u) & (j != v),
    ])
    if not torch.all(masks.sum(0) == 1):
        raise AssertionError("roles must partition pairs of directed edges")
    products = y.unsqueeze(-1) * x.unsqueeze(-2)
    return (products.unsqueeze(-3) * masks).sum((-1, -2))


def gap(x, y, what):
    err = float((x - y).detach().abs().max())
    if not err < TOL:
        raise AssertionError((what, err))
    return err


def verify(n, rng):
    terms = tuple(torch.randn(2, 3, n, generator=rng, dtype=DTYPE,
                              requires_grad=True) for _ in range(4))
    coef = torch.randn(3, 7, generator=rng, dtype=DTYPE, requires_grad=True)
    full, fast = explicit(*terms), compressed(*terms)
    loss_signal = torch.randn(2, 3, generator=rng, dtype=DTYPE)
    forward = gap(full, fast, "seven pair sums")
    derivative = 0.
    # Each read separately and a shared learned linear combination of all seven.
    for w in [*torch.eye(7, dtype=DTYPE), coef]:
        def grad(z):
            var = (*terms, coef) if w is coef else terms
            return torch.autograd.grad(((z * w).sum(-1) * loss_signal).sum(),
                                       var, retain_graph=True)
        for u, v in zip(grad(full), grad(fast)):
            derivative = max(derivative, gap(u, v, "read gradients"))
    perm = torch.randperm(n, generator=rng)
    renaming = gap(fast, compressed(*(x[..., perm] for x in terms)), "relabel")
    return dict(n=n, max_forward_error=forward, max_grad_error=derivative,
                max_relabel_error=renaming)


def examples():
    # Direct examples with one old and one current active pair. A,B,C,D = 0,1,2,3.
    u = torch.eye(4, dtype=DTYPE)
    ab, ba, cb, bc, ad, cd = [(u[i], u[j]) for i, j in
                               [(0, 1), (1, 0), (2, 1), (1, 2), (0, 3), (2, 3)]]
    reads = [compressed(*x, *y) for x, y in
             [(ab, ba), (cb, bc), (cb, ba), (ba, cb)]]
    gap(torch.stack(reads), torch.eye(7, dtype=DTYPE)[[1, 1, 4, 5]], "roles")
    # Two earlier records have identical factor means, but different partners.
    histories = [(ab, cd), (ad, cb)]
    kept, merged = [], []
    for history in histories:
        kept.append(torch.stack([compressed(*old, *ba) for old in history]).mean(0))
        means = [torch.stack(z).mean(0) for z in zip(*history)]
        merged.append(compressed(*means, *ba))
    gap(merged[0], merged[1], "both means forget the assignment")
    gap(torch.stack(kept)[:, 1], torch.tensor([.5, 0.], dtype=DTYPE), "time pairing")
    gap(torch.stack(merged)[:, 1], torch.full((2,), .25, dtype=DTYPE), "false pair")
    # Same factors as the 91 high-path witness at steps 5 and 6 in pair_role.py.
    a = torch.zeros(2, 6, dtype=DTYPE)
    a[:, [3, 4]] = torch.tensor([[.2, -.2], [-.2, .2]], dtype=DTYPE)
    b, c, d = (torch.zeros_like(a) for _ in range(3))
    b[:, 0], b[:, 2] = .4, -.4
    c[:, 0], d[:, 3] = .2, .4
    check = compressed(a, b, c, d)
    gap(check, explicit(a, b, c, d), "signed block")
    gap(check[:, 1], torch.tensor([.0064, -.0064], dtype=DTYPE), "role reversal")
    return dict(two_step_role_sums=torch.stack(reads).tolist(),
                reverse_after_comparing_each_record=torch.stack(kept)[:, 1].tolist(),
                reverse_after_averaging_factors=torch.stack(merged)[:, 1].tolist(),
                signed_reverse_sum=check[:, 1].tolist())


if __name__ == "__main__":
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(2021)
    rows = [verify(n, gen) for n in (2, 3, 4, 6, 9)]
    print(json.dumps(dict(verification=rows, examples=examples()), indent=2,
                     allow_nan=False))
