"""Data-free reference checks for both graph branches. PyTorch only, no training."""
import torch
from torch import nn
from torch.nn import functional as F
from relation import Relation, _Scan


class First(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.width, self.mode = 32, "no_feedback"
        self.groups = [{"nodes": g} for g in groups]
        self.slots = list(range(len(groups)))
        ids = sorted(set().union(*groups))
        self.register_buffer("ids", torch.tensor(ids))
        self.register_buffer("incidence", torch.tensor([[i in g for i in ids] for g in groups]).float())
        self.node_weight = nn.Parameter(torch.randn(16, 128) * .1)
        self.fields = nn.Linear(16, 160, bias=False)


def serial(fields, valid, groups, matrices):
    """One timestamp and one receiver at a time. Deliberately no prefix sum."""
    v, k, a, d = fields
    h = torch.zeros_like(v[:, 0])
    r = h.new_zeros(len(h), len(groups), 32)
    out = []
    for t in range(v.size(1)):
        keep, pooled = [], []
        for ids in groups:
            send = h[:, ids]
            keys = k[:, t, ids].tanh()
            for matrix in matrices:
                msgs = []
                for i in range(len(ids)):
                    other = send[:, [j for j in range(len(ids)) if j != i]]
                    if matrix is not None:
                        def unit(z):
                            return z / torch.sqrt(z.square().mean(-1, keepdim=True) + 1.e-5)
                        logits = torch.einsum("bd,ed,bje->bj", unit(keys[:, i]), matrix, unit(other))
                        other = other * (2 * torch.sigmoid(logits / 32**.5))[..., None]
                    msgs.append(other.mean(1) * keys[:, i])
                send = torch.stack(msgs, 1)
            pooled.append(send.mean(1))
            keep.append(d[:, t, ids].mean(1).sigmoid())
        m = valid[:, t, None, None]
        r = r + m * (1 - torch.stack(keep, 1)) * (torch.stack(pooled, 1) - r)
        h = h + m * (1 - a[:, t].sigmoid()) * (v[:, t].tanh() - h)
        out.append(F.layer_norm(r, (32,)) * m)
    return torch.stack(out, 1)


def run(arm):
    torch.manual_seed(2021)
    groups = [[3, 0, 2], [2, 0]]  # shared members, unequal sizes, one uncovered variable
    conv = nn.Conv1d(4, 128, 4, bias=False).double()
    g = Relation(First(groups), groups, arm, score_budget=18).double()
    x = torch.randn(2, 7, 4, dtype=torch.double)
    mask = x.new_ones(2, 7)
    mask[1, -2:] = 0
    mats = [g.edge_map]
    if arm == "deep":
        mats += [g.edge_map2, g.edge_map3]
    with torch.no_grad():
        for mat in mats:
            mat.normal_(0., .07)
    z = g(x, mask, conv)
    f = g.fields1(x, mask, conv)
    r1 = serial(f, mask, [[2, 0, 1], [1, 0]], [None])
    v = f[0].tanh().index_select(2, g.which_member)
    z1 = g.project1(v * r1[:, :, g.which_group])
    second_fields = g.fields2(z1).chunk(4, -1)
    r2 = serial(second_fields, mask, [[0, 1, 2], [3, 4]], mats)
    z2 = g.project2((v if arm == "raw" else z1) * r2[:, :, g.which_group])
    expected = torch.cat((z1, z2), -1)
    torch.testing.assert_close(z, expected, rtol=1.e-9, atol=1.e-10)
    assert z.shape == (2, 7, 5, 64) and not z[1, -2:].count_nonzero()
    assert not z[:, :2, :, 32:].count_nonzero()
    params = [conv.weight, *g.parameters()]
    probe = torch.randn_like(z)
    a = torch.autograd.grad(z, params, probe)
    b = torch.autograd.grad(expected, params, probe)
    for da, db in zip(a, b):
        torch.testing.assert_close(da, db, atol=2.e-8, rtol=2.e-8)
        assert torch.isfinite(da).all() and da.norm() > 0
    with torch.no_grad():
        g.score_budget = 1_000_000
        torch.testing.assert_close(g(x, mask, conv), z)
        changed = x.clone()
        changed[:, 4:] *= -1
        torch.testing.assert_close(g(changed, mask, conv)[:, :4], z[:, :4])
        varied = [v.clone() for v in second_fields]
        varied[0][:, :, :3] += 1
        altered = g.layer(varied, mask, second=True)
        torch.testing.assert_close(altered[:, :, 1], r2[:, :, 1])
    print(arm, "OK | output", float((z - expected).detach().abs().max()),
          "| gradient", max(float((u - v).abs().max()) for u, v in zip(a, b)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for n in (1, 5, 8):
        pair = tuple(torch.rand(1, n, 2, dtype=torch.double, requires_grad=True) for _ in range(2))
        assert torch.autograd.gradcheck(_Scan.apply, pair)
    for variant in ("raw", "deep", "gnn"):
        run(variant)
