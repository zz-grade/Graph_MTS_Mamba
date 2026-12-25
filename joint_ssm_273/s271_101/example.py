"""CPU interface test. Run python -B -m s271_101.example inside joint_ssm_273."""
import torch

from . import S271101, attach_episodes

if "." in __package__:
    from ..s271_91 import S27191, T24
    from ..s271_91.example import make_core
else:
    from s271_91 import S27191, T24
    from s271_91.example import make_core


def equal(a, b):
    torch.testing.assert_close(a, b, atol=0., rtol=0.)


def check():
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    groups = [[0, 1, 2], [4, 2, 1], [0, 4]]
    x = torch.randn(3, 9, 5, dtype=torch.float64)
    valid = torch.ones(3, 9, dtype=torch.bool)
    valid[0, -2:] = False
    ref = S27191(make_core(), groups).double().eval()
    # Expose the high path before comparison so that a zero writeback cannot hide a bug.
    with torch.no_grad():
        ref.read_pair.weight[:, 128:].normal_(0., .02)
        ref.graph.edge_input.sender.normal_(0., .02)
    net = S271101(make_core(), groups).double().eval()
    missing, unexpected = net.load_state_dict(ref.state_dict(), strict=False)
    assert not unexpected and set(missing) == {
        name for name, _ in net.named_parameters() if name.startswith("graph.edge_input.episode.")
    }
    adapter = net.graph.edge_input
    extra = adapter.episode
    assert extra.members_1.tolist() == [1, 2, 3]  # compact indices for variables 1, 2, 4
    with torch.no_grad():
        initial = ref(x, valid)
        equal(net.relation_states(x, valid), ref.relation_states(x, valid))
        equal(net.tokens(x, valid), ref.tokens(x, valid))
        equal(net(x, valid), initial)
        for projection in extra.read.out:
            projection.weight.normal_(0., .03)
        # Base projection is still zero. Only the two new levels can change the result.
        _, q, key = adapter.states(net.graph, x, valid, net.embedding.value_embedding.tokenConv)
        actual = extra(q, key, valid)
        assert actual.shape == (3, 9, 3, 32) and not actual[~valid].count_nonzero()
        for i, group in enumerate(groups):
            ids = [adapter.ids.index(j) for j in sorted(group)]
            equal(actual[:, :, i], extra.read(q[:, :, ids], key[:, :, ids], valid))
        assert not torch.equal(initial, net(x, valid))
    y = net(x, valid)
    loss = torch.nn.functional.cross_entropy(y, torch.tensor([0, 1, 2]))
    loss.backward()
    for projection in (*extra.read.out, *extra.read.combine):
        grad = projection.weight.grad
        assert grad is not None and grad.isfinite().all() and grad.norm() > 0
    copy = S271101(make_core(), groups).double().eval()
    copy.load_state_dict(net.state_dict(), strict=True)
    equal(y, copy(x, valid))
    net.serial_ports = not net.serial_ports
    torch.testing.assert_close(y, net(x, valid), rtol=1e-9, atol=1e-10)
    try:
        attach_episodes(net)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate installation should fail")
    t24 = T24(make_core(), groups, k=3).eval()
    attach_episodes(t24.net)
    a, b = torch.rand_like(x) < .25, torch.rand_like(x) < .25
    loss, with_graph, direct, _ = t24.objective(x.float(), a, b)
    equal(with_graph, direct)
    loss.backward()
    assert loss.isfinite() and t24(x.float()).shape == (3, 640)
    assert all(p.grad is None for p in t24.net.native.parameters())
    assert all(p.weight.grad.norm() > 0 for p in t24.net.graph.edge_input.episode.read.out)
    print("271-101 OK: 91 parity, overlapping groups, task gradient, reload, ports, T24")


if __name__ == "__main__":
    check()
