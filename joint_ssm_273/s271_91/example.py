"""CPU sanity check from joint_ssm_273: python -m s271_91.example"""
import torch
from torch import nn

from . import S27191, T24


class Value(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.tokenConv = nn.Conv1d(channels, 128, 3, padding="same",
                                   padding_mode="replicate", bias=False)

    def forward(self, x):
        return self.tokenConv(x.transpose(1, 2)).transpose(1, 2)


class Embedding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.value_embedding = Value(channels)
        self.dropout = nn.Dropout(.1)

    def position_embedding(self, x):
        return x.new_zeros(1, x.size(1), 128)

    def forward(self, x):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


def make_core(channels=5):
    """Small interface fixture, independent of the CUDA backbone dependencies."""
    core = nn.Module()
    core.embedding = Embedding(channels)
    core.seq = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU())
    core.out = nn.Linear(128, channels)
    core.pool = nn.Sequential(nn.Linear(128, 1), nn.Softmax(dim=1))
    core.readout = nn.Linear(128, 3)
    return core


def check():
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    groups = [[0, 1, 2], [1, 2, 4]]  # overlapping pair, uncovered member 3
    x = torch.randn(4, 12, 5)
    core = make_core()
    model = T24(core, groups, k=3)
    net = model.net
    edge = net.graph.edge_input
    gates = edge.levels.gates
    assert edge.sender.shape == (4, 128, 32) and gates.shape == (2, 257)
    assert edge.src_1.tolist() == [0, 2, 3]  # compact IDs for variables 0, 2, 4
    assert net.native.seq is core.seq and net.native.out is core.out
    assert not any(p.requires_grad for p in net.native.parameters())
    assert all(p.requires_grad for p in net.embedding.parameters())
    assert not net.native.training and net.embedding.training
    m = torch.rand_like(x) < .25
    n = torch.rand_like(x) < .25
    loss, f, d, _ = model.objective(x, m, n)
    torch.testing.assert_close(f, d, atol=0., rtol=0.)
    loss.backward()
    assert edge.sender.grad.norm() > 0 and net.read_pair.weight.grad[:, 128:].norm() > 0
    assert not gates.grad.count_nonzero()
    assert net.graph.change.time.weight.grad.norm() > 0  # T24 second view
    assert all(p.grad is None for p in net.native.parameters())

    # Nonzero test tensors expose both read paths. No training or dataset required.
    model.eval()
    with torch.no_grad():
        edge.sender.normal_(0., .02)
        net.read_pair.weight[:, 128:].normal_(0., .025)
        gates.normal_(0., .02)
    model.zero_grad(set_to_none=True)
    loss = model.objective(x, m, n)[0]
    loss.backward()
    assert torch.isfinite(loss) and (gates.grad.norm(dim=1) > 0).all()
    assert model(x).shape == (4, 640)
    valid = torch.ones(x.shape[:2], dtype=torch.bool)
    valid[0, -2:] = False
    a = net.tokens(x, valid)
    net.serial_ports = False
    torch.testing.assert_close(a, net.tokens(x, valid), rtol=2.e-4, atol=3.e-5)
    copy = T24(make_core(), groups, k=3).eval()
    copy.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(model(x), copy(x), rtol=2.e-4, atol=3.e-5)
    classifier = S27191(make_core(), groups).eval()
    assert classifier(x, valid).shape == (4, 3)
    print("271-91 OK: initial equality, overlap, gradients, frozen T24, both ports, reload")


if __name__ == "__main__":
    check()
