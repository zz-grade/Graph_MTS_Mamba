"""CPU smoke test for both readout paths used by Joint.tokens."""
import torch
from torch import nn

from .model import install_low_rank_ports


def check(width, rank):
    torch.manual_seed(2021)
    net = nn.Module()
    net.ports = nn.ModuleDict({str(i): nn.Linear(width, 128, bias=False) for i in range(2)})
    norms = [p.weight.detach().norm() for p in net.ports.values()]
    rng = torch.get_rng_state()
    install_low_rank_ports(net, rank)
    assert torch.equal(rng, torch.get_rng_state())
    x = torch.randn(2, 5, width)
    weights = torch.stack([p.weight for p in net.ports.values()])
    packed = torch.bmm(x, weights.transpose(1, 2))
    separate = torch.stack([p(x[i]) for i, p in enumerate(net.ports.values())])
    torch.testing.assert_close(packed, separate, atol=1e-5, rtol=1e-5)
    packed.square().mean().backward()
    for norm, port in zip(norms, net.ports.values()):
        torch.testing.assert_close(port.weight.norm(), norm)
        for factor in (port.up, port.down):
            assert factor.grad is not None and torch.isfinite(factor.grad).all() and factor.grad.norm() > 0
    print(f"OK: {width} -> {rank} -> 128")


if __name__ == "__main__":
    check(64, 34)
    check(96, 32)
