"""CPU smoke check. Run python -B -m s271_106.example from joint_ssm_273."""
from copy import deepcopy

import torch
from torch import nn

from . import DIRECT, GNN, S271105, S271106
from .check105 import mock
from .check106 import probe


def main():
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    core = mock(5)
    core.pool = nn.Sequential(nn.Linear(128, 1), nn.Softmax(dim=1))
    core.readout = nn.Linear(128, 3)
    groups = [[0, 1, 2], [1, 2, 4]]
    x = torch.randn(4, 11, 5)
    y = torch.tensor([0, 1, 2, 0])
    parent = S271105(deepcopy(core), groups).eval()
    for mode in (DIRECT, GNN):
        net = S271106(deepcopy(core), groups, read_mode=mode).eval()
        torch.testing.assert_close(net(x), parent(x), rtol=0., atol=0.)
        torch.testing.assert_close(net(x), net.direct(x), rtol=0., atol=0.)
        mem = net.graph.edge_input.memory
        net.objective(x, y)[0].backward()
        assert mem.output.weight.grad.norm() > 0
        with torch.no_grad():
            mem.output.weight.normal_(0., .1)
        net.zero_grad(set_to_none=True)
        net.objective(x, y)[0].backward()
        assert mem.time_bias.grad.norm() > 0
        if mode == GNN:
            assert all(g.norm() > 0 for g in mem.node.weight.grad.chunk(2, 0))
        print(mode, "initial equality and gradients passed")
    example = probe()
    assert example[DIRECT]["read"][0] == example[DIRECT]["read"][1]
    assert example[GNN]["read"][0] != example[GNN]["read"][1]
    print("synthetic read check passed, no training")


if __name__ == "__main__":
    main()
