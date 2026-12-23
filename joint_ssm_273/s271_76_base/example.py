"""Run from joint_ssm_273. Synthetic shape and gradient check, no training."""
import torch
from torch import nn
from model import Classifier
from . import Base271


def main():
    torch.set_num_threads(1)
    cfg = dict(enc_in=4, seq_len=12, num_kernels=3, num_class=3, dropout=.1)
    members = [[0, 1, 2], [1, 3]]
    x = torch.randn(2, 12, 4)
    for task in ("classification", "reconstruction"):
        core = Classifier(cfg, "lru")
        if task == "reconstruction":
            core.out = nn.Linear(128, 4)
        net = Base271(core, members, task=task)
        assert net.native.seq is core.seq and net.embedding is core.embedding
        assert net.outputs["1"].in_features == 64
        y = torch.tensor([0, 2]) if net.labeled else torch.zeros_like(x, dtype=torch.bool)
        if not net.labeled:
            y[:, ::4] = True
        net.train()
        loss, plus, direct = net.objective(x, y)
        torch.testing.assert_close(plus, direct, rtol=0, atol=0)
        loss.backward()
        assert net.read_pair.weight.grad[:, 128:].norm() > 0
        # Open the zero-initialized graph port on this disposable example.
        with torch.no_grad():
            net.read_pair.weight[:, 128:].normal_(0., .01)
        net.zero_grad(set_to_none=True)
        net.objective(x, y)[0].backward()
        assert net.graph.node_weight.grad.norm() > 0
        net.eval()
        with torch.no_grad():
            z = net(x)
            assert z.shape == ((2, 3) if net.labeled else (2, 12, 4))
            print(task, tuple(z.shape), "OK")


if __name__ == "__main__":
    main()
