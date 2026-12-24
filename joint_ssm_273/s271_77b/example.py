"""Run python -m s271_77b.example from joint_ssm_273. No data or training."""
import torch
from torch import nn
from model import Classifier
from s271_76_base.block import Base271
from . import S27177B


def main():
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    cfg = dict(enc_in=4, seq_len=12, num_kernels=3, num_class=3, dropout=.1)
    members = [[0, 1, 2], [1, 3]]
    x = torch.randn(2, 12, 4)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[0, -2:] = False
    for task, frozen in [("classification", False), ("reconstruction", False),
                         ("forecast", False), ("classification", True)]:
        core = Classifier(cfg, "lru")
        if task == "classification":
            y, shape = torch.tensor([0, 2]), (2, 3)
        else:
            core.out = nn.Linear(128, 4)
            if task == "forecast":
                core.time = nn.Linear(12, 6)
                y, shape = torch.randn(2, 6, 4), (2, 6, 4)
            else:
                y, shape = torch.zeros_like(x, dtype=torch.bool), x.shape
                y[:, ::4] = True
        net = S27177B(core, members, task=task, frozen=frozen)
        assert net.native.seq is core.seq and net.embedding is core.embedding
        assert net.outputs["1"].in_features == 64
        assert sum(p.numel() for p in net.graph.change.parameters()) == 4352
        net.train()
        mask = None if task == "forecast" else valid
        loss, plus, direct = net.objective(x, y, mask)
        if frozen:
            assert direct is None and not net.native.training and not net.embedding.training
            assert not any(p.requires_grad for p in net.native.parameters())
            assert not any(p.requires_grad for p in net.embedding.parameters())
            torch.testing.assert_close(plus, nn.functional.cross_entropy(net.direct(x, mask), y))
        else:
            torch.testing.assert_close(plus, direct, rtol=0, atol=0)
            torch.testing.assert_close(loss, (4*plus + 4*direct)/9.)
        loss.backward()
        assert net.read_pair.weight.grad[:, 128:].norm() > 0
        assert net.graph.change.time.weight.grad.count_nonzero() == 0
        # Only for checking the second gradient path. No optimizer step.
        with torch.no_grad():
            net.read_pair.weight[:, 128:].normal_(0., .01)
        net.zero_grad(set_to_none=True)
        net.objective(x, y, mask)[0].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
                   for p in net.graph.change.parameters())
        if frozen:
            assert all(p.grad is None for p in net.native.parameters())
        net.eval()
        with torch.no_grad():
            z = net(x, mask)
            assert z.shape == shape and not net.graph.correction[:, :3].count_nonzero()
            assert net.graph.correction[:, 3:].norm() > 0
            if mask is not None:
                assert not net.graph.correction[0, -2:].count_nonzero()
            if task == "classification":
                base = Base271(core, members, task=task).eval()
                base.load_state_dict({k: v for k, v in net.state_dict().items()
                                      if not k.startswith("graph.change.")}, strict=True)
                net.graph.mode = "off"
                torch.testing.assert_close(net(x, mask), base(x, mask), rtol=0, atol=0)
            print(task, "frozen" if frozen else "joint", tuple(z.shape), "OK")


if __name__ == "__main__":
    main()
