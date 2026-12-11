"""Compare the full write, input gradients and all three weight gradients on CUDA."""
import torch
from torch.nn import functional as F

from .model import InteractionWrite


def main():
    torch.manual_seed(2021)
    torch.backends.cuda.matmul.allow_tf32 = False
    cell = InteractionWrite().cuda()
    keep = torch.rand(3, 13, 2, 32, device="cuda")
    current = torch.randn_like(keep)
    current[0, -2:] = 0
    keep[0, -2:] = 1
    current.requires_grad_()
    keep.requires_grad_()

    def reference(correct):
        h = torch.zeros_like(current[:, 0])
        states = []
        for u, rho in zip(current.unbind(1), keep.unbind(1)):
            p = rho * h + u
            if correct:
                e = cell.evidence(F.rms_norm(u, (32,), eps=1e-5))
                r = cell.query(F.rms_norm(p, (32,), eps=1e-5)).tanh()
                h = p + (1-rho) * cell.revision((e+r+e*r).tanh())
            else:
                h = p
            states.append(h)
        return torch.stack(states, dim=1)

    with torch.no_grad():
        torch.testing.assert_close(cell(current, keep), reference(False))
        cell.revision.weight.normal_(std=0.1)
    actual, expected = cell(current, keep), reference(True)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=2e-5)
    torch.testing.assert_close(actual[0, -1], actual[0, -3], rtol=0, atol=0)
    inputs = (current, keep, *cell.parameters())
    loss_gradient = torch.randn_like(expected)
    observed = torch.autograd.grad(actual, inputs, loss_gradient)
    targets = torch.autograd.grad(expected, inputs, loss_gradient)
    for grad, target in zip(observed, targets):
        torch.testing.assert_close(grad, target, rtol=6e-4, atol=6e-5)
    print("Forward and gradient checks passed; trainable parameters:",
          sum(p.numel() for p in cell.parameters()))


if __name__ == "__main__":
    main()
