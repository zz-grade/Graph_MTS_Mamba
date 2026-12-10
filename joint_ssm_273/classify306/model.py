"""Batch 306 low-rank per-variable readout for a constructed graph model."""
import torch
from torch import nn
from torch.nn import functional as F


class FactorizedPort(nn.Module):
    def __init__(self, dense, rank):
        super().__init__()
        if not isinstance(dense, nn.Linear) or dense.bias is not None:
            raise ValueError("Expected a bias-free dense variable port")
        if not isinstance(rank, int) or not 1 <= rank <= min(dense.weight.shape):
            raise ValueError(f"Invalid rank {rank} for port shape {tuple(dense.weight.shape)}")
        w = dense.weight.detach().cpu().double()
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        retained_norm = s[:rank].norm()
        if retained_norm == 0:
            raise ValueError("Expected a nonzero dense port at initialization")
        balanced = (s[:rank] * (s.norm() / retained_norm)).sqrt()
        trainable = dense.weight.requires_grad
        self.down = nn.Parameter((balanced[:, None] * vh[:rank]).to(dense.weight), requires_grad=trainable)
        self.up = nn.Parameter((u[:, :rank] * balanced).to(dense.weight), requires_grad=trainable)

    @property
    def weight(self):
        # The vectorized reader stacks the effective weights of several variables.
        return self.up @ self.down

    def forward(self, x):
        return F.linear(F.linear(x, self.down), self.up)


def install_low_rank_ports(model, rank):
    """Replace just the variable ports, before creating or restoring the optimizer."""
    if not isinstance(model.ports, nn.ModuleDict) or not len(model.ports):
        raise ValueError("Expected a model with per-variable readout ports")
    ports = {name: FactorizedPort(dense, rank) for name, dense in model.ports.items()}
    model.ports.update(ports)
    return model
