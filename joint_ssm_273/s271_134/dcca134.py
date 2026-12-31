"""Fixed, signed DCCA prior for S271-134."""

import torch


# Bound the materialized residual block independently of the series length.
_BLOCK_ELEMENTS = 1 << 20


@torch.no_grad()
def dcca_prior(train: torch.Tensor, scale: int = 24) -> torch.Tensor:
    """Compute rho_DCCA on one finite [time, variables] TRAIN split.

    The caller must slice TRAIN before calling this function. Scale counts the
    observations per window. Every complete window contributes with stride one.
    A channel with zero detrended energy contributes a zero row and column.
    The caller removes self-edges when constructing the directed graph.
    """
    if train.ndim != 2 or train.shape[1] == 0 or train.is_complex():
        raise ValueError("expected a real [time, variables] TRAIN tensor")
    if not isinstance(scale, int) or not 3 <= scale <= train.shape[0]:
        raise ValueError("scale must be an integer between 3 and the TRAIN length")
    if not torch.isfinite(train).all():
        raise ValueError("DCCA requires finite TRAIN data")

    x = train.to(torch.float64)
    # The integrated profile is affine iff the observations after the first
    # are constant. Explicitly exclude these cases before numerical roundoff.
    variable = (x[1:] != x[1]).any(dim=0)
    # Rho is invariant to positive per-channel scaling. Keep the cumulative
    # profile and Gram matrix well scaled even for extreme input magnitudes.
    magnitude = x.abs().amax(dim=0)
    x = x / magnitude.masked_fill(magnitude == 0, 1)
    profile = (x - x.mean(dim=0)).cumsum(dim=0)
    windows = profile.unfold(0, scale, 1).transpose(1, 2)
    t = torch.arange(scale, device=x.device, dtype=x.dtype) - (scale - 1) / 2
    t = t / t.norm()
    n = x.shape[1]
    gram = x.new_zeros(n, n)
    block = max(1, _BLOCK_ELEMENTS // (n * scale))
    for win in windows.split(block):
        # Project out the two orthogonal regressors, intercept and centered time.
        residual = win - win.mean(dim=1, keepdim=True)
        slope = t.view(1, 1, scale) @ residual
        residual.sub_(t.view(1, scale, 1) * slope)
        rows = residual.reshape(-1, n)
        gram.addmm_(rows.T, rows)

    energy = gram.diagonal()
    active = variable & (energy > 0)
    norm = energy.sqrt().masked_fill(~active, 1)
    rho = gram / norm[:, None] / norm[None, :]
    rho = ((rho + rho.T) * 0.5).clamp_(-1, 1)
    rho.masked_fill_(~(active[:, None] & active[None, :]), 0)
    rho.diagonal().copy_(active)
    return rho.to(train.dtype if train.is_floating_point() else torch.float32)
