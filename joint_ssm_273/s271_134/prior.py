"""Classification adaptation of the fixed TRAIN-only DCCA prior."""
import torch
from .dcca134 import dcca_prior


@torch.no_grad()
def classification_prior(train, lengths=None, scale=24):
    """Average signed correlations across trajectories. Padding must be on the right."""
    if train.ndim != 3 or train.shape[0] == 0:
        raise ValueError("expected [samples, time, variables] with at least one sample")
    n, steps, _ = train.shape
    if lengths is None:
        sizes = [steps] * n
    else:
        lengths = torch.as_tensor(lengths)
        if lengths.shape != (n,) or lengths.dtype not in (torch.int16, torch.int32, torch.int64):
            raise ValueError("expected one integer length per sample")
        sizes = lengths.tolist()
    if any(size > steps or size < scale for size in sizes):
        raise ValueError("each valid prefix must contain at least scale points and fit in TRAIN")
    return torch.stack([dcca_prior(x[:size], scale) for x, size in zip(train, sizes)]).mean(0)
