"""Masked reconstruction on the fitting split. No class labels, K or TEST input."""

import math

import torch

from helpers import reset, state_hash
from frozen271.model271 import trainable, restore

BATCH = 32
SEED = 2021


def mask_for(x, seed):
    gen = torch.Generator(device=x.device).manual_seed(seed)
    size = x[0].numel()
    draws = torch.rand((len(x), size), generator=gen, device=x.device)
    idx = draws.topk(round(size * 0.25), sorted=False).indices
    return torch.zeros_like(draws, dtype=torch.bool).scatter_(1, idx, True).view_as(x)


def masked_loss(net, x, mask):
    y = net(x.masked_fill(mask, 0.0))
    if x.shape != y.shape:
        raise ValueError("Reconstruction and target shapes differ")
    return (mask * (y - x).square()).sum() / mask.sum()


@torch.no_grad()
def validation(net, x, mask):
    net.eval()
    total = sum(
        masked_loss(net, a, b).double() * len(a) for a, b in zip(x.split(BATCH), mask.split(BATCH))
    )
    return (total / len(x)).item()


def fit_model(net, x, val):
    if x.device.type != "cuda":
        raise ValueError("The archived reconstruction protocol uses CUDA")
    init = state_hash(trainable(net))
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01)
    reset(SEED + 10000)
    fixed = mask_for(val, SEED * 1000 + 999)
    start = validation(net, val, fixed)
    best, chosen, trace = float("inf"), 0, []
    for epoch in range(1, 31):
        net.train()
        if hasattr(net, "native") and (net.native.training or net.embedding.training):
            raise RuntimeError("Frozen backbone left evaluation mode")
        mask = mask_for(x, SEED * 1000 + epoch)
        gen = torch.Generator(device=x.device).manual_seed(SEED * 1000 + 500 + epoch)
        order = torch.randperm(len(x), device=x.device, generator=gen)
        total = x.new_zeros(())
        for ids in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = masked_loss(net, x[ids], mask[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 4.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(ids)
        mse = validation(net, val, fixed)
        if not math.isfinite(mse):
            raise ValueError("Non-finite masked validation MSE")
        trace.append(dict(epoch=epoch, train_mse=(total / len(x)).item(), val_mse=mse))
        if mse <= best:
            best, chosen, state = mse, epoch, trainable(net)
        elif epoch - chosen >= 10:
            break
    opt.zero_grad(set_to_none=True)
    restore(net, state)
    if not math.isclose(validation(net, val, fixed), best, rel_tol=2e-6, abs_tol=1e-6):
        raise RuntimeError("Best checkpoint failed validation replay")
    return state, dict(
        init=init,
        best=state_hash(state),
        initial_mse=start,
        best_epoch=chosen,
        val_mse=best,
        trace=trace,
    )
