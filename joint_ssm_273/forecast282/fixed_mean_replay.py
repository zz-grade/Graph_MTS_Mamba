"""Post-hoc ETTh2 readout replay. Estimate mean effective weights on TRAIN only.

Decision: a fixed read better than the same model's closed head, with dynamic worse,
supports separating the shared read and its use. If both lose to closed, the global
mean does not rescue this interface. If dynamic wins, keep sample dependence under
consideration. Mixed or small effects remain unresolved (282's 1% practical scale).
"""
import json
import os
from pathlib import Path

import torch

from forecast282 import data
from forecast282.run import build


@torch.inference_mode()
def run_arm(model, train, val, prior):
    weight = model.native.time.weight
    row_mass = weight.abs().sum(-1)
    total_delta = torch.zeros(model.native.out.out_features, *weight.shape,
                              device=weight.device, dtype=torch.float64)
    total_l1 = 0.
    n = 0
    for x, _, _, _ in data.batches(train, "forecast", 1):
        _, _, delta = model.forecast(x, diagnostics=True)
        total_delta += delta.sum(0, dtype=torch.float64)
        total_l1 += (delta.abs().sum(-1)/row_mass).mean((1, 2)).sum(dtype=torch.float64)
        n += len(x)
    assert n == len(train)
    mean_delta = (total_delta / n).to(weight.dtype)
    adjusted = weight + mean_delta
    torch.testing.assert_close(adjusted.abs().sum(-1), row_mass.expand_as(adjusted[..., 0]),
                               atol=2e-5, rtol=1e-6)
    assert (adjusted * weight >= 0).all()
    names = ("closed", "fixed", "dynamic")
    losses = {name: [] for name in names}
    changes = torch.zeros(2, device=weight.device, dtype=torch.float64)
    count = 0
    for x, y, mask, _ in data.batches(val, "forecast", 1):
        assert mask.all()
        active, closed, delta = model.forecast(x, diagnostics=True)
        main = model.native
        z = main.out(main.seq(main.embedding(x))).transpose(1, 2).unsqueeze(-1)
        fixed = closed + (mean_delta @ z).squeeze(-1).transpose(1, 2)
        rebuilt = closed + (delta @ z).squeeze(-1).transpose(1, 2)
        torch.testing.assert_close(rebuilt, active, rtol=1e-5, atol=2e-6)
        for name, pred in zip(names, (closed, fixed, active)):
            err = (pred.double() - y).unflatten(1, (4, 24))
            losses[name].append(torch.stack((err.square().mean((2,3)),
                                             err.abs().mean((2,3))), -1).cpu())
        changes[0] += (fixed-closed).abs().sum(dtype=torch.float64)
        changes[1] += (active-closed).abs().sum(dtype=torch.float64)
        count += y.numel()
    result = {}
    for name in names:
        errors = torch.cat(losses[name])
        assert len(errors) == len(val)
        result[name] = dict(mse=errors[..., 0].mean().item(), mae=errors[..., 1].mean().item(),
                            mse_horizon_blocks=errors[..., 0].mean(0).tolist(),
                            mse_chronological_quarters=[p.mean().item() for p in errors[..., 0].tensor_split(4)])
    for name, old in (("closed","closed_mse"), ("dynamic","active_mse")):
        assert abs(result[name]["mse"] - prior["val"]["mean"][old]) < 1e-5
    return dict(validation=result,
                train_mean_dynamic_relative_weight_change=(total_l1 / n).item(),
                fixed_relative_weight_change=(mean_delta.abs().sum(-1)/row_mass).mean().item(),
                validation_mean_abs_prediction_change=dict(zip(("fixed","dynamic"), (changes / count).tolist())))


def main():
    here = Path(__file__).resolve().parent
    root = Path(os.environ["ETT_RUN_DIR"])
    series, borders, groups = data.load("ETTh2")
    train, val = data.windows(series[:borders[2]].cuda(), borders[:3], "forecast")
    prior = data.read(here / "train_val_readout_diagnosis.json")
    reference = data.read(data.HERE / "reference274.json")
    result = dict(dataset="ETTh2", backbone="Mamba-2", lookback=96, horizon=96, seed=2021,
                  train_windows=len(train), validation_windows=len(val),
                  construction="Mean of final signed weight changes by variable, horizon and lag over every TRAIN window",
                  validation_pure_mse=reference["pure"]["val"])
    for arm in ("evidence", "memory"):
        model = build(groups, arm == "memory").eval()
        checkpoint = root / arm / "best.pt"
        sha = data.sha(checkpoint)
        assert sha == data.read(root / arm / "result.json")["best_sha"]
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        result[arm] = run_arm(model, train, val, prior[arm])
        result[arm]["checkpoint_sha256"] = sha
    data.put(here / "fixed_mean_replay.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
