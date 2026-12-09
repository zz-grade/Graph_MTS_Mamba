"""Read-only, post-hoc comparison on TRAIN and validation; write summary next to this file."""
import json
import os
from pathlib import Path

import torch

from forecast282 import data
from forecast282.run import build


@torch.inference_mode()
def main():
    series, borders, groups = data.load("ETTh2")
    windows = data.windows(series[:borders[2]].cuda(), borders[:3], "forecast")
    baseline = data.read(data.HERE / "reference274.json")
    root = Path(os.environ["ETT_RUN_DIR"])
    pure_path = Path(os.environ["ETT_PURE_CHECKPOINT"])
    assert data.sha(pure_path) == baseline["pure"]["sha"]
    pure = data.Regressor(7, "forecast", "mamba2").cuda().eval()
    pure.load_state_dict(torch.load(pure_path, weights_only=True))
    report = {"scope": "Post-hoc, full TRAIN and validation, best checkpoints in eval mode.",
              "variables": data.read(data.MANIFESTS / "ETTh2.json")["columns"][1:]}
    for arm in ("evidence", "memory"):
        check = root / arm / "best.pt"
        rec = data.read(root / arm / "result.json")
        assert data.sha(check) == rec["best_sha"]
        model = build(groups, arm == "memory").eval()
        model.load_state_dict(torch.load(check, weights_only=True))
        report[arm] = {}
        for j, label in enumerate(("train", "val")):
            sums = torch.zeros(6, 7, device="cuda", dtype=torch.float64)
            n = 0
            for x, y, mask, _ in data.batches(windows[j], "forecast", 1):
                assert mask.all()
                active, closed, _ = model.forecast(x, diagnostics=True)
                ref = pure(x, None)
                adjusted = (active - closed).double()
                residual = (y - closed).double()
                quantities = [(y-ref).double().square(), residual.square(),
                              (y-active).double().square(), adjusted.square(),
                              2*adjusted*residual, adjusted.abs()]
                sums += torch.stack([v.sum((0, 1)) for v in quantities])
                n += y.size(0)*y.size(1)
            values = sums.cpu() / n
            torch.testing.assert_close(values[2] - values[1], values[3] - values[4],
                                       rtol=1e-4, atol=2e-8)
            names = ("pure_mse", "closed_mse", "active_mse", "correction_cost",
                     "correction_benefit", "mean_abs_correction")
            if j:
                assert abs(values[0].mean().item()-baseline["pure"]["val"]) < 1e-5
                assert abs(values[2].mean().item()-rec["val"]) < 1e-5
            report[arm][label] = {
                "windows": len(windows[j]),
                "mean": dict(zip(names, values.mean(1).tolist())),
                "by_variable": dict(zip(names, values.tolist()))}
    out = Path(__file__).with_name("train_val_readout_diagnosis.json")
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    for arm in ("evidence", "memory"):
        for split in ("train", "val"):
            print(arm, split, report[arm][split]["mean"])


if __name__ == "__main__":
    main()
