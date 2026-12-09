"""Replay the selected memory checkpoint on validation with its readout intervened on."""
import os
from pathlib import Path

import torch

from forecast282 import data
from .model import ParallelForecast
from .run import KINDS


@torch.inference_mode()
def measure(kind, groups, windows, pure_folder):
    folder = data.RUN / kind / "memory"
    record = data.read(folder / "result.json")
    pure_history = data.read(pure_folder / "history.json")
    assert data.sha(folder / "best.pt") == record["sha"]
    model = ParallelForecast(kind, groups, True).cuda().eval()
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))

    def predict(hidden):
        per_step = model.native.out(model.native.seq[2](model.native.seq[1](hidden)))
        return model.native.time(per_step.transpose(1, 2)).transpose(1, 2)

    sums = torch.zeros(3, device=windows.device, dtype=torch.float64)
    count = 0
    for x, target, mask, _ in data.batches(windows, "forecast", 1):
        assert mask.all()
        for xx, yy in zip(x.split(24), target.split(24)):
            embedding = model.native.embedding(xx)
            hidden = model.native.seq[0](embedding)
            base = predict(hidden)
            current = model.relation(xx, False)[0]
            history = model.relation(xx, True)[0]
            preds = (base, predict(hidden + model.read(current.flatten(2))),
                     predict(hidden + model.read(history.flatten(2))))
            for j, pred in enumerate(preds):
                sums[j] += (pred-yy).square().sum(dtype=torch.float64)
            count += yy.numel()
    off, current, full = (sums/count).tolist()
    assert count == record["val"]["count"] and abs(full-record["val"]["mse"]) < 1e-5
    return dict(windows=len(windows), elements=count, selection_epoch=record["epoch"],
                pure_best=data.read(pure_folder / "result.json")["val"]["mse"],
                pure_same_epoch=pure_history[record["epoch"]-1]["val"]["mse"],
                off=off, current_only=current, full=full, checkpoint=record["sha"])


def main():
    series, bounds, groups = data.load("ETTh2")
    windows = data.windows(series.cuda(), bounds, "forecast")[1]
    pure_archive = Path(os.environ["ETT_285_DIR"])
    results = {}
    for kind in KINDS:
        results[kind] = measure(kind, groups, windows, pure_archive/kind/"pure")
        print(kind, results[kind], flush=True)
    data.put(data.RUN/"validation_readout_replay.json", results)


if __name__ == "__main__":
    main()
