"""Descriptive VAL replay at the already selected checkpoints; never selects weights."""
import math
import os
from pathlib import Path
import torch
from torch.nn import functional as F
from forecast282 import data
from forecast283.observer import GroupStateForecast
from .retention import RetentionForecast, smooth_steps


@torch.no_grad()
def inspect(mode, folder, windows, groups):
    model = GroupStateForecast(groups) if mode == "native" else RetentionForecast(groups,mode)
    model = model.cuda().eval()
    model.load_state_dict(torch.load(folder/"best.pt",weights_only=True))
    reset = RetentionForecast(groups,"reset").cuda().eval()
    shared = {k:model.state_dict()[k] for k in reset.state_dict()}
    reset.load_state_dict(shared)
    rates, roughness = [], []
    scan = model.scan
    def observe(x, dt, b, c, head_slice, skip, states=False):
        if head_slice.start == 5:
            core = model.native.seq[0]
            raw = F.softplus(dt + core.dt_bias[5:]) * core.A_log[5:].exp()
            if mode == "fixed":
                rate = (model.initial_step * core.A_log[5:].exp()).expand_as(raw)
            elif mode == "smooth":
                rate = smooth_steps(raw,model.response_logit.sigmoid())
            else:
                rate = raw
            rates.append(rate.flatten(0,1).cpu())
            roughness.append(torch.stack([v.diff(dim=1).abs().sum((0,1)) for v in (raw,rate)]).cpu())
        return scan(x,dt,b,c,head_slice,skip,states)
    model.scan = observe
    totals = torch.zeros(4,device="cuda",dtype=torch.float64)
    count = 0
    for x,y,_,_ in data.batches(windows,"forecast",1,0):
        for inputs,target in zip(x.split(24),y.split(24)):
            mask = inputs.new_ones(len(inputs),96,128)
            fitted = model(inputs,inputs,False,mask,False)
            removed = reset(inputs,inputs,False,mask,False)
            for index, values in enumerate(((fitted-target).square(),(removed-target).square(),
                                            (removed-fitted).square(),fitted.square())):
                totals[index] += values.sum(dtype=torch.float64)
            count += target.numel()
    native_mse,removed_mse,diff,pow_pred = (totals/count).tolist()
    assert abs(native_mse-data.read(folder/"result.json")["val"]["mse"]) < 2e-5
    raw_diff,applied_diff = torch.stack(roughness).sum(0)
    return dict(validation_mse=native_mse, same_weights_reset_mse=removed_mse,
                prediction_relative_rms=math.sqrt(diff/pow_pred),
                local_half_life_median=(math.log(2)/torch.cat(rates)).median(0).values.tolist(),
                relative_step_variation=(applied_diff/raw_diff.clamp_min(1e-15)).tolist())


def main():
    root = data.RUN
    prior = Path(os.environ["ETT_283_DIR"])
    data.read(root/"results.json")
    series,bounds,groups = data.load("ETTh2")
    windows = data.windows(series.cuda(),bounds,"forecast")[1]
    rows = {m:inspect(m,f,windows,groups) for m,f in (
        ("native",prior/"real"),("fixed",root/"fixed"),("smooth",root/"smooth"))}
    data.put(root/"validation_replay.json",rows)
    print(rows,flush=True)


if __name__ == "__main__":
    main()
