import fcntl
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from forecast282 import data
from forecast282.run import batch_hash
from helpers import state_hash
from .model import ParallelForecast


HERE = Path(__file__).resolve().parent
KINDS = ("mamba2", "mamba3", "lru", "linoss_im", "lrc_real")


def check(kind, groups, sample, expected):
    model = ParallelForecast(kind, groups, True).cuda().eval()
    assert state_hash(model.native.state_dict()) == expected
    x = sample[:3, :96].contiguous()
    ones = x.new_ones(len(x), 96, 128)
    with torch.no_grad():
        u = model.native.embedding(x)
        pure = model.native.time(model.native.out(model.native.seq(u)).transpose(1, 2)).transpose(1, 2)
        torch.testing.assert_close(model(x, ones), pure, atol=0, rtol=0)
        current, rho = model.relation(x, False)
        states, _ = model.relation(x, True)
        previous = F.pad(states[:, :-1], (0, 0, 0, 0, 1, 0))
        error = (states - (rho * previous + current)).abs().max().item()
        assert error < 2e-6 and (states-current).norm() > 0
        for group, members in enumerate(groups):
            changed = x.clone()
            changed[:, :, [i for i in range(7) if i not in members]] += 3
            torch.testing.assert_close(model.relation(changed, True)[0][:,:,group], states[:,:,group], atol=0, rtol=0)
        model.read.weight.normal_(std=.02)
    g = torch.autograd.grad(model(x, ones).square().mean(), model.fields.weight)[0]
    assert g.isfinite().all() and g.norm() > 0
    return dict(native=expected, zero_read_exact=True, group_isolation=True, recurrence_max_error=error,
                relation_gradient_norm=g.norm().item())


def run_epoch(model, windows, split, ep=0, optimizer=None):
    train = optimizer is not None
    model.train(train)
    totals = torch.zeros(3, device=windows.device, dtype=torch.float64)
    signatures = []
    first = None
    for x, y, mask, ids in data.batches(windows, "forecast", split, ep):
        assert mask.all()
        if train:
            if first is None:
                first = batch_hash(ids, mask, x, y)
            signatures.append(torch.cat((ids, mask.flatten(1).to(torch.int32).sum(1))))
            optimizer.zero_grad(set_to_none=True)
        drop = F.dropout(x.new_ones(len(x), 96, 128), p=.1, training=train)
        for start in range(0, len(x), 24):
            part = slice(start, start+24)
            error = model(x[part], drop[part]) - y[part]
            if train:
                (error.square().sum()/y.numel()).backward()
            with torch.no_grad():
                totals[0] += error.square().sum(dtype=torch.float64)
                totals[1] += error.abs().sum(dtype=torch.float64)
                totals[2] += error.numel()
        if train:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            optimizer.step()
    assert totals.isfinite().all()
    metrics = dict(mse=(totals[0]/totals[2]).item(), mae=(totals[1]/totals[2]).item(), count=int(totals[2]))
    if train:
        metrics.update(first=first, order=batch_hash(torch.cat(signatures)))
    return metrics


@torch.no_grad()
def sensitivity(model, windows):
    sample = windows[torch.linspace(0,len(windows)-1,96,device=windows.device).round().long(), :96]
    changes, norm = 0., 0.
    for x in sample.split(24):
        drop = x.new_ones(len(x), 96, 128)
        y = model(x, drop)
        model.carry = False
        instant = model(x, drop)
        model.carry = True
        changes += (instant-y).square().sum().item()
        norm += y.square().sum().item()
    return (changes/max(norm, 1e-18))**.5


def fit(kind, arm, groups, windows, expected, baseline):
    folder = data.RUN/kind/arm
    folder.mkdir(exist_ok=True, parents=True)
    best_file, latest, result = [folder/k for k in ("best.pt","resume.pt","result.json")]
    model = ParallelForecast(kind, groups, arm=="memory").cuda()
    assert state_hash(model.native.state_dict()) == expected
    data.fix(data.RUN/kind/"initial.json", dict(native=expected, full=state_hash(model.state_dict())))
    if result.exists():
        rec = data.read(result)
        assert data.sha(best_file) == rec["sha"]
        return rec
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history, best, at = [], float("inf"), 0
    if latest.exists():
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        history, best, at = ck["history"], ck["best"], ck["at"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        data.save(best_file, ck["best_model"])
    for ep in range(len(history)+1,31):
        if ep-1-at >= 10:
            break
        torch.manual_seed(2021+ep)
        train = run_epoch(model, windows[0], 0, ep, opt)
        order = {key:train.pop(key) for key in ("order","first")}
        if ep <= len(baseline):
            assert order == {k:baseline[ep-1][k] for k in order}
        data.fix(data.RUN/"orders"/f"{ep}.json", order)
        with torch.no_grad():
            val = run_epoch(model, windows[1], 1)
        if val["mse"] <= best:
            at, best = ep, val["mse"]
            data.save(best_file, model.state_dict())
        history.append(dict(epoch=ep, val=val, train=train, **order))
        data.save(latest, dict(history=history, best=best, at=at, model=model.state_dict(),
                               optimizer=opt.state_dict(), best_model=torch.load(best_file, weights_only=True, map_location="cpu")))
        data.put(folder/"history.json", history)
        if ep==1 or ep%5==0:
            print(kind, arm, ep, round(best,5), flush=True)
    assert at == 1 + max(range(len(history)), key=lambda i:(-history[i]["val"]["mse"],i))
    model.load_state_dict(torch.load(best_file, weights_only=True))
    model.eval()
    with torch.no_grad():
        read_change = sensitivity(model, windows[1]) if model.carry else None
        test = run_epoch(model, windows[2], 2)
    rec = dict(epoch=at, epochs=len(history), val=history[at-1]["val"], test=test,
               validation_carry_change=read_change, common_pure_epochs=min(len(baseline),len(history)),
               parameters=sum(p.numel() for p in model.parameters()), sha=data.sha(best_file))
    data.put(result,rec)
    print("DONE",kind,arm,test,flush=True)
    return rec


def main():
    root = data.RUN
    root.mkdir(parents=True, exist_ok=True)
    archive = Path(os.environ["ETT_285_DIR"])
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        matched = data.read(archive/"matched_results.json")
        files = [HERE/"model.py", HERE/"run.py", HERE/"README.md", HERE.parent/"forecast282/graphs/ETTh2.json",
                 HERE.parent/"forecast282/data.py", HERE.parent/"forecast285/models.py", HERE.parent/"model.py",
                 HERE.parent/"relational_scan_266.py", HERE.parent/"forecast285/audit.json"]
        data.fix(root/"plan.json", {str(p.relative_to(HERE.parent)):data.sha(p) for p in files})
        series, bounds, groups = data.load("ETTh2")
        windows = data.windows(series.cuda(), bounds, "forecast")
        checks = data.read(HERE.parent/"forecast285/audit.json")
        rows = {}
        for kind in KINDS:
            folder = archive/kind/"pure"
            pure = data.read(folder/"result.json")
            assert pure==matched[kind]["pure"] and data.sha(folder/"best.pt")==pure["sha"]
            expected = checks[kind]["init_hash"]
            assert expected == data.read(folder/"initial.json")["native"]
            data.put(root/kind/"checks.json",check(kind, groups, windows[0], expected))
            print("CHECKED",kind,flush=True)
            rows[kind] = dict(pure=pure)
            history = data.read(folder/"history.json")
            for arm in ("instant","memory"):
                rows[kind][arm] = fit(kind,arm,groups,windows,expected,history)
                data.put(root/"partial.json",rows)
            assert rows[kind]["instant"]["parameters"]==rows[kind]["memory"]["parameters"]
        data.put(root/"results.json",rows)
        print("COMPLETE",flush=True)


if __name__ == "__main__":
    main()
