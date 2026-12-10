"""Run only the two prespecified ETTh2 / Mamba-2 forecasting arms."""
import fcntl
import hashlib
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_

from helpers import state_hash
from . import data
from .readout import HorizonRead, weight_delta


def build(groups, carry):
    data.seed()
    base = data.Regressor(7, "forecast", "mamba2").cuda()
    return HorizonRead(base, groups, carry).cuda()


def batch_hash(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate(model, windows, split):
    model.eval()
    sums = torch.zeros(4, 3, dtype=torch.float64, device="cuda")
    for x, target, mask, _ in data.batches(windows, "forecast", split):
        err = (model(x) - target).abs()
        for j, value in enumerate((err.square() * mask, err * mask, mask)):
            sums[:, j] += value.reshape(len(x), 4, -1).sum((0, 2), dtype=torch.float64)
    assert torch.isfinite(sums).all() and sums[:, 2].min() > 0
    total = sums.sum(dim=0)
    return dict(mse=(total[0] / total[2]).item(), mae=(total[1] / total[2]).item(),
                blocks=(sums[:, 0] / sums[:, 2]).tolist(), count=int(total[2]))


def check(model, x, base):
    assert state_hash(model.native.state_dict()) == base["initial"]["native"]
    assert state_hash(model.fields.state_dict()) == base["initial"]["parts"]["memory"]
    model.train()
    x = x[:3]
    with torch.no_grad():
        data.seed()
        plain = model.native(x, None)
        data.seed()
        torch.testing.assert_close(model(x), plain, atol=0, rtol=0)
    # The fused forward and backward must agree with explicit pair/history recurrence.
    short = x[:, :12]
    fused, ref = model.relations(short), model.relations(short, use_reference=True)
    torch.testing.assert_close(fused, ref, atol=8e-6, rtol=2e-5)
    probe = torch.randn_like(ref)
    grads = [torch.autograd.grad(t, model.fields.weight, probe)[0] for t in (fused, ref)]
    torch.testing.assert_close(*grads, atol=2e-3, rtol=5e-4)
    keep_grad = grads[0].chunk(5)[4].norm().item()
    assert (keep_grad > 0) == model.carry
    w = model.native.time.weight.detach().clone()
    w[0] = 0
    s = torch.randn(2, 7, *w.shape, device=x.device)
    shifted = w + weight_delta(s, w)
    torch.testing.assert_close(shifted.abs().sum(-1), w.abs().sum(-1).expand_as(shifted[..., 0]),
                               atol=1e-5, rtol=1e-5)
    assert (shifted * w >= 0).all() and torch.isfinite(shifted).all()
    return dict(fwd_max=(fused-ref).abs().max().item(), grad_max=(grads[0]-grads[1]).abs().max().item(),
                carry_grad=keep_grad)


@torch.no_grad()
def validation_diagnostics(model, windows):
    ids = torch.linspace(0, len(windows)-1, 128, device=windows.device).long()
    x, y = windows.index_select(0, ids).split(96, dim=1)
    actual, neutral, delta = model.forecast(x, diagnostics=True)
    row_mass = model.native.time.weight.abs().sum(-1).clamp_min(1e-30)
    return dict(relative_weight_change=(delta.abs().sum(-1) / row_mass).mean().item(),
                prediction_change=(actual-neutral).abs().mean().item(),
                active_mse=(actual-y).square().mean().item(),
                neutral_mse=(neutral-y).square().mean().item())


def train(name, groups, windows, baseline, root):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    model = build(groups, name == "memory")
    data.fix(root/"shared_init.json", {"state": state_hash(model.state_dict())})
    sample = next(data.batches(windows[0], "forecast", 0, 1))[0]
    checks = check(model, sample, baseline)
    best_file, last, result = [folder / f for f in ("best.pt", "resume.pt", "result.json")]
    if result.exists():
        rec = data.read(result)
        assert rec["best_sha"] == data.sha(best_file)
        return rec
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history, best, at = [], float("inf"), 0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        history, best, at = ck["history"], ck["best"], ck["at"]
        data.save(best_file, ck["best_model"])
    for ep in range(len(history)+1, 31):
        if ep - 1 - at >= 10:
            break
        torch.manual_seed(2021 + ep)
        model.train()
        order = []
        for j, (x,y,m,ids) in enumerate(data.batches(windows[0], "forecast", 0, ep)):
            if j == 0:
                first = batch_hash(ids,m,x,y)
            order.append(torch.cat((ids,m.flatten(1).to(torch.int32).sum(1))))
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(x)-y).square()*m).sum()/m.sum()
            loss.backward()
            clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            optimizer.step()
        sig = dict(first=first, order=batch_hash(torch.cat(order)))
        if str(ep) in baseline["orders"]:
            assert sig == baseline["orders"][str(ep)]
        data.fix(root/"orders"/f"{ep}.json", sig)
        val = evaluate(model, windows[1], 1)["mse"]
        if val <= best:
            best, at = val, ep
            data.save(best_file, model.state_dict())
        history.append(dict(epoch=ep, val=val, **sig))
        data.save(last, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history,
                             best=best, at=at, best_model=torch.load(best_file, map_location="cpu", weights_only=True)))
        print(name, ep, round(val, 6), at, flush=True)
    assert at == max(range(len(history)), key=lambda i: (-history[i]["val"], i)) + 1
    model.load_state_dict(torch.load(best_file, weights_only=True))
    model.eval()
    diag = validation_diagnostics(model, windows[1])
    assert diag["prediction_change"] > 0 and diag["relative_weight_change"] > 0
    rec = dict(epoch=at, epochs=len(history), val=best, history=history, checks=checks, diagnostics=diag,
               parameters=sum(p.numel() for p in model.parameters()), test=evaluate(model, windows[2], 2),
               best_sha=data.sha(best_file))
    data.put(result, rec)
    return rec


def main():
    root = data.RUN
    root.mkdir(parents=True, exist_ok=True)
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = Path(__file__).resolve().parent
        files = [source / n for n in ("run.py","readout.py","data.py","reference274.json","graphs/ETTh2.json","README.md")]
        files += [source.parent / n for n in ("model.py","helpers.py","relational_scan_266.py")]
        data.fix(root/"plan.json", {f.name: data.sha(f) for f in files})
        baseline = data.read(source/"reference274.json")
        series, borders, groups = data.load("ETTh2")
        assert groups == baseline["groups"]
        windows = data.windows(series.cuda(), borders, "forecast")
        reports = {n: train(n, groups, windows, baseline, root) for n in ("evidence","memory")}
        assert reports["evidence"]["parameters"] == reports["memory"]["parameters"]
        assert all(r["test"]["count"] == baseline["pure"]["test"]["count"] for r in reports.values())
        data.put(root/"results.json", reports)
        print("FINISHED", {k:v["test"] for k,v in reports.items()}, flush=True)


if __name__ == "__main__":
    main()
