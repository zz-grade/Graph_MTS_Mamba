"""One process, one visible RTX 4090, one dataset/backbone/horizon triplet."""
import argparse
import csv
import gc
import sys
from pathlib import Path
from unittest.mock import patch

from protocol import (ARMS, L, PARENT, SEED, Case, check_data, check_lock, code_id,
                      cuts, digest, graph_path, load, raw_csv, require, save, sha,
                      test_record, validate_metrics, validation, windows)

SRC = PARENT / "src"
sys.path[:0] = [str(SRC), str(PARENT), str(PARENT.parent / "triplet271-1208/src/joint_ssm_273")]
import numpy as np
import torch
from torch import nn
from forecast282 import data
from forecast282.run import batch_hash
from forecast285.models import backbone
from forecast286 import run as forecast
from frozen271 import model271
from helpers import state_hash
from model import Extended
import input271


def load_series(raw, name):
    """The same normalization paths and graph order as transfer271_input/worker.py."""
    if name == "ETTh2":
        with patch.object(data, "DATA", raw):
            series, _, groups = data.load(name)
        return series, groups
    md = load(graph_path(name))
    with raw_csv(raw, name).open(encoding="latin1", newline="") as f:
        reader = csv.reader(f)
        columns = next(reader)
        values = np.asarray([row[1:] for row in reader], dtype=np.float64)
    require(columns == md["columns"] and list(values.shape) == md["shape"]
            and np.isfinite(values).all(), "Column order, dimensions or values changed")
    train = values[:md["borders"][1]]
    mean, std = train.mean(0), train.std(0)
    np.testing.assert_allclose(mean, md["train_mean"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(std, md["train_std"], rtol=1e-12, atol=1e-12)
    z = (values[:md["borders"][-1]] - mean) / np.where(std == 0, 1., std)
    return torch.from_numpy(z.astype("float32")), md["graph"]["members"]


def native96(kind, d):
    if d == 7:
        return data.Regressor(7, "forecast", kind) if kind == "mamba2" else backbone(kind)
    if kind in ("mamba2", "lru"):
        return data.Regressor(d, "forecast", kind)
    model = Extended(dict(enc_in=d, num_kernels=3, seq_len=L, dropout=.1, num_class=d), kind)
    net = nn.Module()
    net.embedding, net.seq = model.embedding, model.seq
    net.out = nn.Linear(128, d)
    net.time = nn.Linear(L, L)
    return net


@torch.no_grad()
def resize_head(old, h):
    """Keep all shared initial rows. Extension rows share an independent CPU draw."""
    require(old.weight.shape == (L, L) and old.bias.shape == (L,), "Different native temporal head")
    if h == 96:
        return old
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED + 720)
        bank = nn.Linear(L, 720)
        bank.weight[:L].copy_(old.weight)
        bank.bias[:L].copy_(old.bias)
        layer = nn.Linear(L, h)
        layer.weight.copy_(bank.weight[:h])
        layer.bias.copy_(bank.bias[:h])
    return layer


class Pure(nn.Module):
    carry = False

    def __init__(self, c, d):
        super().__init__()
        data.seed()
        self.native = native96(c.core, d).cuda()
        self.base_init = state_hash(self.native.state_dict())
        if c.name == "ETTh2":
            require(self.base_init == load(SRC/"forecast285/audit.json")[c.core]["init_hash"],
                    f"{c.key}: parent initial weights changed")
        self.native.time = resize_head(self.native.time, c.h).cuda()
        self.h = c.h

    def forward(self, x, drop):
        emb = self.native.embedding
        u = (emb.value_embedding(x) + emb.position_embedding(x)) * drop
        y = self.native.out(self.native.seq(u))
        pred = self.native.time(y.transpose(1, 2)).transpose(1, 2)
        require(pred.shape == (len(x), self.h, x.shape[-1]), "Unexpected prediction shape")
        return pred


@torch.no_grad()
def evaluate(net, block, split, c):
    """Score the full horizon and disjoint lead bands in one stream of predictions."""
    net.eval()
    ends = cuts(c.h)
    totals = torch.zeros(2, c.h, device=block.device, dtype=torch.float64)
    # Preserve the parent reduction order for the checkpoint criterion, including paper96.
    full = torch.zeros(2, device=block.device, dtype=torch.float64)
    n = 0
    for x, y, valid, _ in data.batches(block, "forecast", split):
        require(valid.all().item() and y.shape == (len(x), c.h, x.shape[-1]), "Target mismatch")
        for xj, yj in zip(x.split(24), y.split(24)):
            pred = net(xj, xj.new_ones(len(xj), L, 128))
            require(pred.shape == yj.shape, "Prediction/target broadcasting is forbidden")
            err = pred - yj
            for j, error in enumerate((err.square(), err.abs())):
                full[j] += error.sum(dtype=torch.float64)
                totals[j] += error.sum((0, 2), dtype=torch.float64)
            n += len(xj) * xj.shape[-1]
    totals = totals.cpu()

    def part(lo, hi):
        count = n * (hi-lo)
        mse, mae = (totals[:, lo:hi].sum(1)/count).tolist()
        return dict(mse=mse, mae=mae, count=count)

    mse, mae = (full/(n*c.h)).tolist()
    scores = dict(mse=mse, mae=mae, count=n*c.h)
    scores["bands"] = {str(b): part(a, b) for a, b in zip([0]+ends, ends)}
    validate_metrics(scores, c, split)
    return scores


def expected_order(n, d, h, epoch):
    gen = torch.Generator(device="cuda").manual_seed(SEED+epoch)
    ids = torch.randperm(n, device="cuda", generator=gen)
    signature = torch.cat([torch.cat([a, torch.full_like(a, d*h)]) for a in ids.split(data.BS)])
    return batch_hash(ids), batch_hash(signature)


def train_val(c, job, blocks, groups, d, init):
    old_epoch = forecast.run_epoch

    def epoch(net, block, split, ep=0, optimizer=None):
        if split == 2:
            # Both parent trainers normally call TEST after selection. Defer until the grid is locked.
            require(block is None and optimizer is None, "TEST visible to the fit stage")
            return None
        if split == 1:
            return evaluate(net, block, split, c)
        require(split == 0 and optimizer is not None, "Unexpected training call")

        def verify_shape(module, args, output):
            require(output.shape == (len(args[0]), c.h, d), "TRAIN shape mismatch")

        hook = net.register_forward_hook(verify_shape)
        try:
            return old_epoch(net, block, split, ep, optimizer)
        finally:
            hook.remove()

    results = {}
    for arm in ARMS:
        case = job / arm
        folder = case / c.core / arm
        final = folder / "result.json"
        if final.is_file():
            rec = load(final)
        elif arm == "pure":
            with patch.object(data, "RUN", case), patch.object(forecast, "run_epoch", epoch), \
                 patch.object(forecast, "ParallelForecast", lambda *_: Pure(c, d)):
                rec = forecast.fit(c.core, "pure", groups, blocks, init, [])
        else:
            rec = input271.fit(Pure(c, d), c.core, "forecast", arm, groups, blocks, case, epoch)
        require(sha(folder/"best.pt") == rec["sha"] and rec["test"] is None, "Checkpoint mismatch")
        validate_metrics(rec["val"], c, 1)
        history = load(folder/"history.json")
        best = min(history, key=lambda r: (r["val"]["mse"], -r["epoch"]))
        require(best["epoch"] == rec["epoch"] and best["val"] == rec["val"]
                and len(history) == rec["epochs"], "VAL selection mismatch")
        for row in history:
            order = row if arm == "pure" else row["train"]
            require(order["order"] == expected_order(len(blocks[0]), d, c.h, row["epoch"])[1],
                    f"{c.key}/{arm}: training order drift")
        save(case/"verified.json", dict(sha=rec["sha"], epoch=rec["epoch"], split="VAL"), True)
        results[arm] = rec
        gc.collect()
        torch.cuda.empty_cache()
    return results


def evaluate_test(c, job, out, block, groups, d, rec):
    check_lock(out, c, rec)
    if (job/"test.json").exists():
        test_record(out, c, rec)
        return
    weights = {a: job/a/c.core/a/"best.pt" for a in ARMS}
    for arm, path in weights.items():
        require(sha(path) == rec["arms"][arm]["sha"], "Wrong weights for TEST")
    pure = Pure(c, d)
    pure.load_state_dict(torch.load(weights["pure"], weights_only=True, map_location="cpu"))
    pure.requires_grad_(False).eval()
    frozen = state_hash(pure.native.state_dict())
    scores = {}
    for arm in ARMS:
        part = job/f"test_{arm}.json"
        if part.is_file():
            previous = load(part)
            require(previous["val_sha256"] == digest(rec), "Unmatched partial test")
            scores[arm] = previous["metrics"]
            validate_metrics(scores[arm], c, 2)
            continue
        if arm == "pure":
            net = pure
        else:
            require(frozen == rec["arms"][arm]["frozen_hash"], "Different frozen parent")
            net = input271.Input271(pure, "forecast", c.core, groups, arm).cuda()
            model271.restore(net.graph_model, torch.load(weights[arm], weights_only=True, map_location="cpu"))
        scores[arm] = evaluate(net, block, 2, c)
        require(frozen == state_hash(pure.native.state_dict()), "Pure weights changed during test")
        save(part, dict(val_sha256=digest(rec), metrics=scores[arm]), True)
        del net
    save(job/"test.json", dict(val_sha256=digest(rec), scores=scores), True)
    test_record(out, c, rec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "test", "smoke"))
    parser.add_argument("key")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel, name, kind, size = args.key.split("--")
    c = Case(name, kind, int(size[1:]), panel)
    require(c.key == args.key and __debug__, "Invalid case or Python -O")
    require(torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(), "Bind one 4090")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(21248 * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    require((data.L, data.BS, data.SEED) == (L, 128, SEED), "Parent training protocol changed")
    check_data(args.raw, [name])
    job = c.path(args.out)
    rec = None
    if args.stage == "test":
        rec = validation(args.out, c)
        check_lock(args.out, c, rec)
    series, groups = load_series(args.raw, name)
    d = series.shape[-1]
    end = c.spec()["borders"][3 if rec else 2]
    blocks = windows(series[:end].cuda(), c, (2,) if rec else (0, 1))
    pure = Pure(c, d)
    init = state_hash(pure.native.state_dict())
    base = pure.base_init
    spec = dict(spec=c.spec(), code=code_id(), native_init=init, base_init=base,
                torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    if args.stage == "smoke":
        pure.requires_grad_(False).eval()
        x, y = next(data.batches(blocks[0][:4], "forecast", 0))[:2]
        for arm in ARMS[1:]:
            net = input271.Input271(pure, "forecast", kind, groups, arm).cuda()
            input271.check_entry(net, pure, x)
            pred = net(x, x.new_ones(len(x), L, 128))
            require(pred.shape == y.shape == (len(x), c.h, d), "Smoke target mismatch")
            grad, = torch.autograd.grad((pred - y).square().mean(), net.graph_model.read_pair.weight)
            require(torch.isfinite(grad).all() and grad.norm().item() > 0, "Smoke gradient missing")
        print("smoke OK", c.key, tuple(y.shape))
        return
    save(job/"spec.json", spec, True)
    del pure
    if rec is not None:
        evaluate_test(c, job, args.out, blocks[2], groups, d, rec)
    else:
        arms = train_val(c, job, blocks, groups, d, init)
        order = expected_order(len(blocks[0]), d, c.h, 1)[0]
        save(job/"val.json", dict(**spec, epoch1_ids=order, arms=arms), True)
        validation(args.out, c)
    print("verified", args.stage, c.key, flush=True)


if __name__ == "__main__":
    main()
