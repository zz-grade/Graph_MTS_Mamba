"""Supervised UEA classification. A write-back ablations. From the joint_ssm_273 directory."""
import argparse
import gc
from pathlib import Path
import sys
import tempfile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from classify271_a3.classifier import ROOT, build, shared_hash, original
from classify271_a3.writeback import ARMS
from helpers import capture_rng, digest, reset, restore_rng, state_hash
from run import CORES, batches, evaluate, file_hash, load_data, read, save
from selection import AuthorSelector, NOTICE


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def source_hash():
    paths = [ROOT / p for p in ("model.py", "run.py", "relational_scan_266.py", "lrc_scan.py",
             "selection.py", "helpers.py", "preprocess.py", "frozen271/model271.py",
             "frozen271/archive.json", "pilot_orders.json")]
    paths += [HERE / p for p in ("writeback.py", "classifier.py", "train.py")]
    paths += [ROOT / "classify271_ab" / p for p in ("classifier.py", "relation.py")]
    return digest({p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths})


def checked_pure(root, cfg, hashes, kind):
    """Accept original frozen271 Pure or an equally verified full classification state."""
    path = root / cfg["dataset"] / kind / "pure"
    r = read(path / "metrics.json")
    m = read(path / "manifest.json")
    h = read(path / "history.json")
    wanted = dict(kind=kind, arm="pure", initial=cfg["initial"][kind],
                  config=digest(cfg), seed=2021, data=hashes, notice=NOTICE)
    # Archived 271 Pure configurations have a single-core initialization map.
    narrow = dict(cfg, initial={kind: cfg["initial"][kind]})
    if m.get("config") == digest(narrow):
        wanted["config"] = digest(narrow)
    if (any(m.get(k) != v for k, v in wanted.items()) or any(r.get(k) != v for k, v in m.items())
            or file_hash(path / "best.pt") != r["sha256"] or len(h) != r["epochs"]
            or not 1 <= r["best_epoch"] <= len(h) or h[r["best_epoch"]-1]["report"] != r["best"]):
        raise ValueError(f"Invalid Pure reference: {path}")
    weights = load(path / "best.pt")
    # run.py saves the whole classifier; frozen271/train.py saves only parameters.
    return weights, r, [v["order"] for v in h]


def probe(net, arm, mode, train, micro, spec):
    """Disposable check. Never use the probe weights for optimization."""
    reset()
    if digest([idx.tolist() for *_, idx in train]) != spec["first_order"]:
        raise RuntimeError("TRAIN order mismatch")
    x, mask, y, _ = next(batches(train))
    n = min(micro, 3, len(y))
    x, mask, y = x[:n], mask[:n], y[:n].cuda()
    net.train()
    if arm != "pure":
        if net.native.training != (mode == "joint") or net.embedding.training != (mode == "joint"):
            raise RuntimeError("Unexpected dropout mode")
        with torch.no_grad():
            reset()
            expected = net.native(net.embedding(x), mask)
            reset()
            torch.testing.assert_close(net(x, mask), expected, atol=0, rtol=0)
            net.read_pair.weight[:, 128:].copy_(.25 * torch.eye(128, device=x.device))
            if arm == "w4_split":
                net.read_pair.weight[:, :128].copy_(.25 * torch.eye(128, device=x.device))
    logits = net(x, mask)
    F.cross_entropy(logits, y).backward()
    for k, p in net.named_parameters():
        if p.requires_grad:
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError("Missing/nonfinite gradient: " + k)
            if ("edge_map" in k or "project" in k or "fields2" in k) and p.grad.norm() == 0:
                raise RuntimeError("Zero gradient: " + k)
        elif p.grad is not None:
            raise RuntimeError("Unexpected gradient: " + k)
    if arm in ("w1_sum", "w2_scale", "w3_gate"):
        grad = net.read_pair.weight.grad
        assert grad[:, :128].count_nonzero() == 0 and grad[:, 128:].count_nonzero() > 0
    return list(logits.shape)


def fit(args, cfg, spec, data, hashes, source, arm, parent, shared, orders):
    name, kind, opt = cfg["dataset"], spec["kind"], cfg["train"]
    mode, size = args.mode, opt["batch_size"]
    micro = args.micro or (1 if name in ("MotorImagery", "PEMS-SF", "DuckDuckGeese") else cfg["micro"])
    if not (opt["seed"] == 2021 and opt["patience"] == 10 and 1 <= micro <= size):
        raise ValueError("Expected seed 2021, patience 10 and 1 <= micro <= batch size")
    train, test = [DataLoader(ds, batch_size=size, shuffle=(i == 0), num_workers=0)
                   for i, ds in enumerate(data)]
    net = build(cfg, spec, arm, mode, parent[0] if parent else None)
    if arm != "pure":
        common = shared_hash(net)
        if shared.setdefault("initial", common) != common:
            raise RuntimeError("A3 parent parameters differ")
        base = net.base_hash()
    else:
        common, base = None, state_hash(net.state_dict())
    if base != shared.setdefault("base", base):
        raise RuntimeError("Backbones differ")
    ident = dict(source=source, config=digest(cfg), data=hashes, kind=kind, arm=arm, mode=mode,
                 seed=2021, initial=cfg["initial"][kind], baseline=base, shared=common,
                 graph_members=digest(cfg["members"]), dims=[16, 32, 64, 128] if common else None,
                 micro=micro, notice=NOTICE, torch=str(torch.__version__),
                 parent_sha256=parent[1]["sha256"] if parent is not None else None,
                 trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
    print(name, kind, arm, mode, "micro", micro, "trainable", ident["trainable"], flush=True)
    if args.check:
        print("CHECK OK", probe(net, arm, mode, train, micro, spec), flush=True)
        return

    folder = args.out / mode / name / kind / arm
    folder.mkdir(parents=True, exist_ok=True)
    manifest, resume, best, history, result = (folder / n for n in
        ("manifest.json", "resume.pt", "best.pt", "history.json", "metrics.json"))
    if manifest.exists():
        if read(manifest) != ident:
            raise RuntimeError(f"Experiment changed, choose a new output directory: {folder}")
    elif any(folder.iterdir()):
        raise RuntimeError(f"Unknown existing output in {folder}")
    else:
        save(manifest, ident)

    def record_order(ep, sig):
        if orders.setdefault(ep, sig) != sig:
            raise RuntimeError(f"{name}/{kind}/{arm} TRAIN order differs at epoch {ep}")

    if result.exists():
        r, hist = read(result), read(history)
        if (any(r[k] != v for k, v in ident.items()) or r["epochs"] != len(hist)
                or r["sha256"] != file_hash(best) or r["best"] != hist[r["best_epoch"] - 1]["report"]):
            raise RuntimeError("Invalid previous result: " + str(folder))
        for row in hist:
            record_order(row["epoch"], row["order"])
        print("Already complete", r["best"], flush=True)
        return
    parts = [net] if mode == "joint" else original.blocks(net)
    opts = [torch.optim.RAdam(p.parameters(), lr=opt["learning_rate"], weight_decay=opt["weight_decay"])
            for p in parts]
    selector = AuthorSelector(patience=10)
    hist, selected = [], None
    reset(2021)
    if resume.exists():
        ck = load(resume)
        if ck["identity"] != ident or len(ck["opts"]) != len(opts):
            raise RuntimeError("Incompatible resume")
        original.restore(net, ck["model"])
        for optimizer, state in zip(opts, ck["opts"]):
            optimizer.load_state_dict(state)
        selector.__dict__.update(ck["selector"])
        hist, selected = ck["history"], ck["selected"]
        for row in hist:
            record_order(row["epoch"], row["order"])
        restore_rng(ck["rng"])
        del ck
    for ep in range(len(hist) + 1, opt["epochs"] + 1):
        if selector.stopped:
            break
        net.train()
        order = []
        for x, m, y, idx in batches(train):
            order.append(idx.tolist())
            for optimizer in opts:
                optimizer.zero_grad(set_to_none=True)
            for xx, mm, yy in zip(x.split(micro), m.split(micro), y.split(micro)):
                loss = F.cross_entropy(net(xx, mm), yy.cuda())
                (loss * (len(yy) / len(y))).backward()
            for block, optimizer in zip(parts, opts):
                torch.nn.utils.clip_grad_norm_(block.parameters(), opt["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
        sig = digest(order)
        record_order(ep, sig)
        first, _ = evaluate(net, test, micro)
        second, _ = evaluate(net, test, micro)
        weights = original.trainable(net)
        if selector.observe(first["accuracy"], first["loss"], ep):
            selected = weights
        hist.append(dict(epoch=ep, order=sig, selection=first, report=second))
        # Recovery is atomic even if interrupted between a best epoch and history.json.
        save(resume, dict(identity=ident, model=weights, selected=selected, history=hist,
                          selector=vars(selector), opts=[o.state_dict() for o in opts], rng=capture_rng()))
        save(history, hist)
        print(name, kind, arm, ep, second["correct"], selector.best_epoch, flush=True)
    original.restore(net, selected)
    measured, z = evaluate(net, test, micro)
    reported = hist[selector.best_epoch - 1]["report"]
    if measured["correct"] != reported["correct"] or abs(measured["loss"] - reported["loss"]) > 1.e-5:
        raise RuntimeError("Checkpoint replay differs from reported TEST values")
    if mode == "frozen" and net.base_hash() != base:
        raise RuntimeError("Frozen backbone changed")
    save(history, hist)
    save(best, selected)
    save(folder / "logits.pt", z)
    save(result, dict(**ident, best=reported, best_epoch=selector.best_epoch,
                      epochs=len(hist), sha256=file_hash(best)))
    print("DONE", name, kind, arm, selector.best_epoch, reported, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["RacketSports"])
    p.add_argument("--cores", nargs="+", choices=CORES, default=["lru"])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=["a_r2"])
    p.add_argument("--mode", choices=("joint", "frozen"), default="joint")
    p.add_argument("--pure-root", type=Path, help="Frozen only: directory containing DATASET/CORE/pure")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "classify271_a3")
    p.add_argument("--micro", type=int, help="Apply the same cap to every arm in this call")
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("INDEX", "COUNT"))
    p.add_argument("--check", action="store_true", help="TRAIN probes only. No fits or checkpoint writes.")
    args = p.parse_args()
    i, n = args.shard
    if not 0 <= i < n or (args.micro is not None and args.micro < 1):
        p.error("Use 0 <= INDEX < COUNT and a positive microbatch")
    if (args.mode == "frozen") != (args.pure_root is not None) or (args.mode == "frozen" and "pure" in args.arms):
        p.error("Frozen only: specify --pure-root and omit pure from --arms")
    if not torch.cuda.is_available() or not __debug__:
        p.error("CUDA and standard (non-optimized) Python are required")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    known = read(ROOT / "configs/uea30.json")
    names = known if args.datasets == ["all"] else args.datasets
    if set(names) - set(known) or any(len(v) != len(set(v)) for v in (names, args.cores, args.arms)):
        p.error("Unknown or duplicate dataset, core or arm")
    if "BasicMotions" in names and set(names) != set(known):
        p.error("BasicMotions is reserved for the full UEA30 run")
    specs = read(ROOT / "frozen271/archive.json")
    pilot = read(ROOT / "pilot_orders.json")
    source = source_hash()
    print(NOTICE, flush=True)
    for j, name in enumerate(names):
        kinds = [k for u, k in enumerate(args.cores) if (j * len(args.cores) + u) % n == i]
        if not kinds:
            continue
        cfg = read(ROOT / "configs" / (name + ".json"))
        arms = args.arms
        if not cfg["members"]:
            print(name, "empty graph: Libras uses Pure only, excluded from distinct-graph pairs")
            arms = [arm for arm in arms if arm == "pure"]
            if not arms:
                continue
        with tempfile.TemporaryDirectory() as tmp:
            data, hashes = load_data(cfg, args.data_root, tmp)
            for kind in kinds:
                key = name + "/" + kind
                spec = specs[key]
                if cfg["dataset"] != name or digest(cfg) != spec["config"] or spec["kind"] != kind:
                    raise RuntimeError("Unexpected classification config " + key)
                parent = checked_pure(args.pure_root, cfg, hashes, kind) if args.pure_root else None
                orders = {1: spec["first_order"]}
                for check in (pilot.get(key, []), parent[2] if parent else []):
                    for ep, sig in enumerate(check, 1):
                        if orders.setdefault(ep, sig) != sig:
                            raise RuntimeError("Conflicting reference TRAIN orders: " + key)
                shared = {}
                for arm in arms:
                    fit(args, cfg, spec, data, hashes, source, arm, parent, shared, orders)
                    gc.collect()
                    torch.cuda.empty_cache()
            del data


if __name__ == "__main__":
    main()
