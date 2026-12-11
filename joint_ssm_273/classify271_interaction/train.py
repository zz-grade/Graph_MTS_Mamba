"""Fit just the graph branch of 271 interaction ② from a paired pure checkpoint."""
import argparse
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "frozen271")]
from classify271_interaction.model import install
from frozen271 import train as engine
from helpers import digest, state_hash
from run import evaluate, file_hash, load_data, read, save


def prepare_donor(source, dest, expected_sha):
    """The archived trainer reads Pure from its own arm directory."""
    if source.resolve() == dest.resolve():
        raise ValueError("Choose a fresh output root separate from the baseline.")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "logits.pt"):
        original = (source / name).resolve(strict=True)
        target = dest / name
        if not target.exists():
            target.symlink_to(original)
        if file_hash(target) != file_hash(original):
            raise ValueError(f"Different existing donor {target}")
    if file_hash(dest / "best.pt") != expected_sha:
        raise ValueError("Pure checkpoint does not match metrics.json")
    history = read(source / "history.json")
    if not all("order" in row for row in history):
        history = [read(source / "orders" / f"{row['epoch']}.json") for row in history]
    if (dest / "history.json").exists() and read(dest / "history.json") != history:
        raise ValueError("Existing Pure history has different TRAIN orders")
    save(dest / "history.json", history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--core", choices=engine.CORES, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pure-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="Root of a separate experiment")
    mode.add_argument("--replay-dir", type=Path, help="Existing interaction8 no_feedback directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    print(engine.NOTICE, flush=True)
    key = args.dataset + "/" + args.core
    spec = read(ROOT / "frozen271/archive.json")[key]
    cfg = read(ROOT / "configs" / (args.dataset + ".json"))
    if digest(cfg) != spec["config"] or not cfg["members"]:
        raise ValueError("Expected matching nonempty batch-271 subgraphs")
    pure = read(args.pure_dir / "metrics.json")
    if file_hash(args.pure_dir / "best.pt") != pure["sha256"]:
        raise ValueError("Pure weights do not match their metrics")
    with tempfile.TemporaryDirectory() as tmp:
        data, hashes = load_data(cfg, args.data_root, tmp)
    published = {(r["dataset"], r["backbone"]): r for r in read(HERE / "results.json")["rows"]}
    reference = published.get((args.dataset, args.core))
    original_attach = engine.attach

    def attach(native, members, spec):
        net = install(original_attach(native, members, spec))
        if engine.frozen_hash(net) != spec["historical_base"]:
            raise ValueError("Frozen backbone differs from the paired 271 reference")
        if reference and state_hash(net.graph.inner_write.state_dict()) != reference["interaction_init"]:
            raise ValueError("Interaction initialization differs from the measured arm")
        return net

    if args.replay_dir:
        folder = args.replay_dir
        rec = read(folder / "metrics.json")
        if (rec["data"] != hashes or rec["baseline"] != spec["historical_base"]
                or rec["kind"] != args.core or rec["config"] != spec["config"]):
            raise ValueError("Checkpoint data or frozen backbone mismatch")
        if file_hash(folder / "best.pt") != rec["sha256"]:
            raise ValueError("Invalid graph checkpoint")
        native = engine.backbone(cfg, args.core)
        engine.restore(native, engine.load(args.pure_dir / "best.pt"))
        net = attach(native, cfg["members"], spec).eval()
        engine.restore(net, engine.load(folder / "best.pt"))
        test = DataLoader(data[1], batch_size=cfg["train"]["batch_size"])
        metrics, logits = evaluate(net, test, rec["micro"])
        target = engine.load(folder / "logits.pt")
        torch.testing.assert_close(logits, target, rtol=1e-4, atol=2e-5)
        assert torch.equal(logits.argmax(1), target.argmax(1))
        assert metrics["correct"] == rec["best"]["correct"]
        if reference and rec["sha256"] == reference["checkpoint_sha256"]:
            assert metrics["correct"] == reference["interaction8"]
        print(key, "replay", metrics["correct"], "/", len(logits),
              "max_logit_error", (logits-target).abs().max().item())
        return

    dest = args.out / args.dataset / args.core / "pure"
    prepare_donor(args.pure_dir, dest, pure["sha256"])
    sources = [HERE / f for f in ("model.py", "signals.py", "scan.py", "train.py")]
    sources += [ROOT / f for f in ("frozen271/model271.py", "frozen271/train.py", "run.py",
                                   "selection.py", "relational_scan_266.py", "model.py",
                                   "preprocess.py", "helpers.py", "lrc_scan.py")]
    identity = digest({str(path.relative_to(ROOT)): file_hash(path) for path in sources})
    with patch.object(engine, "attach", attach):
        engine.stage(cfg, spec, data, hashes, args.out, identity, pure)


if __name__ == "__main__":
    main()
