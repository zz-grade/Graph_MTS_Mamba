"""Read verified A/B TEST reports. No data files, PyTorch or GPU required."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from selection import AuthorSelector, NOTICE


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_arm(folder, mode):
    rec = read(folder / "metrics.json")
    hist = read(folder / "history.json")
    manifest = read(folder / "manifest.json")
    if (any(rec.get(k) != v for k, v in manifest.items()) or rec["mode"] != mode
            or rec["kind"] != folder.parent.name or rec["arm"] != folder.name
            or rec["notice"] != NOTICE or rec["epochs"] != len(hist)):
        raise ValueError(f"Manifest or training protocol mismatch: {folder}")
    checksum = hashlib.sha256()
    with (folder / "best.pt").open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            checksum.update(chunk)
    if rec["sha256"] != checksum.hexdigest():
        raise ValueError(f"Corrupt best checkpoint: {folder}")
    selector = AuthorSelector(patience=10)
    for ep, h in enumerate(hist, 1):
        if selector.stopped or h["epoch"] != ep:
            raise ValueError(f"Invalid stop/order: {folder}")
        q = h["selection"]
        selector.observe(q["accuracy"], q["loss"], ep)
    if (selector.best_epoch != rec["best_epoch"] or hist[selector.best_epoch-1]["report"] != rec["best"]
            or rec["best"]["accuracy"] != rec["best"]["correct"] / rec["best"]["n"]):
        raise ValueError(f"Selected/report epoch mismatch: {folder}")
    return rec, [h["order"] for h in hist]


def pairs(root, mode):
    rows, pending = [], []
    fields = ("source", "config", "data", "graph_members", "initial", "baseline", "parent_sha256",
              "shared", "micro", "torch", "seed", "dims", "mode", "notice")
    for cell in sorted((root / mode).glob("*/*")):
        if not cell.is_dir() or not any((cell / a).is_dir() for a in ("raw", "deep")):
            continue
        if not all((cell / a / "metrics.json").is_file() for a in ("raw", "deep")):
            pending.append(cell)
            continue
        (a, ha), (b, hb) = [load_arm(cell / arm, mode) for arm in ("raw", "deep")]
        count = min(len(ha), len(hb))
        key = cell.parent.name + "/" + cell.name
        if (not count or ha[:count] != hb[:count] or any(a[k] != b[k] for k in fields)
                or a["best"]["n"] != b["best"]["n"] or b["trainable"] - a["trainable"] != 2048):
            raise ValueError("Unpaired A/B runs: " + key)
        aa, bb = a["best"], b["best"]
        rows.append(dict(dataset=cell.parent.name, core=cell.name, mode=mode, seed=a["seed"],
                         n=aa["n"], raw_correct=aa["correct"], deep_correct=bb["correct"],
                         raw_acc_pct=100 * aa["accuracy"], deep_acc_pct=100 * bb["accuracy"],
                         deep_minus_raw_pp=100 * (bb["correct"] - aa["correct"]) / aa["n"],
                         raw_epoch=a["best_epoch"], deep_epoch=b["best_epoch"], common_epochs=count))
    return rows, pending


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "classify271_ab")
    p.add_argument("--mode", choices=("joint", "frozen"), default="joint")
    p.add_argument("--csv", type=Path, help="Optional new file; existing files are not overwritten")
    p.add_argument("--expect", type=int, help="Require this many complete nonempty pairs")
    args = p.parse_args()
    rows, pending = pairs(args.out, args.mode)
    print(NOTICE)
    print("Distinct graph pairs", len(rows), "| started but incomplete", len(pending))
    if args.expect is not None and (len(rows) != args.expect or pending):
        p.error("Unexpected number of complete pairs")
    if not rows:
        p.error("No completed A/B classification pair")
    print("dataset / core    A(raw)    B(deep)    B - A (pp)")
    for r in rows:
        print(r["dataset"], r["core"], f'{r["raw_acc_pct"]:.3f}% {r["deep_acc_pct"]:.3f}% '
              f'{r["deep_minus_raw_pp"]:+.3f}')
    delta = [r["deep_minus_raw_pp"] for r in rows]
    print("Macro by dataset x backbone | A %.4f%% | B %.4f%% | B-A %+.4f pp | B wins/ties/losses %d/%d/%d" %
          (statistics.mean(r["raw_acc_pct"] for r in rows), statistics.mean(r["deep_acc_pct"] for r in rows),
           statistics.mean(delta), sum(x > 0 for x in delta), delta.count(0), sum(x < 0 for x in delta)))
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
