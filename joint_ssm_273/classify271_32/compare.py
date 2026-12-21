"""Export matched 271-32 minus A3 classification scores. Reads verified run folders only."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify271_a3.compare import ROOT, read, verified, paired


def collect(a3, out):
    sources = {}
    specs = read(ROOT / "frozen271/archive.json")
    for mode in ("joint", "frozen"):
        for key, spec in sorted(specs.items()):
            dataset, kind = key.split("/")
            if dataset == "Libras":
                continue
            new = out / mode / key / "paced"
            if not (new / "metrics.json").is_file():
                continue
            parent = a3 / mode / key / "a_r2"
            if not (parent / "metrics.json").is_file():
                raise ValueError(f"Missing matched A3 folder for {key} ({mode})")
            ref, order = verified(parent, mode)
            rec = paired(new, mode, ref, order)
            if (rec["structure"] != "271-32" or ref["config"] != spec["config"]
                    or order[0] != spec["first_order"]
                    or rec["trainable"] - ref["trainable"] != 5184):
                raise ValueError(f"Check parent, order and parameter count for {key}")
            for tag, row in (("a3", ref), ("paced", rec)):
                if sources.setdefault((mode, tag), row["source"]) != row["source"]:
                    raise ValueError("Mixed source versions within a cohort")
                v = row["best"]
                if v["n"] <= 0 or abs(v["accuracy"] - v["correct"] / v["n"]) > 1.e-9:
                    raise ValueError("Inconsistent score and correct count")
            a, b = ref["best"], rec["best"]
            yield [mode, dataset, kind, 2021, b["n"], a["correct"], b["correct"],
                   a["accuracy"], b["accuracy"], 100*(b["correct"]-a["correct"])/b["n"],
                   ref["best_epoch"], rec["best_epoch"], rec["trainable"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a3", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = list(collect(args.a3, args.out))
    if not rows:
        parser.error("No completed 271-32 runs")
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["mode", "dataset", "core", "seed", "n", "a3_correct", "paced_correct",
                "a3_accuracy", "paced_accuracy", "delta_pp", "a3_epoch", "paced_epoch", "trainable"])
    w.writerows(rows)
    print(f"Verified {len(rows)} completed pairs", file=sys.stderr)


if __name__ == "__main__":
    main()
