"""Export verified W-minus-A3 TEST pairs. No accelerator required."""
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify271_ab.pairs import load_arm, read, ROOT

ARMS = ("w1_sum", "w2_scale", "w3_gate", "w4_split")
FIELDS = ("seed", "config", "data", "kind", "mode", "initial", "graph_members",
          "baseline", "shared", "parent_sha256", "micro", "torch", "notice", "dims")


def verified(folder, mode):
    rec, order = load_arm(folder, mode)
    if rec["seed"] != 2021 or not order or not (folder / "logits.pt").stat().st_size:
        raise ValueError("Incomplete or incompatible run")
    if bool(rec["parent_sha256"]) != (mode == "frozen"):
        raise ValueError("Unexpected Pure parent")
    return rec, order


def paired(folder, mode, ref, seq):
    rec, order = verified(folder, mode)
    for key in FIELDS:
        if rec[key] != ref[key]:
            raise ValueError(f"Pair mismatch in {key}")
    if rec["best"]["n"] != ref["best"]["n"] or any(x != y for x,y in zip(order,seq)):
        raise ValueError("TEST size or TRAIN order mismatch")
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a3", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    table = csv.writer(sys.stdout, lineterminator="\n")
    table.writerow(["mode","dataset","core","arm","seed","n","a3_correct","correct",
                    "a3_accuracy","accuracy","delta_pp","a3_epoch","epoch","trainable"])
    sources = {}
    rows = []
    for mode in ("joint", "frozen"):
        for key in sorted(read(ROOT / "frozen271/archive.json")):
            dataset, core = key.split("/")
            if dataset == "Libras":
                continue
            refdir = args.a3 / mode / key / "a_r2"
            if not (refdir / "metrics.json").is_file():
                continue
            ref, seq = verified(refdir, mode)
            for arm in ARMS:
                folder = args.out / mode / key / arm
                if not (folder / "metrics.json").is_file():
                    continue
                rec = paired(folder, mode, ref, seq)
                for group, result in (("a3",ref),("new",rec)):
                    if sources.setdefault(group,result["source"]) != result["source"]:
                        raise ValueError("Mixed code versions within a cohort")
                a, b = ref["best"], rec["best"]
                rows.append([mode,dataset,core,arm,2021,b["n"],a["correct"],b["correct"],
                            a["accuracy"],b["accuracy"],100*(b["accuracy"]-a["accuracy"]),
                            ref["best_epoch"],rec["best_epoch"],rec["trainable"]])
    table.writerows(rows)
    print(f"Verified {len(rows)}/1160 pairs", file=sys.stderr)


if __name__ == "__main__":
    main()
