"""Verify published TRAIN inputs; optionally run the original 296 selector for one dataset."""
import argparse
import hashlib
from itertools import combinations
import json
import struct
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from preprocess import _rows


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fingerprint(path, dimensions, cached=None):
    h = hashlib.sha256(b"303-ts-v1\0")
    count = 0
    shortest, longest = None, 0
    for index, (row, label, length) in enumerate(_rows(path)):
        label_bytes = label.encode("utf8")
        if len(row) != dimensions:
            raise ValueError(f"{path}: unexpected channel count in sample {index}")
        h.update(struct.pack("<QQQ", dimensions, length, len(label_bytes)))
        h.update(label_bytes)
        if cached is not None:
            x, y, lengths = cached
            if lengths[index] != length or str(y[index]) != label:
                raise ValueError(f"{path}: historical case {index} label or length differs")
        for j, field in enumerate(row):
            a = np.fromstring(field.replace("?", "nan"), sep=",", dtype="<f8")
            if len(a) != length or np.isinf(a).any():
                raise ValueError(f"{path}: malformed sample {index} channel {j}")
            a[np.isnan(a)] = np.nan
            h.update(a.tobytes())
            if cached is not None and not np.array_equal(a.astype(np.float32), x[index,:length,j], equal_nan=True):
                raise ValueError(f"{path}: historical case {index} channel {j} differs")
        shortest = length if shortest is None else min(length, shortest)
        longest = max(longest, length)
        count += 1
    if not count or (cached is not None and any(len(a) != count for a in cached)):
        raise ValueError(f"{path}: unexpected case count")
    return dict(numeric_sha256=h.hexdigest(), samples=count, min_length=shortest, max_length=longest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--select-groups", type=Path, metavar="OUTPUT_DIR")
    args = parser.parse_args()
    name = args.dataset
    source = json.loads((HERE/"candidate_inputs.json").read_text(encoding="utf8"))[name]
    cfg = json.loads((ROOT/"configs"/(name+".json")).read_text(encoding="utf8"))
    path = args.data_root/name/(name+"_TRAIN.ts")
    raw_hash = sha(path)
    meta = source["train"]
    d = cfg["model"]["enc_in"]
    if list(range(d)) != source["variable_order"] or digest(cfg["members"]) != source["members_sha256"]:
        raise ValueError("Configuration variables or original groups differ")
    edges = list(map(tuple, source["edges"]))
    if sorted(set(edges)) != edges or any(not (0 <= i < j < d) for i,j in edges) or digest(source["edges"]) != source["edges_sha256"]:
        raise ValueError("Invalid support edge table")
    union = set(edges)
    for members in cfg["members"]:
        union.update(combinations(sorted(members), 2))
    if len(union) != source["union_edges"] or digest(sorted(union)) != source["union_sha256"]:
        raise ValueError("Candidate union differs from the design machine")
    measured = fingerprint(path, d)
    if measured != {k:meta[k] for k in ("numeric_sha256","samples","min_length","max_length")}:
        raise ValueError(f"{name}: TRAIN mismatch; measured {measured}, expected {meta}")
    if name in ("RacketSports","NATOPS"):
        anchor = json.loads((ROOT/"classify295/candidates.json").read_text(encoding="utf8"))[name]
        if any(source[k] != anchor[k] for k in ("edges","receipt_hash","upstream")):
            raise ValueError("295 reference differs")
    print(name, len(edges), "skeleton edges;", source["union_edges"], "296 candidate edges; TRAIN",
          "byte-identical" if raw_hash == meta["sha256"] else "numeric-identical only", raw_hash, flush=True)
    if args.select_groups is None:
        return
    if source["panel"] != "first7":
        raise ValueError("Expansion dataset: variable-length and resource checks are pending; verification only")
    from classify296 import compare
    output = args.select_groups
    output.mkdir(parents=True, exist_ok=True)
    target = output/(name+".json")
    if target.exists():
        raise FileExistsError(target)
    # 296 reads only TRAIN, cfg.members and candidates. Isolate its input lookup
    # so archived configs/295 candidates and their protocol hashes stay intact.
    with tempfile.TemporaryDirectory(dir=output) as directory:
        work = Path(directory)
        (work/"configs").mkdir()
        (work/"classify295").mkdir()
        cfg = dict(cfg, original_sha={"TRAIN":raw_hash})
        (work/"configs"/target.name).write_text(json.dumps(cfg), encoding="utf8")
        (work/"classify295/candidates.json").write_text(json.dumps({name:source}), encoding="utf8")
        with patch.object(compare, "ROOT", work):
            compare.run_dataset(name, args.data_root, work)
        candidate = json.loads((work/target.name).read_text(encoding="utf8"))
        if candidate["train_sha"] != raw_hash or digest(candidate["universe"]) != source["union_sha256"]:
            raise ValueError("296 output TRAIN or candidate union mismatch")
        (work/target.name).rename(target)


if __name__ == "__main__":
    main()
