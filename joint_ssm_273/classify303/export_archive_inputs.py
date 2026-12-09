"""Design-side export from archived 210/212 support, original UEA TRAIN and 139 cache."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from verify_inputs import ROOT, digest, fingerprint, sha


FIRST = "NATOPS RacketSports FingerMovements ArticularyWordRecognition HandMovementDirection Cricket PhonemeSpectra".split()
EXTRA = "JapaneseVowels SpokenArabicDigits Heartbeat FaceDetection InsectWingbeat MotorImagery PEMS-SF DuckDuckGeese".split()


def extract(name, project, data):
    archive = project/"experiment_archive"
    f = archive/"212_fixed_vs_intersection_uea30/preparation"/(name+".json")
    if not f.is_file():
        f = archive/"210_threshold_sampled_support/uea30/preparation"/(name+".json")
    prep = json.loads(f.read_bytes())
    original = archive/"139_probabilistic_member_edges/uea30"/name
    selection = json.loads((original/"selection.json").read_bytes())
    upstream = sha(original/"edge_existence.npz")
    selected_sha = sha(original/"selection.json")
    support = prep["support"]
    if (prep["name"] != name or support["dataset"] != name or
        prep.get("source_edges_sha256", prep.get("edges_sha256")) != upstream or
        prep.get("source_selection_sha256", prep.get("selection_sha256")) != selected_sha or
        selection["evidence"]["draws"]["scope_sha256"] != upstream):
        raise ValueError(f"{name}: archived upstream evidence disagrees")
    cfg = json.loads((ROOT/"configs"/(name+".json")).read_bytes())
    d = cfg["model"]["enc_in"]
    edges = list(map(tuple,support["backbone_edges"]))
    if (edges != sorted(set(edges)) or any(not (0 <= i < j < d) for i,j in edges)
        or len(support["classes"]) != d or selection["variables"] != d):
        raise ValueError(f"{name}: invalid variable indices")
    path = data/name/(name+"_TRAIN.ts")
    raw_hash = sha(path)
    if cfg["original_sha"].get("TRAIN", raw_hash) != raw_hash:
        raise ValueError(f"{name}: existing TRAIN SHA mismatch")
    gen = selection["spec"]["train_generation"]
    folder = project/"data/uea_cache"/name/gen
    cached = [np.load(folder/("TRAIN_"+kind+".npy"), mmap_mode="r", allow_pickle=False)
              for kind in ("x","y","lengths")]
    train = fingerprint(path, d, cached)
    union = set(edges)
    for members in cfg["members"]:
        union.update(combinations(sorted(members), 2))
    row = dict(edges=edges, receipt_hash=sha(f), upstream=upstream,
               receipt_path=f.relative_to(project).as_posix(), selection_sha256=selected_sha,
               generation=gen, train=dict(sha256=raw_hash, **train), variable_order=list(range(d)),
               panel="first7" if name in FIRST else "extension",
               edges_sha256=digest(edges), members_sha256=digest(cfg["members"]),
               union_edges=len(union), union_sha256=digest(sorted(union)))
    if name in FIRST[:2]:
        anchor = json.loads((ROOT/"classify295/candidates.json").read_bytes())[name]
        if any(row[k] != anchor[k] for k in ("receipt_hash","upstream")) or edges != list(map(tuple,anchor["edges"])):
            raise ValueError(f"{name}: 295 reference mismatch")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    for name in FIRST + EXTRA:
        result[name] = extract(name,args.project,args.data_root)
        print(name, len(result[name]["edges"]), result[name]["train"], flush=True)
    args.out.write_text("{\n" + ",\n".join(json.dumps(k) + ":" + json.dumps(v,separators=(",",":"))
                                          for k,v in result.items()) + "\n}\n", encoding="utf8")
