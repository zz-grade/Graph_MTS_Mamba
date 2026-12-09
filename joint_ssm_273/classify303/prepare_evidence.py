"""Replay the original TRAIN-only 299 and 302 functions for a verified 296 graph."""
import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from verify_inputs import HERE, digest, fingerprint, sha
from classify299.evidence import memory_evidence
from classify302 import screen
from preprocess import _rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    graph = json.loads(args.graph.read_bytes())
    name = graph["dataset"]
    meta = json.loads((HERE/"candidate_inputs.json").read_bytes())[name]
    train = args.data_root/name/(name+"_TRAIN.ts")
    if meta["panel"] != "first7" or digest(graph["universe"]) != meta["union_sha256"]:
        raise ValueError("Unsupported panel or graph universe")
    identity = meta["train"]
    found = fingerprint(train, len(meta["variable_order"]))
    if any(found[k] != identity[k] for k in found):
        raise ValueError("TRAIN content differs from design source")
    train_sha = sha(train)
    if graph["train_sha"] != train_sha:
        raise ValueError("Use the 296 graph verified or rebuilt for these exact TRAIN bytes")
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out/name
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=args.out) as directory:
        work = Path(directory)
        graph_dir = work/"classify296/graphs"
        graph_dir.mkdir(parents=True)
        (graph_dir/(name+".json")).write_bytes(args.graph.read_bytes())
        raw = np.stack([np.stack([np.fromstring(v,sep=",") for v in row], -1) for row,_,_ in _rows(train)])
        groups = [g["selected"]["edges"] for g in graph["groups"]]
        evidence = dict(dataset=name, train_sha=train_sha, **memory_evidence(raw,groups))
        del raw
        with patch.object(screen,"ROOT",work):
            selected = screen.screen(name,args.data_root)
        result = work/"results"
        result.mkdir()
        for filename, data in (("299.json",evidence),("302.json",selected)):
            (result/filename).write_text(json.dumps(data,allow_nan=False,indent=2),encoding="utf8")
        manifest = dict(graph_sha=sha(args.graph), train_sha=train_sha,
                        hashes={f:sha(result/f) for f in ("299.json","302.json")})
        (result/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        result.rename(dest)
        print(name, "removed in each slot:", [len(g["removed"]) for g in selected["groups"]])


if __name__ == "__main__":
    main()
