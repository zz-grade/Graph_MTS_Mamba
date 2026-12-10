"""Build the approved TRAIN-only full-support graphs for the 271 transfer extension."""
import csv
import hashlib
import heapq
import itertools
import json
import os
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
GRAPH_DIR = ROOT / "src/forecast282/graphs"
TAG = "train-corr-full-support-v1"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def publish(path, payload):
    assert path.resolve() == path and ROOT in path.parents
    content = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(content)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Conflicting manifest at {path}")
    finally:
        tmp.unlink()


def make_graph(x, thresholds):
    d = x.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.nan_to_num(np.abs(np.corrcoef(x.T)))
    np.fill_diagonal(scores, 0.)
    centers = [int(np.argmax(scores.sum(1)))]
    while len(centers) < 3:
        strongest = scores[:, centers].max(1)
        strongest[centers] = np.inf
        centers.append(int(np.argmin(strongest)))
    classes = scores[:, centers].argmax(1)
    classes[centers] = np.arange(len(centers))
    edges = set()
    for i in range(d):
        nearest = sorted((j for j in range(d) if j != i), key=lambda j: (-scores[i,j], j))[:2]
        edges.update(tuple(sorted((i,j))) for j in nearest)
    edges = sorted(edges)
    values = np.sort(scores[np.triu_indices(d,1)])
    adj = [[] for _ in range(d)]
    for i,j in edges:
        q = scores[i,j]
        mid = (values.searchsorted(q, "left") + values.searchsorted(q, "right")) / 2
        weight = .5 + .5 * mid / len(values)
        adj[i].append((j,weight))
        adj[j].append((i,weight))

    members, singletons = [], []
    for c in centers:
        best, queue = {c: 1.}, [(-1., c)]
        while queue:
            neg, i = heapq.heappop(queue)
            if -neg < best[i]:
                continue
            for j, weight in adj[i]:
                strength = -neg * weight
                cutoff = thresholds[int(classes[i] != classes[j])]
                if strength + 1e-15 >= cutoff and strength > best.get(j,0.):
                    best[j] = strength
                    heapq.heappush(queue, (-strength,j))
        nodes = [c, *sorted(set(best)-{c})]
        if len(nodes) >= 2:
            members.append(nodes)
        else:
            singletons.append(c)
    if not members:
        raise ValueError("No non-singleton TRAIN groups")
    return scores, dict(centers=centers, classes=classes.tolist(), backbone_edges=[list(e) for e in edges],
                        thresholds=thresholds, members=members, excluded_singleton_centers=singletons,
                        covered=sorted(set().union(*(set(g) for g in members))))


def generate():
    protocol = read(ROOT/"protocol.json")
    reference_path = GRAPH_DIR/"ETTh2.json"
    reference = read(reference_path)
    thresholds = reference["graph"]["thresholds"]
    audit = dict(version=TAG, reference_sha256=sha(reference_path), generator_sha256=sha(Path(__file__)),
                 edge_policy="full two-nearest-neighbour support; no stochastic edge opening",
                 threshold_source="fixed ETTh2 TRAIN reference", datasets={})
    staged = {}
    for name in ["ETTh2", *(n for n in protocol["datasets"] if n != "ETTh2")]:
        path = ROOT/"raw"/(name+".csv")
        digest = sha(path)
        assert digest == protocol["data_sha"][name]
        meta = read(ROOT/"runs"/name/"forecast/lru/pure/input.json")
        borders = meta["borders"]
        assert borders[0] == 0 and meta["sha"] == digest
        with path.open(encoding="latin1", newline="") as f:
            rows = csv.reader(f)
            columns = next(rows)
            x = np.asarray([r[1:] for r in itertools.islice(rows,borders[1])], dtype=np.float64)
            n = len(x) + sum(1 for _ in rows)
        assert x.shape == (borders[1], meta["dimensions"]) and np.isfinite(x).all()
        scores, graph = make_graph(x, thresholds)
        if name == "ETTh2":
            expected = reference["graph"]
            np.testing.assert_allclose(scores, expected["scores"], rtol=1e-12, atol=1e-14)
            for key in ("centers","classes","backbone_edges"):
                assert graph[key] == expected["support"][key]
            assert graph["members"] == expected["members"]
            assert reference["columns"] == columns and reference["borders"] == borders
            audit["reference_checks"] = dict(max_score_error=float(np.max(abs(scores-expected["scores"]))),
                                            ordered_members=True, centers=True, classes=True, backbone_edges=True)
        else:
            staged[name] = dict(dataset=name, graph_protocol=TAG, generator_sha256=audit["generator_sha256"],
                                reference_sha256=audit["reference_sha256"], sha256=digest, shape=[n,x.shape[1]],
                                columns=columns,borders=borders,train_mean=x.mean(0).tolist(),
                                train_std=x.std(0).tolist(), graph=graph)
        audit["datasets"][name] = dict(train_rows=len(x), variables=x.shape[1], group_sizes=list(map(len,graph["members"])),
                                      covered=len(graph["covered"]), excluded_singleton_centers=graph["excluded_singleton_centers"])
    for name,payload in staged.items():
        p = GRAPH_DIR/(name+".json")
        publish(p,payload)
        audit["datasets"][name]["manifest_sha256"] = sha(p)
    publish(ROOT/"train_graph_extension_audit.json", audit)
    print(json.dumps(audit,ensure_ascii=False))


if __name__ == "__main__":
    generate()

