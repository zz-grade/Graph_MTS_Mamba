"""Fit and audit sparse predictive read/write groups using whole TRAIN cases."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from preprocess import _rows


HERE = Path(__file__).resolve().parent
NAMES = ("RacketSports", "NATOPS")
RULES = ("exclusive", "overlap")


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ridge(x, y):
    gram = x.T @ x
    return np.linalg.solve(gram + np.eye(gram.shape[0]) * (1e-4 * len(x)), x.T @ y)


def observer(raw, fit):
    x = (raw - raw[fit].mean((0, 1))) / raw[fit].std((0, 1)).clip(1e-8)
    h = np.zeros_like(x)
    for i in range(x.shape[2]):
        history = np.stack([x[:, 1:-1, i], x[:, :-2, i], np.ones_like(x[:, :-2, i])], -1)
        coef = ridge(history[fit].reshape(-1, 3), x[fit, 2:, i].reshape(-1))
        h[:, 2:, i] = history @ coef
    return x, np.tanh(h)


def target_data(raw, edges, folds):
    fit, select, audit = folds
    x, h = observer(raw, fit)
    ii, jj = np.array(edges).T
    z = h[:, :, ii] * np.tanh(x[:, :, jj])
    zlag = np.stack([z[:, 4-j:z.shape[1]-1-j] for j in range(3)], -1)
    xlag = np.stack([x[:, 4-j:x.shape[1]-1-j] for j in range(3)], -1)
    y = z[:, 5:]
    cache = {}
    for f, (i, j) in enumerate(edges):
        b = np.concatenate([np.ones_like(y[:, :, f:f+1]), zlag[:, :, f],
                            xlag[:, :, i], xlag[:, :, j]], axis=-1)
        bfit = b[fit].reshape(-1, b.shape[-1])
        gram = bfit.T @ bfit
        inv = np.linalg.solve(gram + 1e-4 * len(bfit) * np.eye(len(gram)), bfit.T)
        residual = y[:, :, f] - b @ (inv @ y[fit, :, f].ravel())
        cache[f] = (b, inv, residual, max(1e-10, np.mean(residual[fit] ** 2)))
    return zlag, cache


def proposals(undirected, rng):
    edges = [tuple(v) for v in undirected]
    for _ in range(96):
        chosen = [edges[rng.integers(len(edges))]]
        while len(chosen) < 6:
            nodes = set().union(*chosen)
            options = [e for e in edges if e not in chosen and nodes.intersection(e)]
            if not options:
                raise ValueError("Pilot requires six connected candidate edges")
            chosen.append(options[rng.integers(len(options))])
        rng.shuffle(chosen)
        yield [e if rng.integers(2) else e[::-1] for e in chosen]


def groups(block, shared, swap):
    result = []
    for reverse in (False, True):
        readers = [e[::-1] if reverse else e for e in block[:2]]
        writers = [e[::-1] if reverse != swap else e for e in block[2:]]
        if shared:
            writers = writers[:2] + [readers[0], readers[0][::-1]]
        result.append(dict(write=sorted(writers), read=sorted(readers)))
    return result


def errors(group_list, indices, lag, cache, folds):
    fit, select, audit = folds
    base, extra = [], []
    for group in group_list:
        for target in group["read"]:
            f = indices[target]
            sources = [indices[e] for e in group["write"] if e != target]
            features = lag[:, :, sources].mean(2)
            b, inv, residual, scale = cache[f]
            features = features - b @ (inv @ features[fit].reshape(-1, 3))
            coef = ridge(features[fit].reshape(-1, 3), residual[fit].reshape(-1))
            base.append(np.mean(residual**2, axis=1) / scale)
            extra.append(np.mean((residual - features @ coef)**2, axis=1) / scale)
    return np.mean(base, axis=0), np.mean(extra, axis=0)


def gains(base, real, sham):
    return np.array([1 - real.mean() / base.mean(), 1 - real.mean() / sham.mean()])


def evaluate_dataset(name, data_root, out):
    d = json.loads((HERE/"candidates.json").read_text())[name]
    cfg = json.loads((HERE.parent/"configs"/(name+".json")).read_text())
    path = data_root/name/(name+"_TRAIN.ts")
    assert sha(path) == cfg["original_sha"]["TRAIN"]
    raw = np.stack([np.stack([np.fromstring(col, sep=",") for col in cols], -1)
                    for cols, _, _ in _rows(path)])
    assert np.isfinite(raw).all()
    order = np.random.default_rng(2021).permutation(len(raw))
    folds = np.split(order, [len(raw)*3//5, len(raw)*4//5])
    edges = sorted({tuple(pair[::step]) for pair in d["edges"] for step in (1, -1)})
    indices = {e:k for k,e in enumerate(edges)}
    lag, cache = target_data(raw, edges, folds)
    choices = {arm:None for arm in RULES}
    for block in proposals(d["edges"], np.random.default_rng(295)):
        for shared in (False, True):
            graph = [groups(block, shared, swap) for swap in (False, True)]
            base, first = errors(graph[0], indices, lag, cache, folds)
            _, second = errors(graph[1], indices, lag, cache, folds)
            select = folds[1]
            for real, sham, forward in [(first, second, True), (second, first, False)]:
                score = gains(base[select], real[select], sham[select])
                for arm in (("overlap",) if shared else RULES):
                    prior = choices[arm]
                    if score.min() > (prior[0] if prior else 0):
                        choices[arm] = (float(score.min()), dict(real=graph[int(not forward)],
                            sham=graph[int(forward)]), score.tolist(), base, real, sham)
    result = dict(dataset=name, candidates=len(edges), train_sha=sha(path), source=d,
                  folds=[v.tolist() for v in folds], rules={})
    audit = folds[-1]
    for arm, item in choices.items():
        if item is None:
            result["rules"][arm] = None
            continue
        _, graph, selection, base, real, sham = item
        bootstrap = np.random.default_rng(295).choice(audit, size=(2000,len(audit)))
        intervals = np.quantile([gains(base[i], real[i], sham[i]) for i in bootstrap],
                                [0.025, 0.975], axis=0).T.tolist()
        delta = gains(base[audit], real[audit], sham[audit])
        result["rules"][arm] = dict(graph=graph, selection=selection, audit=delta.tolist(),
            interval=intervals, audit_mse=[float(a[audit].mean()) for a in (base,real,sham)],
            audit_pass=bool(np.all(delta>0)), actual_overlap=sum(len(set(g["read"]) & set(g["write"]))
                 for g in graph["real"]))
    write(out/(name+".json"),result)
    print(name, {k:(v["audit"],v["actual_overlap"]) if v else None for k,v in result["rules"].items()},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for n in NAMES:
        evaluate_dataset(n,a.data_root,a.out)
