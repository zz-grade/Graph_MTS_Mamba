"""Compare scored edge groups with the exact relation sets aggregated by 291."""
import argparse
import hashlib
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

from classify295.graph import NAMES, observer, sha, write
from preprocess import _rows


ROOT = Path(__file__).resolve().parents[1]


def clique(nodes):
    return frozenset(combinations(sorted(nodes), 2))


def members(edges):
    return sorted(set().union(*edges))


def candidate_pool(group, universe, rng):
    original = clique(group)
    center = group[0]
    width = len(group)
    vertices = members(universe)
    others = sorted(set(vertices) - {center})
    full = {original}
    if comb(len(others), width - 1) <= 500:
        for subset in combinations(others, width - 1):
            candidate = clique((center,) + subset)
            if candidate <= universe:
                full.add(candidate)
    else:
        current = set(group)
        visited = {}
        for _ in range(200):
            key = tuple(sorted(current))
            if key not in visited:
                visited[key] = [current - {a} | {b} for a in sorted(current - {center})
                                for b in sorted(set(vertices) - current)
                                if all(tuple(sorted((b, c))) in universe for c in current - {a})]
            choices = visited[key]
            if not choices or len(full) >= 49:
                break
            current = choices[rng.integers(len(choices))]
            full.add(clique(current))
    pool = [original] + sorted(full - {original}, key=sorted)
    if len(original) == len(universe):
        return pool
    seen = set(pool)
    for _ in range(96):
        chosen = set()
        nodes = {center}
        while len(chosen) < len(original):
            frontier = [e for e in sorted(universe - chosen) if nodes.intersection(e)]
            if not frontier:
                raise ValueError("Candidate graph cannot fill the edge budget")
            edge = frontier[rng.integers(len(frontier))]
            chosen.add(edge)
            nodes.update(edge)
        candidate = frozenset(chosen)
        if candidate not in seen:
            seen.add(candidate)
            pool.append(candidate)
        if len(pool) >= len(full) + 48:
            break
    assert all(len(g) == len(original) and center in members(g) for g in pool)
    return pool


def case_errors(raw, pairs, groups, fit):
    x, h = observer(raw, fit)
    i, j = np.array(pairs).T
    src, dst = np.r_[i, j], np.r_[j, i]
    z = h[:, :, src] * np.tanh(x[:, :, dst])
    # Row t predicts z[t] from t-1, t-2 and t-3.
    lags = [slice(5 - n, -n) for n in (1, 2, 3)]
    zmean = sum(z[:, lag] for lag in lags) / 3
    pairs_mean = (zmean[:, :, :len(i)] + zmean[:, :, len(i):]) / 2
    mask = np.array([[e in g for g in groups] for e in pairs], dtype=float)
    sizes = mask.sum(0)
    assert (sizes >= 2).all()
    pooled_sum = np.ascontiguousarray(pairs_mean @ mask)
    n, t = pooled_sum.shape[:2]
    base = np.zeros((n, len(groups)))
    extra = np.zeros_like(base)
    for e, (a, b) in enumerate(zip(src, dst)):
        pair = e % len(pairs)
        active = np.flatnonzero(mask[pair])
        if not len(active):
            continue
        design = np.stack([np.ones((n,t))] + [arr[:, lag, v] for arr,v in
                           ((z,e),(x,a),(x,b)) for lag in lags], axis=-1)
        xfit = design[fit].reshape(-1, design.shape[-1])
        inv = np.linalg.solve(xfit.T @ xfit + np.eye(xfit.shape[1]) * 1e-4 * len(xfit), xfit.T)
        target = z[:, 5:, e]
        residual = target - design @ (inv @ target[fit].ravel())
        scale = max(1e-10, np.mean(residual[fit] ** 2))
        base[:, active] += (residual ** 2).mean(1)[:, None] / scale
        for start in range(0, len(active), 24):
            ids = active[start:start + 24]
            context = (pooled_sum[:, :, ids] - pairs_mean[:, :, pair, None]) / (sizes[ids] - 1)
            coef = inv @ context[fit].reshape(-1, len(ids))
            context = context - design @ coef
            ctx = context[fit].reshape(-1, len(ids))
            energy = np.einsum("ng,ng->g", ctx, ctx)
            slopes = (residual[fit].ravel() @ ctx) / np.maximum(energy * 1.0001, 1e-10)
            extra[:, ids] += ((residual[:, :, None] - context * slopes) ** 2).mean(1) / scale
    return base / (2*sizes), extra / (2*sizes)


def run_dataset(name, data_root, out):
    cfg = json.loads((ROOT/"configs"/(name+".json")).read_text())
    source = json.loads((ROOT/"classify295/candidates.json").read_text())[name]
    train = data_root/name/(name+"_TRAIN.ts")
    assert sha(train) == cfg["original_sha"]["TRAIN"]
    raw = np.stack([np.stack([np.fromstring(v, sep=",") for v in row], -1)
                    for row, _, _ in _rows(train)])
    assert np.isfinite(raw).all()
    original = cfg["members"]
    universe = set(map(tuple, source["edges"])).union(*(clique(g) for g in original))
    order = np.random.default_rng(2021).permutation(len(raw))
    fit, select, audit = np.split(order, [len(raw)*3//5, len(raw)*4//5])
    pools = [candidate_pool(g, universe, np.random.default_rng(296+k)) for k,g in enumerate(original)]
    groups = list(dict.fromkeys(g for pool in pools for g in pool))
    indices = {g:k for k,g in enumerate(groups)}
    base, extra = case_errors(raw, sorted(universe), groups, fit)
    def scores(rows):
        return 1 - extra[rows].mean(axis=-2) / base[rows].mean(axis=-2)
    sel = scores(select)
    aud = scores(audit)
    boot = scores(np.random.default_rng(296).choice(audit, size=(2000, len(audit))))
    def choice(g, orig):
        idx, ref = indices[g], indices[orig]
        return dict(members=members(g), edges=sorted(g), same=g==orig, shared=len(g & orig),
                    jaccard=len(g & orig)/len(g | orig), selection=float(sel[idx]),
                    audit=float(aud[idx]), versus_original=float(aud[idx]-aud[ref]),
                    ci=np.quantile(boot[:,idx]-boot[:,ref], [.025,.975]).tolist())
    results = []
    for group,pool in zip(original,pools):
        orig = clique(group)
        dense = [g for g in pool if len(members(g))==len(group)]
        def winner(candidates):
            return max(candidates, key=lambda g: sel[indices[g]])
        results.append(dict(center=group[0], candidates=len(pool), complete_candidates=len(dense),
                            original=choice(orig,orig), selected=choice(winner(pool),orig),
                            compatible291=choice(winner(dense),orig)))
    write(out/(name+".json"), dict(dataset=name,train_sha=sha(train),fold_sizes=list(map(len,(fit,select,audit))),
          universe=sorted(universe),groups=results,pool_sha=hashlib.sha256(
              json.dumps([[sorted(g) for g in p] for p in pools]).encode()).hexdigest()))
    for r in results:
        s = r["selected"]
        print(name,r["center"],r["candidates"],s["shared"],len(s["edges"]),s["versus_original"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for dataset in NAMES:
        run_dataset(dataset, args.data_root, args.out)
