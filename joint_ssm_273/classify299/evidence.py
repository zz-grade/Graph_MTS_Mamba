"""TRAIN-only evidence for assigning a relationship to a shared memory slot."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from classify295.graph import observer, ridge
from preprocess import _rows

ROOT = Path(__file__).resolve().parents[1]


def prior(groups):
    edge_sets = [{tuple(edge) for edge in group} for group in groups]
    pairs = sorted(set().union(*edge_sets))
    ids = sorted({v for edge in pairs for v in edge})
    in_group = np.array([[pair in group for group in edge_sets] for pair in pairs], float)
    hard = in_group / in_group.sum(1, keepdims=True)
    degree = np.zeros((len(ids), len(groups)))
    src, dst = np.array([[ids.index(a), ids.index(b)] for a,b in pairs]).T
    np.add.at(degree, src, hard)
    np.add.at(degree, dst, hard)
    score = 0.5 * np.log(degree + 0.5)
    weights = np.exp(score[src] + score[dst])
    return pairs, weights / weights.sum(1, keepdims=True)


def fold_losses(x, forward, backward, pairs, weights, fit, held):
    # Each directed target is scored individually. The entire unordered pair is
    # removed from peer history, including its reverse channel at every lag.
    pair_signal = (forward + backward) / 2
    pooled = pair_signal @ weights
    cases = len(held)
    result = np.zeros((cases, len(pairs), 2, weights.shape[1], 2))
    for e, (a,b) in enumerate(pairs):
        mass = weights.sum(0) - weights[e]
        if np.any(mass < 1e-9):
            raise ValueError("Each slot needs at least one other contributing relation")
        peers = (pooled - pair_signal[:,:,e,None]*weights[e]) / mass
        for direction, z in enumerate((forward[:,:,e], backward[:,:,e])):
            target = z[:,5:]
            cols = [np.ones_like(target)] + [v[:,5-lag:-lag] for v in (z,x[:,:,a],x[:,:,b])
                                               for lag in (1,2,3)]
            for g in range(weights.shape[1]):
                peer = peers[:,:,g]
                short = np.stack(cols + [peer[:,4:-1]], axis=-1)
                full = np.concatenate([short, peer[:,3:-2,None], peer[:,2:-3,None]], axis=-1)
                for condition, design in enumerate((short, full)):
                    beta = ridge(design[fit].reshape(-1, design.shape[-1]), target[fit].ravel())
                    result[:,e,direction,g,condition] = ((target[held]-design[held] @ beta)**2).mean(1)
    return result


def memory_evidence(raw, groups):
    if raw.shape[1] < 6 or len(raw)<3 or not np.isfinite(raw).all():
        raise ValueError("Expected finite, equal-length TRAIN sequences of at least six time steps")
    pairs, weights = prior(groups)
    i,j = np.array(pairs).T
    folds = np.array_split(np.random.default_rng(2021).permutation(len(raw)), 3)
    sums = np.zeros((len(pairs), 2, len(groups), 2))
    for f, held in enumerate(folds):
        fit = np.concatenate([idx for k,idx in enumerate(folds) if k!=f])
        x,h = observer(raw,fit)
        sums += fold_losses(x,h[:,:,i]*np.tanh(x[:,:,j]),h[:,:,j]*np.tanh(x[:,:,i]),
                            pairs, weights, fit, held).sum(0)
    mse = sums / len(raw)
    short, full = mse[...,0], mse[...,1]
    # A constant target gives no information about which slot to use.
    floor = 1e-12
    evidence = (np.log(np.maximum(short,floor))-np.log(np.maximum(full,floor))).mean(1)
    if not np.isfinite(evidence).all():
        raise ValueError("Non-finite held-out memory evidence")
    adjusted = weights * np.exp(evidence - evidence.max(1,keepdims=True))
    adjusted /= adjusted.sum(1,keepdims=True)
    movement = abs(adjusted-weights).sum(1)/2
    return dict(groups=groups, pairs=pairs, log_gain=evidence.tolist(), directional_mse=mse.tolist(),
                fold_sizes=list(map(len,folds)), mean_tv=movement.mean().item(),
                max_tv=movement.max().item(), top_swaps=int((weights.argmax(1)!=adjusted.argmax(1)).sum()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for name in ("RacketSports","NATOPS"):
        record=json.loads((ROOT/"classify296/graphs"/(name+".json")).read_text(encoding="utf8"))
        groups=[g["selected"]["edges"] for g in record["groups"]]
        path=args.data_root/name/(name+"_TRAIN.ts")
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha==record["train_sha"]
        raw=np.stack([np.stack([np.fromstring(z,sep=",") for z in features],-1)
                      for features,_,_ in _rows(path)])
        out=dict(dataset=name, train_sha=sha, **memory_evidence(raw,groups))
        p=args.out/(name+".json")
        temp=p.with_suffix(".tmp")
        temp.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
        temp.replace(p)
        print(name,len(out["pairs"]),out["mean_tv"],out["max_tv"],out["top_swaps"],flush=True)
