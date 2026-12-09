"""One TRAIN-only substitute search for each edge and receiving group."""
import argparse
import json
from pathlib import Path

import numpy as np

from classify295.graph import observer, sha, write
from preprocess import _rows


ROOT = Path(__file__).resolve().parents[1]
LEVEL = PEAK = .10
FORECAST = .02


def regression(x, y, fit):
    x0, y0 = x[fit].reshape(-1, x.shape[-1]), y[fit].reshape(-1, y.shape[-1])
    mean, std = x0.mean(0), x0.std(0).clip(1e-8)
    u = (x0 - mean) / std
    coef = np.linalg.solve(u.T @ u + 1e-4 * len(u) * np.eye(u.shape[1]), u.T @ (y0-y0.mean(0)))
    return ((x-mean)/std) @ coef + y0.mean(0)


def sketch(z, fit):
    rows = z[fit].reshape(-1, z.shape[-2]*2)
    rows = (rows - rows.mean(0)) / rows.std(0).clip(1e-8)
    rng = np.random.default_rng(302)
    projected = (rng.standard_normal((32,len(rows))) @ rows).reshape(32,-1,2)
    # Invariant to reversal of the pair and sign of a directed channel.
    return np.sort(abs(projected)/np.sqrt(len(rows)), axis=2).transpose(1,0,2).reshape(z.shape[2],-1)


def reconstruction(z, e, donors, fit):
    other = z[:,:,donors,:].reshape(z.shape[0],z.shape[1],-1)
    x = np.concatenate([other[:,1:], other[:,:-1]], axis=-1)
    return regression(x, z[:,1:,e], fit)


def ratios(target, recon, fit, held):
    y, yh = target[held], recon[held]
    err = (y-yh)**2
    den = ((y-target[fit].mean((0,1)))**2).mean((0,1))
    dy = np.diff(y, axis=1)
    de = dy - np.diff(yh, axis=1)
    count = max(1,int(np.ceil(.1*dy.shape[1])))
    ix = np.argsort(abs(dy), axis=1)[:,-count:]
    energy = np.take_along_axis(dy**2, ix, axis=1).mean((0,1))
    if np.any(np.minimum(den,energy) < 1e-12):
        return 1e6, 1e6
    return float(max(err.mean((0,1))/den)), float(max(np.take_along_axis(de**2,ix,axis=1).mean((0,1))/energy))


def substitution_cost(z, e, donors_prediction, peers, fit, holds):
    # One fixed predictor per other directed target. Only e's contribution is replaced.
    real = z[:,1:-1,e]
    replacement = donors_prediction[:,:-1]
    worst = np.zeros(len(holds))
    for p in peers:
        if e == p:
            continue
        for direction in (0,1):
            own = z[:,1:-1,p,direction,None]
            target = z[:,2:,p,direction,None]
            x = np.concatenate([own, real], axis=-1)
            substituted = np.concatenate([own, replacement], axis=-1)
            joined = np.concatenate([x,substituted],axis=0)
            true_pred, alt_pred = np.split(regression(joined,np.concatenate([target,target]),fit),2)
            for j,h in enumerate(holds):
                loss = ((true_pred[h]-target[h])**2).mean()
                alt = ((alt_pred[h]-target[h])**2).mean()
                worst[j] = max(worst[j], (alt-loss)/max(loss,1e-12))
    return worst.tolist()


def controls(z, fit, holds):
    # Append an exact duplicate and an independently sample-permuted copy of it.
    rng = np.random.default_rng(762)
    shuffled = z[:,:,0].copy()
    for fold in (fit,*holds):
        shuffled[fold] = z[rng.permutation(fold),:,0]
    aug = np.concatenate([z,z[:,:,:1],shuffled[:,:,None,:]],axis=2)
    outcomes = []
    for e in (aug.shape[2]-2,aug.shape[2]-1):
        pred = reconstruction(aug,e,[0],fit)
        errors = [ratios(aug[:,1:,e],pred,fit,s) for s in holds]
        cost = substitution_cost(aug,e,pred,[1],fit,holds)
        outcomes.append(dict(errors=errors,cost=cost,passed=all(a<=LEVEL and b<=PEAK for a,b in errors)
                             and max(cost)<=FORECAST))
    assert outcomes[0]["passed"] and not outcomes[1]["passed"]
    return outcomes


def screen_group(z, embedded, group, frequency, fit, holds):
    ids = sorted(group)
    axes = np.random.default_rng(302).standard_normal((embedded.shape[1],8))
    keys = embedded @ axes
    ordered = [np.array(ids)[np.argsort(keys[ids,k],kind="stable")] for k in range(keys.shape[1])]
    sorted_keys = [keys[ordered[k],k] for k in range(len(ordered))]
    order = sorted(range(len(embedded)),key=lambda e:(e in group,frequency[e],e))
    protected, removed = set(), set()
    rows = []
    for e in order:
        if e in protected:
            continue
        pool = set()
        for k, sequence in enumerate(ordered):
            pos = sorted_keys[k].searchsorted(keys[e,k])
            pool.update(sequence[max(0,pos-6):pos+7].tolist())
        near = sorted(pool, key=lambda n: (np.square(embedded[e]-embedded[n]).sum(), n))[:12]
        donors = [n for n in near if n!=e and n not in removed][:3]
        if not donors:
            continue
        pred = reconstruction(z,e,donors,fit)
        scores = [ratios(z[:,1:,e],pred,fit,h) for h in holds]
        level = max(s[0] for s in scores)
        peak = max(s[1] for s in scores)
        cost = None
        if level <= LEVEL and peak <= PEAK:
            cost = max(substitution_cost(z,e,pred,ids,fit,holds))
            if cost <= FORECAST:
                removed.add(e)
                protected.update(donors)
        rows.append(dict(edge=e,donors=donors,level=level,peak=peak,cost=cost,removed=e in removed))
    assert removed.isdisjoint(protected)
    assert all(all(d in group and d not in removed for d in row["donors"]) for row in rows if row["removed"])
    return dict(removed=sorted(removed),protected=sorted(protected),tested=len(rows),
                pass_level=sum(r["level"]<=LEVEL for r in rows),
                pass_peak=sum(r["cost"] is not None for r in rows),
                rows=rows)


def screen(name, root):
    graph=json.loads((ROOT/"classify296/graphs"/(name+".json")).read_text())
    p=root/name/(name+"_TRAIN.ts")
    assert sha(p)==graph["train_sha"]
    raw=np.stack([np.stack([np.fromstring(v,sep=",") for v in features],-1) for features,_,_ in _rows(p)])
    assert np.isfinite(raw).all()
    ids=np.random.default_rng(2021).permutation(len(raw))
    fit,first,last=np.split(ids,[len(raw)*3//5,len(raw)*4//5])
    x,h=observer(raw,fit)
    pairs=list(map(tuple,graph["universe"]))
    i,j=np.array(pairs).T
    z=np.stack([h[:,:,i]*np.tanh(x[:,:,j]),h[:,:,j]*np.tanh(x[:,:,i])],axis=-1)[:,2:]
    index={e:k for k,e in enumerate(pairs)}
    groups=[{index[tuple(e)] for e in g["selected"]["edges"]} for g in graph["groups"]]
    freq=[sum(e in g for g in groups) for e in range(len(pairs))]
    embedded=sketch(z,fit)
    test=controls(z,fit,[first,last])
    results=[screen_group(z,embedded,g,freq,fit,[first,last]) for g in groups]
    return dict(dataset=name,train_sha=sha(p),fold_sizes=list(map(len,(fit,first,last))),pairs=pairs,
                controls=test,groups=results,thresholds=[LEVEL,PEAK,FORECAST])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("data-root","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for name in ("RacketSports","NATOPS"):
        report=screen(name,args.data_root)
        write(args.out/(name+".json"), report)
        print(name,[(g["tested"],g["pass_level"],g["pass_peak"],len(g["removed"])) for g in report["groups"]],flush=True)
