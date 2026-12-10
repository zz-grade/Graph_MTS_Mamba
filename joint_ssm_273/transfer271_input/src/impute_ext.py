"""Paired single-pass imputation with the parallel relation memory used in 286."""
import fcntl
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from forecast282 import data
from forecast285.models import backbone
from forecast286.model import ParallelForecast
from forecast286.run import KINDS
from helpers import state_hash


HERE = Path(__file__).resolve().parent
ARMS = ("pure", "instant", "memory")


class Pure(nn.Module):
    def __init__(self, kind):
        super().__init__()
        data.seed()
        native = data.Regressor(7, "impute", kind) if kind == "mamba2" else backbone(kind)
        native.time = nn.Identity()
        self.native = native.cuda()

    def forward(self, x, drop):
        emb = self.native.embedding
        u = (emb.value_embedding(x) + emb.position_embedding(x)) * drop
        return self.native.out(self.native.seq(u))


def build(kind, groups, arm):
    if arm == "pure":
        return Pure(kind)
    model = ParallelForecast(kind, groups, carry=arm=="memory").cuda()
    model.native.time = nn.Identity()
    return model


def epoch(model, windows, split, ep=0, optimizer=None):
    training = optimizer is not None
    model.train(training)
    signature = hashlib.sha256()
    totals = torch.zeros(2, device=windows.device, dtype=torch.float64)
    count = 0
    for x, target, mask, ids in data.batches(windows, "impute", split, ep):
        signature.update(ids.cpu().numpy().tobytes())
        signature.update(mask.cpu().numpy().tobytes())
        n_hidden = len(x)*(96*x.shape[-1]//4)
        if training:
            optimizer.zero_grad(set_to_none=True)
        drop = F.dropout(x.new_ones(len(x), 96, 128), p=.1, training=training)
        for step in range(0, len(x), 24):
            part = slice(step, step+24)
            error = (model(x[part], drop[part]) - target[part]) * mask[part]
            if training:
                (error.square().sum()/n_hidden).backward()
            with torch.no_grad():
                totals[0] += error.square().sum(dtype=torch.float64)
                totals[1] += error.abs().sum(dtype=torch.float64)
        count += n_hidden
        if training:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            optimizer.step()
    assert totals.isfinite().all() and count == len(windows)*(96*windows.shape[-1]//4)
    data.fix(data.RUN/"masks"/f"{split}_{ep}.json", dict(sha=signature.hexdigest(), windows=len(windows)))
    return dict(mse=(totals[0]/count).item(), mae=(totals[1]/count).item(), count=count)


@torch.no_grad()
def check(kind, groups, sample):
    x, target, mask, _ = next(data.batches(sample, "impute", 1))
    assert (mask.sum((1,2))==(96*x.shape[-1]//4)).all() and x[mask].count_nonzero()==0
    assert torch.equal(x[~mask],target[~mask])
    ones = x.new_ones(len(x),96,128)
    pure = build(kind,groups,"pure").eval()
    graph = build(kind,groups,"memory").eval()
    assert state_hash(pure.native.state_dict()) == state_hash(graph.native.state_dict())
    torch.testing.assert_close(pure(x,ones),graph(x,ones),rtol=0,atol=0)
    return state_hash(pure.native.state_dict())


def fit(kind, groups, arm, windows, expected):
    folder = data.RUN/kind/arm
    folder.mkdir(parents=True,exist_ok=True)
    best_file, last, result = [folder/name for name in ("best.pt","resume.pt","result.json")]
    model = build(kind,groups,arm)
    assert state_hash(model.native.state_dict()) == expected
    if arm != "pure":
        data.fix(folder.parent/"graph_init.json", dict(hash=state_hash(model.state_dict())))
    data.fix(folder.parent/"native_init.json", dict(hash=expected))
    if result.exists():
        rec = data.read(result)
        assert data.sha(best_file)==rec["sha"]
        return rec
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history, best, at = [], float("inf"), 0
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location="cpu")
        history, best, at = ck["history"], ck["best"], ck["at"]
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["opt"])
        data.save(best_file,ck["best_model"])
    for ep in range(len(history)+1,31):
        if ep-1-at>=10:
            break
        torch.manual_seed(2021+ep)
        tr = epoch(model,windows[0],0,ep,optimizer)
        with torch.no_grad():
            val = epoch(model,windows[1],1)
        if val["mse"]<=best:
            best, at = val["mse"], ep
            data.save(best_file,model.state_dict())
        history.append(dict(epoch=ep,train=tr,val=val))
        data.save(last,dict(model=model.state_dict(),opt=optimizer.state_dict(),best=best,at=at,
                            history=history,best_model=torch.load(best_file,map_location="cpu",weights_only=True)))
        data.put(folder/"history.json",history)
        if ep==1 or ep%10==0:
            print(kind,arm,ep,round(best,6),flush=True)
    assert at==1+max(range(len(history)),key=lambda i:(-history[i]["val"]["mse"],i))
    model.load_state_dict(torch.load(best_file,weights_only=True))
    with torch.no_grad():
        replay = {}
        if arm=="memory":
            hook = model.read.register_forward_hook(lambda mod,args,out: torch.zeros_like(out))
            try:
                replay["off"] = epoch(model,windows[1],1)["mse"]
            finally:
                hook.remove()
            model.carry = False
            replay["current_only"] = epoch(model,windows[1],1)["mse"]
            model.carry = True
            replay["full"] = epoch(model,windows[1],1)["mse"]
            assert abs(replay["full"]-best)<1e-5
        test = epoch(model,windows[2],2)
    rec = dict(epoch=at, epochs=len(history),val=history[at-1]["val"],test=test,sha=data.sha(best_file),
               parameters=sum(p.numel() for p in model.parameters()),validation_replay=replay)
    data.put(result,rec)
    print("DONE",kind,arm,rec["val"]["mse"],test["mse"],flush=True)
    return rec


def main():
    root=data.RUN
    root.mkdir(parents=True,exist_ok=True)
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        files=[HERE/"run.py",HERE/"README.md",HERE.parent/"forecast286/model.py",HERE.parent/"forecast285/models.py",
               HERE.parent/"forecast282/data.py",HERE.parent/"forecast282/graphs/ETTh2.json",
               HERE.parent/"model.py",HERE.parent/"relational_scan_266.py"]
        data.fix(root/"plan.json",{str(p.relative_to(HERE.parent)):data.sha(p) for p in files})
        series,bounds,groups=data.load("ETTh2")
        assert series.isfinite().all() and len(groups)==3
        windows=data.windows(series.cuda(),bounds,"impute")
        rows={}
        for kind in KINDS:
            init=check(kind,groups,windows[1][:4])
            print("CHECK",kind,flush=True)
            rows[kind]={}
            for arm in ARMS:
                rows[kind][arm]=fit(kind,groups,arm,windows,init)
                data.put(root/"partial.json",rows)
            assert rows[kind]["instant"]["parameters"]==rows[kind]["memory"]["parameters"]
        data.put(root/"results.json",rows)
        print("COMPLETE",flush=True)


if __name__ == "__main__":
    main()
