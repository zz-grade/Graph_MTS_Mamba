"""Paired member-selection trial with a prespecified stop after ETTh2."""
import fcntl
import hashlib
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from forecast282 import data
from helpers import state_hash
from impute287 import run as original
from impute288.bridge import Bridge, routes
from .selector import Selector, install

HERE = Path(__file__).resolve().parent
KIND = "linoss_im"


def build(groups, arm):
    if arm == "real":
        return Bridge(KIND, groups, arm).cuda()
    return original.build(KIND, groups, "memory")


def batch_errors(model, x, target, mask, drop, backward):
    sums = torch.zeros(2, device=x.device, dtype=torch.float64)
    with torch.set_grad_enabled(backward):
        for start in range(0, len(x), 24):
            idx = slice(start, start + 24)
            error = (model(x[idx], drop[idx]) - target[idx]) * mask[idx]
            if backward:
                (error.square().sum() / (len(x) * 168)).backward()
            err = error.detach()
            sums[0] += err.square().sum(dtype=torch.float64)
            sums[1] += err.abs().sum(dtype=torch.float64)
    return sums


def train_epoch(model, windows, ep, opt, selector):
    model.train()
    signature = hashlib.sha256()
    totals = torch.zeros(2, device=windows.device, dtype=torch.float64)
    starts = (2, ((len(windows)+data.BS-1)//data.BS)//2+1)
    events = []
    proposal = None
    for i, (x, target, mask, ids) in enumerate(data.batches(windows, "impute", 0, ep)):
        signature.update(ids.cpu().numpy().tobytes())
        signature.update(mask.cpu().numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        drop = F.dropout(x.new_ones(len(x), 96, 128), p=.1, training=True)
        first = i in starts
        if first:
            proposal = selector.propose()
            gaps = []
        if proposal is not None:
            trial = proposal[-1]
            alternate, active = (selector.groups, trial) if first else (trial, selector.groups)
            install(model, alternate)
            other = batch_errors(model, x, target, mask, drop, False)
            install(model, active)
        sums = batch_errors(model, x, target, mask, drop, True)
        totals += sums
        if proposal is not None:
            diff = (sums[0]-other[0]).item()/(len(x)*168)
            gaps.append(diff if first else -diff)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
        opt.step()
        if proposal is not None and not first:
            events.append(selector.update(proposal, sum(gaps)/2))
            install(model, selector.groups)
            proposal = None
    assert len(events)==2 and totals.isfinite().all()
    data.fix(data.RUN/"masks"/f"0_{ep}.json", dict(sha=signature.hexdigest(), windows=len(windows)))
    return dict(mse=totals[0].item()/(len(windows)*168), proposals=events)


def validate_install(graph, train):
    groups = graph["members"]
    selector = Selector(graph)
    move = next(trial for g in range(len(groups)) for _,_,trial in selector.moves(g)
                if routes(trial)!=routes(groups))
    x,_,_,_ = next(data.batches(train[:4], "impute", 1))
    validation = {}
    with torch.no_grad():
        for arm in ("memory","real"):
            model, fresh = build(groups,arm).eval(), build(move,arm).eval()
            orig = state_hash(model.state_dict())
            baseline = model.relation(x,True)[0]
            for k,p in fresh.named_parameters():
                p.copy_(dict(model.named_parameters())[k])
            install(model,move)
            assert state_hash(model.state_dict())==state_hash(fresh.state_dict())
            mod = model.relation(x,True)[0]
            torch.testing.assert_close(mod,fresh.relation(x,True)[0],rtol=0,atol=0)
            delta = float((mod-baseline).norm()/baseline.norm())
            assert delta > 1e-5
            install(model,groups)
            assert state_hash(model.state_dict())==orig
            validation[arm]=dict(init=orig,changed_state_relative=delta)
    return validation


def fit(arm, dynamic, graph, windows, mask_ref=None):
    groups = graph["members"]
    selector = Selector(graph)
    model = build(groups,arm)
    assert all(p.requires_grad for p in model.parameters())
    folder = data.RUN/(("learned_" if dynamic else "fixed_")+arm)
    folder.mkdir(exist_ok=True,parents=True)
    result, best_file, last = [folder/f for f in ("result.json","best.pt","resume.pt")]
    if result.exists():
        row = data.read(result)
        assert data.sha(best_file)==row["sha"]
        return row
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history, at, best = [], 0, float("inf")
    if last.exists():
        ck = torch.load(last,map_location="cpu",weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history,at,best=ck["history"],ck["at"],ck["best"]
        selector.restore(ck["selector"])
        data.save(best_file,ck["best_model"])
    def verify_mask(split, ep):
        if mask_ref is not None:
            file=f"{split}_{ep}.json"
            if split==0 and not (mask_ref/"masks"/file).exists():
                return  # original arm early-stopped before this epoch
            assert data.read(data.RUN/"masks"/file)==data.read(mask_ref/"masks"/file)
    for ep in range(len(history)+1,31):
        if ep-1-at>=10:
            break
        torch.manual_seed(2021+ep)
        tr = train_epoch(model,windows[0],ep,opt,selector) if dynamic else original.epoch(model,windows[0],0,ep,opt)
        verify_mask(0,ep)
        with torch.no_grad():
            val=original.epoch(model,windows[1],1)
        verify_mask(1,0)
        if val["mse"]<=best:
            at,best=ep,val["mse"]
            data.save(best_file,model.state_dict())
        history.append(dict(ep=ep,train=tr,val=val,groups=selector.groups))
        data.save(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,
                            at=at,best=best,selector=selector.state(),
                            best_model=torch.load(best_file,map_location="cpu",weights_only=True)))
        data.put(folder/"history.json",history)
        if ep==1 or ep%5==0:
            print(folder.name,ep,best,flush=True)
    saved = torch.load(best_file,weights_only=True)
    model.load_state_dict(saved)
    best_groups=history[at-1]["groups"]
    with torch.no_grad():
        install(model,groups)
        original_val=original.epoch(model,windows[1],1)
        install(model,best_groups)
        assert state_hash(model.state_dict())==state_hash(saved)
        verify=original.epoch(model,windows[1],1)
        assert abs(verify["mse"]-best)<1e-6
        test=original.epoch(model,windows[2],2)
    verify_mask(2,0)
    events=[p for h in history for p in h["train"].get("proposals",[])]
    row=dict(epoch=at,epochs=len(history),val=verify,test=test,groups=best_groups,initial_groups=groups,
             original_roster_val=original_val,proposals=len(events),accepted=sum(p["accepted"] for p in events),
             changed_groups=sum(set(a)!=set(b) for a,b in zip(groups,best_groups)),
             changed_routes=len(set(map(tuple,routes(groups)))-set(map(tuple,routes(best_groups)))),
             sha=data.sha(best_file))
    data.put(result,row)
    print("DONE",folder.name,verify["mse"],test["mse"],flush=True)
    return row


def trial(name,root):
    data.RUN=root/name
    series,bounds,groups=data.load(name)
    windows=data.windows(series.cuda(),bounds,"impute")
    graph=data.read(data.MANIFESTS/(name+".json"))["graph"]
    checked=validate_install(graph,windows[0])
    data.fix(data.RUN/"check.json",checked)
    rows={}
    for arm,source,key,init_json in (("memory","ETT_287_DIR","hash","graph_init.json"),("real","ETT_288_DIR","full","init.json")):
        archive=Path(os.environ[source]) if name=="ETTh2" else None
        if archive is None:
            fixed=fit(arm,False,graph,windows)
        else:
            ref=archive/KIND/arm
            fixed=data.read(ref/"result.json")
            assert checked[arm]["init"]==data.read(archive/KIND/init_json)[key]
            assert data.sha(ref/"best.pt")==fixed["sha"]
            model=build(groups,arm)
            model.load_state_dict(torch.load(ref/"best.pt",weights_only=True))
            with torch.no_grad():
                replay=original.epoch(model,windows[1],1)
            assert abs(replay["mse"]-fixed["val"]["mse"])<1e-6
            del model
        rows["fixed_"+arm]=fixed
        rows["learned_"+arm]=fit(arm,True,graph,windows,archive)
    gains={arm:{s:(1-rows["learned_"+arm][s]["mse"]/rows["fixed_"+arm][s]["mse"])
                for s in ("val","test")} for arm in ("memory","real")}
    passed=all(gains["real"][s]>=.01 and gains["real"][s]>gains["memory"][s] for s in ("val","test"))
    row=dict(rows=rows,gains=gains,passed=passed)
    data.put(data.RUN/"comparison.json",row)
    print(name,gains,"pass",passed,flush=True)
    return row


def main():
    root=data.RUN
    root.mkdir(exist_ok=True,parents=True)
    with (root/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data.fix(root/"spec.json",{p.name:data.sha(p) for p in (HERE/"README.md",HERE/"run.py",HERE/"selector.py")})
        first=trial("ETTh2",root)
        report={"ETTh2":first}
        if first["passed"]:
            data.MANIFESTS=HERE.parent/"regression274/graphs"
            for name in ("ETTh1","ETTm1"):
                graph=data.read(data.MANIFESTS/(name+".json"))["graph"]
                selector=Selector(graph)
                if any(routes(trial)!=routes(selector.groups) for g in range(len(selector.groups))
                       for _,_,trial in selector.moves(g)):
                    report[name]=trial(name,root)
                    break
        data.put(root/"summary.json",report)


if __name__=="__main__":
    main()
