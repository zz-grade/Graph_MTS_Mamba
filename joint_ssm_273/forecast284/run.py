import fcntl
import math
import os
from pathlib import Path
import torch
from forecast282 import data
from forecast283.run import precheck, residual_targets, run_epoch
from helpers import state_hash
from .check import verify_scan
from .retention import RetentionForecast

HERE = Path(__file__).resolve().parent
ARMS = ("reset", "fixed", "smooth")


def train(arm, groups, windows, args, root, prior):
    folder = root / arm
    folder.mkdir(exist_ok=True)
    best_file, resume, result = (folder/name for name in ("best.pt", "resume.pt", "result.json"))
    model = RetentionForecast(groups, arm).cuda()
    common = {k:v for k,v in model.state_dict().items() if k not in ("response_logit", "initial_step")}
    assert state_hash(common) == data.read(prior/"initial.json")["model"]
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    if result.exists():
        rec = data.read(result)
        assert data.sha(best_file) == rec["sha"]
        return rec
    history, best, at = [], float("inf"), 0
    if resume.exists():
        record = torch.load(resume, map_location="cpu", weights_only=True)
        history, best, at = record["history"],record["best"],record["at"]
        model.load_state_dict(record["model"])
        opt.load_state_dict(record["optimizer"])
        data.save(best_file, record["best_model"])
    for ep in range(len(history)+1,31):
        if ep-1-at >= 10:
            break
        torch.manual_seed(2021+ep)
        tr = run_epoch(model,windows[0],*args,0,ep,False,opt)
        order = tr.pop("order")
        parent_order = prior/"orders"/f"{ep}.json"
        if parent_order.exists():
            assert order == data.read(parent_order)
        data.fix(root/"orders"/f"{ep}.json",order)
        with torch.no_grad():
            val = run_epoch(model,windows[1],*args,1,0,False)
        if val["mse"] <= best:
            best,at = val["mse"],ep
            data.save(best_file,model.state_dict())
        history.append(dict(epoch=ep,train=tr,val=val,**order))
        data.save(resume,dict(history=history,best=best,at=at,model=model.state_dict(),
                              optimizer=opt.state_dict(), best_model=torch.load(best_file,map_location="cpu",weights_only=True)))
        data.put(folder/"history.json",history)
        print(arm,ep,round(val["mse"],5),at,flush=True)
    assert at == max(range(len(history)), key=lambda i:(-history[i]["val"]["mse"],i))+1
    model.load_state_dict(torch.load(best_file,weights_only=True))
    with torch.no_grad():
        test = run_epoch(model,windows[2],*args,2,0,False)
    rec = dict(epoch=at, epochs=len(history), val=history[at-1]["val"], test=test,
               parameters=sum(p.numel() for p in model.parameters()),sha=data.sha(best_file))
    if arm == "smooth":
        rec["alpha"] = model.response_logit.sigmoid().detach().cpu().tolist()
    if arm == "fixed":
        rec["half_life_hours"] = (math.log(2)/(model.initial_step*model.native.seq[0].A_log[5:].exp())).detach().cpu().tolist()
    data.put(result,rec)
    return rec


def main():
    prior = Path(os.environ["ETT_283_DIR"])
    root = data.RUN
    root.mkdir(parents=True,exist_ok=True)
    assert root.resolve() != prior.resolve()
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        recorded = data.read(prior/"plan.json")
        for name, sha in recorded.items():
            assert data.sha(HERE.parent/name) == sha, name
        parent = data.read(prior/"real/result.json")
        assert data.sha(prior/"real/best.pt") == parent["sha"]
        assert parent == data.read(HERE.parent/"forecast283/metrics.json")["real"]
        for epoch in range(1,parent["epochs"]+1):
            assert (prior/"orders"/f"{epoch}.json").is_file()
        data.fix(root/"plan.json",dict(parent=recorded, reference=parent["sha"],
                 files={n:data.sha(HERE/n) for n in ("README.md","run.py","check.py","retention.py")}))
        reference = data.read(data.HERE/"reference274.json")
        series,bounds,groups = data.load("ETTh2")
        assert groups == reference["groups"]
        resid,valid,audit = residual_targets(series,bounds[1])
        series = series.cuda()
        windows = data.windows(series,bounds,"forecast")
        args = (series,bounds,(resid,valid))
        checks = {}
        for arm in ARMS:
            model = RetentionForecast(groups,arm).cuda()
            checks[arm] = dict(scan=verify_scan(model), structure=precheck(model,windows[0][:3,:96],groups,reference))
            del model
        data.put(root/"checks.json", dict(models=checks, ridge=audit))
        print("CHECKS PASSED",checks,flush=True)
        rows = {arm:train(arm,groups,windows,args,root,prior) for arm in ARMS}
        for row in rows.values():
            assert row["test"]["own_only_mse"] == parent["test"]["own_only_mse"]
        data.put(root/"results.json",dict(native=parent,**rows))
        print("COMPLETE",flush=True)


if __name__ == "__main__":
    main()
