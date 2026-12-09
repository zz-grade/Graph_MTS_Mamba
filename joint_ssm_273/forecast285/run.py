import fcntl
import json
from pathlib import Path
import torch
from forecast282 import data
from forecast283.run import residual_targets,run_epoch
from helpers import state_hash
from .models import Forecast

HERE = Path(__file__).resolve().parent
KINDS = ("lru","linoss_im","lrc_real","mamba3")


def audit(kind,groups,x):
    pure = Forecast(kind,groups,False).cuda().eval()
    model = Forecast(kind,groups,True).cuda().eval()
    initial = state_hash(model.native.state_dict())
    assert initial == state_hash(pure.native.state_dict())
    ones = x.new_ones(len(x),x.size(1),128)
    with torch.no_grad():
        u = model.native.embedding(x)
        native = model.native.seq[0](u)
        banked,_ = model.states((u,u,u,u),check_native=True)
        scale_error = (banked-native).norm()/native.norm().clamp_min(1e-8)
        assert scale_error < .004, (kind,scale_error)
        y0,_ = pure(x,x,False,ones)
        torch.testing.assert_close(y0,pure.native.time(pure.native.out(pure.native.seq(u)).transpose(1,2)).transpose(1,2))
    def local(raw):
        views = (u.detach(),*model.lift(model.relations(raw)).unbind(2))
        _,s = model.states(views)
        return s if kind == "mamba3" else s[:,-1]
    original = local(x)
    with torch.no_grad():
        for idx,members in enumerate(groups):
            other = [j for j in range(7) if j not in members]
            changed = x.clone()
            changed[:,:,other] += 4
            torch.testing.assert_close(local(changed)[:,idx],original[:,idx],rtol=0,atol=0)
        model.aux_target.normal_(std=.02)
    x = x.detach().requires_grad_()
    forecast,aux = model(x,x,False,ones)
    grad_aux,grad_x = torch.autograd.grad(aux[:,0,groups[0][0]].sum(),(model.fields.weight,x),retain_graph=True)
    grad_main = torch.autograd.grad(forecast.square().mean(),model.fields.weight)[0]
    assert grad_aux.isfinite().all() and grad_aux.norm()>0
    assert grad_main.isfinite().all() and grad_main.norm()>0
    assert grad_x[:,:,[j for j in range(7) if j not in groups[0]]].count_nonzero()==0
    return dict(init_hash=initial, native_relative_rms=float(scale_error),member_isolation=True,
                aux_grad=float(grad_aux.norm()),main_grad=float(grad_main.norm()))


def fit(kind,graph,groups,windows,args,reference,folder,initial):
    folder.mkdir(parents=True,exist_ok=True)
    model = Forecast(kind,groups,graph).cuda()
    assert state_hash(model.native.state_dict()) == initial
    data.fix(folder/"initial.json",dict(native=initial,model=state_hash(model.state_dict())))
    best_file,last_file,result = [folder/n for n in ("best.pt","resume.pt","result.json")]
    if result.exists():
        record=data.read(result)
        assert data.sha(best_file)==record["sha"]
        return record
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history,best,epoch = [],float("inf"),0
    if last_file.exists():
        ck=torch.load(last_file,map_location="cpu",weights_only=True)
        history,best,epoch=ck["history"],ck["best"],ck["epoch"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        data.save(best_file,ck["best_model"])
    for ep in range(len(history)+1,31):
        if ep-1-epoch>=10:
            break
        torch.manual_seed(2021+ep)
        tr=run_epoch(model,windows[0],*args,0,ep,False,opt)
        order=tr.pop("order")
        if str(ep) in reference["orders"]:
            assert order==reference["orders"][str(ep)]
        data.fix(data.RUN/"orders"/f"{ep}.json",order)
        with torch.no_grad():
            val=run_epoch(model,windows[1],*args,1,0,False)
        if val["mse"]<=best:
            best,epoch=val["mse"],ep
            data.save(best_file,model.state_dict())
        history.append(dict(epoch=ep,val=val,train=tr,**order))
        data.save(last_file,dict(history=history,best=best,epoch=epoch,model=model.state_dict(),
                                 optimizer=opt.state_dict(),best_model=torch.load(best_file,map_location="cpu",weights_only=True)))
        data.put(folder/"history.json",history)
        if ep==1 or ep%5==0:
            print(kind,folder.name,ep,best,flush=True)
    assert epoch==max(range(len(history)),key=lambda i:(-history[i]["val"]["mse"],i))+1
    model.load_state_dict(torch.load(best_file,weights_only=True))
    with torch.no_grad():
        test=run_epoch(model,windows[2],*args,2,0,False)
    record=dict(epoch=epoch,epochs=len(history),val=history[epoch-1]["val"],test=test,
                sha=data.sha(best_file),parameters=sum(p.numel() for p in model.parameters()))
    data.put(result,record)
    print("DONE",kind,folder.name,test["mse"],flush=True)
    return record


def main():
    root=data.RUN
    root.mkdir(parents=True,exist_ok=True)
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reference=data.read(data.HERE/"reference274.json")
        imported=data.read(HERE.parent/"forecast283/metrics.json")["real"]
        pure=reference["pure"]
        rows={"mamba2":dict(pure=dict(val=dict(mse=pure["val"]),test=pure["test"],sha=pure["sha"]),graph=imported)}
        files=[HERE/n for n in ("run.py","models.py","README.md")]
        files += [HERE.parent/n for n in ("model.py","lrc_scan.py","relational_scan_266.py","forecast283/run.py",
                                          "forecast282/readout.py","forecast282/data.py","forecast282/reference274.json",
                                          "forecast283/metrics.json","forecast282/graphs/ETTh2.json")]
        data.fix(root/"plan.json",{str(p.relative_to(HERE.parent)):data.sha(p) for p in files})
        series,bounds,groups=data.load("ETTh2")
        assert groups==reference["groups"]
        resid,valid,_=residual_targets(series,bounds[1])
        series=series.cuda()
        windows=data.windows(series,bounds,"forecast")
        for kind in KINDS:
            check=audit(kind,groups,windows[0][:3,:96])
            data.fix(root/kind/"check.json",check)
            print("CHECKED",kind,check,flush=True)
            pair={}
            for arm in ("pure","graph"):
                pair[arm]=fit(kind,arm=="graph",groups,windows,(series,bounds,(resid,valid)),
                              reference,root/kind/arm,check["init_hash"])
            assert pair["pure"]["test"]["own_only_mse"]==pair["graph"]["test"]["own_only_mse"]
            rows[kind]=pair
            data.put(root/"partial.json",rows)
        data.put(root/"results.json",rows)
        print("COMPLETE",flush=True)

if __name__ == "__main__":
    main()
