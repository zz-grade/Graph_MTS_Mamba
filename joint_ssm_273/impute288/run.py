import fcntl
import os
from pathlib import Path

import torch

from forecast282 import data
from helpers import state_hash
from impute287 import run as original
from .affine import Affine
from .bridge import Bridge, routes


HERE=Path(__file__).resolve().parent
KINDS=("mamba2","linoss_im")
ARMS=("real","sham")


def check_scan():
    torch.manual_seed(980)
    a=torch.rand(3,25,29,device="cuda",requires_grad=True)
    u=torch.randn_like(a,requires_grad=True)
    s=torch.zeros_like(a[:,0])
    values=[]
    for aa,uu in zip(a.unbind(1),u.unbind(1)):
        s=aa*s+uu
        values.append(s)
    ref=torch.stack(values,1)
    fused=Affine.apply(a,u)
    d=torch.randn_like(u)
    torch.testing.assert_close(fused,ref,rtol=2e-5,atol=2e-6)
    for g1,g2 in zip(torch.autograd.grad(ref,(a,u),d),torch.autograd.grad(fused,(a,u),d)):
        torch.testing.assert_close(g1,g2,rtol=2e-5,atol=4e-6)


def check(kind,groups,sample,archive):
    rs=routes(groups)
    assert all(i!=p for _,_,i,p in rs)
    assert sorted((g,s,i) for g,s,i,_ in rs)==sorted((g,s,p) for g,s,_,p in rs)
    base=original.build(kind,groups,"memory").eval()
    model=Bridge(kind,groups,"real").cuda().eval()
    trained=data.read(archive/kind/"memory/result.json")
    assert data.sha(archive/kind/"memory/best.pt")==trained["sha"]
    old_hash=data.read(archive/kind/"graph_init.json")["hash"]
    assert state_hash(base.state_dict())==old_hash
    assert state_hash({k:model.state_dict()[k] for k in base.state_dict()})==old_hash
    x,_,_,_=next(data.batches(sample,"impute",1))
    ones=x.new_ones(len(x),96,128)
    with torch.no_grad():
        ref=base.relation(x,True)[0]
        local=model.relation(x,True)[0]
        torch.testing.assert_close(ref,local,atol=0,rtol=0)
        torch.testing.assert_close(model(x,ones),base(x,ones),atol=0,rtol=0)
        model.read.weight.normal_(std=.03)
        model.transfer.weight.copy_(torch.eye(32,device=x.device))
        linked=model.relation(x,True)[0]
        model.mode="sham"
        perm=model.relation(x,True)[0]
        contrast=float((linked-perm).norm()/linked.norm())
        assert contrast>1e-4
        model.mode="real"
        altered=x.clone()
        altered[:,48:]+=1
        torch.testing.assert_close(model.relation(altered,True)[0][:,:48],linked[:,:48],atol=2e-6,rtol=2e-5)
    grads=torch.autograd.grad(model(x,ones).square().mean(),(model.query.weight,model.transfer.weight))
    assert all(g.isfinite().all() and g.norm()>0 for g in grads)
    return dict(routes=len(rs),permuted=len(rs),common_init=old_hash,native_init=state_hash(base.native.state_dict()),
                zero_bridge_exact=True,causal=True,probe_real_sham_state_relative=contrast,
                query_and_value_gradient_norms=[float(g.norm()) for g in grads])


@torch.inference_mode()
def replay(model,windows):
    modes=("off","real","sham")
    totals=torch.zeros(7,dtype=torch.float64,device=windows.device)
    count=0
    for x,target,mask,_ in data.batches(windows,"impute",1):
        for xx,yy,mm in zip(x.split(24),target.split(24),mask.split(24)):
            hidden=model.native.seq[0](model.native.embedding(xx))
            preds,states=[],[]
            for j,mode in enumerate(modes):
                model.mode=mode
                state=model.relation(xx,True)[0]
                z=hidden+model.read(state.flatten(2))
                pred=model.native.out(model.native.seq[2](model.native.seq[1](z)))
                totals[j]+=((pred-yy)*mm).square().sum(dtype=torch.float64)
                preds.append(pred)
                states.append(state)
            totals[3]+=((preds[1]-preds[2])*mm).square().sum(dtype=torch.float64)
            totals[4]+=(preds[1]*mm).square().sum(dtype=torch.float64)
            totals[5]+=(states[1]-states[2]).square().sum(dtype=torch.float64)
            totals[6]+=states[1].square().sum(dtype=torch.float64)
            count+=len(xx)*168
    return {**{m:float(totals[j]/count) for j,m in enumerate(modes)},
            "prediction_swap_relative_rms":float((totals[3]/totals[4]).sqrt()),
            "state_swap_relative_rms":float((totals[5]/totals[6]).sqrt())}


def check_mask(archive,split,ep):
    file=f"{split}_{ep}.json"
    assert data.read(data.RUN/"masks"/file)==data.read(archive/"masks"/file)


def fit(kind,arm,groups,windows,archive):
    folder=data.RUN/kind/arm
    folder.mkdir(parents=True,exist_ok=True)
    model=Bridge(kind,groups,arm).cuda()
    data.fix(folder.parent/"init.json",dict(full=state_hash(model.state_dict())))
    best_file,last,result=[folder/name for name in ("best.pt","resume.pt","result.json")]
    if result.exists():
        rec=data.read(result)
        assert data.sha(best_file)==rec["sha"]
        return rec
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history,best,at=[],float("inf"),0
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history,best,at=ck["history"],ck["best"],ck["at"]
        data.save(best_file,ck["best_model"])
    for ep in range(len(history)+1,31):
        if ep-1-at>=10:
            break
        torch.manual_seed(2021+ep)
        train=original.epoch(model,windows[0],0,ep,opt)
        check_mask(archive,0,ep)
        with torch.no_grad():
            val=original.epoch(model,windows[1],1)
        check_mask(archive,1,0)
        if val["mse"]<=best:
            at,best=ep,val["mse"]
            data.save(best_file,model.state_dict())
        history.append(dict(epoch=ep,train=train,val=val))
        data.save(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best,at=at,
                            best_model=torch.load(best_file,map_location="cpu",weights_only=True)))
        data.put(folder/"history.json",history)
        if ep==1 or ep%5==0:
            print(kind,arm,ep,round(best,6),flush=True)
    assert at==1+max(range(len(history)),key=lambda i:(-history[i]["val"]["mse"],i))
    model.load_state_dict(torch.load(best_file,weights_only=True))
    model.eval()
    diag=replay(model,windows[1])
    assert abs(diag[arm]-best)<1e-5
    model.mode=arm
    with torch.no_grad():
        test=original.epoch(model,windows[2],2)
    check_mask(archive,2,0)
    rec=dict(epoch=at,epochs=len(history),val=history[at-1]["val"],test=test,sha=data.sha(best_file),
             parameters=sum(p.numel() for p in model.parameters()),validation_intervention=diag)
    data.put(result,rec)
    print("DONE",kind,arm,rec["val"]["mse"],test["mse"],flush=True)
    return rec


def main():
    root=data.RUN
    root.mkdir(parents=True,exist_ok=True)
    archive=Path(os.environ["ETT_287_DIR"])
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        series,bounds,groups=data.load("ETTh2")
        windows=data.windows(series.cuda(),bounds,"impute")
        files=[HERE/n for n in ("bridge.py","run.py","affine.py","README.md")]
        files.extend([original.HERE/"run.py",HERE.parent/"forecast286/model.py",data.HERE/"graphs/ETTh2.json"])
        data.fix(root/"plan.json",{str(p.relative_to(HERE.parent)):data.sha(p) for p in files})
        data.fix(root/"routes.json",dict(groups=groups,routes=routes(groups)))
        check_scan()
        rows={}
        for kind in KINDS:
            data.put(root/kind/"check.json",check(kind,groups,windows[0][:6],archive))
            baseline=original.build(kind,groups,"memory")
            baseline.load_state_dict(torch.load(archive/kind/"memory/best.pt",weights_only=True))
            ref=data.read(archive/kind/"memory/result.json")
            with torch.no_grad():
                val=original.epoch(baseline,windows[1],1)
            assert abs(val["mse"]-ref["val"]["mse"])<1e-5
            check_mask(archive,1,0)
            print("CHECK",kind,flush=True)
            rows[kind]=dict(independent=ref)
            for arm in ARMS:
                rows[kind][arm]=fit(kind,arm,groups,windows,archive)
                data.put(root/"partial.json",rows)
            assert rows[kind]["real"]["parameters"]==rows[kind]["sham"]["parameters"]
        data.put(root/"results.json",rows)
        print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
