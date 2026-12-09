import argparse
import fcntl
import math
from itertools import combinations
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from classify291.run import flips, make as old_model
from helpers import capture_rng, digest, reset, restore_rng, state_hash
from run import ROOT, batches, build, evaluate, file_hash, load_data, read, save
from selection import AuthorSelector, NOTICE
from .model import IdentityMemory

ARMS=("tied","learned")


def construct(cfg,kind,arm):
    native,_=build(cfg,kind,"pure")
    return IdentityMemory(native,cfg["members"],learn=arm=="learned").cuda()


def check(cfg,kind,data,base,old_path):
    old=old_model(cfg,kind,"real").eval()
    net=construct(cfg,kind,"learned").eval()
    tied=construct(cfg,kind,"tied")
    assert state_hash(old.state_dict())==base["initial"]
    assert state_hash({k:net.state_dict()[k] for k in old.state_dict()})==base["initial"]
    assert state_hash(net.state_dict())==state_hash(tied.state_dict())
    assert sum(p.numel() for p in net.parameters())==1+sum(p.numel() for p in tied.parameters())
    x,n,_,_=data[0].tensors
    x=x[:3,:17].cuda()
    valid=(torch.arange(x.size(1))[None,:]<n[:len(x),None]).float().cuda()
    valid[-1,-3:]=0
    with torch.no_grad():
        torch.testing.assert_close(old(x,valid),net(x,valid),atol=0,rtol=0)
    # Exercise a trained nonzero cross route. Throw away these models before fitting.
    weights=torch.load(old_path,weights_only=True)
    old.load_state_dict(weights)
    missing=net.load_state_dict(weights,strict=False)
    assert set(missing.missing_keys)=={"bias","pair_ids","pair_mean"} and not missing.unexpected_keys
    conv=net.native.embedding.value_embedding.tokenConv
    with torch.no_grad():
        ref0=old.signals(x,valid,conv)
        torch.testing.assert_close(net.signals(x,valid,conv),ref0,atol=0,rtol=0)
        torch.testing.assert_close(net(x,valid),old(x,valid),atol=0,rtol=0)
        shifts=[]
        for value in (-math.log(2),math.log(2)):
            net.bias.fill_(value)
            s,r,j=net.compute(x,valid,conv)
            take=valid.bool()
            assert ((j[take]-r[take])*value>0).all()
            assert (j[~take]==1).all() and not s[~take].count_nonzero()
            shifts.append(float((s-ref0).norm()/ref0.norm()))
        assert min(shifts)>1e-5
    s=net.signals(x,valid,conv)
    slow=net.signals(x,valid,conv,reference=True)
    torch.testing.assert_close(s,slow,atol=3e-5,rtol=4e-4)
    d=torch.randn_like(s)
    ps=(net.bias,net.query.weight,net.transfer.weight,net.fields.weight)
    g=torch.autograd.grad(s,ps,d)
    gr=torch.autograd.grad(slow,ps,d)
    for a,b in zip(g,gr):
        torch.testing.assert_close(a,b,atol=8e-4,rtol=4e-3)
        assert a.isfinite().all() and a.norm()>0
    return dict(native_hash=cfg["initial"][kind],shared_hash=base["initial"],zero_exact=True,
                relative_state_for_minus_plus_log2=shifts,bias_gradient=float(g[0]))


@torch.no_grad()
def diagnostics(net,test,labels,size,z):
    conv=net.native.embedding.value_embedding.tokenConv
    totals=torch.zeros(6,dtype=torch.float64,device="cuda")
    for x,m,_,_ in batches(test):
        _,base,identity=net.compute(x,m,conv)
        valid=m.bool()
        window=valid.unfold(1,4,1).all(-1)
        for offset,r in enumerate((base,identity)):
            v=r[valid].double()
            survival=r.unfold(1,4,1)[window].double().prod(-1)
            totals[offset]+=v.log().sum()
            totals[2+offset]+=survival.sum()
            if offset==0:
                totals[4]+=v.numel()
                totals[5]+=survival.numel()
    b=float(net.bias)
    net.bias.zero_()
    alt,zo=evaluate(net,test,size)
    net.bias.fill_(b)
    return dict(bias_best=b,half_life=(-math.log(2)/(totals[:2]/totals[4])).tolist(),
                survival4=(totals[2:4]/totals[5]).tolist(),reset_correct=alt["correct"],
                reset_relative_logits=float((z-zo).norm()/z.norm()),**flips(z,zo,labels))


def fit(cfg,kind,arm,data,folder,base,orders,code):
    folder.mkdir(parents=True,exist_ok=True)
    net=construct(cfg,kind,arm)
    assert all(p.requires_grad for p in net.parameters())
    opt=cfg["train"]
    size=opt["batch_size"]
    assert opt["seed"]==2021 and opt["patience"]==10 and size==base["micro"]==base["batch"]
    ident=dict(kind=kind,arm=arm,source=code,config=digest(cfg),seed=2021,micro=size,data=base["data"],
               initial=base["native_init"],whole_init=state_hash(net.state_dict()),dims=[16,32,128],
               parameters=sum(p.numel() for p in net.parameters()),notice=NOTICE)
    manifest=folder/"manifest.json"
    if manifest.exists():
        assert read(manifest)==ident
    save(manifest,ident)
    best,last,result=(folder/n for n in ("best.pt","resume.pt","metrics.json"))
    if result.exists():
        assert file_hash(best)==read(result)["sha256"]
        return
    train,test=[DataLoader(ds,batch_size=size,shuffle=i==0,num_workers=0) for i,ds in enumerate(data)]
    optimizer=torch.optim.RAdam(net.parameters(),lr=opt["learning_rate"],weight_decay=opt["weight_decay"])
    sel=AuthorSelector(patience=10)
    hist=[]
    reset(2021)
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=True)
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        sel.__dict__.update(ck["selector"])
        hist=ck["history"]
        save(best,ck["best"])
        restore_rng(ck["rng"])
    for ep in range(len(hist)+1,opt["epochs"]+1):
        if sel.stopped:
            break
        indices=[]
        net.train()
        for x,m,y,idx in batches(train):
            optimizer.zero_grad(set_to_none=True)
            logits=net(x,m)
            loss=F.cross_entropy(logits,y.cuda())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),opt["grad_clip"],error_if_nonfinite=True)
            optimizer.step()
            indices.append(idx.tolist())
        order=digest(indices)
        if ep<=len(orders):
            assert order==orders[ep-1]["order"]
        first,_=evaluate(net,test,size)
        second,_=evaluate(net,test,size)
        if sel.observe(first["accuracy"],first["loss"],ep):
            save(best,net.state_dict())
        hist.append(dict(epoch=ep,order=order,selection=first,report=second,bias=float(net.bias.detach())))
        save(last,dict(model=net.state_dict(),optimizer=optimizer.state_dict(),selector=vars(sel),history=hist,
                       best=torch.load(best,map_location="cpu",weights_only=True),rng=capture_rng()))
    save(folder/"history.json",hist)
    net.load_state_dict(torch.load(best,weights_only=True))
    measured,z=evaluate(net,test,size)
    row=hist[sel.best_epoch-1]["report"]
    assert row["correct"]==measured["correct"] and abs(row["loss"]-measured["loss"])<1e-5
    save(folder/"logits.pt",z)
    diag=diagnostics(net,test,data[1].tensors[2],size,z)
    diag["bias_last_epoch"]=hist[-1]["bias"]
    save(result,dict(**ident,best=row,best_epoch=sel.best_epoch,epochs=len(hist),sha256=file_hash(best),diagnostics=diag))
    print("DONE",cfg["dataset"],kind,arm,row["correct"],"/",row["n"],flush=True)


def common(histories):
    limit=min(map(len,histories.values()))
    rows={}
    for arm,h in histories.items():
        sel=AuthorSelector(10)
        for s in h[:limit]:
            sel.observe(s["selection"]["accuracy"],s["selection"]["loss"],s["epoch"])
        rows[arm]=h[sel.best_epoch-1]["report"]["correct"]
    return dict(epochs=limit,correct=rows)


def compare(folder,old,labels):
    folders={"291":old/"real",**{a:folder/a for a in ARMS}}
    hist={a:read(f/"history.json") for a,f in folders.items()}
    for a,b in combinations(hist.values(),2):
        assert all(x["order"]==y["order"] for x,y in zip(a,b))
    rows={a:read(f/"metrics.json") for a,f in folders.items()}
    assert rows["tied"]["whole_init"]==rows["learned"]["whole_init"]
    assert rows["learned"]["parameters"]==rows["tied"]["parameters"]+1
    z={a:torch.load(f/"logits.pt",map_location="cpu",weights_only=True) for a,f in folders.items()}
    return dict(rows=rows,common=common(hist),learned_vs_tied=flips(z["learned"],z["tied"],labels),
                tied_vs_291=flips(z["tied"],z["291"],labels),pure=read(old/"pure"/"metrics.json")["best"])


def main():
    p=argparse.ArgumentParser()
    for flag in ("--data-root","--baseline","--out"):
        p.add_argument(flag,type=Path,required=True)
    args=p.parse_args()
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    old_plan=read(args.baseline/"plan.json")
    assert all(file_hash(ROOT/k)==v for k,v in old_plan.items())
    plan={**old_plan,**{"classify294/"+n:file_hash(ROOT/"classify294"/n) for n in ("README.md","run.py","model.py")}}
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (args.out/"plan.json").exists():
            assert read(args.out/"plan.json")==plan
        save(args.out/"plan.json",plan)
        print(NOTICE,flush=True)
        rows={}
        for name in ("RacketSports","NATOPS"):
            cfg=read(ROOT/"configs"/(name+".json"))
            with tempfile.TemporaryDirectory() as tmp:
                data,hashes=load_data(cfg,args.data_root,tmp)
                for kind in ("linoss_im","mamba2"):
                    folder=args.out/name/kind
                    folder.mkdir(parents=True,exist_ok=True)
                    old=args.baseline/name/kind
                    base=read(old/"real"/"manifest.json")
                    assert base["source"]==digest(old_plan) and base["config"]==digest(cfg) and base["data"]==hashes
                    assert file_hash(old/"real"/"best.pt")==read(old/"real"/"metrics.json")["sha"]
                    save(folder/"check.json",check(cfg,kind,data,base,old/"real"/"best.pt"))
                    orders=read(old/"real"/"history.json")
                    for arm in ARMS:
                        fit(cfg,kind,arm,data,folder/arm,base,orders,digest(plan))
                    rows[name+"/"+kind]=compare(folder,old,data[1].tensors[2])
                    save(args.out/"partial.json",rows)
        save(args.out/"results.json",rows)
        print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
