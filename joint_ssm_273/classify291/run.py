import argparse
import fcntl
from itertools import combinations
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from helpers import capture_rng, digest, reset, restore_rng, state_hash
from impute288.bridge import routes
from run import ROOT, batches, build, evaluate, file_hash, load_data, read, save
from selection import AuthorSelector, NOTICE
from .bridge import ClassificationBridge


HERE=Path(__file__).resolve().parent
ARMS=("pure","ref","real","sham")


def make(cfg,kind,arm):
    if arm in ("pure","ref"):
        return build(cfg,kind,arm)[0]
    native,_=build(cfg,kind,"pure")
    return ClassificationBridge(native,cfg["members"],arm).cuda()


def check(cfg,kind,data):
    native=make(cfg,kind,"pure")
    base=make(cfg,kind,"ref")
    net=make(cfg,kind,"real")
    sham=make(cfg,kind,"sham")
    assert state_hash(native.state_dict())==state_hash(net.native.state_dict())==cfg["initial"][kind]
    assert state_hash({k:net.state_dict()[k] for k in base.state_dict()})==state_hash(base.state_dict())
    assert state_hash(net.state_dict())==state_hash(sham.state_dict())
    x,n,_,_=data[0].tensors
    x=x[:4,:23].cuda()
    valid=(torch.arange(x.size(1))[None,:]<n[:len(x),None]).float().cuda()
    valid[-1,-4:]=0
    base.eval()
    net.eval()
    conv=net.native.embedding.value_embedding.tokenConv
    with torch.no_grad():
        torch.testing.assert_close(net.signals(x,valid,conv),base.signals(x,valid,conv),rtol=0,atol=0)
        torch.testing.assert_close(net(x,valid),base(x,valid),rtol=0,atol=0)
        net.transfer.weight.copy_(torch.eye(net.r,device=x.device))
        net.graph_read.weight.normal_(std=.03)
        for arm in ("real","sham"):
            net.arm=arm
            state=net.signals(x,valid,conv)
            slow=net.signals(x,valid,conv,True)
            torch.testing.assert_close(state,slow,rtol=4e-4,atol=3e-5)
            assert torch.count_nonzero(state[-1,-4:])==0
            if arm=="real":
                real=state
        delta=float((real-state).norm()/real.norm())
        assert delta>1e-4
    net.arm="real"
    grads=torch.autograd.grad(net(x,valid).square().mean(),(net.transfer.weight,net.query.weight))
    assert all(g.isfinite().all() and g.norm()>0 for g in grads)
    r=routes(cfg["members"])
    assert sorted((d,s,i) for d,s,i,_ in r)==sorted((d,s,p) for d,s,_,p in r)
    return dict(native_init=cfg["initial"][kind],common_graph_init=state_hash(base.state_dict()),
                zero_exact=True,routes=len(r),permuted=sum(i!=p for _,_,i,p in r),
                relative_state_probe=delta,gradient_norms=[float(g.norm()) for g in grads])


def flips(z1,z0,labels):
    p,q=z1.argmax(1),z0.argmax(1)
    return dict(changed=int((p!=q).sum()),fixed=int(((p==labels)&(q!=labels)).sum()),
                harmed=int(((p!=labels)&(q==labels)).sum()))


def fit(cfg,kind,arm,data,folder,hashes,plan):
    folder.mkdir(exist_ok=True,parents=True)
    net=make(cfg,kind,arm)
    assert all(p.requires_grad for p in net.parameters())
    opt=cfg["train"]
    size=opt["batch_size"]
    assert opt["seed"]==2021 and opt["patience"]==10
    ident=dict(arm=arm,kind=kind,source=plan,config=digest(cfg),seed=opt["seed"],initial=state_hash(net.state_dict()),
               native_init=cfg["initial"][kind],data=hashes,batch=size,micro=size,notice=NOTICE,
               parameters=sum(p.numel() for p in net.parameters()))
    manifest=folder/"manifest.json"
    if manifest.exists():
        assert read(manifest)==ident
    save(manifest,ident)
    best,last,result=(folder/name for name in ("best.pt","resume.pt","metrics.json"))
    if result.exists():
        rec=read(result)
        assert file_hash(best)==rec["sha"]
        return rec
    train,test=[DataLoader(ds,batch_size=size,shuffle=i==0,num_workers=0) for i,ds in enumerate(data)]
    optimizer=torch.optim.RAdam(net.parameters(),lr=opt["learning_rate"],weight_decay=opt["weight_decay"])
    selector=AuthorSelector(patience=10)
    pilot=read(ROOT/"pilot_orders.json").get(cfg["dataset"]+"/"+kind,[])
    hist=[]
    reset(opt["seed"])
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=True)
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["opt"])
        selector.__dict__.update(ck["selector"])
        hist=ck["history"]
        save(best,ck["best"])
        restore_rng(ck["rng"])
    for ep in range(len(hist)+1,opt["epochs"]+1):
        if selector.stopped:
            break
        net.train()
        order=[]
        for x,m,y,idx in batches(train):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(net(x,m),y.cuda()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),opt["grad_clip"],error_if_nonfinite=True)
            optimizer.step()
            order.append(idx.tolist())
        sig=digest(order)
        if ep<=len(pilot):
            assert sig==pilot[ep-1]
        first,_=evaluate(net,test,size)
        second,_=evaluate(net,test,size)
        if selector.observe(first["accuracy"],first["loss"],ep):
            save(best,net.state_dict())
        hist.append(dict(epoch=ep,order=sig,selection=first,report=second))
        save(last,dict(model=net.state_dict(),opt=optimizer.state_dict(),selector=vars(selector),
                       history=hist,rng=capture_rng(),best=torch.load(best,weights_only=True,map_location="cpu")))
        save(folder/"history.json",hist)
    net.load_state_dict(torch.load(best,weights_only=True))
    measured,logits=evaluate(net,test,size)
    bestrow=hist[selector.best_epoch-1]["report"]
    assert measured["correct"]==bestrow["correct"] and abs(measured["loss"]-bestrow["loss"])<1e-5
    save(folder/"logits.pt",logits)
    diag={}
    if arm=="real":
        for mode in ("off","sham"):
            net.arm=mode
            alt,z=evaluate(net,test,size)
            diag[mode]=dict(correct=alt["correct"],**flips(logits,z,data[1].tensors[2]))
    rec=dict(arm=arm,best=bestrow,best_epoch=selector.best_epoch,epochs=len(hist),sha=file_hash(best),diagnostics=diag)
    save(result,rec)
    print("DONE",cfg["dataset"],kind,arm,bestrow["correct"],"/",bestrow["n"],"epoch",selector.best_epoch,len(hist),flush=True)
    return rec


def compare(folder,labels):
    rows={a:read(folder/a/"metrics.json") for a in ARMS}
    hist={a:read(folder/a/"history.json") for a in ARMS}
    for a,b in combinations(ARMS,2):
        assert all(x["order"]==y["order"] for x,y in zip(hist[a],hist[b]))
    limit=min(len(hist[a]) for a in ("ref","real","sham"))
    common={}
    for a in ("ref","real","sham"):
        sel=AuthorSelector(patience=10)
        for h in hist[a][:limit]:
            s=h["selection"]
            sel.observe(s["accuracy"],s["loss"],h["epoch"])
        common[a]=hist[a][sel.best_epoch-1]["report"]["correct"]
    z={a:torch.load(folder/a/"logits.pt",map_location="cpu",weights_only=True) for a in ARMS}
    return dict(rows=rows,common_epochs=limit,common_correct=common,flips={
        a:flips(z["real"],z[a],labels) for a in ("ref","sham","pure")})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    paths=[HERE/"README.md",HERE/"run.py",HERE/"bridge.py",ROOT/"run.py",ROOT/"model.py",ROOT/"relational_scan_266.py",
           ROOT/"selection.py",ROOT/"helpers.py",ROOT/"preprocess.py",ROOT/"impute288/bridge.py",ROOT/"impute288/affine.py"]
    plan={str(f.relative_to(ROOT)):file_hash(f) for f in paths}
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (args.out/"plan.json").exists():
            assert plan==read(args.out/"plan.json")
        save(args.out/"plan.json",plan)
        print(NOTICE,flush=True)
        summary={}
        for name in ("RacketSports","NATOPS"):
            cfg=read(ROOT/"configs"/(name+".json"))
            with tempfile.TemporaryDirectory() as tmp:
                data,hashes=load_data(cfg,args.data_root,tmp)
                for kind in ("linoss_im","mamba2"):
                    folder=args.out/name/kind
                    folder.mkdir(parents=True,exist_ok=True)
                    save(folder/"check.json",check(cfg,kind,data))
                    for arm in ARMS:
                        fit(cfg,kind,arm,data,folder/arm,hashes,digest(plan))
                    summary[name+"/"+kind]=compare(folder,data[1].tensors[2])
                    save(args.out/"partial.json",summary)
        save(args.out/"results.json",summary)
        print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
