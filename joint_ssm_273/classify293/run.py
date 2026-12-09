import argparse
import fcntl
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
from .model import HistoryUse,scale_from_train

ARMS=("expect_individual","expect_joint","gate_individual","gate_joint")


def construct(cfg,kind,arm,scale):
    native,_=build(cfg,kind,"pure")
    return HistoryUse(native,cfg["members"],arm,scale).cuda()


def check(cfg,kind,data,scale,base):
    old=old_model(cfg,kind,"real").eval()
    assert state_hash(old.state_dict())==base["initial"]
    x,n,_,_=data[0].tensors
    x=x[:3,:17].cuda()
    valid=(torch.arange(x.size(1))[None,:]<n[:len(x),None]).float().cuda()
    valid[-1,-2:]=0
    checks={}
    for arm in ARMS:
        net=construct(cfg,kind,arm,scale).eval()
        conv=net.native.embedding.value_embedding.tokenConv
        assert state_hash(net.native.state_dict())==cfg["initial"][kind]
        shared={k:p for k,p in old.state_dict().items() if k in net.state_dict()}
        assert state_hash(shared)==state_hash({k:net.state_dict()[k] for k in shared})
        with torch.no_grad():
            torch.testing.assert_close(net(x,valid),old(x,valid),atol=0,rtol=0)
            s,_=net.compute(x,valid,conv)
            expected=old.signals(x,valid,conv)
            torch.testing.assert_close(F.layer_norm(s,(net.r,))*valid[:,:,None,None],
                                       expected,atol=3e-5,rtol=4e-4)
            layer=net.evidence if net.mode=="expect" else net.cross_gate
            layer.weight.normal_(std=.25)
        s,aux=net.compute(x,valid,conv)
        off,_=net.compute(x,valid,conv,torch.zeros(x.size(1),device=x.device))
        effect=float(((s-off).norm()/s.norm()).detach())
        assert effect>1e-4
        if net.mode=="expect":
            target=int(net.targets[0].nonzero()[0])
            changed=x.clone()
            changed[:,7,net.ids[target]]+=5
            _,perturbed=net.compute(changed,valid,conv)
            for name in ("pred0","pred1"):
                torch.testing.assert_close(aux[name][:,7,0,target],perturbed[name][:,7,0,target],rtol=0,atol=0)
            assert torch.isfinite(aux["loss"])
        else:
            with torch.no_grad():
                net.state_gate.normal_(std=.2)
            s,_=net.compute(x,valid,conv)
            slow,_=net.compute(x,valid,conv,reference=True)
            torch.testing.assert_close(s,slow,rtol=2e-4,atol=2e-5)
            direction=torch.randn_like(s)
            ps=(net.state_gate,net.cross_gate.weight,net.fields.weight)
            a=torch.autograd.grad(s,ps,direction)
            b=torch.autograd.grad(slow,ps,direction)
            for g,r in zip(a,b):
                torch.testing.assert_close(g,r,rtol=2e-3,atol=5e-4)
                assert g.norm()>0 and g.isfinite().all()
        checks[arm]=dict(forced_state_change=effect,init_logits_equal=True)
    return checks


@torch.no_grad()
def diagnostics(net,test,labels,size,z):
    length=test.dataset.tensors[0].size(1)
    net.cut=torch.zeros(length,device="cuda")
    alt,zo=evaluate(net,test,size)
    net.cut=None
    conv=net.native.embedding.value_embedding.tokenConv
    sums=torch.zeros((4,2),device="cuda",dtype=torch.float64)
    totals=torch.zeros(3,device="cuda",dtype=torch.float64)
    tau=length//3
    for x,m,_,_ in batches(test):
        keep=torch.arange(length,device=x.device)
        # Both paths use identical history before tau. After tau both sources are off.
        pulse,unused=net.compute(x,m,conv,(keep<=tau).float())
        closed,unused=net.compute(x,m,conv,(keep<tau).float())
        for j,lag in enumerate((0,1,4,8)):
            t=tau+lag
            mask=m[:,t,None,None]
            sums[j,0]+=((pulse[:,t]-closed[:,t]).square()*mask).sum()
            sums[j,1]+=(pulse[:,t].square()*mask).sum()
        if net.mode=="expect":
            _,aux=net.compute(x,m,conv)
            totals+=torch.stack([aux[k] for k in ("error0","error1","count")])
    record=dict(off_correct=alt["correct"],**flips(z,zo,labels),
                relative_logits=float((z-zo).norm()/z.norm()),pulse_time=tau,
                pulse_relative=(sums[:,0]/sums[:,1].clamp_min(1e-15)).sqrt().tolist())
    if net.mode=="expect":
        record["test_mse_local"],record["test_mse_with_source"]=(totals[:2]/totals[2]).tolist()
    return record


def fit(cfg,kind,arm,data,scale,folder,base,orders,code):
    folder.mkdir(parents=True,exist_ok=True)
    net=construct(cfg,kind,arm,scale)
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
            loss=F.cross_entropy(logits,y.cuda())+.1*net.aux_loss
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
        hist.append(dict(epoch=ep,order=order,selection=first,report=second))
        save(last,dict(model=net.state_dict(),optimizer=optimizer.state_dict(),selector=vars(sel),history=hist,
                       best=torch.load(best,map_location="cpu",weights_only=True),rng=capture_rng()))
    save(folder/"history.json",hist)
    net.load_state_dict(torch.load(best,weights_only=True))
    measured,z=evaluate(net,test,size)
    row=hist[sel.best_epoch-1]["report"]
    assert row["correct"]==measured["correct"] and abs(row["loss"]-measured["loss"])<1e-5
    save(folder/"logits.pt",z)
    diag=diagnostics(net,test,data[1].tensors[2],size,z)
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
    histories={k:read(v/"history.json") for k,v in folders.items()}
    for a,b in combinations(histories.values(),2):
        assert all(x["order"]==y["order"] for x,y in zip(a,b))
    rows={k:read(v/"metrics.json") for k,v in folders.items()}
    paired={}
    for mode in ("expect","gate"):
        k,j=mode+"_individual",mode+"_joint"
        assert rows[k]["whole_init"]==rows[j]["whole_init"] and rows[k]["parameters"]==rows[j]["parameters"]
        logits=[torch.load(folders[t]/"logits.pt",map_location="cpu",weights_only=True) for t in [j,k,"291"]]
        paired[mode]=dict(common=common({t:histories[t] for t in ("291",k,j)}),
                          joint_vs_individual=flips(logits[0],logits[1],labels),joint_vs_291=flips(logits[0],logits[2],labels))
    return dict(pure=read(old/"pure"/"metrics.json")["best"],rows=rows,paired=paired,common_all=common(histories))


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
    plan={**old_plan,**{"classify293/"+n:file_hash(ROOT/"classify293"/n) for n in ("README.md","run.py","gates.py","model.py")}}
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
                scale=scale_from_train(data[0])
                for kind in ("linoss_im","mamba2"):
                    folder=args.out/name/kind
                    folder.mkdir(parents=True,exist_ok=True)
                    old=args.baseline/name/kind
                    base=read(old/"real"/"manifest.json")
                    assert base["source"]==digest(old_plan) and base["config"]==digest(cfg) and base["data"]==hashes
                    assert file_hash(old/"real"/"best.pt")==read(old/"real"/"metrics.json")["sha"]
                    save(folder/"check.json",check(cfg,kind,data,scale,base))
                    orders=read(old/"real"/"history.json")
                    for arm in ARMS:
                        fit(cfg,kind,arm,data,scale,folder/arm,base,orders,digest(plan))
                    rows[name+"/"+kind]=compare(folder,old,data[1].tensors[2])
                    save(args.out/"partial.json",rows)
        save(args.out/"results.json",rows)
        print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
