"""Frozen high-gain mechanism panel. Run only the explicitly specified dataset/core pairs."""
import argparse
import fcntl
import gc
import statistics
import sys
import tempfile
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent),str(HERE.parent/"frozen271"),str(HERE.parent/"ablation279"),str(HERE.parent/"controls280")]
from controls280.train import model, frozen_hash, prior, orders, load, probe, save
from model271 import blocks, trainable, restore
from run import ROOT, read, file_hash, load_data, batches, evaluate
from helpers import digest, reset, state_hash, capture_rng, restore_rng
from selection import AuthorSelector, NOTICE
from plans import PANEL, plans
from observations import check, install_observation


def make(cfg,spec,weights,plan):
    native = model(cfg,spec,weights,{"readers":plan["readers"],"members":plan["readers"]})
    return install_observation(native,plan)


def audit(net,reference,x,m,labels):
    # Match signal ordering to the actual owner readout on both sides.
    net.eval()
    with torch.no_grad():
        expected = reference.native(reference.embedding(x),m,None,None)
        torch.testing.assert_close(net(x,m),expected,rtol=0,atol=0)
        q,z = probe(reference,x,m),probe(net,x,m)
        rel = float((q-z).norm()/q.norm().clamp_min(1e-12))
        net.read_pair.weight[:,128:].copy_(torch.eye(128,device=x.device)*.25)
    timing = []
    net.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    for i in range(6):
        net.zero_grad(set_to_none=True)
        start = time.perf_counter()
        F.cross_entropy(net(x,m),labels).backward()
        torch.cuda.synchronize()
        if i:
            timing.append(1000*(time.perf_counter()-start))
    peak = torch.cuda.max_memory_allocated()-before
    grad = net.graph.fields.weight.grad.view(5,-1).norm(dim=1)
    assert torch.isfinite(grad).all() and grad[3:].sum()==0 and grad[:3].min()>0
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        net.read_pair.weight[:,128:].zero_()
    return dict(relative=rel,probe_ms=statistics.median(timing),probe_peak_MiB=peak/2**20,probe_batch=len(x))


def run_arm(cfg,spec,pair,data,output,arm,plan,source,archive,ref_dir,old280):
    name,kind = cfg["dataset"],spec["kind"]
    opt = cfg["train"]
    parent = prior(archive,"pure")
    ref = prior(ref_dir,"instant_no_feedback")
    assert opt["seed"]==2021 and opt["patience"]==10 and opt["grad_clip"]==4.
    assert parent["sha256"]==ref["parent_pure"] and ref["baseline"]==spec["historical_base"]
    assert ref["config"]==digest(cfg)==spec["config"] and ref["branch"]==spec["branch"]
    assert pair["instant"]==ref["best"]["correct"] and pair["pure"]==parent["best"]["correct"]
    size,micro = opt["batch_size"],ref["micro"]
    ordered = [orders(archive,"pure"),orders(ref_dir,"instant_no_feedback")]
    train,test = [DataLoader(ds,batch_size=size,shuffle=(i==0)) for i,ds in enumerate(data)]
    labels = data[1].tensors[2]
    ref_logits = load(ref_dir/"instant_no_feedback/logits.pt")
    fq = ref_logits.argmax(-1)
    assert (fq==labels).sum().item()==pair["instant"]
    folder = output/name/kind/arm
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(source=source,arm=arm,config=digest(cfg),plan=digest(plan),branch=spec["branch"],
                    pure=parent["sha256"],ref=ref["sha256"],micro=micro,notice=NOTICE)
    manifest = folder/"manifest.json"
    if manifest.exists():
        assert read(manifest)==identity
    else:
        save(manifest,identity)
    if (folder/"result.json").exists():
        res = read(folder/"result.json")
        assert res["logits_sha"]==file_hash(folder/"logits.pt")
        return res
    weights = load(archive/"pure/best.pt")
    base = model(cfg,spec,weights)
    net = make(cfg,spec,weights,plan)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==ref["trainable"]
    count = min(micro,8,len(data[0]))
    x,n,y,_ = data[0][:count]
    mask = (torch.arange(x.size(1))[None,:]<n[:,None]).float().cuda()
    prof = audit(net,base,x.cuda(),mask,y.cuda())
    if arm!="original":
        assert prof["relative"]>1e-6
    else:
        assert prof["relative"]==0
    assert state_hash(trainable(net))==spec["branch"]
    del base
    hist = []
    reused = None
    if arm=="original":
        d = ref_dir/"instant_no_feedback"
        reused = "279"
    elif arm in ("perm1","perm2","global") and (old280/name/kind/arm/"metrics.json").exists():
        d = old280/name/kind/arm
        rec = prior(d.parent,arm)
        oldplan = read(old280/"plans.json")[name]["variants"][arm]
        assert oldplan["members"]==plan["groups"] and oldplan["readers"]==plan["readers"]
        assert rec["routing"]==digest(oldplan) and rec["parent_279"]==ref["sha256"]
        assert rec["data"]==ref["data"] and rec["parent_pure"]==parent["sha256"] and rec["branch"]==spec["branch"]
        reused = "280"
    if reused:
        rec = read(d/"metrics.json")
        restore(net,load(d/"best.pt"))
        hist = read(d/"history.json")
        best_epoch = rec["best_epoch"]
        z = load(d/"logits.pt")
        replay,actual = evaluate(net,test,micro)
        torch.testing.assert_close(actual,z,rtol=2e-5,atol=3e-6)
        assert replay["correct"]==rec["best"]["correct"]
    else:
        base_score,base_logits = evaluate(net,test,micro)
        assert base_score["correct"]==pair["pure"]
        assert torch.equal(base_logits.argmax(-1),load(archive/"pure/logits.pt").argmax(-1))
        parts = blocks(net)
        assert len(parts)==2
        opts = [torch.optim.RAdam(block.parameters(),lr=opt["learning_rate"],weight_decay=opt["weight_decay"]) for block in parts]
        selector = AuthorSelector(patience=10)
        reset(2021)
        if (folder/"resume.pt").exists():
            ck = load(folder/"resume.pt")
            restore(net,ck["weights"])
            for op,st in zip(opts,ck["opts"],strict=True):
                op.load_state_dict(st)
            selector.__dict__.update(ck["selector"])
            hist = ck["hist"]
            restore_rng(ck["rng"])
            del ck
        for ep in range(len(hist)+1,opt["epochs"]+1):
            if selector.stopped:
                break
            net.train()
            order = []
            for x,m,y,idx in batches(train):
                order.append(idx.tolist())
                for op in opts:
                    op.zero_grad(set_to_none=True)
                for xx,mm,yy in zip(x.split(micro),m.split(micro),y.split(micro),strict=True):
                    (F.cross_entropy(net(xx,mm),yy.cuda())*(len(xx)/len(x))).backward()
                for block,op in zip(parts,opts,strict=True):
                    torch.nn.utils.clip_grad_norm_(block.parameters(),4.,error_if_nonfinite=True)
                    op.step()
            sig = digest(order)
            assert (ep!=1 or sig==spec["first_order"]) and all(ep>len(o) or sig==o[ep-1] for o in ordered)
            first,_ = evaluate(net,test,micro)
            second,_ = evaluate(net,test,micro)
            assert first["correct"]==second["correct"]
            if selector.observe(first["accuracy"],first["loss"],ep):
                save(folder/"best.pt",trainable(net))
            hist.append(dict(epoch=ep,order=sig,selection=first,report=second))
            save(folder/"resume.pt",dict(weights=trainable(net),opts=[op.state_dict() for op in opts],
                 selector=vars(selector),hist=hist,rng=capture_rng()))
            print(name,kind,arm,ep,second["correct"],flush=True)
        best_epoch = selector.best_epoch
        restore(net,load(folder/"best.pt"))
        replay,z = evaluate(net,test,micro)
    best = hist[best_epoch-1]["report"]
    assert replay["correct"]==best["correct"] and abs(replay["loss"]-best["loss"])<1e-5
    assert frozen_hash(net)==spec["historical_base"]
    assert all(all(i>=len(o) or h["order"]==o[i] for o in ordered) for i,h in enumerate(hist))
    pred = z.argmax(-1)
    save(folder/"logits.pt",z)
    save(folder/"history.json",hist)
    res = dict(dataset=name,core=kind,arm=arm,n=len(labels),pure=pair["pure"],original=pair["instant"],
               correct=best["correct"],fixed=int(((fq!=labels)&(pred==labels)).sum()),
               harmed=int(((fq==labels)&(pred!=labels)).sum()),changed=int((fq!=pred).sum()),
               epochs=len(hist),best_epoch=best_epoch,reused=reused,logits_sha=file_hash(folder/"logits.pt"),**prof)
    save(folder/"result.json",res)
    return res


def main():
    p = argparse.ArgumentParser()
    for key in ("data","out","parent","old280"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--prior",type=Path,action="append",required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True,exist_ok=True)
    lock = (args.out/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print(NOTICE,flush=True)
    check()
    source = digest({str(path.relative_to(ROOT)):file_hash(path) for path in
        [*HERE.glob("*.py"),*ROOT.glob("*.py"),ROOT/"controls280/train.py",ROOT/"controls280/plan.py",
         ROOT/"ablation279/instant.py",ROOT/"frozen271/model271.py"] if path.name not in ("report.py","sync_progress.py")})
    history = read(args.parent/"pairs.json")
    specs = read(ROOT/"frozen271/archive.json")
    rows = []
    for name,kind in PANEL.items():
        cfg = read(ROOT/"configs"/(name+".json"))
        spec = specs[name+"/"+kind]
        ref_dir = args.parent/name/kind
        pair, = [r for r in history if r["dataset"]==name and r["kind"]==kind]
        assert (pair["instant"]-pair["pure"])>=4 and 100*(pair["instant"]-pair["pure"])/pair["n"]>=2
        candidates = [d/name/kind for d in args.prior if d.name.startswith(str(spec["source"]))
                      and (d/name/kind/"pure/metrics.json").exists()]
        archive, = candidates
        arms = {"original":dict(readers=cfg["members"],groups=cfg["members"],mode="full"),**plans(name,cfg["members"])}
        save(args.out/(name+"-plans.json"),arms)
        with tempfile.TemporaryDirectory() as tmp:
            data,hashes = load_data(cfg,args.data,tmp)
            assert hashes==read(ref_dir/"instant_no_feedback/metrics.json")["data"]
            save(args.out/(name+"-labels.pt"),data[1].tensors[2])
            for arm,plan in arms.items():
                save(args.out/"status.json",dict(state="running",dataset=name,arm=arm,complete=len(rows)))
                row = run_arm(cfg,spec,pair,data,args.out,arm,plan,source,archive,ref_dir,args.old280)
                rows.append(row)
                save(args.out/"pairs.json",rows)
                print("DONE",name,arm,row["correct"],row["n"],flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            del data
    save(args.out/"status.json",dict(state="complete",complete=len(rows)))

if __name__=="__main__":
    main()
