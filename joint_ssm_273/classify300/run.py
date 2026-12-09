import argparse
import fcntl
from pathlib import Path
import tempfile

import torch
from torch.utils.data import DataLoader

from classify291.bridge import ClassificationBridge
from classify295.run import compare
from classify297.run import fit
from classify299.model import HistoryCalibratedMemory
from helpers import digest, state_hash
from run import ROOT, build, evaluate, file_hash, load_data, read, save
from selection import NOTICE


def changed_cases(new, old, labels):
    rows = (new.argmax(1) != old.argmax(1)).nonzero().flatten().tolist()
    return [dict(test_index=i, label=int(labels[i]), before=int(old[i].argmax()),
                 after=int(new[i].argmax())) for i in rows]


def check_reference(cfg, kind, groups, evidence, meta, query):
    net = HistoryCalibratedMemory(build(cfg,kind,"pure")[0],groups,evidence).cuda()
    with torch.no_grad():
        net.query.weight.copy_(query)
    assert all(p.requires_grad for p in net.parameters())
    assert state_hash({k:v for k,v in net.state_dict().items() if k!="memory_evidence"}) == meta["whole_init"]
    assert sum(p.numel() for p in net.parameters())==meta["parameters"]
    return net


def train_pair(cfg, kind, data, hashes, groups, evidence, args, plan):
    name=cfg["dataset"]
    old=args.baseline/name/kind/"learned"
    meta=read(old/"manifest.json")
    historical=read(old/"metrics.json")
    assert meta["data"]==hashes and meta["config"]==digest(cfg) and meta["graph"]==digest(groups)
    assert meta["initial"]==cfg["initial"][kind] and file_hash(old/"best.pt")==historical["sha256"]
    orders=read(old/"history.json")
    query=ClassificationBridge(build(cfg,kind,"pure")[0],cfg["members"],"real").query.weight.detach().clone()
    root=args.out/name/kind
    rows={}
    for arm in ("off","on"):
        net=check_reference(cfg,kind,groups,evidence,meta,query)
        if arm=="off":
            net.memory_evidence.zero_()
        folder=root/arm
        rows[arm]=fit(net,cfg,kind,arm,data,hashes,folder,digest(plan),groups,orders)
    net.load_state_dict(torch.load(root/"on/best.pt",weights_only=True))
    labels=data[1].tensors[2]
    loader=DataLoader(data[1],batch_size=cfg["train"]["batch_size"],shuffle=False)
    off,on,previous=[torch.load(p/"logits.pt",map_location="cpu",weights_only=True)
                     for p in (root/"off",root/"on",old)]
    with torch.no_grad():
        selected,z=evaluate(net,loader,cfg["train"]["batch_size"])
        torch.testing.assert_close(z,on,atol=1e-5,rtol=1e-5)
        ii,jj=net.support.triu(1).nonzero(as_tuple=True)
        stored=net.routing()[:,ii,jj]
        net.memory_evidence.zero_()
        neutral=net.routing()[:,ii,jj]
        removed,z0=evaluate(net,loader,cfg["train"]["batch_size"])
    tv=(stored-neutral).abs().sum(0)/2
    paired=compare([root/"on",root/"off"],labels)
    cases=changed_cases(on,off,labels)
    assert len(cases)==paired["changed"] and selected["correct"]-rows["off"]["best"]["correct"]==paired["fixed"]-paired["harmed"]
    return dict(accuracy={k:v["best"] for k,v in rows.items()},historical=historical["best"],
                original_cases=changed_cases(off,previous,labels),paired=paired,cases=cases,
                replay_without=removed,replay_cases=changed_cases(z,z0,labels),
                replay_logits_relative=((z-z0).norm()/z.norm()).item(),mean_tv=tv.mean().item(),
                max_tv=tv.max().item(),best_epoch={k:v["best_epoch"] for k,v in rows.items()},
                epochs={k:v["epochs"] for k,v in rows.items()})


def run(args):
    names=("RacketSports","NATOPS")
    baseline=read(args.baseline/"plan.json")
    for key,sig in baseline["parent"].items():
        path=ROOT/"classify296/graphs"/(key+".json") if key in names else ROOT/key
        assert file_hash(path)==sig
    for key,sig in baseline["files"].items():
        assert file_hash(ROOT/"classify298"/key)==sig
    files=("classify299/model.py","classify299/evidence.py","classify300/run.py","classify300/README.md")
    plan=dict(baseline=baseline,files={p:file_hash(ROOT/p) for p in files},
              evidence={s:digest(read(args.evidence/(s+".json"))) for s in names})
    if (args.out/"plan.json").exists():
        assert read(args.out/"plan.json")==plan
    save(args.out/"plan.json",plan)
    report={}
    for name in names:
        cfg=read(ROOT/"configs"/(name+".json"))
        groups=[g["selected"]["edges"] for g in read(ROOT/"classify296/graphs"/(name+".json"))["groups"]]
        evidence=read(args.evidence/(name+".json"))
        with tempfile.TemporaryDirectory() as temp:
            data,hashes=load_data(cfg,args.data_root,temp)
            assert evidence["train_sha"]==hashes["TRAIN"] and evidence["dataset"]==name
            for kind in ("linoss_im","mamba2"):
                report[name+"/"+kind]=train_pair(cfg,kind,data,hashes,groups,evidence,args,plan)
                save(args.out/"partial.json",report)
    save(args.out/"results.json",report)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("data-root","baseline","evidence","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    print(NOTICE,flush=True)
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
