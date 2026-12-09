import argparse
import fcntl
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from classify291.run import flips
from helpers import capture_rng, digest, reset, restore_rng, state_hash
from run import ROOT, batches, build, evaluate, file_hash, load_data, read, save
from selection import AuthorSelector, NOTICE
from .graph import HERE, NAMES, RULES
from .model import RoleMemory


def model(cfg,kind,graph):
    net=RoleMemory(build(cfg,kind,"pure")[0],graph).cuda()
    assert all(p.requires_grad for p in net.parameters())
    return net


def trainable_hash(net):
    return state_hash(dict(net.named_parameters()))


def check(cfg,kind,graph,data):
    real,sham=[model(cfg,kind,graph[k]) for k in ("real","sham")]
    assert trainable_hash(real)==trainable_hash(sham)
    assert torch.equal(real.ids,sham.ids) and torch.equal(real.inc,sham.inc)
    assert torch.equal(real.edge_ends,sham.edge_ends) and torch.equal(real.read_ids,sham.read_ids)
    assert not torch.equal(real.write_map,sham.write_map)
    assert torch.equal(real.write_map.ne(0).sum(0),sham.write_map.ne(0).sum(0))
    assert torch.equal(real.write_map.ne(0).sum(1),sham.write_map.ne(0).sum(1))
    x,n,_,_=data[0].tensors
    x=x[:3,:18].cuda()
    m=(torch.arange(x.size(1))[None,:]<n[:3,None]).float().cuda()
    m[-1,-2:]=0
    real.eval()
    sham.eval()
    conv=real.native.embedding.value_embedding.tokenConv
    with torch.no_grad():
        torch.testing.assert_close(real(x,m),real.native(x,m),atol=0,rtol=0)
        real.v_feedback.fill_(0.3)
        sham.v_feedback.fill_(0.3)
        real.graph_read.weight.normal_(std=0.03)
        fast=real.signals(x,m,conv)
        slow=real.signals(x,m,conv,True)
        torch.testing.assert_close(fast,slow,atol=1e-4,rtol=4e-4)
        assert not fast[-1,-2:].count_nonzero()
        effect=float((fast-sham.signals(x,m,conv)).norm()/fast.norm())
        assert effect>1e-4
        edge,retain=real.edge_messages(x,m,conv,False)
        base=real.read_edges(edge,retain)
        for r,target in enumerate(real.read_ids.tolist()):
            if not real.feedback_map[r,target]:
                modified=edge.clone()
                modified[:,:7,target]+=0.4
                torch.testing.assert_close(real.read_edges(modified,retain)[:,7:,r],base[:,7:,r],
                                           atol=0,rtol=0)
    fast=real.signals(x,m,conv)
    slow=real.signals(x,m,conv,True)
    direction=torch.randn_like(fast)
    p=(real.p,real.v_feedback,real.node.weight,real.fields.weight)
    for a,b in zip(torch.autograd.grad(fast,p,direction),torch.autograd.grad(slow,p,direction)):
        torch.testing.assert_close(a,b,atol=1e-3,rtol=4e-3)
        assert a.norm()>0 and torch.isfinite(a).all()
    return dict(zero_exact=True,sensitivity=effect,paired_initial=trainable_hash(sham),
                actual_matrices={a:state_hash(dict(n.named_buffers())) for a,n in [('real',real),('sham',sham)]})


def fit(cfg,kind,graph,arm,data,hashes,folder,source,orders):
    folder.mkdir(parents=True,exist_ok=True)
    net=model(cfg,kind,graph)
    opt=cfg["train"]
    size=opt["batch_size"]
    assert opt["seed"]==2021 and opt["patience"]==10
    ident=dict(kind=kind,arm=arm,source=source,config=digest(cfg),seed=2021,
               micro=size,initial=cfg["initial"][kind],data=hashes,
               whole_init=state_hash(net.state_dict()),param_init=trainable_hash(net),
               parameters=sum(p.numel() for p in net.parameters()),graph=digest(graph),
               dims=[16,32,128],notice=NOTICE)
    mf=folder/"manifest.json"
    if mf.exists(): assert read(mf)==ident
    save(mf,ident)
    best,last,result=[folder/n for n in ("best.pt","resume.pt","metrics.json")]
    if result.exists():
        rec=read(result)
        assert rec["sha256"]==file_hash(best)
        return rec
    train,test=[DataLoader(ds,batch_size=size,shuffle=i==0,num_workers=0) for i,ds in enumerate(data)]
    optimizer=torch.optim.RAdam(net.parameters(),lr=opt["learning_rate"],weight_decay=opt["weight_decay"])
    selector=AuthorSelector(patience=10)
    hist=[]
    reset(2021)
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=True)
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["opt"])
        selector.__dict__.update(ck["selector"])
        hist=ck["history"]
        save(best,ck["best"])
        restore_rng(ck["rng"])
    for ep in range(len(hist)+1,opt["epochs"]+1):
        if selector.stopped: break
        net.train()
        indices=[]
        for x,m,y,idx in batches(train):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(net(x,m),y.cuda()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),opt["grad_clip"],error_if_nonfinite=True)
            optimizer.step()
            indices.append(idx.tolist())
        order=digest(indices)
        if ep<=len(orders): assert order==orders[ep-1]["order"]
        first,_=evaluate(net,test,size)
        second,_=evaluate(net,test,size)
        if selector.observe(first["accuracy"],first["loss"],ep):
            save(best,net.state_dict())
        hist.append(dict(epoch=ep,order=order,selection=first,report=second))
        save(last,dict(model=net.state_dict(),opt=optimizer.state_dict(),selector=vars(selector),
                       history=hist,rng=capture_rng(),best=torch.load(best,map_location="cpu",weights_only=True)))
    net.load_state_dict(torch.load(best,weights_only=True))
    measured,z=evaluate(net,test,size)
    row=hist[selector.best_epoch-1]["report"]
    assert measured["correct"]==row["correct"] and abs(measured["loss"]-row["loss"])<1e-5
    save(folder/"history.json",hist)
    save(folder/"logits.pt",z)
    rec=dict(**ident,best=row,best_epoch=selector.best_epoch,epochs=len(hist),sha256=file_hash(best))
    save(result,rec)
    print("DONE",cfg["dataset"],kind,arm,row["correct"],"/",row["n"],flush=True)
    return rec


def compare(paths,labels):
    hist=[read(p/"history.json") for p in paths]
    count=min(map(len,hist))
    assert all(a["order"]==b["order"] for a,b in zip(*hist))
    correct=[]
    for h in hist:
        selector=AuthorSelector(10)
        for row in h[:count]:
            s=row["selection"]
            selector.observe(s["accuracy"],s["loss"],row["epoch"])
        correct.append(h[selector.best_epoch-1]["report"]["correct"])
    return dict(common_epochs=count,common_correct=correct,**flips(
        *[torch.load(p/"logits.pt",map_location="cpu",weights_only=True) for p in paths],labels))


def run(args):
    parent=read(args.baseline/"plan.json")
    assert all(file_hash(ROOT/k)==v for k,v in parent.items())
    plan={**parent,**{"classify295/"+f:file_hash(HERE/f) for f in
                        ("model.py","graph.py","run.py","README.md","candidates.json")}}
    for name in NAMES: plan[name]=file_hash(args.out/(name+".json"))
    if (args.out/"plan.json").exists(): assert read(args.out/"plan.json")==plan
    save(args.out/"plan.json",plan)
    summary={}
    for name in NAMES:
        graph_file=read(args.out/(name+".json"))
        cfg=read(ROOT/"configs"/(name+".json"))
        with tempfile.TemporaryDirectory() as tmp:
            data,hashes=load_data(cfg,args.data_root,tmp)
            assert graph_file["train_sha"]==hashes["TRAIN"]
            for kind in ("linoss_im","mamba2"):
                old=args.baseline/name/kind
                ref=read(old/"ref"/"manifest.json")
                assert ref["data"]==hashes and ref["config"]==digest(cfg) and ref["native_init"]==cfg["initial"][kind]
                orders=read(old/"ref"/"history.json")
                seen={}
                for rule in RULES:
                    selection=graph_file["rules"][rule]
                    key="/".join((name,kind,rule))
                    if not selection:
                        summary[key]=dict(no_graph=True)
                        continue
                    graph=selection["graph"]
                    root=args.out/name/kind
                    root.mkdir(parents=True,exist_ok=True)
                    receipt=check(cfg,kind,graph,data)
                    save(root/(rule+"_check.json"),receipt)
                    sig=digest([graph,receipt["paired_initial"],receipt["actual_matrices"]])
                    if sig in seen:
                        summary[key]=dict(same_as=seen[sig])
                        continue
                    paths=[root/(rule+"_"+r) for r in ("real","sham")]
                    rows=[fit(cfg,kind,graph[r],path.name,data,hashes,path,digest(plan),orders)
                          for r,path in zip(("real","sham"),paths)]
                    assert rows[0]["parameters"]==rows[1]["parameters"] and rows[0]["param_init"]==rows[1]["param_init"]
                    seen[sig]=key
                    summary[key]=dict(real=rows[0]["best"],sham=rows[1]["best"],
                                      pure=read(old/"pure"/"metrics.json")["best"],ref=read(old/"ref"/"metrics.json")["best"],
                                      **compare(paths,data[1].tensors[2]))
                    save(args.out/"partial.json",summary)
    save(args.out/"results.json",summary)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for n in ("out","data-root","baseline"):
        parser.add_argument("--"+n,type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    print(NOTICE,flush=True)
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
