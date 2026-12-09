import argparse
import fcntl
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from classify291.bridge import ClassificationBridge
from classify295.run import compare
from helpers import capture_rng, digest, reset, restore_rng, state_hash
from run import ROOT, batches, build, evaluate, file_hash, load_data, read, save
from selection import AuthorSelector, NOTICE
from .bridge import EdgeBridge
from .graphs import select_arms


def make(cfg, kind, groups, old_query):
    net = EdgeBridge(build(cfg,kind,"pure")[0], groups).cuda()
    with torch.no_grad():
        net.query.weight.copy_(old_query)
    assert all(p.requires_grad for p in net.parameters())
    return net


def verify(cfg, kind, graphs, data, historical_hash):
    old = ClassificationBridge(build(cfg,kind,"pure")[0],cfg["members"],"real").cuda().eval()
    assert state_hash(old.state_dict()) == historical_hash
    initial_query = old.query.weight.detach().clone()
    nets = {k:make(cfg,kind,g,initial_query).eval() for k,g in graphs.items()}
    x, lengths, _, _ = data[0].tensors
    x = x[:3,:18].cuda()
    m = (torch.arange(x.size(1))[None,:] < lengths[:3,None]).float().cuda()
    m[-1,-2:] = 0
    param_counts = {k:sum(p.numel() for p in n.parameters()) for k,n in nets.items()}
    assert param_counts["selected"] == param_counts["random"]
    for n in nets.values():
        for key, param in n.named_parameters():
            other = dict(old.named_parameters()).get(key)
            if other is not None and param.shape == other.shape:
                assert torch.equal(param, other), key
        torch.testing.assert_close(n(x,m),old.native(x,m),atol=0,rtol=0)
    receipt = {}
    states = {}
    for name, n in nets.items():
        conv = n.native.embedding.value_embedding.tokenConv
        with torch.no_grad():
            n.transfer.weight.copy_(torch.eye(n.r,device=x.device))
            n.graph_read.weight.fill_(.005)
        signal = n.signals(x,m,conv)
        ref = n.signals(x,m,conv,True)
        torch.testing.assert_close(signal,ref,atol=5e-5,rtol=4e-4)
        assert signal[-1,-2:].count_nonzero() == 0
        direction = torch.randn_like(signal)
        params = (n.fields.weight,n.query.weight,n.transfer.weight)
        for a,b in zip(torch.autograd.grad(signal,params,direction),torch.autograd.grad(ref,params,direction)):
            torch.testing.assert_close(a,b,atol=.0008,rtol=.004)
            assert a.norm()>0 and torch.isfinite(a).all()
        if name == "original":
            with torch.no_grad():
                old.transfer.weight.copy_(n.transfer.weight)
            result = old.signals(x,m,old.native.embedding.value_embedding.tokenConv)
            dense = n.signals(x,m,conv)
            torch.testing.assert_close(dense,result,atol=5e-5,rtol=4e-4)
            for a,b in zip(torch.autograd.grad(dense,(n.fields.weight,n.query.weight),direction),
                           torch.autograd.grad(result,(old.fields.weight,old.query.weight),direction)):
                torch.testing.assert_close(a,b,atol=.0008,rtol=.004)
            receipt["dense_error"] = (dense-result).abs().max().item()
        active = n.adjacency.nonzero().cpu().tolist()
        ids = n.ids.tolist()
        actual = sorted((g,ids[i],ids[j]) for g,i,j in active)
        expected = sorted((g,a,b) for g,edges in enumerate(graphs[name])
                          for i,j in edges for a,b in ((i,j),(j,i)))
        assert actual == expected
        receipt[name] = dict(edge_hash=digest(actual), route_count=n.dest.numel(),
                             parameters=param_counts[name],gradient_check=True)
        states[name] = signal.detach()
    probe = (states["selected"]-states["random"]).norm()/states["selected"].norm()
    assert probe>1e-5
    receipt["state_difference"] = probe.item()
    return initial_query, receipt


def fit(net,cfg,kind,arm,data,hashes,folder,source,groups,orders):
    folder.mkdir(parents=True,exist_ok=True)
    opt = cfg["train"]
    size = opt["batch_size"]
    assert opt["seed"] == 2021 and opt["patience"] == 10
    meta = dict(kind=kind,arm=arm,source=source,config=digest(cfg),seed=2021,micro=size,
                initial=cfg["initial"][kind],data=hashes,whole_init=state_hash(net.state_dict()),
                parameters=sum(p.numel() for p in net.parameters()),graph=digest(groups),
                dims=[16,32,128],notice=NOTICE)
    mf, best, last, metrics = [folder/n for n in ("manifest.json","best.pt","resume.pt","metrics.json")]
    if mf.exists():
        assert read(mf)==meta
    save(mf,meta)
    if metrics.exists():
        rec = read(metrics)
        assert file_hash(best)==rec["sha256"]
        return rec
    train,test = [DataLoader(ds,batch_size=size,shuffle=i==0,num_workers=0) for i,ds in enumerate(data)]
    optimizer = torch.optim.RAdam(net.parameters(),lr=opt["learning_rate"],weight_decay=opt["weight_decay"])
    selector = AuthorSelector(10)
    history = []
    reset(2021)
    if last.exists():
        checkpoint = torch.load(last,map_location="cpu",weights_only=True)
        net.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["opt"])
        selector.__dict__.update(checkpoint["selector"])
        history = checkpoint["history"]
        save(best,checkpoint["best"])
        restore_rng(checkpoint["rng"])
    for epoch in range(len(history)+1,opt["epochs"]+1):
        if selector.stopped:
            break
        net.train()
        indices = []
        for x,m,y,idx in batches(train):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(net(x,m),y.cuda()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),opt["grad_clip"],error_if_nonfinite=True)
            optimizer.step()
            indices.append(idx.tolist())
        order = digest(indices)
        if epoch <= len(orders):
            assert order == orders[epoch-1]["order"]
        first,_ = evaluate(net,test,size)
        second,_ = evaluate(net,test,size)
        if selector.observe(first["accuracy"],first["loss"],epoch):
            save(best,net.state_dict())
        history.append(dict(epoch=epoch,order=order,selection=first,report=second))
        save(last,dict(model=net.state_dict(),opt=optimizer.state_dict(),selector=vars(selector),
                       history=history,rng=capture_rng(),best=torch.load(best,map_location="cpu",weights_only=True)))
    net.load_state_dict(torch.load(best,weights_only=True))
    measured,z = evaluate(net,test,size)
    row = history[selector.best_epoch-1]["report"]
    assert measured["correct"]==row["correct"] and abs(measured["loss"]-row["loss"])<1e-5
    save(folder/"logits.pt",z)
    save(folder/"history.json",history)
    rec = dict(**meta,best=row,epochs=len(history),best_epoch=selector.best_epoch,sha256=file_hash(best))
    save(metrics,rec)
    print("DONE",cfg["dataset"],kind,arm,row["correct"],"/",row["n"],flush=True)
    return rec


def run(args):
    parent = read(args.baseline/"plan.json")
    assert all(file_hash(ROOT/k)==v for k,v in parent.items())
    paths = ["classify297/"+n for n in ("README.md","bridge.py","graphs.py","run.py")]
    paths += ["classify296/compare.py","classify295/run.py","classify295/graph.py","classify295/model.py"]
    plan = {**parent,**{p:file_hash(ROOT/p) for p in paths}}
    names = ("RacketSports","NATOPS")
    for name in names:
        plan[name] = file_hash(args.graphs/(name+".json"))
    if (args.out/"plan.json").exists():
        assert read(args.out/"plan.json")==plan
    save(args.out/"plan.json",plan)
    summary = {}
    for name in names:
        cfg = read(ROOT/"configs"/(name+".json"))
        record = read(args.graphs/(name+".json"))
        graphs,eligible = select_arms(record,cfg["members"])
        save(args.out/(name+".json"),dict(graphs=graphs,eligible_random=eligible))
        with tempfile.TemporaryDirectory() as tmp:
            data,hashes = load_data(cfg,args.data_root,tmp)
            assert hashes["TRAIN"]==record["train_sha"]
            for kind in ("linoss_im","mamba2"):
                root = args.out/name/kind
                root.mkdir(parents=True,exist_ok=True)
                old = args.baseline/name/kind
                mf = read(old/"real"/"manifest.json")
                assert mf["data"]==hashes and mf["config"]==digest(cfg) and mf["native_init"]==cfg["initial"][kind]
                orders = read(old/"real"/"history.json")
                query,receipt = verify(cfg,kind,graphs,data,mf["initial"])
                save(root/"check.json",receipt)
                rows, folders, same = {},{},{}
                for arm, groups in graphs.items():
                    key = digest(groups)
                    if key in same:
                        other = same[key]
                        rows[arm],folders[arm] = rows[other],folders[other]
                        continue
                    folders[arm] = root/arm
                    same[key] = arm
                    rec = fit(make(cfg,kind,groups,query),cfg,kind,arm,data,hashes,folders[arm],
                              digest(plan),groups,orders)
                    rows[arm] = rec["best"]
                pairs = {arm:compare((folders["selected"],folders[arm]),data[1].tensors[2])
                         for arm in ("original","random","compatible291")}
                summary[name+"/"+kind] = dict(rows=rows,pairs=pairs,
                    historical=read(old/"real"/"metrics.json")["best"],pure=read(old/"pure"/"metrics.json")["best"],
                    references={a:p.name for a,p in folders.items()})
                save(args.out/"partial.json",summary)
    save(args.out/"results.json",summary)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for flag in ("data-root","graphs","baseline","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    print(NOTICE,flush=True)
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
