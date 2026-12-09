import argparse
import fcntl
from itertools import combinations
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from classify291.run import flips, make as baseline_model
from helpers import capture_rng, digest, reset, restore_rng, state_hash
from run import ROOT, batches, build, evaluate, file_hash, load_data, read, save
from selection import AuthorSelector, NOTICE
from .slots import SlotMemory


def make(cfg, kind, arm):
    native, _ = build(cfg, kind, "pure")
    return SlotMemory(native, cfg["members"], arm).cuda()


def check(cfg, kind, data, baseline):
    net = make(cfg, kind, "split").eval()
    control = make(cfg, kind, "duplicate")
    old = baseline_model(cfg, kind, "real").eval()
    old_hash = state_hash(old.state_dict())
    assert old_hash == baseline["initial"]
    assert state_hash({k:net.state_dict()[k] for k in old.state_dict()}) == old_hash
    assert state_hash(net.state_dict()) == state_hash(control.state_dict())
    assert state_hash(net.native.state_dict()) == baseline["native_init"] == cfg["initial"][kind]
    x, n, _, _ = data[0].tensors
    x = x[:4,:23].cuda()
    valid = (torch.arange(x.size(1))[None] < n[:len(x),None]).float().cuda()
    valid[-1,-4:] = 0
    conv = net.native.embedding.value_embedding.tokenConv
    with torch.no_grad():
        torch.testing.assert_close(net(x,valid),old(x,valid),atol=0,rtol=0)
        identity = torch.eye(net.r,device=x.device)
        for m in (old,net):
            m.transfer.weight.copy_(identity)
        expected = old.signals(x,valid,conv)
        errs = []
        for arm in ("duplicate","split"):
            net.arm = arm
            actual = net.signals(x,valid,conv)
            torch.testing.assert_close(actual,expected,atol=3e-5,rtol=4e-4)
            errs.append(float((actual-expected).abs().max()))
        net.keep_bias.copy_(torch.linspace(-.55,.55,net.r,device=x.device))
        net.read_direction.fill_(.21)
        net.role_logit.copy_(torch.linspace(-1,1,len(net.role_logit),device=x.device))
    state = net.signals(x,valid,conv)
    slow = net.signals(x,valid,conv,reference=True)
    torch.testing.assert_close(state,slow,atol=3e-5,rtol=4e-4)
    assert not state[-1,-4:].count_nonzero()
    direction = torch.randn_like(state)
    parameters = (net.role_logit,net.keep_bias,net.read_direction)
    grad = torch.autograd.grad(state,parameters,direction)
    for g, ref in zip(grad,torch.autograd.grad(slow,parameters,direction)):
        torch.testing.assert_close(g,ref,atol=2e-4,rtol=2e-3)
        assert g.isfinite().all() and g.norm() > 0
    net.arm = "duplicate"
    with torch.no_grad():
        change = float((state - net.signals(x,valid,conv)).norm()/state.norm())
    assert change > 1e-4
    return dict(common_init=old_hash,neutral_max_error=errs,
                detectable_state_change=change,gradient_norms=[float(g.norm()) for g in grad])


def fit(cfg,kind,arm,data,folder,baseline,source):
    folder.mkdir(parents=True,exist_ok=True)
    net = make(cfg,kind,arm)
    assert all(p.requires_grad for p in net.parameters())
    opt = cfg["train"]
    size = opt["batch_size"]
    assert size == baseline["batch"] == baseline["micro"]
    assert opt["seed"] == 2021 and opt["patience"] == 10
    ident = dict(arm=arm,initial=state_hash(net.state_dict()),source=source,base=baseline,
                 parameters=sum(p.numel() for p in net.parameters()),notice=NOTICE)
    manifest = folder/"manifest.json"
    if manifest.exists():
        assert read(manifest) == ident
    save(manifest,ident)
    best, last, result = (folder/p for p in ("best.pt","resume.pt","metrics.json"))
    if result.exists():
        assert file_hash(best) == read(result)["sha"]
        return
    train,test = [DataLoader(ds,batch_size=size,shuffle=i==0,num_workers=0) for i,ds in enumerate(data)]
    optimizer = torch.optim.RAdam(net.parameters(),lr=opt["learning_rate"],weight_decay=opt["weight_decay"])
    sel = AuthorSelector(patience=10)
    hist = []
    initial_role = net.role_logit.detach().clone()
    reset(opt["seed"])
    if last.exists():
        ck = torch.load(last,map_location="cpu",weights_only=True)
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["opt"])
        sel.__dict__.update(ck["selector"])
        hist = ck["history"]
        save(best,ck["best"])
        restore_rng(ck["rng"])
    for ep in range(len(hist)+1,opt["epochs"]+1):
        if sel.stopped:
            break
        net.train()
        indices = []
        for x,m,y,idx in batches(train):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(net(x,m),y.cuda()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),opt["grad_clip"],error_if_nonfinite=True)
            optimizer.step()
            indices.append(idx.tolist())
        first,_ = evaluate(net,test,size)
        second,_ = evaluate(net,test,size)
        if sel.observe(first["accuracy"],first["loss"],ep):
            save(best,net.state_dict())
        hist.append(dict(epoch=ep,order=digest(indices),selection=first,report=second))
        save(last,dict(model=net.state_dict(),opt=optimizer.state_dict(),selector=vars(sel),history=hist,
                       rng=capture_rng(),best=torch.load(best,map_location="cpu",weights_only=True)))
    save(folder/"history.json",hist)
    net.load_state_dict(torch.load(best,weights_only=True))
    measured,z = evaluate(net,test,size)
    row = hist[sel.best_epoch-1]["report"]
    assert measured["correct"] == row["correct"] and abs(measured["loss"]-row["loss"]) < 1e-5
    save(folder/"logits.pt",z)
    diag = {}
    if arm == "split":
        net.arm = "duplicate"
        alt,za = evaluate(net,test,size)
        diag = dict(no_split_correct=alt["correct"],**flips(z,za,data[1].tensors[2]),
                    relative_logit_change=float((z-za).norm()/z.norm().clamp_min(1e-8)),
                    role_probability_min=float(net.role_logit.detach().sigmoid().min()),
                    role_probability_max=float(net.role_logit.detach().sigmoid().max()),
                    role_probability_mean_move=float((net.role_logit.detach().sigmoid()-initial_role.sigmoid()).abs().mean()))
    save(result,dict(best=row,epochs=len(hist),epoch=sel.best_epoch,sha=file_hash(best),diagnostics=diag))
    print("DONE",cfg["dataset"],kind,arm,row["correct"],"/",row["n"],flush=True)


def compare(folders,labels):
    hist = [read(f/"history.json") for f in folders]
    for a,b in combinations(hist,2):
        assert all(x["order"] == y["order"] for x,y in zip(a,b))
    limit = min(map(len,hist))
    common = []
    for rows in hist:
        sel = AuthorSelector(patience=10)
        for h in rows[:limit]:
            s = h["selection"]
            sel.observe(s["accuracy"],s["loss"],h["epoch"])
        common.append(rows[sel.best_epoch-1]["report"]["correct"])
    logits = [torch.load(f/"logits.pt",map_location="cpu",weights_only=True) for f in folders]
    return dict(arms=["real291","duplicate","split"],rows=[read(f/"metrics.json") for f in folders],
                common_epochs=limit,common_correct=common,split_vs_duplicate=flips(logits[2],logits[1],labels))


def main():
    p = argparse.ArgumentParser()
    for flag in ("--data-root","--baseline","--out"):
        p.add_argument(flag,type=Path,required=True)
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    print(NOTICE,flush=True)
    old_plan = read(args.baseline/"plan.json")
    assert all(file_hash(ROOT/k)==v for k,v in old_plan.items())
    plan = {**old_plan,**{"classify292/"+n:file_hash(ROOT/"classify292"/n) for n in ("run.py","slots.py","README.md")}}
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (args.out/"plan.json").exists():
            assert read(args.out/"plan.json") == plan
        save(args.out/"plan.json",plan)
        summary = {}
        for name in ("RacketSports","NATOPS"):
            cfg = read(ROOT/"configs"/(name+".json"))
            with tempfile.TemporaryDirectory() as tmp:
                data,hashes = load_data(cfg,args.data_root,tmp)
                for kind in ("linoss_im","mamba2"):
                    folder = args.out/name/kind
                    folder.mkdir(parents=True,exist_ok=True)
                    ref = args.baseline/name/kind/"real"
                    manifest = read(ref/"manifest.json")
                    assert manifest["source"]==digest(old_plan) and manifest["data"]==hashes and manifest["config"]==digest(cfg)
                    assert file_hash(ref/"best.pt")==read(ref/"metrics.json")["sha"]
                    save(folder/"check.json",check(cfg,kind,data,manifest))
                    for arm in ("duplicate","split"):
                        fit(cfg,kind,arm,data,folder/arm,manifest,digest(plan))
                    summary[name+"/"+kind] = compare([ref,folder/"duplicate",folder/"split"],data[1].tensors[2])
                    save(args.out/"partial.json",summary)
        save(args.out/"results.json",summary)
        print("COMPLETE",flush=True)


if __name__ == "__main__":
    main()
