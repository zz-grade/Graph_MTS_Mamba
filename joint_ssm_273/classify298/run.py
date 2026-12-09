import argparse
import fcntl
from pathlib import Path
import tempfile

import torch
from torch.utils.data import DataLoader

from classify291.bridge import ClassificationBridge
from classify291.run import flips
from classify295.run import compare
from classify297.run import fit
from helpers import digest, state_hash
from run import ROOT, build, evaluate, file_hash, load_data, read, save
from selection import NOTICE
from .model import RoutedMemory

MODES = ("hard","static","learned")


def make(cfg,kind,groups,mode,query):
    net = RoutedMemory(build(cfg,kind,"pure")[0],groups,mode).cuda()
    with torch.no_grad():
        net.query.weight.copy_(query)
    assert all(p.requires_grad for p in net.parameters())
    return net


def verify(cfg,kind,groups,data,query):
    nets = {m:make(cfg,kind,groups,m,query).eval() for m in MODES}
    fixed, learned = nets["static"],nets["learned"]
    base = state_hash(dict(fixed.named_parameters()))
    for name,net in nets.items():
        pars = {k:v for k,v in net.named_parameters() if k!="variable_score"}
        assert state_hash(pars)==base
        actual = net.routing()
        expected_support = net.hard_route.ne(0) if name=="hard" else net.support[None].expand_as(actual)
        assert torch.equal(actual.ne(0),expected_support)
        torch.testing.assert_close(actual.sum(0), net.support.float())
        assert torch.equal(net.support,net.support.T) and not net.support.diag().any()
    expected = {tuple(e) for g in groups for e in g}
    ids=learned.ids.tolist()
    i,j=learned.support.triu(1).nonzero(as_tuple=True)
    assert {(ids[a],ids[b]) for a,b in zip(i.tolist(),j.tolist())}==expected
    x,n,_,_ = data[0].tensors
    x = x[:3,:18].cuda()
    valid = (torch.arange(x.shape[1])[None,:]<n[:3,None]).float().cuda()
    valid[-1,-2:]=0
    for net in nets.values():
        with torch.no_grad():
            torch.testing.assert_close(net(x,valid),net.native(x,valid),rtol=0,atol=0)
            net.graph_read.weight.normal_(std=.025)
            net.transfer.weight.copy_(torch.eye(net.r,device=x.device))
    with torch.no_grad():
        fixed.graph_read.weight.copy_(learned.graph_read.weight)
        torch.testing.assert_close(fixed(x,valid),learned(x,valid),rtol=0,atol=0)
    fast=learned.tokens(x,valid)
    slow=learned.tokens(x,valid,True)
    torch.testing.assert_close(fast,slow,rtol=.0005,atol=5e-5)
    probe=torch.randn_like(fast)
    params=(learned.variable_score,learned.fields.weight,learned.graph_read.weight)
    grads=torch.autograd.grad(fast,params,probe)
    for a,b in zip(grads,torch.autograd.grad(slow,params,probe)):
        torch.testing.assert_close(a,b,rtol=.006,atol=.0015)
        assert a.norm()>0 and torch.isfinite(a).all()
    conv=learned.native.embedding.value_embedding.tokenConv
    with torch.no_grad():
        before=learned.signals(x,valid,conv)
        assert before[-1,-2:].count_nonzero()==0
        learned.variable_score[0,0]+=1.
        relative=(learned.signals(x,valid,conv)-before).norm()/before.norm()
        assert relative>1e-4
    return dict(common_initial=base,union_edges=len(expected),group_count=len(groups),
                extra_parameters=learned.variable_score.numel(),projection_grad=grads[0].norm().item(),
                probe_state_change=relative.item(),matched_soft_start=True)


@torch.no_grad()
def inspect(net,test,size,best_logits):
    loader=DataLoader(test,batch_size=size,shuffle=False)
    net.eval()
    current,z=evaluate(net,loader,size)
    torch.testing.assert_close(z,best_logits,atol=1e-5,rtol=1e-5)
    ii,jj=net.support.triu(1).nonzero(as_tuple=True)
    def row_weights():
        return net.routing()[:,ii,jj].T.cpu()
    weights=row_weights()
    net.mode="static"
    start=row_weights()
    reset,reset_logits=evaluate(net,loader,size)
    net.mode="hard"
    hard=row_weights()
    net.mode="learned"
    tv=(weights-start).abs().sum(1)/2
    hard_tv=(weights-hard).abs().sum(1)/2
    return dict(edges=[[int(net.ids[i]),int(net.ids[j])] for i,j in zip(ii,jj)],
                hard=hard.tolist(),start=start.tolist(),learned=weights.tolist(),
                mean_tv=tv.mean().item(),max_tv=tv.max().item(),mean_from_hard=hard_tv.mean().item(),
                top_swaps=int((weights.argmax(1)!=start.argmax(1)).sum()),
                tied_start=int((start==start.amax(1,keepdim=True)).sum(1).gt(1).sum()),
                reset_correct=reset["correct"],learned_correct=current["correct"],
                reset_flips=flips(z,reset_logits,test.tensors[2]),
                logit_relative=float((z-reset_logits).norm()/z.norm()))


def run(args):
    parent=read(args.baseline/"plan.json")
    names=("RacketSports","NATOPS")
    for k,v in parent.items():
        src=ROOT/"classify296/graphs"/(k+".json") if k in names else ROOT/k
        assert file_hash(src)==v
    code=dict(parent=parent,files={n:file_hash(Path(__file__).parent/n) for n in
                                   ("README.md","model.py","run.py")})
    if (args.out/"plan.json").exists():
        assert read(args.out/"plan.json")==code
    save(args.out/"plan.json",code)
    result={}
    for name in names:
        cfg=read(ROOT/"configs"/(name+".json"))
        groups=read(args.baseline/(name+".json"))["graphs"]["selected"]
        frozen=read(ROOT/"classify296/graphs"/(name+".json"))
        assert groups==[g["selected"]["edges"] for g in frozen["groups"]]
        with tempfile.TemporaryDirectory() as tmp:
            data,hashes=load_data(cfg,args.data_root,tmp)
            for kind in ("linoss_im","mamba2"):
                hist=args.baseline/name/kind/"selected"
                meta=read(hist/"manifest.json")
                assert meta["graph"]==digest(groups) and meta["data"]==hashes and meta["config"]==digest(cfg)
                old=ClassificationBridge(build(cfg,kind,"pure")[0],cfg["members"],"real")
                query=old.query.weight.detach().clone()
                root=args.out/name/kind
                root.mkdir(parents=True,exist_ok=True)
                save(root/"check.json",verify(cfg,kind,groups,data,query))
                orders=read(hist/"history.json")
                rows={}
                for mode in MODES:
                    net=make(cfg,kind,groups,mode,query)
                    rec=fit(net,cfg,kind,mode,data,hashes,root/mode,digest(code),groups,orders)
                    rows[mode]=rec["best"]
                net.load_state_dict(torch.load(root/"learned/best.pt",weights_only=True))
                diag=inspect(net,data[1],cfg["train"]["batch_size"],
                             torch.load(root/"learned/logits.pt",weights_only=True))
                save(root/"routing.json",diag)
                pairs={m:compare([root/"learned",root/m],data[1].tensors[2]) for m in ("hard","static")}
                # Check the third matched pair even if it trains for more epochs than learned.
                hard,static=[read(root/m/"history.json") for m in ("hard","static")]
                assert all(a["order"]==b["order"] for a,b in zip(hard,static))
                result[name+"/"+kind]=dict(rows=rows,pairs=pairs,
                    diagnostics={k:v for k,v in diag.items() if k not in ("edges","hard","start","learned")},
                    historical=read(hist/"metrics.json")["best"])
                save(args.out/"partial.json",result)
    save(args.out/"results.json",result)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for flag in ("data-root","baseline","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    print(NOTICE,flush=True)
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
