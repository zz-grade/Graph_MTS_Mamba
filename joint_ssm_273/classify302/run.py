import argparse
import fcntl
from pathlib import Path
import tempfile

import torch
from torch.utils.data import DataLoader

from classify291.bridge import ClassificationBridge
from classify297.run import fit
from classify300.run import changed_cases
from classify301.model import GraphPriorMemory
from classify301.run import common_result
from helpers import digest, state_hash
from run import ROOT, build, evaluate, file_hash, load_data, read, save
from selection import NOTICE


class FilteredMemory(GraphPriorMemory):
    def __init__(self, native, groups, universe, evidence, screen):
        super().__init__(native,groups,universe,evidence)
        assert universe == screen["pairs"] and len(groups) == len(screen["groups"])
        keep = torch.ones_like(self.hard_route, dtype=torch.bool)
        ids = {int(v):j for j,v in enumerate(self.ids)}
        for k, audit in enumerate(screen["groups"]):
            removed = set(audit["removed"])
            for proof in audit["rows"]:
                if proof["removed"]:
                    assert proof["edge"] in removed and proof["edge"] not in proof["donors"]
                    assert all(p not in removed and universe[p] in groups[k] for p in proof["donors"])
            for p in removed:
                i,j = (ids[v] for v in universe[p])
                keep[k,i,j] = keep[k,j,i] = False
        self.register_buffer("filter_keep",keep)
        self.filter_on = True

    def routing(self):
        route = super().routing()
        return route * self.filter_keep if self.filter_on else route


def test_one(cfg,kind,graph,screen,evidence,data,hashes,args,plan):
    name = cfg["dataset"]
    groups = [g["selected"]["edges"] for g in graph["groups"]]
    old = args.baseline/name/kind/"full"
    if not old.exists():
        assert set(map(tuple,graph["universe"])) == {tuple(e) for g in groups for e in g}
        old = old.parent/"prior_only"
    previous = read(old/"metrics.json")
    orders = read(old/"history.json")
    old_z = torch.load(old/"logits.pt",map_location="cpu",weights_only=True)
    assert hashes == previous["data"] and previous["initial"] == cfg["initial"][kind]
    assert previous["config"] == digest(cfg) and previous["graph"] == digest(groups)
    assert previous["source"] == plan["baseline"] and file_hash(old/"best.pt") == previous["sha256"]
    query = ClassificationBridge(build(cfg,kind,"pure")[0],cfg["members"],"real").query.weight.detach()
    def make():
        net = FilteredMemory(build(cfg,kind,"pure")[0],groups,graph["universe"],evidence,screen).cuda()
        with torch.no_grad():
            net.query.weight.copy_(query)
        state = {k:v for k,v in net.state_dict().items() if k!="filter_keep"}
        assert state_hash(state) == previous["whole_init"]
        assert all(p.requires_grad for p in net.parameters())
        assert sum(p.numel() for p in net.parameters()) == previous["parameters"]
        return net
    net = make()
    net.filter_on = False
    old_route = net.routing().detach()
    net.filter_on = True
    route = net.routing().detach()
    removals = sum(len(g["removed"]) for g in screen["groups"])
    assert (old_route!=route).sum().item() == 2 * removals
    assert torch.equal(old_route[net.filter_keep], route[net.filter_keep])
    forbidden = (route==0).all(0) & (old_route>0).any(0)
    erased = int(forbidden.triu(1).sum())
    test = DataLoader(data[1],batch_size=cfg["train"]["batch_size"],shuffle=False)
    labels = data[1].tensors[2]
    def measure():
        row,z = evaluate(net,test,cfg["train"]["batch_size"])
        return row,z
    def load_previous():
        missing,unexpected=net.load_state_dict(torch.load(old/"best.pt",weights_only=True),strict=False)
        assert missing==["filter_keep"] and unexpected==[]
    load_previous()
    net.filter_on = False
    original,y0 = measure()
    torch.testing.assert_close(y0, old_z, atol=1e-5, rtol=1e-5)
    assert original["correct"] == previous["best"]["correct"]
    net.filter_on = True
    replay,y1 = measure()
    summary = dict(old=previous["best"],removed=removals,global_erased=erased,
                   initial_mass_removed=float((old_route-route).sum()/old_route.sum()),
                   baseline_with_filter=replay, baseline_replay_changes=changed_cases(y1,y0,labels),
                   baseline_replay_logit_delta=float((y1-y0).norm()/y0.norm()))
    if not removals:
        assert torch.equal(y0,y1) and torch.equal(old_route,route)
        return dict(**summary,best=original,alias=True)
    net = make()
    folder = args.out/name/kind/"screened"
    trained = fit(net,cfg,kind,"screened",data,hashes,folder,digest(plan),groups,orders)
    net.load_state_dict(torch.load(folder/"best.pt",weights_only=True))
    best, z = measure()
    torch.testing.assert_close(z,torch.load(folder/"logits.pt",map_location="cpu",weights_only=True))
    net.filter_on = False
    restored,z2 = measure()
    return dict(**summary,best=best, alias=False,changes=changed_cases(z,old_z,labels),
                common=common_result([orders,read(folder/"history.json")]),
                restore=restored,restore_changes=changed_cases(z2,z,labels),
                restore_logit_delta=float((z2-z).norm()/z.norm()),best_epoch=trained["best_epoch"])


def run(args):
    parent = read(args.baseline/"plan.json")
    assert all(file_hash(ROOT/"classify301"/p)==h for p,h in parent["files"].items())
    names=("NATOPS","RacketSports")
    plan=dict(baseline=digest(parent), files={p:file_hash(ROOT/"classify302"/p)
        for p in ("screen.py","run.py","README.md")},
        inputs={name:[file_hash(args.screen/(name+".json")), file_hash(args.evidence/(name+".json")),
                file_hash(ROOT/"classify296/graphs"/(name+".json"))] for name in names})
    if (args.out/"plan.json").exists():
        assert plan==read(args.out/"plan.json")
    save(args.out/"plan.json",plan)
    results={}
    for name in names:
        cfg=read(ROOT/"configs"/(name+".json"))
        graph=read(ROOT/"classify296/graphs"/(name+".json"))
        screen=read(args.screen/(name+".json"))
        evidence=read(args.evidence/(name+".json"))
        with tempfile.TemporaryDirectory(dir=args.out) as folder:
            data,hashes=load_data(cfg,args.data_root,folder)
            assert hashes["TRAIN"]==graph["train_sha"]==screen["train_sha"]==evidence["train_sha"]
            for kind in ("linoss_im","mamba2"):
                key=name+"/"+kind
                results[key]=test_one(cfg,kind,graph,screen,evidence,data,hashes,args,plan)
                save(args.out/"partial.json",results)
                print(key,results[key]["best"]["correct"],"alias",results[key]["alias"],flush=True)
    save(args.out/"results.json",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for flag in ("data-root","baseline","evidence","screen","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    print(NOTICE,flush=True)
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
