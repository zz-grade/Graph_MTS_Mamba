import argparse
import fcntl
from pathlib import Path
import tempfile

import torch
from torch.utils.data import DataLoader

from classify291.bridge import ClassificationBridge
from classify297.run import fit
from classify299.model import HistoryCalibratedMemory
from classify300.run import changed_cases
from helpers import digest, state_hash
from run import ROOT, batches, build, evaluate, file_hash, load_data, read, save
from selection import AuthorSelector, NOTICE
from .model import GraphPriorMemory


def common_result(histories):
    limit = min(map(len, histories))
    assert all(a["order"] == b["order"] for a, b in zip(*histories))
    best = []
    for h in histories:
        selector = AuthorSelector(10)
        for row in h[:limit]:
            m = row["selection"]
            selector.observe(m["accuracy"], m["loss"], row["epoch"])
        best.append(h[selector.best_epoch - 1]["report"]["correct"])
    return dict(epochs=limit, correct=best)


@torch.no_grad()
def inspect(net, data, size, expected):
    loader = DataLoader(data, batch_size=size, shuffle=False)
    labels = data.tensors[2]
    net.eval()
    _, trained = evaluate(net, loader, size)
    torch.testing.assert_close(trained, expected, rtol=1e-5, atol=1e-5)
    def replay():
        row, z = evaluate(net, loader, size)
        return dict(measured=row, cases=changed_cases(z, trained, labels),
                    relative_logit_change=float((trained-z).norm()/trained.norm()))
    route = net.routing()
    share = net.admission.sigmoid()
    diag = dict(gates=share.tolist(), new_pairs=net.extra_pairs,
                extra_mass_fraction=float(2*share.sum()/route.sum()) if net.use_extra else 0.)
    if net.use_extra and net.extra_pairs:
        num = den = 0.
        conv = net.native.embedding.value_embedding.tokenConv
        for x, m, _, _ in batches(loader):
            net.use_extra = True
            a = net.signals(x, m, conv)
            net.use_extra = False
            b = net.signals(x, m, conv)
            num += float((a-b).double().square().sum())
            den += float(a.double().square().sum())
        diag["relative_relation_readout_change"] = (num/max(den, 1e-20))**.5
        diag["without_new_edges"] = replay()
        net.use_extra = True
    net.use_prior = False
    diag["without_group_prior"] = replay()
    net.use_prior = True
    weights = net.graph_read.weight.clone()
    net.graph_read.weight.zero_()
    diag["without_graph_readout"] = replay()
    net.graph_read.weight.copy_(weights)
    return diag


def train(cfg, kind, graph, evidence, data, hashes, args, plan):
    name = cfg["dataset"]
    groups = [g["selected"]["edges"] for g in graph["groups"]]
    prev = args.baseline/name/kind/"on"
    meta = read(prev/"metrics.json")
    orders = read(prev/"history.json")
    assert file_hash(prev/"best.pt") == meta["sha256"]
    assert meta["initial"] == cfg["initial"][kind] and meta["graph"] == digest(groups)
    assert meta["config"] == digest(cfg) and meta["data"] == hashes
    labels = data[1].tensors[2]
    old_z = torch.load(prev/"logits.pt", map_location="cpu", weights_only=True)
    assert int((old_z.argmax(1) == labels).sum()) == meta["best"]["correct"]
    query = ClassificationBridge(build(cfg, kind, "pure")[0], cfg["members"], "real").query.weight.detach()
    base = HistoryCalibratedMemory(build(cfg, kind, "pure")[0], groups, evidence).cuda()
    with torch.no_grad():
        base.query.weight.copy_(query)
    assert state_hash(base.state_dict()) == meta["whole_init"]
    before = base.routing().detach()
    summary = dict(previous=meta["best"], arms={})
    run_paths = {}
    for arm in ("prior_only", "full"):
        net = GraphPriorMemory(build(cfg, kind, "pure")[0], groups, graph["universe"], evidence).cuda()
        with torch.no_grad():
            net.query.weight.copy_(query)
        assert all(p.requires_grad for p in net.parameters())
        for key, tensor in base.state_dict().items():
            assert torch.equal(tensor, net.state_dict()[key]), key
        net.use_prior = net.use_extra = False
        assert torch.equal(net.routing(), before)
        net.use_prior = True
        prior = net.routing().detach()
        net.use_extra = arm == "full"
        route = net.routing()
        assert torch.equal(prior[:, net.support], route[:, net.support])
        expected = graph["universe"] if net.use_extra else sorted({tuple(e) for g in groups for e in g})
        local = route.sum(0).triu(1).nonzero().tolist()
        actual = [(int(net.ids[i]), int(net.ids[j])) for i, j in local]
        assert actual == sorted(map(tuple, expected))
        if arm == "full" and not net.extra_pairs:
            summary["full_alias"] = "prior_only"
            break
        if net.use_extra:
            # Probe the actual relation readout and its gradient without changing training weights.
            x, m, _, _ = next(batches(DataLoader(data[0], batch_size=3)))
            conv = net.native.embedding.value_embedding.tokenConv
            live = net.signals(x, m, conv)
            grad, = torch.autograd.grad(live.square().mean(), net.admission)
            net.use_extra = False
            masked = net.signals(x, m, conv)
            net.use_extra = True
            assert torch.isfinite(grad).all() and (grad != 0).all() and not torch.equal(live, masked)
            summary["precheck"] = dict(gate_grad_norm=float(grad.norm()),
                readout_shift=float(((live-masked).norm()/live.norm()).detach()))
        folder = args.out/name/kind/arm
        result = fit(net, cfg, kind, arm, data, hashes, folder, digest(plan), groups, orders)
        net.load_state_dict(torch.load(folder/"best.pt", weights_only=True))
        logits = torch.load(folder/"logits.pt", map_location="cpu", weights_only=True)
        hist = read(folder/"history.json")
        diag = inspect(net, data[1], cfg["train"]["batch_size"], logits)
        summary["arms"][arm] = dict(best=result["best"], epoch=result["best_epoch"],
            epochs=result["epochs"], compared_to_300=changed_cases(logits, old_z, labels),
            common_with_300=common_result([orders, hist]), diagnostics=diag)
        if arm == "full":
            ablated = run_paths["prior_only"]
            other = torch.load(ablated/"logits.pt", map_location="cpu", weights_only=True)
            summary["full_vs_prior"] = dict(cases=changed_cases(logits, other, labels),
                common=common_result([read(ablated/"history.json"), hist]))
        run_paths[arm] = folder
    return summary


def run(args):
    parent = read(args.baseline/"plan.json")
    for p, sig in parent["files"].items():
        assert file_hash(ROOT/p) == sig
    for p, sig in parent["baseline"]["files"].items():
        assert file_hash(ROOT/"classify298"/p) == sig
    for k, sig in parent["baseline"]["parent"].items():
        path = ROOT/"classify296/graphs"/(k+".json") if k in parent["evidence"] else ROOT/k
        assert file_hash(path) == sig
    plan = dict(parent=digest(parent), files={n:file_hash(ROOT/"classify301"/n)
                for n in ("run.py","model.py","README.md")})
    if (args.out/"plan.json").exists():
        assert plan == read(args.out/"plan.json")
    save(args.out/"plan.json", plan)
    results = {}
    for name in ("NATOPS","RacketSports"):
        cfg = read(ROOT/"configs"/(name+".json"))
        graph = read(ROOT/"classify296/graphs"/(name+".json"))
        evidence = read(args.evidence/(name+".json"))
        assert digest(evidence) == parent["evidence"][name]
        with tempfile.TemporaryDirectory(dir=args.out) as temp:
            data, hashes = load_data(cfg,args.data_root,temp)
            assert hashes["TRAIN"] == graph["train_sha"] == evidence["train_sha"]
            for kind in ("linoss_im","mamba2"):
                results[name+"/"+kind] = train(cfg, kind, graph, evidence, data, hashes, args, plan)
                save(args.out/"partial.json", results)
    save(args.out/"results.json", results)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("data-root","baseline","evidence","out"):
        parser.add_argument("--"+flag, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    print(NOTICE, flush=True)
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
