"""Measure how far removing source assignment travels at the selected split checkpoints."""
import argparse
from pathlib import Path
import tempfile

import torch
from torch.utils.data import DataLoader

from run import ROOT, batches, file_hash, load_data, read, save
from .run import make


@torch.no_grad()
def inspect(cfg,kind,dataset,folder):
    net = make(cfg,kind,"split").eval()
    assert file_hash(folder/"best.pt") == read(folder/"metrics.json")["sha"]
    net.load_state_dict(torch.load(folder/"best.pt",weights_only=True))
    role = net.role_logit.sigmoid()
    role_ranges = []
    for group in range(len(cfg["members"])):
        scores = role[net.group==group]
        role_ranges.append([float(scores.min()),float(scores.max())])
    conv = net.native.embedding.value_embedding.tokenConv
    error = energy = 0.
    for x,m,_,_ in batches(DataLoader(dataset,batch_size=cfg["train"]["batch_size"])):
        net.arm = "split"
        real = net.signals(x,m,conv)
        net.arm = "duplicate"
        alt = net.signals(x,m,conv)
        error += float((real-alt).square().sum())
        energy += float(real.square().sum())
    return dict(group_role_ranges=role_ranges,mean_abs_keep_logit_gap=float(2*net.keep_bias.abs().mean()),
                relative_graph_state_change=(error/energy)**.5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    rows = {}
    for name in ("RacketSports","NATOPS"):
        cfg = read(ROOT/"configs"/(name+".json"))
        with tempfile.TemporaryDirectory() as tmp:
            data,_ = load_data(cfg,args.data_root,tmp)
            for kind in ("linoss_im","mamba2"):
                rows[name+"/"+kind] = inspect(cfg,kind,data[1],args.out/name/kind/"split")
    save(args.out/"state_diagnostics.json",rows)
