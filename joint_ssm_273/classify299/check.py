"""Check the exact 298 fallback and classifier gradient on each real pilot graph."""
import argparse
from pathlib import Path
import tempfile

import torch

from classify298.model import RoutedMemory
from classify291.bridge import ClassificationBridge
from run import ROOT, build, load_data, read
from .model import HistoryCalibratedMemory


def check(name, evidence_root, data_root):
    evidence=read(evidence_root/(name+".json"))
    groups=[g["selected"]["edges"] for g in read(ROOT/"classify296/graphs"/(name+".json"))["groups"]]
    cfg=read(ROOT/"configs"/(name+".json"))
    with tempfile.TemporaryDirectory() as temp:
        data,hashes=load_data(cfg,data_root,temp)
        assert evidence["train_sha"]==hashes["TRAIN"]
        x,n,_,_=data[0].tensors
        x=x[:3,:18].cuda()
        mask=(torch.arange(18)[None,:]<n[:3,None]).float().cuda()
    for kind in ("linoss_im","mamba2"):
        query=ClassificationBridge(build(cfg,kind,"pure")[0],cfg["members"],"real").query.weight
        old=RoutedMemory(build(cfg,kind,"pure")[0],groups,"learned").cuda().eval()
        new=HistoryCalibratedMemory(build(cfg,kind,"pure")[0],groups,evidence).cuda().eval()
        with torch.no_grad():
            for net in (old,new):
                net.query.weight.copy_(query)
            assert all(torch.equal(dict(old.named_parameters())[p],v) for p,v in new.named_parameters())
            # Probe away from the zero output initialization of the graph path.
            old.graph_read.weight.normal_(std=.025)
            new.graph_read.weight.copy_(old.graph_read.weight)
            saved=new.memory_evidence.clone()
            new.memory_evidence.zero_()
            torch.testing.assert_close(new.routing(),old.routing(),atol=0,rtol=0)
            torch.testing.assert_close(new(x,mask),old(x,mask),atol=0,rtol=0)
            new.memory_evidence.copy_(saved)
            weights=new.routing()
            torch.testing.assert_close(weights.sum(0),new.support.float())
            assert weights[:,~new.support].count_nonzero()==0
            i,j=new.support.triu(1).nonzero(as_tuple=True)
            tv=(weights[:,i,j]-old.routing()[:,i,j]).abs().sum(0).mean()/2
            assert abs(tv.item()-evidence["mean_tv"])<1e-6
        grad=torch.autograd.grad(new(x,mask).square().mean(),new.variable_score)[0]
        assert torch.isfinite(grad).all() and grad.norm()>0
        print(name,kind,"zero_exact=True","route_check=True","grad_norm=",grad.norm().item(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    for name in ("RacketSports","NATOPS"):
        check(name,args.evidence,args.data_root)
