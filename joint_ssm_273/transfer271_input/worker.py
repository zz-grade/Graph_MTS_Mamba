"""Run one backbone/arm in the paired 286 forecasting or 287 imputation protocol."""
import csv
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
SRC=ROOT/"src"
sys.path[:0]=[str(SRC),str(ROOT.parent/"triplet271-1208/src/joint_ssm_273")]
args=argparse.ArgumentParser(description=__doc__)
for key in ("dataset","task","core","arm"):
    args.add_argument(key)
args.add_argument("--data-dir",type=Path,default=ROOT/"raw")
args.add_argument("--runs-dir",type=Path,default=ROOT/"runs")
args.add_argument("--local-device",action="store_true",help="Use the design GPU; record its identity separately.")
options=args.parse_args()
name,task,kind,arm=options.dataset,options.task,options.core,options.arm
case=options.runs_dir.resolve()/name/task/kind/arm
os.environ["ETT_RUN_DIR"]=str(case)
os.environ["ETT_DATA_DIR"]=str(options.data_dir.resolve())
import numpy as np
import torch
from torch import nn
from forecast282 import data
from forecast285.models import backbone
from forecast286 import run as forecast
from impute287 import run as impute
from helpers import state_hash
from model import Extended

assert torch.cuda.device_count()==1
if not options.local_device:
    assert "4090" in torch.cuda.get_device_name()
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(1)
if options.local_device:
    data.fix(case/"design_device.json",dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                                             cuda=torch.version.cuda))
else:
    torch.cuda.set_per_process_memory_fraction(21248*1024**2/torch.cuda.get_device_properties(0).total_memory)
settings=data.read(ROOT/"protocol.json")
csv_path=data.DATA/(name+".csv")
assert data.sha(csv_path)==settings["data_sha"][name]
if name=="ETTh2":
    series,borders,groups=data.load(name)
else:
    with csv_path.open(encoding="latin1",newline="") as f:
        reader=csv.reader(f);columns=next(reader)
        values=np.asarray([row[1:] for row in reader],dtype=np.float64)
    n=len(values)
    assert values.shape[1]+1==len(columns) and np.isfinite(values).all()
    if name.startswith("ETT"):
        k=4 if name.startswith("ETTm") else 1
        borders=[0,8640*k,11520*k,14400*k]
    else:
        borders=[0,int(n*.7),n-int(n*.2),n]
    assert borders[-1]<=n
    train=values[:borders[1]]
    mean=train.mean(0);std=train.std(0)
    series=torch.from_numpy(((values[:borders[-1]]-mean)/np.where(std==0,1.,std)).astype("float32"))
    groups=None
    # For extensions, require a dataset-specific manifest with verified input identity.
    manifest=SRC/"forecast282/graphs"/(name+".json")
    if manifest.is_file():
        md=data.read(manifest)
        assert md["sha256"]==settings["data_sha"][name] and md["columns"]==columns and md["borders"]==borders
        assert md["shape"]==list(values.shape)
        np.testing.assert_allclose(mean,md["train_mean"],rtol=1e-12,atol=1e-12)
        groups=md["graph"]["members"]
    del values,train
dims=series.shape[1]
assert torch.isfinite(series).all()
windows=data.windows(series.cuda(),borders,task)
hidden=96*dims//4
data.fix(case/"input.json",dict(dataset=name,sha=settings["data_sha"][name],borders=borders,task=task,
         dimensions=dims,groups=groups,windows=list(map(len,windows)),seed=2021,hidden=hidden if task=="impute" else None))
def extended_native(k,requested):
    if dims==7:
        return data.Regressor(7,requested,k) if k=="mamba2" else backbone(k)
    if k in ("mamba2","lru"):
        return data.Regressor(dims,requested if k=="mamba2" else "forecast",k)
    model=Extended(dict(enc_in=dims,num_kernels=3,seq_len=96,dropout=.1,num_class=dims),k)
    net=nn.Module()
    net.embedding,net.seq=model.embedding,model.seq
    net.out=nn.Linear(128,dims)
    net.time=nn.Linear(96,96)
    return net

class Pure(nn.Module):
    carry=False
    def __init__(self):
        super().__init__()
        data.seed()
        self.native=extended_native(kind,task)
        if task=="impute":self.native.time=nn.Identity()
        self.native.cuda()
    def forward(self,x,drop):
        emb=self.native.embedding
        u=(emb.value_embedding(x)+emb.position_embedding(x))*drop
        y=self.native.out(self.native.seq(u))
        return y if task=="impute" else self.native.time(y.transpose(1,2)).transpose(1,2)

native_hash=state_hash(Pure().native.state_dict())
if name=="ETTh2":
    path,key=("forecast285/audit.json","init_hash") if task=="forecast" else ("impute287/audit.json","native_init")
    published=data.read(SRC/path)[kind][key]
    data.fix(case/"initial_audit.json",dict(actual=native_hash,design_machine=published,match=(native_hash==published)))
    assert native_hash==published, "ETTh2 native initial weights differ from the design run"
print(name,task,kind,arm,"TRAIN starts",flush=True)
if arm!="pure":
    if arm in ("write_from_current","write_from_history","write_without_read"):
        from inner271 import fit
    else:
        from input271 import fit
    assert settings["graph_mode"]=="frozen271" and settings["writeback"]=="271_per_variable_input_embedding"
    if task=="forecast":
        epoch=forecast.run_epoch
    elif dims==7:
        epoch=impute.epoch
    else:
        from impute_ext import epoch
    result=fit(Pure(),kind,task,arm,groups,windows,case,epoch)
elif task=="forecast":
    with patch.object(forecast,"ParallelForecast",lambda *_:Pure()):
        result=forecast.fit(kind,"pure",groups,windows,native_hash,[])
else:
    if dims!=7:
        import impute_ext as imp
    else:
        imp=impute
    with patch.object(imp,"build",lambda *_:Pure()):
        result=imp.fit(kind,groups,arm,windows,native_hash)
folder=case/kind/arm
assert data.sha(folder/"best.pt")==result["sha"] and all(np.isfinite(result["test"][v]) for v in ("mse","mae"))
if arm!="pure" and task=="impute":
    masks=case/"masks"; source=case.parent/"pure"/"masks"
    for f in masks.iterdir():
        other=source/f.name
        if other.exists():assert data.read(other)==data.read(f)
data.put(case/"verified.json",dict(dataset=name,task=task,core=kind,arm=arm,seed=2021,native_hash=native_hash,
                    test=result["test"],val=result["val"],epochs=result["epochs"],sha=result["sha"]))
