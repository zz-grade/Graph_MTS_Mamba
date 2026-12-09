"""Shared data and fixed TRAIN graph manifests for the three ETT replication cases."""
import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from model import Classifier

HERE = Path(__file__).resolve().parent
RUN = Path(os.environ.get("ETT_RUN_DIR", str(HERE / "runs"))).resolve()
OUT = RUN / "reports"
MANIFESTS = HERE / "graphs"
DATA = Path(os.environ.get("ETT_DATA_DIR", str(HERE / "data"))).resolve()
NAMES = ("ETTh2",)
TASKS = ("forecast",)
SEED, BS, L = 2021, 128, 96


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, weights):
    temp = path.with_suffix(".new")
    torch.save(weights, temp)
    temp.replace(path)


def put(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item()),encoding='utf8')
    tmp.replace(p)
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def fix(p,obj):
    if p.exists():
        if read(p)!=json.loads(json.dumps(obj,default=lambda x:x.item())):
            raise ValueError(f'Frozen spec changed {p}')
    else: put(p,obj)
def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

def load(name):
    metadata = read(MANIFESTS / (name + ".json"))
    file = DATA / (name + ".csv")
    if sha(file) != metadata["sha256"]:
        raise ValueError(f"{file}: CSV SHA-256 differs from the paired experiment")
    with file.open(encoding="latin1") as stream:
        records = csv.reader(stream)
        columns = next(records)
        rows = list(records)
    series = np.asarray([row[1:] for row in rows], dtype=np.float64)
    assert list(series.shape) == metadata["shape"] and columns == metadata["columns"]
    borders = metadata["borders"]
    train = series[:borders[1]]
    mean, std = np.nanmean(train, 0), np.nanstd(train, 0)
    np.testing.assert_allclose(mean, metadata["train_mean"], rtol=1e-12)
    np.testing.assert_allclose(std, metadata["train_std"], rtol=1e-12)
    series = (series[:borders[-1]] - mean) / std
    return torch.tensor(series, dtype=torch.float32), borders, metadata["graph"]["members"]


def windows(x,borders,task):
    splits=[]
    for a,b in zip(borders,borders[1:]):
        start=a-L if task=='forecast' and a else a
        block=x[start:b].unfold(0,2*L if task=='forecast' else L,1).transpose(1,2)
        assert start+(L if task=='forecast' else 0)>=a and start+len(block)-1+block.shape[1]==b
        splits.append(block)
    return splits

def batches(w,task,split,ep=0):
    # Independent RNGs avoid coupling either masks or order to dropout/model construction.
    gen=torch.Generator(device=w.device).manual_seed(SEED+10000*split+ep)
    idx=torch.randperm(len(w),device=w.device,generator=gen) if split==0 else torch.arange(len(w),device=w.device)
    for ids in idx.split(BS):
        row=w.index_select(0,ids)
        if task=='forecast':
            x=row[:,:L].contiguous()
            y=row[:,L:].contiguous()
            m=torch.isfinite(y)
        else:
            y=row
            u=torch.rand((len(y),L*y.size(2)),device=w.device,generator=gen)
            u.masked_fill_(~y.isfinite().flatten(1),-1.)
            loc=u.topk(u.size(1)//4,dim=1,sorted=False).indices
            m=torch.zeros_like(u,dtype=torch.bool).scatter_(1,loc,True).view_as(y)
            x=y.masked_fill(m,0.)
        yield torch.nan_to_num(x),torch.nan_to_num(y),m,ids

class Regressor(nn.Module):
    def __init__(self,c,task,kind):
        super().__init__()
        model=Classifier(dict(enc_in=c,num_kernels=3,seq_len=L,dropout=.1,num_class=c),kind)
        self.embedding,self.seq=model.embedding,model.seq
        self.out=nn.Linear(128,c)
        self.time=nn.Linear(L,L) if task=='forecast' else nn.Identity()
    def forward(self,x,valid,*_):
        z=self.out(self.seq(self.embedding(x)))
        return self.time(z.transpose(1,2)).transpose(1,2)
