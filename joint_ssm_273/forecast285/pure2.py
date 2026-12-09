"""Pair the archived Mamba-2 graph run with an identical microbatch pure training run."""
import fcntl
import os
from pathlib import Path

import torch
from torch import nn
from forecast282 import data
from forecast283.run import residual_targets,run_epoch
from helpers import state_hash


class Pure(nn.Module):
    def __init__(self,groups):
        super().__init__()
        data.seed()
        self.native=data.Regressor(7,"forecast","mamba2").cuda()
        membership=torch.zeros(3,7)
        for g,members in enumerate(groups):
            membership[g,members]=1
        self.register_buffer("membership",membership)

    def forward(self,x,donor,shuffled,drop):
        assert not shuffled
        emb=self.native.embedding
        u=(emb.value_embedding(x)+emb.position_embedding(x))*drop
        y=self.native.out(self.native.seq(u))
        return self.native.time(y.transpose(1,2)).transpose(1,2), x.new_zeros(len(x),3,7,2)


def main():
    root=data.RUN
    folder=root/"mamba2"/"pure"
    folder.mkdir(parents=True,exist_ok=True)
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=Path(os.environ["ETT_283_DIR"])
        rows=data.read(root/"results.json")
        graph=data.read(source/"real/result.json")
        assert graph==rows["mamba2"]["graph"] and graph["sha"]==data.sha(source/"real/best.pt")
        data.fix(folder/"protocol.json",dict(source=data.sha(Path(__file__)),parent=data.sha(source/"plan.json"),
                                          selection="validation_mse",microbatch=24,batch=128))
        series,bounds,groups=data.load("ETTh2")
        residual,valid,_=residual_targets(series,bounds[1])
        series=series.cuda()
        windows=data.windows(series,bounds,"forecast")
        args=(series,bounds,(residual,valid))
        model=Pure(groups).cuda()
        assert state_hash(model.native.state_dict())==data.read(source/"initial.json")["native"]
        data.fix(folder/"initial.json",dict(native=state_hash(model.native.state_dict())))
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        best_file,resume,result=[folder/name for name in ("best.pt","resume.pt","result.json")]
        if not result.exists():
            best,at,history=float("inf"),0,[]
            if resume.exists():
                ck=torch.load(resume,weights_only=True,map_location="cpu")
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                best,at,history=ck["best"],ck["at"],ck["history"]
                data.save(best_file,ck["best_model"])
            for ep in range(len(history)+1,31):
                if ep-1-at>=10:
                    break
                torch.manual_seed(2021+ep)
                tr=run_epoch(model,windows[0],*args,0,ep,False,opt)
                order=tr.pop("order")
                if ep<=graph["epochs"]:
                    assert order==data.read(source/"orders"/f"{ep}.json")
                data.fix(root/"orders"/f"{ep}.json",order)
                with torch.no_grad():
                    val=run_epoch(model,windows[1],*args,1,0,False)
                if val["mse"]<=best:
                    at,best=ep,val["mse"]
                    data.save(best_file,model.state_dict())
                history.append(dict(epoch=ep,train=tr,val=val,**order))
                data.save(resume,dict(model=model.state_dict(),opt=opt.state_dict(),at=at,best=best,history=history,
                                     best_model=torch.load(best_file,map_location="cpu",weights_only=True)))
                data.put(folder/"history.json",history)
                if ep==1 or ep%5==0:
                    print("mamba2 pure",ep,best,flush=True)
            assert at==max(range(len(history)),key=lambda i:(-history[i]["val"]["mse"],i))+1
            model.load_state_dict(torch.load(best_file,weights_only=True))
            with torch.no_grad():
                test=run_epoch(model,windows[2],*args,2,0,False)
            assert test["own_only_mse"]==graph["test"]["own_only_mse"]
            data.put(result,dict(epoch=at,epochs=len(history),val=history[at-1]["val"],test=test,
                                parameters=sum(p.numel() for p in model.parameters()),sha=data.sha(best_file)))
        record=data.read(result)
        assert data.sha(best_file)==record["sha"]
        rows["mamba2"]["pure_274_fullbatch"]=rows["mamba2"]["pure"]
        rows["mamba2"]["pure"]=record
        data.put(root/"matched_results.json",rows)
        print("COMPLETE matched Mamba-2",record["val"]["mse"],record["test"]["mse"],flush=True)


if __name__=="__main__":
    main()
