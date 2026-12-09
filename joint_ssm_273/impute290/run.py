import fcntl
import hashlib
import math
import os
from pathlib import Path

import torch

from forecast282 import data
from helpers import state_hash
from impute287.run import epoch
from impute288.bridge import Bridge, routes
from impute288.run import check_mask
from .bridge import RecipientBridge


HERE = Path(__file__).resolve().parent
KINDS = ("linoss_im","mamba2")


@torch.no_grad()
def check_ports(model, groups):
    # Independent per-route, per-time reference, including nested subgraphs.
    h = torch.randn(2,11,len(model.ids),32,device="cuda")
    k = torch.randn_like(h)
    rho = torch.rand(2,11,len(groups),32,device="cuda")
    ids = model.ids.tolist()
    def explicit(beta):
        result = []
        for d,s,i,_ in routes(groups):
            j = [ids.index(v) for v in groups[s] if v!=ids[i]]
            w = h.new_tensor([beta if ids[v] not in groups[d] else 0. for v in j]).softmax(0)
            obs = torch.einsum("btvc,v->btc",h[:,:,j],w)*k[:,:,i]
            keep = rho[:,:,s]
            z = torch.zeros_like(obs[:,0])
            series = []
            for u,a in zip(obs.unbind(1),keep.unbind(1)):
                series.append(z)
                z = a*z + (1-a)*u
            result.append(torch.stack(series,dim=1))
        return torch.stack(result,dim=2)
    flat = explicit(0.)
    errors = []
    for val in (-math.log(2),0.,math.log(2)):
        model.beta.fill_(val)
        calc = model.weight_history(flat,h,k,rho)
        ref = explicit(val)
        torch.testing.assert_close(calc,ref,atol=3e-6,rtol=2e-5)
        errors.append(float((calc-ref).abs().max()))
    model.beta.zero_()
    return errors


def check(kind, groups, windows, archive, ref):
    folder = archive/kind/"real"
    assert data.sha(folder/"best.pt")==ref["sha"]
    original = Bridge(kind,groups,"real").cuda().eval()
    new = RecipientBridge(kind,groups).cuda().eval()
    params = new.state_dict()
    common_init = state_hash({k:params[k] for k in original.state_dict()})
    assert common_init==state_hash(original.state_dict())==data.read(archive/kind/"init.json")["full"]
    assert all(p.requires_grad for p in new.parameters())
    assert sum(p.numel() for p in new.parameters())==ref["parameters"]+1
    port_errors = check_ports(new,groups)
    saved = torch.load(folder/"best.pt",weights_only=True)
    original.load_state_dict(saved)
    new.load_state_dict(dict(saved,beta=new.beta.detach().clone()))
    x,y,m,_ = next(data.batches(windows[0][:6],"impute",1))
    drop = x.new_ones(len(x),96,128)
    with torch.no_grad():
        torch.testing.assert_close(new.relation(x,True)[0],original.relation(x,True)[0],atol=0,rtol=0)
        torch.testing.assert_close(new(x,drop),original(x,drop),atol=0,rtol=0)
        replay = epoch(new,windows[1],1)
        assert abs(replay["mse"]-ref["val"]["mse"])<1e-6
        check_mask(archive,1,0)
    grad, = torch.autograd.grad(((new(x,drop)-y)[m]).square().mean(),new.beta)
    assert torch.isfinite(grad) and grad.abs()>1e-9
    return dict(common_init=common_init,
                reference_best_sha=ref["sha"],full_validation_at_zero=replay,zero_outputs_exact_on_sample=True,
                port_max_errors=port_errors,train_beta_gradient_at_reference=float(grad))


@torch.no_grad()
def diagnose(model, windows):
    """All alternatives use the same best checkpoint and masked validation windows."""
    beta = float(model.beta)
    totals = torch.zeros(6,device=windows.device,dtype=torch.float64)
    n = 0
    model.eval()
    for x,y,mask,_ in data.batches(windows,"impute",1):
        for xx,yy,mm in zip(x.split(24),y.split(24),mask.split(24)):
            # Backbone is identical in each replay, including the embedding.
            hidden = model.native.seq[0](model.native.embedding(xx))
            preds = []
            for j,b in enumerate((beta,0.,math.log(2))):
                model.beta.fill_(b)
                relation = model.relation(xx,True)[0]
                z = hidden + model.read(relation.flatten(2))
                pred = model.native.out(model.native.seq[2](model.native.seq[1](z)))
                totals[j] += ((pred-yy)*mm).square().sum(dtype=torch.float64)
                preds.append(pred)
            totals[3] += ((preds[0]-preds[1])*mm).square().sum(dtype=torch.float64)
            totals[4] += ((preds[2]-preds[1])*mm).square().sum(dtype=torch.float64)
            totals[5] += (preds[1]*mm).square().sum(dtype=torch.float64)
            n += len(xx)*168
    model.beta.fill_(beta)
    return dict(learned=float(totals[0]/n),zero=float(totals[1]/n),double=float(totals[2]/n),
                prediction_relative_learned_zero=float((totals[3]/totals[5]).sqrt()),
                prediction_relative_double_zero=float((totals[4]/totals[5]).sqrt()))


def fit(kind, groups, windows, archive, ref):
    folder = data.RUN/kind
    folder.mkdir(exist_ok=True,parents=True)
    best_file,last,result = (folder/n for n in ("best.pt","resume.pt","result.json"))
    if result.exists():
        row = data.read(result)
        assert data.sha(best_file)==row["sha"]
        return row
    model = RecipientBridge(kind,groups).cuda()
    common = {k:v for k,v in model.state_dict().items() if k!="beta"}
    assert state_hash(common)==data.read(archive/kind/"init.json")["full"] and model.beta.item()==0
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    hist,best,at = [],float("inf"),0
    if last.exists():
        ck = torch.load(last,weights_only=True,map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        hist,best,at = ck["hist"],ck["best"],ck["at"]
        data.save(best_file,ck["best_model"])
    for ep in range(len(hist)+1,31):
        if ep-1-at>=10:
            break
        torch.manual_seed(2021+ep)
        tr = epoch(model,windows[0],0,ep,opt)
        check_mask(archive,0,ep)
        with torch.no_grad():
            val = epoch(model,windows[1],1)
        check_mask(archive,1,0)
        if val["mse"]<=best:
            best,at = val["mse"],ep
            data.save(best_file,model.state_dict())
        hist.append(dict(epoch=ep,beta=float(model.beta.detach()),train=tr,val=val))
        data.save(last,dict(model=model.state_dict(),opt=opt.state_dict(),hist=hist,best=best,at=at,
                            best_model=torch.load(best_file,map_location="cpu",weights_only=True)))
        data.put(folder/"history.json",hist)
        if ep==1 or ep%5==0:
            print(kind,ep,"best",round(best,6),"beta",round(hist[-1]["beta"],5),flush=True)
    assert at==1+max(range(len(hist)),key=lambda i:(-hist[i]["val"]["mse"],i))
    model.load_state_dict(torch.load(best_file,weights_only=True))
    beta = float(model.beta.detach())
    assert beta==hist[at-1]["beta"]
    diag = diagnose(model,windows[1])
    assert abs(diag["learned"]-best)<1e-6 and model.beta.item()==beta
    with torch.no_grad():
        test = epoch(model,windows[2],2)
    check_mask(archive,2,0)
    gains = dict(val=1-best/ref["val"]["mse"],test=1-test["mse"]/ref["test"]["mse"])
    row = dict(epoch=at,epochs=len(hist),val=hist[at-1]["val"],test=test,beta=beta,outside_ratio=math.exp(beta),
               val_replay=diag,gains=gains,sha=data.sha(best_file),parameters=sum(p.numel() for p in model.parameters()),
               reference=dict(val=ref["val"],test=ref["test"],sha=ref["sha"]))
    data.put(result,row)
    print("DONE",kind,gains,beta,flush=True)
    return row


def main():
    root = data.RUN
    root.mkdir(parents=True,exist_ok=True)
    archive = Path(os.environ["ETT_288_DIR"])
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old = data.read(archive/"plan.json")
        for path,sha in old.items():
            file = HERE.parent/path
            if path=="forecast282/graphs/ETTh2.json":
                # Git includes a final newline absent in the original archived manifest.
                assert hashlib.sha256(file.read_bytes().removesuffix(b"\n")).hexdigest()==sha,path
            else:
                assert data.sha(file)==sha,path
        files = [HERE/f for f in ("run.py","bridge.py","README.md")]
        data.fix(root/"plan.json",dict(parent=old,files={p.name:data.sha(p) for p in files}))
        series,borders,groups = data.load("ETTh2")
        assert groups==data.read(archive/"routes.json")["groups"]
        windows = data.windows(series.cuda(),borders,"impute")
        results = {}
        for kind in KINDS:
            ref = data.read(archive/kind/"real/result.json")
            record = check(kind,groups,windows,archive,ref)
            data.put(root/kind/"check.json",record)
            print("CHECK",kind,record["train_beta_gradient_at_reference"],flush=True)
            results[kind] = fit(kind,groups,windows,archive,ref)
        data.put(root/"results.json",results)
        print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
