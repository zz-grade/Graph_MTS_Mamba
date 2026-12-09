"""Two matched joint-training runs for the prespecified ETTh2 pilot."""
import fcntl
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from helpers import state_hash
from forecast282 import data
from forecast282.run import batch_hash
from .observer import GroupStateForecast


def residual_targets(series, train_end):
    """Direct ridge AR(24); train labels use six expanding chronological blocks."""
    lookback, horizons = 24, (1, 24)
    # Index the design, target and residual by the last observed time.
    design = torch.zeros(len(series), 7, lookback+1, dtype=torch.float64)
    design[lookback-1:, :, :-1] = series.unfold(0,lookback,1)
    design[:, :, -1] = 1.
    times = torch.arange(len(series))
    residual = torch.zeros(len(series), 7, 2, dtype=torch.float32)
    available = torch.zeros(len(series), dtype=torch.bool)
    block = train_end//6
    audit = []
    for cut in [*range(block,train_end,block), train_end]:
        end = min(cut+block, train_end) if cut < train_end else len(series)
        for hidx, h in enumerate(horizons):
            inputs = design[lookback-1:cut-h].transpose(0,1)
            targets = series[lookback-1+h:cut].T.double().unsqueeze(-1)
            gram = inputs.transpose(1,2) @ inputs
            ridge = torch.eye(lookback+1, dtype=torch.float64) * (1.e-3*inputs.size(1))
            ridge[-1,-1] = 0.
            w = torch.linalg.solve(gram+ridge, inputs.transpose(1,2) @ targets).squeeze(-1)
            # Targets at the first validation/test instant can also use this TRAIN-only fit.
            begin = cut-1 if cut == train_end else cut
            idx = times[begin:min(end,len(series)-h)]
            pred = (design[idx] * w).sum(-1)
            residual[idx,:,hidx] = (series[idx+h] - pred).float()
            audit.append(dict(first_origin=begin, fit_last_target=cut-1, horizon=h))
        available[begin:min(end,len(series)-max(horizons))] = True
    return residual.cuda(), available.cuda(), audit


def donors(series, starts, train_end, epoch, split):
    # Draw complete, non-overlapping 96-step TRAIN histories. A deterministic
    # local RNG leaves dropout and data-order RNGs undisturbed.
    latest = torch.minimum(starts-96, torch.full_like(starts,train_end-96))
    gen = torch.Generator().manual_seed(9131 + split*100003 + epoch)
    rnd = torch.rand(len(starts), generator=gen).to(starts.device)
    begin = torch.where(latest >= 0, (rnd*(latest+1)).long(), starts)
    assert ((begin[latest>=0]+96 <= starts[latest>=0]) &
            (begin[latest>=0]+96 <= train_end)).all()
    return series.unfold(0,96,1).transpose(1,2), begin


def auxiliary_mse(aux, target, membership):
    errors = (aux-target[:,None]).square()
    # Equal weight per target variable even when its membership overlaps.
    scale = membership / membership.sum(0,keepdim=True)
    return (errors * scale[None,:,:,None]).sum(1).mean(1)


def precheck(model, sample, groups, baseline):
    assert state_hash(model.native.state_dict()) == baseline["initial"]["native"]
    assert state_hash(model.fields.state_dict()) == baseline["initial"]["parts"]["memory"]
    model.eval()
    x = sample[:3].clone()
    one = torch.ones(len(x),96,128,device=x.device)
    native_parts = []
    core = model.native.seq[0]
    hook = core.norm.register_forward_pre_hook(lambda _,args: native_parts.append(tuple(p.detach() for p in args)))
    with torch.no_grad():
        model.native(x,None)
    hook.remove()
    with torch.no_grad():
        fy, fz = model.free(x,one)
        torch.testing.assert_close(fy,native_parts[0][0][:,:,:160],atol=2e-5,rtol=1e-4)
        torch.testing.assert_close(fz,native_parts[0][1][:,:,:160],atol=2e-6,rtol=1e-5)
        true, _ = model(x,x,False,one)
        same, _ = model(x,x,True,one)
        torch.testing.assert_close(true,same,atol=4e-5,rtol=2e-4)
        torch.testing.assert_close(true,model(x,x,False,one,False),atol=2e-6,rtol=1e-5)
        before, _, states = model.local(x)
        for g, members in enumerate(groups):
            outsider = [i for i in range(7) if i not in members]
            changed = x.clone()
            changed[:,:,outsider] += 5.
            after, _, final = model.local(changed)
            torch.testing.assert_close(final[:,g],states[:,g],atol=0,rtol=0)
            torch.testing.assert_close(after.view(3,96,3,32)[:,:,g],
                                       before.view(3,96,3,32)[:,:,g],atol=0,rtol=0)
        change = x.clone()
        change[:,48:] += 3.
        later, _, _ = model.local(change)
        torch.testing.assert_close(later[:,:48],before[:,:48],atol=1e-6,rtol=1e-5)
        model.aux_target.normal_(std=.02)
    xin = x.requires_grad_()
    _, aux = model(xin,xin,False,one)
    param_grad, input_grad = torch.autograd.grad(aux[:,0,groups[0][0],:].sum(), (model.fields.weight,xin))
    assert torch.isfinite(param_grad).all() and param_grad.norm()>0
    assert not input_grad[:,:,[i for i in range(7) if i not in groups[0]]].count_nonzero()
    return dict(aux_grad=param_grad.norm().item(), native_free_max=(fy-native_parts[0][0][:,:,:160]).abs().max().item(),
                true_sham_identical_input_max=(true-same).abs().max().item())


def run_epoch(model, windows, series, bounds, tables, split, epoch, shuffled, optimizer=None):
    training = optimizer is not None
    model.train(training)
    starts = torch.arange(len(windows),device=series.device) + (bounds[split]-96 if split else 0)
    bank, donor_ids = donors(series,starts,bounds[1],epoch if training else 0,split)
    aux_target, aux_valid = tables
    totals = torch.zeros(4,3,device=series.device,dtype=torch.float64)
    aux_totals = torch.zeros(2,2,device=series.device,dtype=torch.float64)
    n_aux = 0
    signatures = []
    first = None
    for x,y,mask,ids in data.batches(windows,"forecast",split,epoch):
        assert mask.all()
        if training:
            if first is None:
                first = batch_hash(ids,mask,x,y)
            signatures.append(torch.cat((ids,mask.flatten(1).to(torch.int32).sum(1))))
            optimizer.zero_grad(set_to_none=True)
        orig = starts[ids]+95
        valid = aux_valid[orig]
        nvalid = valid.sum().clamp_min(1)
        drop = F.dropout(x.new_ones(len(x),96,128), p=.1, training=training)
        for offset in range(0,len(x),24):
            sl = slice(offset,offset+24)
            inputs = x[sl]
            donor = bank[donor_ids[ids[sl]]] if shuffled else inputs
            prediction, aux = model(inputs, donor, shuffled, drop[sl])
            err = prediction-y[sl]
            target = aux_target[orig[sl]]
            per = auxiliary_mse(aux,target,model.membership)
            if training:
                loss = err.square().sum()/y.numel() + .1*(per*valid[sl,None]).sum()/(2*nvalid)
                loss.backward()
            with torch.no_grad():
                for k,v in enumerate((err.square(), err.abs(), mask[sl])):
                    totals[:,k] += v.reshape(len(inputs),4,-1).sum((0,2),dtype=torch.float64)
                aux_totals[0] += (per*valid[sl,None]).sum(0,dtype=torch.float64)
                aux_totals[1] += (target.square().mean(1)*valid[sl,None]).sum(0,dtype=torch.float64)
            n_aux += int(valid[sl].sum())
        if training:
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
            optimizer.step()
    assert totals.isfinite().all() and aux_totals.isfinite().all() and n_aux>0
    total = totals.sum(0)
    stats = dict(mse=(total[0]/total[2]).item(), mae=(total[1]/total[2]).item(),
                 blocks=(totals[:,0]/totals[:,2]).tolist(), count=int(total[2]), aux_windows=n_aux,
                 aux_mse=(aux_totals[0]/n_aux).tolist(), own_only_mse=(aux_totals[1]/n_aux).tolist())
    if training:
        stats["order"] = dict(first=first,order=batch_hash(torch.cat(signatures)))
    return stats


def train(arm, groups, windows, series, bounds, tables, reference, root):
    folder = root/arm
    folder.mkdir(parents=True,exist_ok=True)
    model = GroupStateForecast(groups).cuda()
    data.fix(root/"initial.json",dict(model=state_hash(model.state_dict()),
                                     native=state_hash(model.native.state_dict())))
    assert state_hash(model.native.state_dict()) == reference["initial"]["native"]
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    result, best_file, last = [folder/name for name in ("result.json","best.pt","resume.pt")]
    if result.exists():
        rec=data.read(result)
        assert data.sha(best_file)==rec["sha"]
        return rec
    history, best, at = [],float("inf"),0
    if last.exists():
        ck = torch.load(last,weights_only=True,map_location="cpu")
        history,best,at = ck["history"],ck["best"],ck["at"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        data.save(best_file,ck["best_model"])
    for ep in range(len(history)+1,31):
        if ep-1-at>=10:
            break
        torch.manual_seed(2021+ep)
        args = (series,bounds,tables)
        tr = run_epoch(model,windows[0],*args,0,ep,arm=="shuffled",opt)
        order = tr.pop("order")
        if str(ep) in reference["orders"]:
            assert order == reference["orders"][str(ep)]
        data.fix(root/"orders"/f"{ep}.json",order)
        with torch.no_grad():
            val = run_epoch(model,windows[1],*args,1,0,arm=="shuffled")
        if val["mse"]<=best:
            best,at=val["mse"],ep
            data.save(best_file,model.state_dict())
        history.append(dict(epoch=ep,train=tr,val=val,**order))
        data.save(last,dict(history=history,best=best,at=at,model=model.state_dict(),
                            optimizer=opt.state_dict(),best_model=torch.load(best_file,weights_only=True,map_location="cpu")))
        data.put(folder/"history.json",history)
        print(arm,ep,round(val["mse"],5),at,flush=True)
    assert at==max(range(len(history)),key=lambda i:(-history[i]["val"]["mse"],i))+1
    model.load_state_dict(torch.load(best_file,weights_only=True))
    with torch.no_grad():
        test = run_epoch(model,windows[2],series,bounds,tables,2,0,arm=="shuffled")
    rec=dict(epoch=at,epochs=len(history),val=history[at-1]["val"],test=test,
             train=history[at-1]["train"],sha=data.sha(best_file),parameters=sum(p.numel() for p in model.parameters()))
    data.put(result,rec)
    return rec


def main():
    root=data.RUN
    root.mkdir(exist_ok=True,parents=True)
    with (root/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        here=Path(__file__).resolve().parent
        files=[here/n for n in ("observer.py","run.py","README.md")]
        files += [data.HERE/n for n in ("readout.py","data.py","reference274.json","graphs/ETTh2.json")]
        files += [here.parent/n for n in ("model.py","helpers.py","relational_scan_266.py")]
        data.fix(root/"plan.json",{str(f.relative_to(here.parent)):data.sha(f) for f in files})
        reference=data.read(data.HERE/"reference274.json")
        series,bounds,groups=data.load("ETTh2")
        assert groups==reference["groups"]
        resid,valid,audit=residual_targets(series,bounds[1])
        series=series.cuda()
        windows=data.windows(series,bounds,"forecast")
        check=precheck(GroupStateForecast(groups).cuda(),windows[0][:3,:96],groups,reference)
        data.put(root/"checks.json",dict(groups=groups,ridge_fits=audit,**check))
        print("CHECKS PASSED",check,flush=True)
        rows={arm:train(arm,groups,windows,series,bounds,(resid,valid),reference,root)
              for arm in ("real","shuffled")}
        assert rows["real"]["parameters"]==rows["shuffled"]["parameters"]
        assert rows["real"]["test"]["own_only_mse"]==rows["shuffled"]["test"]["own_only_mse"]
        data.put(root/"results.json",rows)
        print("COMPLETE",json.dumps(rows),flush=True)


if __name__=="__main__":
    main()
