"""Batch 279. Fit a fresh no-carry branch to each original frozen 271 base."""
import fcntl, time, traceback
import argparse
import gc
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent), str(HERE.parent/'frozen271')]
from instant import install, check_equations
from run import ROOT, CORES, load_data, file_hash, evaluate, read, save, batches
from helpers import capture_rng, digest, reset, restore_rng, state_hash
from selection import NOTICE, AuthorSelector
from model271 import backbone, attach, blocks, restore, trainable


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def frozen_hash(net):
    return state_hash({**net.native.state_dict(),
                       **{'embedding.' + k: v for k, v in net.embedding.state_dict().items()}})



def prior(root,arm):
    d=root/arm
    m=read(d/'metrics.json')
    assert file_hash(d/'best.pt')==m['sha256']
    return m

def orders(root, arm):
    d=root/arm
    h=read(d/'history.json')
    return [row['order'] if 'order' in row else read(d/'orders'/f'{i}.json')['order']
            for i,row in enumerate(h,1)]

def stage(cfg,spec,data,hashes,output,source,root):
    kind,name,opt=spec['kind'],cfg['dataset'],cfg['train']
    assert opt['seed']==2021 and opt['patience']==10 and opt['grad_clip']==4.
    arm='instant_no_feedback'
    folder=output/name/kind/arm
    pure=prior(root,'pure')
    p=load(root/'pure'/'logits.pt')
    y=data[1].tensors[2]
    assert pure.get('labels',y.tolist())==y.tolist()
    assert (p.softmax(-1).argmax(-1)==y).sum().item()==pure['best']['correct']
    n=len(y)
    common=dict(dataset=name,kind=kind,groups=len(cfg['members']),n=n,pure=pure['best']['correct'],
                pilot=name in read(ROOT/'configs/uea30.json')[:5],source_batch=spec['source'])
    if not cfg['members']:
        assert name=='Libras'
        return dict(**common,memory=common['pure'],instant=common['pure'],fallback=True)
    ref=prior(root,'no_feedback')
    init=root/'no_feedback'/'initialization.json'
    if init.exists():
        info=read(init)
        assert info['members']==cfg['members'] and info['branch']==spec['branch']
        assert info['frozen']==pure['sha256'] and info['baseline']==spec['historical_base']
    else:
        assert ref['branch']==spec['branch'] and ref['baseline']==spec['historical_base']
        assert ref['data']==pure['data']==hashes
    assert ref.get('labels',y.tolist())==y.tolist()
    memory=load(root/'no_feedback'/'logits.pt')
    pm=memory.softmax(-1).argmax(-1)
    assert (pm==y).sum().item()==ref['best']['correct']
    paired=[orders(root,a) for a in ('pure','no_feedback')]
    size=opt['batch_size']
    micro=size if spec['source']==267 else cfg['micro']
    train,test=[DataLoader(ds,batch_size=size,shuffle=(i==0),num_workers=0,drop_last=False)
                for i,ds in enumerate(data)]
    net=backbone(cfg,kind)
    restore(net,load(root/'pure'/'best.pt'))
    baseline=state_hash(net.state_dict())
    assert baseline==spec['historical_base']
    net=install(attach(net,cfg['members'],spec))
    assert frozen_hash(net)==baseline
    assert [net.graph.groups[i]['nodes'] for i in net.graph.slots]==cfg['members']
    enhanced=True
    identity = dict(source=source, config=digest(cfg), data=hashes, kind=kind, arm=arm,
                    dims=[16,32,128] , seed=2021, initial=cfg['initial'][kind],
                    micro=micro, trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                    parent_batch=spec['source'], baseline=baseline, notice=NOTICE,
                    matches_historical_base=True,
                    branch=spec['branch'], parent_memory=ref['sha256'], parent_pure=pure['sha256'])
    parts = blocks(net)
    assert {id(p) for block in parts for p in block.parameters()} == {
        id(p) for p in net.parameters() if p.requires_grad}
    opts = [torch.optim.RAdam(block.parameters(),lr=opt['learning_rate'],
                              weight_decay=opt['weight_decay']) for block in parts]
    folder.mkdir(parents=True, exist_ok=True)
    best,resume,result,manifest,histfile = (folder/f for f in
        ('best.pt','resume.pt','metrics.json','manifest.json','history.json'))
    if manifest.exists():
        # Two completed trajectories predate the fix to the post-training flip counter.
        old=read(manifest)
        if (name=='RacketSports' and kind in ('lru','mamba2') and
                old['source']=='b19659150a8d9c0ae8b1e10133d236a38ce7c16df0af92b2c9440f02af0db792'):
            identity['source']=old['source']
        if old!=identity:
            raise RuntimeError(f'Different experiment in {folder}. Choose a separate --out.')
    elif any(folder.iterdir()):
        raise RuntimeError(f'Unrecognized output folder {folder}')
    else:
        save(manifest,identity)
    if result.exists():
        rec=read(result)
        if (any(rec[k]!=v for k,v in identity.items()) or file_hash(best)!=rec['sha256']
                or len(read(histfile))!=rec['epochs']):
            raise RuntimeError(f'Invalid prior run in {folder}')
        print('Already completed',name,kind,arm,rec['best'],flush=True)
        return read(folder/'comparison.json')
    if enhanced:
        # Zero-initialized graph read must leave the frozen input unchanged.
        def same_tokens(model,args):
            torch.testing.assert_close(args[0],expected[0],rtol=0,atol=0)
        expected=[]
        h1=net.register_forward_pre_hook(lambda m,a: expected.append(m.embedding(a[0])))
        h2=net.native.register_forward_pre_hook(same_tokens)
        h3=net.register_forward_hook(lambda m,a,o: expected.clear())
        try:
            zero,z=evaluate(net,test,micro)
        finally:
            for h in (h1,h2,h3): h.remove()
        z0=p
        if (not torch.equal(z.argmax(-1),z0.argmax(-1)) or abs(zero['loss']-pure['best']['loss'])>=1e-5):
            raise RuntimeError('Frozen checkpoint replay differs from paired pure')
        if not torch.allclose(z,z0,rtol=1e-5,atol=2e-6):
            class Direct(nn.Module):
                def forward(self,x,m):
                    return net.native(net.embedding(x),m,None,None)
            _,direct=evaluate(Direct(),test,micro)
            torch.testing.assert_close(z,direct,rtol=0,atol=0)
        save(folder/'identity.json',dict(max_error=float((z-z0).abs().max()),tokens_exact=True))
    selector=AuthorSelector(patience=10)
    hist=[]
    reset()
    if resume.exists():
        ck=load(resume)
        restore(net,ck['weights'])
        for optimizer,state in zip(opts,ck['opts'],strict=True):
            optimizer.load_state_dict(state)
        selector.__dict__.update(ck['selector'])
        hist=ck['hist']
        restore_rng(ck['rng'])
        save(histfile,hist)
        del ck
    for ep in range(len(hist)+1,opt['epochs']+1):
        if selector.stopped:
            break
        net.train()
        order=[]
        grad=torch.zeros(5,device="cuda")
        for x,m,y,idx in batches(train):
            order.append(idx.tolist())
            for optimizer in opts:
                optimizer.zero_grad(set_to_none=True)
            step=micro if enhanced else size
            for xx,mm,yy in zip(x.split(step),m.split(step),y.split(step),strict=True):
                loss=F.cross_entropy(net(xx,mm),yy.cuda())
                (loss*(len(xx)/len(x))).backward()
            grad+=net.graph.fields.weight.grad.detach().view(5,-1).norm(dim=1)
            for block,optimizer in zip(parts,opts,strict=True):
                nn.utils.clip_grad_norm_(block.parameters(),4.,error_if_nonfinite=True)
                optimizer.step()
        assert grad[3:].sum().item()==0
        sig=digest(order)
        if ((ep==1 and sig!=spec['first_order']) or
                any(ep<=len(s) and sig!=s[ep-1] for s in paired)):
            raise RuntimeError(f'TRAIN order mismatch at epoch {ep}')
        first,_=evaluate(net,test,micro)
        second,_=evaluate(net,test,micro)
        if first['correct']!=second['correct']:
            raise RuntimeError('TEST passes disagree')
        if selector.observe(first['accuracy'],first['loss'],ep):
            save(best,trainable(net))
        hist.append(dict(epoch=ep,order=sig,grads=grad.tolist(),selection=first,report=second))
        save(resume,dict(weights=trainable(net),opts=[o.state_dict() for o in opts],
                         selector=vars(selector),hist=hist,rng=capture_rng()))
        save(histfile,hist)
        print(name,kind,arm,ep,second['correct'],selector.best_epoch,flush=True)
    restore(net,load(best))
    measured,z=evaluate(net,test,micro)
    reported=hist[selector.best_epoch-1]['report']
    if measured['correct']!=reported['correct'] or abs(measured['loss']-reported['loss'])>=1e-5:
        raise RuntimeError('Best checkpoint replay failed')
    if enhanced and frozen_hash(net)!=baseline:
        raise RuntimeError('Frozen tensors changed')
    save(folder/'logits.pt',z)
    rec=dict(**identity,best=reported,best_epoch=selector.best_epoch,
             epochs=len(hist),sha256=file_hash(best))
    y=data[1].tensors[2]  # Test labels, independent of the last training minibatch.
    pi=z.softmax(-1).argmax(-1)
    assert int((pi==y).sum())==reported['correct']
    comparison=dict(**common,memory=ref['best']['correct'],instant=reported['correct'],fallback=False,
          changed=int((pi!=pm).sum()),fixed=int(((pi!=y)&(pm==y)).sum()),
          harmed=int(((pi==y)&(pm!=y)).sum()),logit_mae=float((z-memory).abs().mean()),
          gradients=[sum(h['grads'][i] for h in hist) for i in range(5)],
          orders_checked=[min(len(hist),len(s)) for s in paired],epochs=len(hist),best_epoch=selector.best_epoch)
    assert comparison['fixed']-comparison['harmed']==comparison['memory']-comparison['instant']
    save(folder/'comparison.json',comparison)
    save(result,rec)
    print('DONE',name,kind,arm,reported,flush=True)
    return comparison



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--prior',action='append',type=Path,required=True)
    parser.add_argument('--datasets',nargs='+',default=['all'])
    parser.add_argument('--cores',nargs='+',choices=CORES,default=CORES)
    args=parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    print(NOTICE,flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    lock=(args.out/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_equations()
    archive=read(ROOT/'frozen271'/'archive.json')
    source=digest({str(f.relative_to(ROOT)):file_hash(f) for f in
                   [*ROOT.glob('*.py'),*(ROOT/'frozen271').glob('*.py'),ROOT/'frozen271/archive.json',
                    HERE/'instant.py',HERE/'train.py'] if f.name!='sync_progress.py'})
    names=read(ROOT/'configs/uea30.json')
    selected=names if args.datasets==['all'] else args.datasets
    assert set(selected)<=set(names)
    rows,failed=[],[]
    def status(state,name='',kind=''):
        save(args.out/'status.json',dict(state=state,dataset=name,core=kind,updated=time.time(),
                completed=sum(not x['fallback'] for x in rows),rows=len(rows),failed=failed,source=source))
    for name in selected:
        cfg=read(ROOT/'configs'/f'{name}.json')
        status('loading',name)
        print('LOADING',name,flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                data,hashes=load_data(cfg,args.data_root,tmp)
            except Exception as e:
                traceback.print_exc()
                failed.append([name,'data',repr(e)[:350]])
                continue
            for kind in args.cores:
                if (args.out/'pause').exists():
                    status('paused',name,kind)
                    return
                status('training',name,kind)
                started=time.time()
                try:
                    spec=archive[name+'/'+kind]
                    assert digest(cfg)==spec['config'] and kind==spec['kind']
                    roots=[d/name/kind for d in args.prior if (not d.name[:3].isdigit() or d.name.startswith(str(spec['source']))) and (d/name/kind/'pure'/'metrics.json').exists()
                           and (not cfg['members'] or (d/name/kind/'no_feedback'/'metrics.json').exists())]
                    if len(roots)!=1: raise RuntimeError(f'Expected one archive pair for {name}/{kind}, got {roots}')
                    row=stage(cfg,spec,data,hashes,args.out,source,roots[0])
                    rows.append(row)
                    save(args.out/'pairs.json',rows)
                    print('PAIRED',len(rows),name,kind,row['memory'],row['instant'],row['n'],round(time.time()-started,2),flush=True)
                except Exception as e:
                    traceback.print_exc()
                    failed.append([name,kind,repr(e)[:350]])
                gc.collect()
                torch.cuda.empty_cache()
            del data
    status('incomplete' if failed else 'complete')
    if failed: raise RuntimeError(failed)

if __name__=='__main__':
    main()
