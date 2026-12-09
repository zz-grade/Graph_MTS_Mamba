"""Matched spatial controls for 279, with frozen weights and no independent relation carry."""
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
sys.path.insert(0,str(HERE.parent/'ablation279'))
from plan import design, PANEL, ARMS
from instant import install, check_equations
from run import ROOT, CORES, load_data, file_hash, evaluate, read, save as atomic_save, batches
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


def save(path,obj):
    for attempt in range(10):
        try:
            return atomic_save(path,obj)
        except PermissionError:
            if attempt==9: raise
            time.sleep(min(1.,.03*2**attempt))


def check_route(net,r):
    assert net.graph.ids.tolist()==r['ids']
    assert net.graph.incidence.tolist()==r['incidence']
    assert net.memberships==r['slots'] and net.graph.mode=='no_feedback'
    assert list(net.outputs.keys())==list(map(str,r['ids']))
    for i in r['ids']:
        assert net.outputs[str(i)].in_features==32*len(r['slots'][i])
    if hasattr(net,'fanins'):
        for ids,idx,slots in net.fanins:
            assert ids==idx.tolist()
            assert slots.tolist()==[slot for i in ids for slot in r['slots'][i]]


def model(cfg,spec,weights,variant=None):
    net=backbone(cfg,spec['kind'])
    restore(net,weights)
    assert state_hash(net.state_dict())==spec['historical_base']
    groups=cfg['members'] if variant is None else variant['readers']
    net=install(attach(net,groups,spec))
    if variant is not None and variant['members']!=groups:
        assert all(g==net.graph.ids.tolist() for g in variant['members'])
        net.graph.incidence.fill_(1.)
    assert frozen_hash(net)==spec['historical_base']
    net.eval()
    return net


@torch.no_grad()
def probe(net,x,m):
    z=net.graph.signals(x,m)
    # Align by the actual ordered input of each owner, before the 128-dimensional projection.
    return torch.cat([z[:,:,slots].flatten(2) for slots in net.memberships if slots],-1)


def stage(cfg,spec,data,hashes,output,source,root,parent,arm,check):
    kind,name,opt=spec['kind'],cfg['dataset'],cfg['train']
    assert opt['seed']==2021 and opt['patience']==10 and opt['grad_clip']==4.
    folder=output/name/kind/arm
    pure=prior(root,'pure')
    p=load(root/'pure'/'logits.pt')
    labels=data[1].tensors[2]
    assert pure.get('labels',labels.tolist())==labels.tolist()
    n=len(labels)
    assert int((p.softmax(-1).argmax(-1)==labels).sum())==pure['best']['correct']
    old=parent/name/kind
    ref=prior(old,'instant_no_feedback')
    refdir=old/'instant_no_feedback'
    original=load(refdir/'logits.pt')
    pm=original.softmax(-1).argmax(-1)
    assert (pm==labels).sum().item()==ref['best']['correct']
    assert ref['config']==digest(cfg)==spec['config'] and ref['seed']==2021
    assert ref['data']==hashes==read(ROOT/'ablation279/original_data.json')[name]
    assert ref['baseline']==spec['historical_base'] and ref['branch']==spec['branch']
    assert ref['parent_pure']==pure['sha256'] and ref['dims']==[16,32,128]
    paired=[orders(root,'pure'),orders(old,'instant_no_feedback')]
    size=opt['batch_size']
    micro=size if spec['source']==267 else cfg['micro']
    assert ref['micro']==micro
    train,test=[DataLoader(ds,batch_size=size,shuffle=(i==0),num_workers=0,drop_last=False)
                for i,ds in enumerate(data)]
    plan=design(name)
    variant=plan['variants'][arm]
    weights=load(root/'pure'/'best.pt')
    base=model(cfg,spec,weights)
    check_route(base,plan['base'])
    net=model(cfg,spec,weights,variant)
    check_route(net,variant['routing'])
    assert state_hash(trainable(base))==state_hash(trainable(net))==spec['branch']
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==ref['trainable']
    xx,ll,_,_=data[0][:min(16,len(data[0]))]
    x=xx.cuda()
    m=(torch.arange(x.shape[1])[None,:]<ll[:,None]).float().cuda()
    q=probe(base,x,m)
    z=probe(net,x,m)
    relative=float((q-z).norm()/q.norm().clamp_min(1e-12))
    assert relative>0 and torch.isfinite(z).all()
    del base,q,z
    baseline=spec['historical_base']
    enhanced=True
    identity=dict(source=source,config=digest(cfg),data=hashes,kind=kind,arm=arm,
                  dims=ref['dims'],seed=2021,initial=cfg['initial'][kind],micro=micro,
                  trainable=ref['trainable'],baseline=baseline,notice=NOTICE,branch=spec['branch'],
                  parent_pure=pure['sha256'],parent_279=ref['sha256'],routing=digest(variant))
    if check:
        reset()
        assert digest([idx.tolist() for *_,idx in train])==spec['first_order']
        net.train()
        assert not net.embedding.training and not net.native.training
        with torch.no_grad():
            torch.testing.assert_close(net(x,m),net.native(net.embedding(x),m,None,None),rtol=0,atol=0)
            net.read_pair.weight[:,128:].copy_(torch.eye(128,device=x.device)*0.25)
        F.cross_entropy(net(x,m),data[0].tensors[2][:len(x)].cuda()).backward()
        grad=net.graph.fields.weight.grad.reshape(5,-1).norm(dim=1)
        assert torch.isfinite(grad).all() and grad[3:].sum()==0 and grad[:3].min()>0
        assert frozen_hash(net)==baseline
        print('CHECK',name,kind,arm,relative,flush=True)
        return dict(dataset=name,kind=kind,arm=arm,relative=relative)
    parts = blocks(net)
    assert {id(p) for block in parts for p in block.parameters()} == {
        id(p) for p in net.parameters() if p.requires_grad}
    opts = [torch.optim.RAdam(block.parameters(),lr=opt['learning_rate'],
                              weight_decay=opt['weight_decay']) for block in parts]
    folder.mkdir(parents=True, exist_ok=True)
    best,resume,result,manifest,histfile = (folder/f for f in
        ('best.pt','resume.pt','metrics.json','manifest.json','history.json'))
    if manifest.exists():
        if read(manifest)!=identity:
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
    y=labels
    pi=z.softmax(-1).argmax(-1)
    assert int((pi==y).sum())==reported['correct']
    comparison=dict(dataset=name,kind=kind,arm=arm,n=n,pure=pure['best']['correct'],
          original=ref['best']['correct'],control=reported['correct'],relative=relative,
          changed=int((pi!=pm).sum()),fixed=int(((pi!=y)&(pm==y)).sum()),
          harmed=int(((pi==y)&(pm!=y)).sum()),logit_mae=float((z-original).abs().mean()),
          gradients=[sum(h['grads'][i] for h in hist) for i in range(5)],
          orders_checked=[min(len(hist),len(s)) for s in paired],epochs=len(hist),best_epoch=selector.best_epoch)
    assert comparison['fixed']-comparison['harmed']==comparison['original']-comparison['control']
    save(folder/'comparison.json',comparison)
    save(result,rec)
    return comparison

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--prior',action='append',type=Path,required=True)
    parser.add_argument('--datasets',nargs='+',default=['all'])
    parser.add_argument('--cores',nargs='+',choices=CORES,default=CORES)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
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
                    ROOT/'ablation279/instant.py',HERE/'plan.py',HERE/'train.py'] if f.name!='sync_progress.py'})
    names=read(ROOT/'configs/uea30.json')
    selected=PANEL if args.datasets==['all'] else args.datasets
    assert set(selected)<=set(PANEL)<=set(names)
    save(args.out/'plans.json',{n:design(n) for n in selected})
    rows,failed=[],[]
    def status(state,name='',kind=''):
        save(args.out/'status.json',dict(state=state,dataset=name,core=kind,updated=time.time(),
                completed=len(rows),rows=len(rows),failed=failed,source=source))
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
            for kind,arm in [(k,a) for k in args.cores for a in ARMS]:
                if (args.out/'pause').exists():
                    status('paused',name,kind)
                    return
                status('checking' if args.check else 'training',name,kind+'/'+arm)
                started=time.time()
                try:
                    spec=archive[name+'/'+kind]
                    assert digest(cfg)==spec['config'] and kind==spec['kind']
                    roots=[d/name/kind for d in args.prior if (not d.name[:3].isdigit() or d.name.startswith(str(spec['source']))) and (d/name/kind/'pure'/'metrics.json').exists()
                           and (not cfg['members'] or (d/name/kind/'no_feedback'/'metrics.json').exists())]
                    if len(roots)!=1: raise RuntimeError(f'Expected one archive pair for {name}/{kind}, got {roots}')
                    row=stage(cfg,spec,data,hashes,args.out,source,roots[0],args.parent,arm,args.check)
                    rows.append(row)
                    save(args.out/'pairs.json',rows)
                    if not args.check: print('PAIRED',len(rows),name,kind,arm,row['original'],row['control'],row['n'],round(time.time()-started,2),flush=True)
                except Exception as e:
                    traceback.print_exc()
                    failed.append([name,kind,arm,repr(e)[:350]])
                gc.collect()
                torch.cuda.empty_cache()
            del data
    status('incomplete' if failed else 'complete')
    if failed: raise RuntimeError(failed)

if __name__=='__main__':
    main()
