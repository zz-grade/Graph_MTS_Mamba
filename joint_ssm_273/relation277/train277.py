"""Batch 277. Matched frozen-backbone comparison. Training loop adapted from frozen271/train.py."""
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
FROZEN = HERE.parent/'frozen271'
sys.path[:0] = [str(HERE.parent), str(FROZEN)]
from relation import ARMS, upgrade
from run import ROOT, CORES, load_data, file_hash, evaluate, read, save, batches
from helpers import capture_rng, digest, reset, restore_rng, state_hash
from selection import NOTICE, AuthorSelector
from model271 import backbone, attach, blocks, restore, trainable


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def frozen_hash(net):
    return state_hash({**net.native.state_dict(),
                       **{'embedding.' + k: v for k, v in net.embedding.state_dict().items()}})


def stage(cfg, spec, data, hashes, output, source, pure=None, check=False, variant='no_feedback'):
    kind, name, opt = spec['kind'], cfg['dataset'], cfg['train']
    enhanced = pure is not None
    arm = variant if enhanced else 'pure'
    root = output / name / kind
    folder = root / arm
    size = opt['batch_size']
    micro = size if spec['source']==267 else cfg['micro']
    train, test = [DataLoader(ds, batch_size=size, shuffle=(i==0), num_workers=0,
                              drop_last=False) for i,ds in enumerate(data)]
    net = backbone(cfg, kind)
    baseline = None
    paired = []
    if enhanced:
        if not check:
            path = root/'pure'/'best.pt'
            if file_hash(path) != pure['sha256']:
                raise RuntimeError('Invalid pure checkpoint')
            restore(net,load(path))
            paired = read(root/'pure'/'history.json')
        baseline = state_hash(net.state_dict())
        net = attach(net,cfg['members'],spec)
        if arm != 'no_feedback':
            net = upgrade(net, arm)
        if frozen_hash(net)!=baseline:
            raise RuntimeError('Backbone changed while attaching graph')
    identity = dict(source=source, config=digest(cfg), data=hashes, kind=kind, arm=arm,
                    dims=[16,32,128] if enhanced else None, seed=2021, initial=cfg['initial'][kind],
                    micro=micro, trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                    parent_batch=spec['source'], baseline=baseline, notice=NOTICE,
                    matches_historical_base=(baseline==spec['historical_base']) if enhanced else None,
                    branch=spec['branch'] if enhanced else None,
                    control_init=state_hash(net.graph.control.state_dict()) if arm in ARMS else None)
    parts = blocks(net)
    assert {id(p) for block in parts for p in block.parameters()} == {
        id(p) for p in net.parameters() if p.requires_grad}
    opts = [torch.optim.RAdam(block.parameters(),lr=opt['learning_rate'],
                              weight_decay=opt['weight_decay']) for block in parts]
    if check:
        reset()
        order = [idx.tolist() for *_,idx in train]
        if digest(order)!=spec['first_order']:
            raise RuntimeError('TRAIN order mismatch')
        x,mask,y,_=next(batches(train))
        x,mask,y=x[:micro],mask[:micro],y[:micro]
        net.train()
        if enhanced:
            with torch.no_grad():
                expected=net.native(net.embedding(x),mask)
                torch.testing.assert_close(net(x,mask),expected,rtol=0,atol=0)
                net.read_pair.weight[:,128:].copy_(torch.eye(128,device=x.device)*0.25)
        F.cross_entropy(net(x,mask),y.cuda()).backward()
        for block in parts:
            nn.utils.clip_grad_norm_(block.parameters(),4.,error_if_nonfinite=True)
        if enhanced:
            assert not net.native.training and not net.embedding.training
            assert net.graph.fields.weight.grad.norm()>0 and frozen_hash(net)==baseline
        if arm in ARMS:
            ctrl=net.graph.control
            assert ctrl.step_head.weight.grad.norm()>0
            assert ctrl.log_rate.grad.norm()>0
            if ctrl.write_head is not None:
                assert ctrl.write_head.weight.grad.norm()>0
        print('CHECK OK',name,kind,arm,identity['trainable'],flush=True)
        return identity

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
        return rec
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
        z0=load(root/'pure'/'logits.pt')
        if (not torch.equal(z.argmax(-1),z0.argmax(-1)) or abs(zero['loss']-pure['best']['loss'])>=1e-5):
            raise RuntimeError('Frozen checkpoint replay differs from paired pure')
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
        for x,m,y,idx in batches(train):
            order.append(idx.tolist())
            for optimizer in opts:
                optimizer.zero_grad(set_to_none=True)
            step=micro if enhanced else size
            for xx,mm,yy in zip(x.split(step),m.split(step),y.split(step),strict=True):
                loss=F.cross_entropy(net(xx,mm),yy.cuda())
                (loss*(len(xx)/len(x))).backward()
            for block,optimizer in zip(parts,opts,strict=True):
                nn.utils.clip_grad_norm_(block.parameters(),4.,error_if_nonfinite=True)
                optimizer.step()
        sig=digest(order)
        if ((ep==1 and sig!=spec['first_order']) or
                (ep<=len(paired) and sig!=paired[ep-1]['order'])):
            raise RuntimeError(f'TRAIN order mismatch at epoch {ep}')
        first,_=evaluate(net,test,micro)
        second,_=evaluate(net,test,micro)
        if first['correct']!=second['correct']:
            raise RuntimeError('TEST passes disagree')
        if selector.observe(first['accuracy'],first['loss'],ep):
            save(best,trainable(net))
        hist.append(dict(epoch=ep,order=sig,selection=first,report=second))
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
    if arm in ARMS:
        # Same first TRAIN examples for both variants. Never use for checkpoint selection.
        x,lengths,*_=data[0].tensors
        x=x[:micro].cuda()
        mask=(torch.arange(x.size(1))[None,:]<lengths[:micro,None]).cuda().float()
        rec['train_probe']=dict(n=len(x),**net.graph.inspect(x,mask))
    save(result,rec)
    print('DONE',name,kind,arm,reported,flush=True)
    return rec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'runs'/'relation277')
    parser.add_argument('--datasets',nargs='+',default=['RacketSports'])
    parser.add_argument('--cores',nargs='+',choices=CORES,default=['lru'])
    parser.add_argument('--check',action='store_true',help='Input and gradient checks only. No fits or writes.')
    args=parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('Linux CUDA required')
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    print(NOTICE,flush=True)
    archive=read(FROZEN/'archive.json')
    source=digest({str(f.relative_to(ROOT)):file_hash(f) for f in
                   [*ROOT.glob('*.py'),*FROZEN.glob('*.py'),*HERE.glob('*.py'),FROZEN/'archive.json'] if f.name!='sync_progress.py'})
    names=read(ROOT/'configs/uea30.json')
    for name in (names if args.datasets==['all'] else args.datasets):
        if name not in names:
            parser.error('Unknown dataset '+name)
        cfg=read(ROOT/'configs'/f'{name}.json')
        with tempfile.TemporaryDirectory() as tmp:
            data,hashes=load_data(cfg,args.data_root,tmp)
            for kind in args.cores:
                spec=archive[name+'/'+kind]
                if digest(cfg)!=spec['config'] or kind!=spec['kind']:
                    raise RuntimeError('Config does not match batch 271')
                pure=stage(cfg,spec,data,hashes,args.out,source,check=args.check)
                if cfg['members']:
                    for variant in ('no_feedback',*ARMS):
                        stage(cfg,spec,data,hashes,args.out,source,pure,check=args.check,variant=variant)
                        if not args.check and variant != 'no_feedback':
                            pair=args.out/name/kind
                            prev='no_feedback' if variant=='coupled' else 'coupled'
                            old=read(pair/prev/'history.json')
                            new=read(pair/variant/'history.json')
                            if any(a['order']!=b['order'] for a,b in zip(old,new)):
                                raise RuntimeError(f'Differing branch sample orders: {prev} vs {variant}')
                else:
                    print(name,kind,'empty graph, use pure directly')
                gc.collect()
                torch.cuda.empty_cache()
            del data


if __name__=='__main__':
    main()
