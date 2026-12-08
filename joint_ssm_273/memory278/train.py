"""278 pilot. Requires matching local 277 pure, frozen original and joint ref artifacts."""
import argparse
import gc
import tempfile
from conditional import HERE, ROOT, build, run, state_hash, torch, F, nn, Path
from run import read, save, digest, file_hash, reset, evaluate, batches, AuthorSelector, NOTICE
from helpers import capture_rng, restore_rng
from checks import check


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def previous(folder,cfg,kind,hashes):
    m=read(folder/'metrics.json')
    assert m['kind']==kind and m['arm']==folder.name and m['initial']==cfg['initial'][kind]
    assert m['data']==hashes and m['config']==digest(cfg) and m['seed']==2021
    assert m['notice']==NOTICE and m['micro']==16 and m['sha256']==file_hash(folder/'best.pt')
    h=read(folder/'history.json')
    assert len(h)==m['epochs'] and h[m['best_epoch']-1]['report']==m['best']
    return m,h


@torch.no_grad()
def probe(net,data):
    net.eval()
    x,n,*_=data[0].tensors
    x=x[:16].cuda()
    mask=(torch.arange(x.size(1))[None,:]<n[:16,None]).cuda().float()
    trace,blank={},{}
    z=net(x,mask,trace=trace)
    z0=net.native(x,mask)
    z1=net(x,mask,blank=True,trace=blank)
    live=mask.bool()
    a=net.controls.alpha.item()
    return dict(n=len(x),alpha=a,rel_readout=float((a*trace['extra'][live]).norm()/trace['base'][live].norm().clamp_min(1e-12)),
                write_change=float((trace['w']-blank['w'])[live].abs().mean()),
                read_change=float((trace['q']-blank['q'])[live].abs().mean()),
                state_off_logit_mae=float((z-z0).abs().mean()),relation_off_logit_mae=float((z-z1).abs().mean()),
                state_off_flips=int((z.argmax(-1)!=z0.argmax(-1)).sum()),
                relation_off_flips=int((z.argmax(-1)!=z1.argmax(-1)).sum()))


def experiment(args,cfg,data,hashes,kind,mode,source):
    ds,opt=cfg['dataset'],cfg['train']
    assert opt['batch_size']==16 and opt['seed']==2021 and opt['patience']==10
    base=args.previous/'frozen'/ds/kind/'pure'
    old=args.previous/mode/ds/kind/('ref' if mode=='joint' else 'no_feedback')
    pure,hp=previous(base,cfg,kind,hashes)
    ref,hr=previous(old,cfg,kind,hashes)
    net,donor=build(cfg,kind,mode,base/'best.pt',ref)
    if args.check:
        print(ds,kind,mode,flush=True)
        check(net,donor,data)
        return
    del donor
    native_hash=state_hash(net.native.state_dict())
    assert native_hash==(ref['baseline'] if net.frozen else ref['initial'])
    assert all(p.requires_grad!=net.frozen for p in net.native.parameters())
    arm='conditional'
    ident=dict(source=source,config=digest(cfg),data=hashes,kind=kind,mode=mode,arm=arm,
               initial=ref['initial'],backbone_start=native_hash,whole_init=state_hash(net.state_dict()),
               graph_start=state_hash(net.graph.state_dict()),control_start=state_hash(net.controls.state_dict()),
               groups=cfg['members'],dims=[16,32,128 if kind=='lru' else 8],seed=2021,micro=16,
               trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),notice=NOTICE,
               ref_sha=ref['sha256'],pure_sha=pure['sha256'])
    root=args.out/mode/ds/kind/arm
    root.mkdir(parents=True,exist_ok=True)
    manifest,resume,best,result=(root/f for f in ['manifest.json','resume.pt','best.pt','metrics.json'])
    if manifest.exists():
        assert read(manifest)==ident
    else:
        assert not any(root.iterdir())
        save(manifest,ident)
    if result.exists():
        assert file_hash(best)==read(result)['sha256']
        return
    train,test=[run.DataLoader(d,batch_size=16,shuffle=(i==0),num_workers=0,drop_last=False)
                for i,d in enumerate(data)]
    parts=[net.graph,net.controls] if net.frozen else [net]
    opts=[torch.optim.RAdam(p.parameters(),lr=opt['learning_rate'],weight_decay=opt['weight_decay']) for p in parts]
    selector=AuthorSelector(patience=10)
    hist=[]
    if net.frozen and not resume.exists():
        _,z=evaluate(net,test,16)
        # Separate zero-path identity from numerical drift across CUDA processes.
        native_score,native_z=evaluate(net.native,test,16)
        torch.testing.assert_close(z,native_z,atol=0,rtol=0)
        archived=load(base/'logits.pt')
        assert torch.equal(native_z.argmax(-1),archived.argmax(-1))
        assert abs(native_score['loss']-pure['best']['loss'])<1e-5
        save(root/'identity.json',dict(native_exact=True,changed=0,
                                      archive_max_abs=float((native_z-archived).abs().max()),
                                      loss_diff=native_score['loss']-pure['best']['loss']))
    reset(2021)
    if resume.exists():
        ck=load(resume)
        net.load_state_dict(ck['model'])
        for o,state in zip(opts,ck['opts'],strict=True):
            o.load_state_dict(state)
        selector.__dict__.update(ck['selector'])
        hist=ck['history']
        restore_rng(ck['rng'])
        save(root/'history.json',hist)
    print('START',ds,kind,mode,ident['trainable'],flush=True)
    for ep in range(len(hist)+1,opt['epochs']+1):
        if selector.stopped:
            break
        net.train()
        order=[]
        for x,m,y,idx in batches(train):
            order.append(idx.tolist())
            for op in opts:
                op.zero_grad(set_to_none=True)
            F.cross_entropy(net(x,m),y.cuda()).backward()
            for block,op in zip(parts,opts,strict=True):
                nn.utils.clip_grad_norm_(block.parameters(),opt['grad_clip'],error_if_nonfinite=True)
                op.step()
        sig=digest(order)
        for h in (hp,hr):
            if ep<=len(h):
                assert sig==h[ep-1]['order'],(ds,kind,mode,ep)
        first,_=evaluate(net,test,16)
        second,_=evaluate(net,test,16)
        if selector.observe(first['accuracy'],first['loss'],ep):
            save(best,net.state_dict())
        hist.append(dict(epoch=ep,order=sig,selection=first,report=second,alpha=net.controls.alpha.item()))
        save(resume,dict(model=net.state_dict(),opts=[o.state_dict() for o in opts],
                         selector=vars(selector),history=hist,rng=capture_rng()))
        save(root/'history.json',hist)
        print(ds,kind,mode,ep,second['correct'],selector.best_epoch,flush=True)
    net.load_state_dict(load(best))
    measured,z=evaluate(net,test,16)
    b=hist[selector.best_epoch-1]['report']
    assert measured['correct']==b['correct'] and abs(measured['loss']-b['loss'])<1e-5
    assert (state_hash(net.native.state_dict())==native_hash)==net.frozen
    label=data[1].tensors[2]
    new=z.softmax(-1).argmax(-1)
    def compare(path,other):
        prev=load(path/'logits.pt').softmax(-1).argmax(-1)
        assert int((prev==label).sum())==other['best']['correct']
        return dict(previous=other['best']['correct'],pp=100*(b['accuracy']-other['best']['accuracy']),
                    changed=int((prev!=new).sum()),corrected=int(((prev!=label)&(new==label)).sum()),
                    harmed=int(((prev==label)&(new!=label)).sum()))
    save(root/'logits.pt',z)
    rec=dict(**ident,best=b,best_epoch=selector.best_epoch,epochs=len(hist),sha256=file_hash(best),
             train_probe=probe(net,data),vs_ref=compare(old,ref),vs_pure=compare(base,pure))
    save(result,rec)
    print('DONE',ds,kind,mode,b,rec['vs_ref'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data-root','previous','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--check',action='store_true')
    p.add_argument('--modes',nargs='+',choices=['frozen','joint'],default=['frozen','joint'])
    p.add_argument('--cores',nargs='+',choices=['lru','mamba2'],default=['lru','mamba2'])
    args=p.parse_args()
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    print(NOTICE,flush=True)
    sources=[*ROOT.glob('*.py'),*HERE.glob('*.py'),ROOT/'frozen271/model271.py',ROOT/'frozen271/archive.json',
             *(ROOT/'mamba_ssm').rglob('*.py')]
    source=digest({str(f.relative_to(ROOT)):file_hash(f) for f in sources if f.name!='sync_progress.py'})
    for ds in ['RacketSports','NATOPS','Handwriting']:
        cfg=read(ROOT/'configs'/f'{ds}.json')
        with tempfile.TemporaryDirectory() as tmp:
            data,hashes=run.load_data(cfg,args.data_root,tmp)
            for k in args.cores:
                for mode in args.modes:
                    experiment(args,cfg,data,hashes,k,mode,source)
                    gc.collect()
                    torch.cuda.empty_cache()
            del data


if __name__=='__main__':
    main()
