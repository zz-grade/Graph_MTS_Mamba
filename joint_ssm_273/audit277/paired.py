"""Verify batch 277 on the same small panel used by the design machine. No training."""
from pathlib import Path
import argparse
from statistics import mean
import sys
import tempfile
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import read, save, file_hash, digest, load_data, AuthorSelector, NOTICE


def load(p):
    return torch.load(p, map_location='cpu', weights_only=True)


def verify(folder, cfg, data, y, orders):
    rec = read(folder / 'metrics.json')
    assert all(rec[k] == v for k,v in read(folder / 'manifest.json').items())
    assert rec['sha256'] == file_hash(folder / 'best.pt')
    assert rec['seed'] == 2021 and rec['micro'] == cfg['train']['batch_size'] == 16
    assert rec['data'] == data and rec['config'] == digest(cfg)
    assert rec['initial'] == cfg['initial'][folder.parent.name]
    assert rec['kind'] == folder.parent.name and rec['arm'] == folder.name
    assert rec['notice'] == NOTICE
    hist = read(folder / 'history.json')
    assert len(hist) == rec['epochs']
    sel = AuthorSelector(patience=10)
    for i, h in enumerate(hist,1):
        assert i == h['epoch'] and not sel.stopped
        assert orders.setdefault(i,h['order']) == h['order'], (folder,i)
        for stage in ('selection','report'):
            b = h[stage]
            assert b['n'] == len(y) and b['correct']/len(y) == b['accuracy']
        a = h['selection']
        sel.observe(a['accuracy'],a['loss'],i)
    assert sel.stopped or len(hist)==cfg['train']['epochs']
    assert sel.best_epoch == rec['best_epoch']
    assert hist[sel.best_epoch-1]['report'] == rec['best']
    z = load(folder / 'logits.pt')
    assert torch.isfinite(z).all() and len(z)==len(y)
    pred = z.softmax(-1).argmax(-1)
    assert int((pred==y).sum()) == rec['best']['correct']
    loss=torch.stack([torch.nn.functional.cross_entropy(l,t) for l,t in zip(z.split(16),y.split(16))]).mean()
    assert abs(loss.item()-rec['best']['loss'])<1e-5
    if folder.name in ('coupled','independent'):
        assert rec['train_probe']['n']==16
        assert rec['train_probe']['write_gap']<1e-6 or folder.name=='independent'
    return rec,pred


def compare(a,b,y):
    old,new = a[1],b[1]
    good = int(((old!=y)&(new==y)).sum())
    bad = int(((old==y)&(new!=y)).sum())
    return dict(corrected=good, harmed=bad, changed=int((new!=old).sum()), pp=100*(good-bad)/len(y))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True,help='parent of frozen/ and joint/')
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    backend=args.out/'frozen'/'frozen_execution.json'
    execution=read(backend) if backend.exists() else {}
    for entry in execution.values():
        assert all(file_hash(ROOT/k)==v for k,v in entry['files'].items())
        assert entry['first_replay_epoch']>=1
    rows=[]
    sources={}
    for name in ['RacketSports','NATOPS','Handwriting']:
        cfg=read(ROOT/'configs'/f'{name}.json')
        with tempfile.TemporaryDirectory() as tmp:
            data, hashes=load_data(cfg,args.data_root,tmp)
            y=data[1].tensors[2]
            del data
        for core in ['lru','mamba2']:
            orders={}
            base=args.out/'frozen'/name/core/'pure'
            if args.partial and not (base/'metrics.json').exists():
                continue
            pure=verify(base,cfg,hashes,y,orders)
            for mode,ref in [('frozen','no_feedback'),('joint','ref')]:
                root=args.out/mode/name/core
                keys=(ref,'coupled','independent')
                if args.partial and not all((root/k/'metrics.json').exists() for k in keys):
                    continue
                trio=[verify(root/k,cfg,hashes,y,orders) for k in keys]
                r,c,i=trio
                for metrics,pred in trio:
                    assert sources.setdefault(mode,metrics['source'])==metrics['source']
                if mode=='joint':
                    assert len({a['shared_init'] for a,_ in trio})==1
                    assert all(a['replay']==r[0]['replay'] for a,_ in trio)
                else:
                    assert pure[0]['source']==sources[mode]
                    assert len({(a['baseline'],a['branch']) for a,_ in trio})==1
                row=dict(dataset=name,core=core,mode=mode,n=len(y),groups=len(cfg['members']),
                         historical=r[0].get('matches_historical_base'),
                         correct=[a['best']['correct'] for a,_ in [pure,*trio]],
                         accuracy=[a['best']['accuracy']*100 for a,_ in [pure,*trio]],
                         best_epoch=[a['best_epoch'] for a,_ in [pure,*trio]],
                         epochs=[a['epochs'] for a,_ in [pure,*trio]],
                         coupled_ref=compare(r,c,y),independent_ref=compare(r,i,y),
                         independent_coupled=compare(c,i,y),probes=[c[0]['train_probe'],i[0]['train_probe']])
                rows.append(row)
                print(name,core,mode,row['correct'],'fix/harm',[(row[k]['corrected'],row[k]['harmed']) for k in
                                                             ['coupled_ref','independent_ref','independent_coupled']])
    summary={}
    for mode in ['frozen','joint']:
        paired=[r for r in rows if r['mode']==mode]
        if not paired:
            continue
        avg=[mean(z) for z in zip(*(r['accuracy'] for r in paired))]
        out=dict(accuracy=avg)
        for k in ['coupled_ref','independent_ref','independent_coupled']:
            diff=[r[k]['pp'] for r in paired]
            out[k]=dict(pp=mean(diff),wtl=[sum(v>0 for v in diff),diff.count(0),sum(v<0 for v in diff)],
                        **{f:sum(r[k][f] for r in paired) for f in ('corrected','harmed','changed')})
        summary[mode]=out
        print(mode,out)
    if not args.partial:
        assert len(rows)==12
        save(args.out/'paired.json',dict(notice=NOTICE,columns=['pure','reference','coupled','independent'],
                                         sources=sources,rows=rows,summary=summary,frozen_execution=execution))


if __name__=='__main__':
    main()
