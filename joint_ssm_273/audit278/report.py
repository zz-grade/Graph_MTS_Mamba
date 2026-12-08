"""Audit saved checkpoints and predictions. No fitting, no checkpoint changes."""
from pathlib import Path
import sys
from statistics import mean
import argparse
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'audit277')]
from paired import verify,compare
from run import read,save,load_data,torch,NOTICE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data-root','previous','out'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    rows=[]
    source=set()
    for name in ['RacketSports','NATOPS','Handwriting']:
        cfg=read(ROOT/'configs'/f'{name}.json')
        with tempfile.TemporaryDirectory() as tmp:
            data,hashes=load_data(cfg,a.data_root,tmp)
            y=data[1].tensors[2]
            del data
        for k in ('lru','mamba2'):
            orders={}
            pure=verify(a.previous/'frozen'/name/k/'pure',cfg,hashes,y,orders)
            starts=set()
            for mode in ('frozen','joint'):
                ref=verify(a.previous/mode/name/k/('ref' if mode=='joint' else 'no_feedback'),cfg,hashes,y,orders)
                new=verify(a.out/mode/name/k/'conditional',cfg,hashes,y,orders)
                m=new[0]
                assert m['groups']==cfg['members'] and m['mode']==mode
                assert m['ref_sha']==ref[0]['sha256'] and m['pure_sha']==pure[0]['sha256']
                assert m['backbone_start']==(ref[0]['baseline'] if mode=='frozen' else ref[0]['initial'])
                starts.add(m['control_start'])
                source.add(m['source'])
                for prev,field in [(ref,'vs_ref'),(pure,'vs_pure')]:
                    for key,value in compare(prev,new,y).items():
                        assert abs(value-m[field][key])<1e-8
                row=dict(dataset=name,core=k,mode=mode,groups=len(cfg['members']),n=len(y),
                         correct=[v[0]['best']['correct'] for v in (pure,ref,new)],
                         accuracy=[100*v[0]['best']['accuracy'] for v in (pure,ref,new)],
                         **{key:m[key] for key in ('best_epoch','epochs','train_probe','vs_ref','vs_pure','trainable')})
                rows.append(row)
                print(name,k,mode,row['correct'],row['vs_ref']['pp'],row['vs_pure']['changed'])
            assert len(starts)==1
    # Pilot: last pair changed only the pre-fit zero-path check. No training code changed.
    assert len(source)==1 or source=={'a303fd3db9779b8766dffdf894580fab354fa80fe6beefb86495ae6347721cbe',
                                      '4b56d1ac3134a7ef5bc1565f11c1c3050f54ae8ab0885fb31e994e8665b6f3d7'}
    summary={}
    for mode in ('frozen','joint'):
        sub=[r for r in rows if r['mode']==mode]
        avg=[mean(v) for v in zip(*(r['accuracy'] for r in sub))]
        r=dict(accuracy=avg)
        for key in ('vs_ref','vs_pure'):
            diff=[x[key]['pp'] for x in sub]
            r[key]=dict(mean=mean(diff),wtl=[sum(d>0 for d in diff),diff.count(0),sum(d<0 for d in diff)],
                        per_core={k:mean(x[key]['pp'] for x in sub if x['core']==k) for k in ('lru','mamba2')})
        summary[mode]=r
        print(mode,r)
    save(a.out/'paired.json',dict(sources=sorted(source),notice=NOTICE,columns=['pure','ref','conditional'],
                                  rows=rows,summary=summary))


if __name__=='__main__':
    main()
