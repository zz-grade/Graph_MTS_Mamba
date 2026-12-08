"""Optional CUDA graph execution for the relation277 frozen runner. The source of the training loop is unchanged."""
import argparse
import sys
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'joint277'),str(ROOT/'relation277')]
from adapter import ScanReplay
import train277
from relation import RelationGraph
from run import read, save, file_hash
import torch
from torch.nn import functional as F


class FastGraph(RelationGraph):
    def __init__(self, base, arm):
        super().__init__(base,arm)
        self.cache = ScanReplay()

    def signals(self,x,valid):
        s,ell=self.observations(x,valid)
        raw=self.cache(self.control,s,ell,valid)
        return F.layer_norm(raw,(self.width,))*valid[:,:,None,None]


def upgrade(net, arm):
    net.graph=FastGraph(net.graph,arm)
    return net


def exact(a,b,key=''):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and torch.equal(a,b),key
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),key
        for k in a:
            exact(a[k],b[k],key+'/'+str(k))
    elif isinstance(a,(tuple,list)):
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            exact(x,y,key+'/'+str(i))
    else:
        assert a==b,key


class Verified(Exception):
    pass


def main():
    train277.upgrade=upgrade
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--verify-prefix',type=Path,help='Compare a coupled checkpoint from epoch 1 in a temporary directory')
    p.add_argument('--out',type=Path,required=True)
    args,remaining=p.parse_known_args()
    paths=[Path(__file__).resolve(),ROOT/'joint277/adapter.py']
    info={str(f.relative_to(ROOT)):file_hash(f) for f in paths}
    if args.verify_prefix is None:
        note=args.out/'frozen_execution.json'
        record=read(note) if note.exists() else {}
        original=train277.stage
        def stage(*a,**kw):
            variant=kw.get('variant','')
            if variant in ('coupled','independent') and not kw.get('check'):
                dst=a[4]/a[0]['dataset']/a[1]['kind']/variant
                if not (dst/'metrics.json').exists():
                    key=str(dst.relative_to(args.out))
                    start=len(train277.load(dst/'resume.pt')['hist']) if (dst/'resume.pt').exists() else 0
                    if key in record:
                        assert record[key]['files']==info
                    else:
                        record[key]=dict(files=info,first_replay_epoch=start+1)
                        save(note,record)
            return original(*a,**kw)
        train277.stage=stage
        sys.argv=[sys.argv[0],*remaining,'--out',str(args.out)]
        train277.main()
        return
    src=args.verify_prefix.resolve()
    assert src.name=='coupled' and src.parents[2]==args.out.resolve()
    target=train277.load(src/'resume.pt')
    epochs=len(target['hist'])
    assert epochs>0
    print('Reference',src.parent.parent.name,src.parent.name,epochs,flush=True)
    def verify(path,obj):
        save(path,obj)
        if path.name=='resume.pt' and path.parent.name=='coupled':
            n=len(obj['hist'])
            exact(obj['hist'],target['hist'][:n],'history')
            if n==epochs:
                exact(train277.load(path),target)
                print('EXACT',epochs,'epochs including weights, optimizers, RNG, selector and both evaluations',flush=True)
                raise Verified
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        folder=root/src.parent.relative_to(args.out.resolve())
        for arm in ('pure','no_feedback'):
            shutil.copytree(src.parent/arm,folder/arm)
        train277.save=verify
        sys.argv=[sys.argv[0],*remaining,'--out',str(root),'--datasets',src.parent.parent.name,'--cores',src.parent.name]
        try:
            train277.main()
        except Verified:
            return
        raise RuntimeError('Reference epoch not reached')


if __name__=='__main__':
    main()
