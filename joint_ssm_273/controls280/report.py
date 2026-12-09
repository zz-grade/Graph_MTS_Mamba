"""Audit the paired pilot, giving each dataset and backbone one vote."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import sys,hashlib,json,argparse
from plan import PANEL, ARMS, design, read, ROOT
sys.path.insert(0,str(ROOT))
from selection import AuthorSelector

CORES=('lru','mamba2','linoss_im','lrc_real','mamba3')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit(out,parent):
    groups=defaultdict(dict)
    plans=read(out/'plans.json')
    for name in PANEL:
        assert plans[name]==design(name)
    for r in read(out/'pairs.json'):
        n,k,a=r['dataset'],r['kind'],r['arm']
        f=out/n/k/a
        ref=parent/n/k/'instant_no_feedback'
        m=read(f/'metrics.json')
        orig=read(ref/'metrics.json')
        assert m['sha256']==sha(f/'best.pt')
        assert orig['sha256']==m['parent_279']==sha(ref/'best.pt')
        assert r==read(f/'comparison.json') and read(f/'identity.json')['tokens_exact']
        assert all(m[t]==orig[t] for t in ('branch','data','seed','parent_pure','baseline','initial','micro','config','trainable','dims'))
        assert (r['n'],r['original'],r['control'])==(orig['best']['n'],orig['best']['correct'],m['best']['correct'])
        assert r['fixed']-r['harmed']==r['original']-r['control']
        assert r['gradients'][3:]==[0,0] and r['relative']>0
        history=read(f/'history.json')
        base=read(ref/'history.json')
        assert len(history)==r['epochs']==m['epochs']
        selector=AuthorSelector(patience=10)
        for i,h in enumerate(history,1):
            assert h['epoch']==i and not selector.stopped
            if i<=len(base):assert h['order']==base[i-1]['order']
            sel=h['selection']
            assert sel['accuracy']==sel['correct']/r['n'] and sel['correct']==h['report']['correct']
            selector.observe(sel['accuracy'],sel['loss'],i)
        assert selector.stopped or len(history)==read(ROOT/'configs'/(n+'.json'))['train']['epochs']
        assert selector.best_epoch==m['best_epoch'] and history[m['best_epoch']-1]['report']==m['best']
        assert a not in groups[n,k]
        groups[n,k][a]=r
    return groups

def paired(rows):
    assert set(rows)==set(ARMS)
    n=rows['global']['n']
    raw={k:rows['global'][k] for k in ('pure','original')}
    raw.update({a:r['control'] for a,r in rows.items()})
    raw['random']=(raw['perm1']+raw['perm2'])/2
    return {k:100*v/n for k,v in raw.items()}

def line(name,values):
    t={key:mean(x[key] for x in values) for key in values[0]}
    return ('|'+name+'|{pure:.2f}|{original:.2f}|{perm1:.2f}|{perm2:.2f}|{random:.2f}|{global:.2f}|'.format(**t)+
           '{:+.3f}|{:+.3f}|'.format(t['original']-t['random'],t['original']-t['global']))

def summary(out,parent):
    groups=audit(out,parent)
    rows={nk:paired(g) for nk,g in groups.items() if len(g)==3}
    heading=['|范围|纯骨干|279 原图|置换一|置换二|置换均值|全局|原图减置换|原图减全局|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    msg=['# 第 280 批　固定子图组织方式消融','',f'完成 {sum(map(len,groups.values()))}/60 次训练，已核验 {len(rows)}/20 组完整配对。冻结主干，seed 2021，TEST 参与选优。准确率单位为 %，差值单位为百分点。','']
    if not rows:return '\n'.join(msg)
    msg.extend(heading)
    bydata={}
    for n in PANEL:
        vals=[x for (dataset,_),x in rows.items() if dataset==n]
        if len(vals)==5:
            bydata[n]=vals
            msg.append(line(n,vals))
    if len(rows)==20:
        msg.append(line('平均',list(rows.values())))
        msg.extend(['','## 逐骨干','',*heading])
        for k in CORES:msg.append(line(k,[rows[n,k] for n in PANEL]))
        for a in ['random','global','perm1','perm2','pure']:
            dif=[x['original']-x[a] for x in rows.values()]
            deltas=[mean(x['original']-x[a] for x in bydata[n]) for n in PANEL]
            print(a,round(mean(dif),5),'win/tie/loss',sum(x>0 for x in dif),dif.count(0),sum(x<0 for x in dif),
                  'dataset delta',list(map(lambda x:round(x,4),deltas)))
        msg.extend(['','## 关系与改判','',
            '训练前用前 16 条 TRAIN 样本计算各变量按实际归属取回的关系向量，相对变化为差值范数除以原值范数。改对与改错均按对照换回原图计算。','',
            '|条件|平均相对变化|发生改判的组合|改判数|改对|改错|','|---|---:|---:|---:|---:|---:|'])
        for a in ARMS:
            v=[g[a] for g in groups.values()]
            msg.append(f'|{a}|{mean(r["relative"] for r in v):.2%}|{sum(r["changed"]>0 for r in v)}/20|'+
                       '|'.join(str(sum(r[k] for r in v)) for k in ('changed','fixed','harmed'))+'|')
        msg.extend(['','## 逐项结果','',*heading])
        msg.extend(line(n+' / '+k,[r]) for (n,k),r in rows.items())
    msg+=['','原图、两份置换图和全局组共享相同的训练起点、变量历史与回写预算。全局组所有位置接收同一向量，独立信息更少。该组不能单独识别评分贡献。单次训练种子与两份固定置换不构成等效性检验。']
    return '\n'.join(msg)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('parent',type=Path)
    p.add_argument('--save',type=Path)
    args=p.parse_args()
    s=summary(args.out,args.parent)
    if args.save:args.save.write_bytes(s.encode())
    print(s)
