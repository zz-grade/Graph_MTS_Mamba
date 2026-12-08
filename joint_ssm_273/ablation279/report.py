"""Summarize only complete, replay-checked comparisons. No GPU required."""
from pathlib import Path
from statistics import mean
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from selection import AuthorSelector
CORES=('lru','mamba2','linoss_im','lrc_real','mamba3')

def read(f):
    return json.loads(f.read_bytes())

def collect(out):
    specs=read(ROOT/'frozen271/archive.json')
    inputs=read(Path(__file__).with_name('original_data.json'))
    results=read(out/'pairs.json')
    assert len({(r['dataset'],r['kind']) for r in results})==len(results)
    for r in results:
        name,k=r['dataset'],r['kind']
        cfg=read(ROOT/'configs'/(name+'.json'))
        a=specs[name+'/'+k]
        assert len(cfg['members'])==r['groups'] and a['source']==r['source_batch']
        if r['fallback']:
            assert name=='Libras' and r['pure']==r['memory']==r['instant']
            continue
        folder=out/name/k/'instant_no_feedback'
        assert r==read(folder/'comparison.json')
        m=read(folder/'metrics.json')
        assert m['data']==inputs[name] and m['config']==a['config']
        assert m['baseline']==a['historical_base'] and m['branch']==a['branch']
        assert m['best']['n']==r['n'] and m['best']['correct']==r['instant']
        assert read(folder/'identity.json')['tokens_exact']
        h=read(folder/'history.json')
        assert len(h)==m['epochs'] and h[0]['order']==a['first_order']
        selector=AuthorSelector(patience=10)
        for i,v in enumerate(h,1):
            assert not selector.stopped and i==v['epoch']
            x=v['selection']
            assert x['accuracy']==x['correct']/r['n'] and v['report']['correct']==x['correct']
            selector.observe(x['accuracy'],x['loss'],i)
        assert selector.stopped or len(h)==cfg['train']['epochs']
        assert selector.best_epoch==m['best_epoch']==r['best_epoch']
        assert h[selector.best_epoch-1]['report']==m['best']
        assert r['gradients'][3:]==[0.,0.]
        assert r['memory']-r['instant']==r['fixed']-r['harmed']
    return results

def score(rows):
    values={key:mean(100*r[key]/r['n'] for r in rows) for key in ('pure','instant','memory')}
    gain=values['memory']-values['instant']
    w=sum(r['memory']>r['instant'] for r in rows)
    l=sum(r['memory']<r['instant'] for r in rows)
    return dict(count=len(rows),**values,gain=gain,w=w,t=len(rows)-w-l,l=l,
                changed=sum(r.get('changed',0) for r in rows),fixed=sum(r.get('fixed',0) for r in rows),
                harmed=sum(r.get('harmed',0) for r in rows))

def report(out):
    rows=collect(out)
    active=[r for r in rows if not r['fallback']]
    done=[n for n in read(ROOT/'configs/uea30.json') if sum(r['dataset']==n for r in rows)==5]
    summary=['# 第 279 批　独立关系记忆消融','',
          f'已完成 {len(active)}/145 次训练，{len(done)}/30 个数据集完成五骨干配对。另有 {len(rows)-len(active)} 组空图同一模型回退。','',
          '差值为第 271 批保留关系记忆减去第 279 批关闭关系累积，单位为百分点。两个版本均保留变量历史。冻结同一主干，seed 2021。TEST 参与选优。','',
          '改对与改错按无累积版到原版统计。改判还包含从一个错误类别改到另一个错误类别。各骨干内等权，数据集未齐时仅描述进度。','']
    for title,subset in [('扩展集（主判据）',[r for r in active if not r['pilot']]),
           ('全部非空图',active),('原五集',[r for r in active if r['pilot']]),
           ('多子图',[r for r in active if r['groups']>1]),('含空图回退',rows)]:
        summary.extend(['## '+title,'','|骨干|集数|纯模型|无累积|保留记忆|差值|胜/平/负|改判|改对/改错|',
                         '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for k in CORES:
            s=[r for r in subset if r['kind']==k]
            if not s:continue
            stats=score(s)
            summary.append(('|'+k+'|{count}|{pure:.2f}%|{instant:.2f}%|{memory:.2f}%|{gain:+.2f}|{w}/{t}/{l}|{changed}|{fixed}/{harmed}|').format(**stats))
            if title.startswith('扩展') and len(s)==24:
                g=stats['gain']
                print(k,'support' if g>=.5 and stats['w']>stats['l'] else
                         'deprioritize' if g<=-.5 and stats['w']<stats['l'] else 'undecided')
        summary.append('')
    summary+=['## 逐集配对','','|数据集|骨干|样本数|纯模型|无累积|保留记忆|差值|改判|改对/改错|logits 平均绝对差|',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        k=r['kind']
        diag='同一模型|—|—' if r['fallback'] else '{changed}|{fixed}/{harmed}|{logit_mae:.5f}'.format(**r)
        summary.append(('|{dataset}|{kind}|{n}|'.format(**r))+
                       '{pure:.2f}%|{instant:.2f}%|{memory:.2f}%|{gain:+.2f}|'.format(**score([r]))+diag+'|')
    muted=[r['dataset']+'/'+r['kind'] for r in active if min(r['gradients'][:3])<=0]
    summary+=['','变量值、键或保留率梯度全程为零的组合有 '+('、'.join(muted) if muted else '0 组')+'。']
    return '\n'.join(summary)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--save',type=Path)
    args=p.parse_args()
    text=report(args.out)
    if args.save:
        tmp=args.save.with_suffix('.tmp')
        tmp.write_text(text,encoding='utf8')
        tmp.replace(args.save)
    print(text[:920])
