"""Paired sample changes, costs and limitations for the preselected high-gain panel."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from plans import PANEL


def paired(difference):
    d = np.asarray(difference)
    values, counts = np.unique(d,return_counts=True)
    rng = np.random.default_rng(2021)
    reps = (rng.multinomial(len(d),counts/len(d),size=20000)@values)/len(d)
    lo,hi = np.quantile(reps,[.025,.975])*100
    return f"{100*d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def paired_bounds(a,b):
    # Conservative simultaneous exact marginal bounds on the two discordance probabilities.
    n=len(a)
    def upper(count):
        if count==n:
            return 1.
        if count==0:
            return -math.expm1(math.log(.0125)/n)
        k=np.arange(count+1)
        logcoef=np.array([math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1) for i in k])
        lo,hi=0.,1.
        for _ in range(48):
            p=(lo+hi)/2
            logcdf=np.logaddexp.reduce(logcoef+k*math.log(p)+(n-k)*math.log1p(-p))
            if logcdf>math.log(.0125):
                lo=p
            else:
                hi=p
        return hi
    def bounds(count):
        return 1.-upper(n-count),upper(count)
    p=bounds(int(((a==1)&(b==0)).sum()))
    q=bounds(int(((b==1)&(a==0)).sum()))
    return f"[{100*(p[0]-q[1]):+.2f}, {100*(p[1]-q[0]):+.2f}]"


def document(root,priors):
    rows=json.loads((root/"pairs.json").read_text())
    out=["# 第 281 批　已获益配对的三项机制验证","",
         f"已核验 {len(rows)}/33 项。原图、已有 280 的相同对照从最佳权重复核，其余各自训练至作者早停。",
         "每项均冻结同一骨干，seed 2021，两次 TEST 评估，TEST 参与选优。三个案例依据历史增益选定。",
         "准确率以 % 计，差值以百分点计。括号内区间为固定预测上的 20,000 次配对样本重抽，仅描述测试样本的不确定性。"]
    out.extend(["","## 三个问题的配对总表","",
                "|数据集 / 骨干|纯模型|逐变量历史|组内同变量乘积|组内跨变量乘积|",
                "|---|---:|---:|---:|---:|"])
    for name,core in PANEL.items():
        by_arm={r["arm"]:r for r in rows if r["dataset"]==name}
        if all(a in by_arm for a in ("original","self_variable","self_group")):
            first=by_arm["original"]
            counts=[first["pure"],by_arm["self_variable"]["correct"],by_arm["self_group"]["correct"],first["correct"]]
            out.append(f"|{name} / {core}|"+'|'.join(f"{100*v/first['n']:.2f}%" for v in counts)+"|")
    out.extend(["","|数据集|原完整分组减随机|50% 预算原图减随机|25%|10%|",
                "|---|---:|---:|---:|---:|"])
    for name in PANEL:
        by_arm={r["arm"]:r for r in rows if r["dataset"]==name}
        if "perm2" in by_arm:
            values=[]
            for suffix in ("","_50","_25","_10"):
                keys=[a+suffix for a in ("original","perm1","perm2")]
                if all(k in by_arm for k in keys):
                    x,p,q=[by_arm[k]["correct"] for k in keys]
                    values.append(f"{100*(x-(p+q)/2)/by_arm['original']['n']:+.2f}")
                else:
                    values.append("待完成")
            out.append(f"|{name}|"+'|'.join(values)+"|")
    out.append("\n随机取两个固定置换的平均。只有后两集能够在保留每个变量归属次数时真正改变分组。")
    for name,core in PANEL.items():
        panel={r["arm"]:r for r in rows if r["dataset"]==name}
        if not panel:
            continue
        y=torch.load(root/(name+"-labels.pt"),weights_only=True).numpy()
        n=len(y)
        ok={}
        for arm,row in panel.items():
            z=torch.load(root/name/core/arm/"logits.pt",weights_only=True).argmax(-1).numpy()
            ok[arm]=(z==y).astype(float)
            assert int(ok[arm].sum())==row["correct"]
        first=panel["original"]
        out.extend(["",f"## {name} / {core}","","### 变量历史与跨变量乘积","",
            "|组别|正确数 / 样本量|准确率|相对纯模型|","|---|---:|---:|---:|",
            f"|纯模型|{first['pure']} / {n}|{100*first['pure']/n:.2f}%|—|"])
        for arm,title in [("self_variable","逐变量历史回写"),("self_group","组内自身乘积均值"),("original","组内异变量乘积均值")]:
            if arm in panel:
                r=panel[arm]
                out.append(f"|{title}|{r['correct']} / {n}|{100*r['correct']/n:.2f}%|{100*(r['correct']-r['pure'])/n:+.2f}|")
        for a,b in [("original","self_group"),("self_group","self_variable"),("original","self_variable")]:
            if a in ok and b in ok:
                out.append(f"\n{a} 减 {b} 为 {paired(ok[a]-ok[b])}。另以两种改判概率的同时区间保守核对接近程度，95% 范围 {paired_bounds(ok[a],ok[b])}。")
        if priors and "self_variable" in ok:
            key=json.loads((root/name/core/"original/manifest.json").read_text())["pure"]
            frozen=[]
            for parent in priors:
                folder=parent/name/core/"pure"
                if (folder/"metrics.json").exists() and json.loads((folder/"metrics.json").read_text())["sha256"]==key:
                    frozen.append(torch.load(folder/"logits.pt",weights_only=True).argmax(-1).numpy())
            assert frozen and all(np.array_equal(frozen[0],p) for p in frozen)
            pure=frozen[0]==y
            assert pure.sum()==first["pure"]
            orig=ok["original"].astype(bool)
            own=ok["self_variable"].astype(bool)
            out.append(f"\n纯骨干答错的样本中，两版都改对 {int((~pure&orig&own).sum())} 个，仅原图改对 "
                       f"{int((~pure&orig&~own).sum())} 个，仅逐变量版改对 {int((~pure&~orig&own).sum())} 个。"
                       f"纯骨干本已答对的样本中，两版分别又错 {int((pure&~orig).sum())}、{int((pure&~own).sum())} 个。")
        if name=="RacketSports":
            out.append("\n两组嵌套，保持每个变量所属组数的置换无法改变实际分组。")
        elif "global" in ok:
            out.extend(["","### 同预算的原图与两份固定置换","",
                "|预算|唯一有向对|原图|置换一|置换二|原图减置换均值与配对区间|原图减全局|",
                "|---|---:|---:|---:|---:|---:|---:|"])
            plans=json.loads((root/(name+"-plans.json")).read_text())
            global_score=ok["global"].mean()
            ids=set().union(*plans["original"]["groups"])
            out.append(f"|全局|{len(ids)*(len(ids)-1)}|{100*global_score:.2f}%|—|—|—|—|")
            for tag,label in [("","原成员表"),("_50","50%"),("_25","25%"),("_10","10%")]:
                arms=[a+tag for a in ("original","perm1","perm2")]
                if not all(a in ok for a in arms):
                    continue
                v,p,q=[ok[a] for a in arms]
                plan=plans[arms[0]]
                count=len(set().union(*[set(map(tuple,g)) for g in plan["edges"]])) if tag else len(
                    {(i,j) for g in plan["groups"] for i in g for j in g if i!=j})
                out.append(f"|{label}|{count}|{100*v.mean():.2f}%|{100*p.mean():.2f}%|{100*q.mean():.2f}%|"
                           f"{paired(v-(p+q)/2)}|{100*(v.mean()-global_score):+.2f}|")
            if all(a in ok for a in ("original","perm1","perm2")):
                def edge_set(plan):
                    if "edges" in plan:
                        return {tuple(edge) for group in plan["edges"] for edge in group}
                    return {(i,j) for group in plan["groups"] for i in group for j in group if i!=j}
                out.extend(["","|预算|两次置换各替换原有多少个不同有向对|各槽接收到的有向对数（含跨组重复）|",
                            "|---|---:|---|"])
                for suffix,label in [("","原成员表"),("_50","50%"),("_25","25%"),("_10","10%")]:
                    plan=plans["original"+suffix]
                    actual=edge_set(plan)
                    gs=[len(x) for x in plan["edges"]] if "edges" in plan else [len(g)*(len(g)-1) for g in plan["groups"]]
                    swaps=[len(actual-edge_set(plans[a+suffix])) for a in ("perm1","perm2")]
                    out.append(f"|{label}|{swaps[0]} / {swaps[1]}|{', '.join(map(str,gs))}|")
                out.extend(["","|预算|原图相对自身完整分组|两次置换平均相对各自完整分组|二者的变化量之差|原图相对全局的保守范围|",
                            "|---|---:|---:|---:|---:|"])
                for budget in (50,25,10):
                    keys=[f"{a}_{budget}" for a in ("original","perm1","perm2")]
                    if all(k in ok for k in keys):
                        v,p,q=[ok[a] for a in keys]
                        dv=v-ok["original"]
                        dp=(p+q-ok["perm1"]-ok["perm2"])/2
                        out.append(f"|{budget}%|{100*dv.mean():+.2f}|{100*dp.mean():+.2f}|{paired(dv-dp)}|{paired_bounds(v,ok['global'])}|")
        out.extend(["","### 路径与资源实测","",
            "|组别|TRAIN 探针相对原信号变化|原图预测改判数|相对原图改对 / 改错|前反向毫秒|额外峰值 MiB|复用|",
            "|---|---:|---:|---:|---:|---:|---|"])
        for arm,r in panel.items():
            out.append(f"|{arm}|{r['relative']:.4f}|{r['changed']}|{r['fixed']} / {r['harmed']}|"
                       f"{r['probe_ms']:.2f}|{r['probe_peak_MiB']:.2f}|{r['reused'] or '新训练'}|")
        out.append(f"\n资源为同设备、相同 {first['probe_batch']} 个 TRAIN 样本、探针回写非零时，预热后五次前反向的中位时间和增量显存。全量组用等价的因式分解，稀疏组用显式掩码。")
    out.extend(["","固定两份置换、一次裁边顺序和单个训练种子。两份随机组的均值保留同一样本上的配对。稀疏档组的读出仍按原成员路由。三个预算不等于三次独立验证。冻结结果与从头联合训练分开。",""])
    return "\n".join(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--prior",type=Path,action="append",default=[])
    a=p.parse_args()
    a.output.write_text(document(a.root,a.prior),encoding="utf8")
