"""Run the six-dataset correction comparison with the archived Pure and memory arms."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"transfer286-287-six-20261209"
sys.path.insert(0,str(BASE))
import gpu_dispatch as dispatch
from guard_1209 import inventory, guard_loop, terminate
ARM="write_product_history"
ADDITIVE=ROOT.parent/"transfer271-history-9efc418"
CORES=("lru","mamba2","mamba3","linoss_im","lrc_real")


def read(p):
    return json.loads(p.read_bytes())


def safe(p):
    if p.resolve()!=p or ROOT not in p.parents:
        raise ValueError(p)
    return p


def write(p,obj):
    tmp=safe(p.with_suffix(".pending"))
    safe(p)
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
    os.replace(tmp,p)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def launch(task,card,gpu):
    name,op,core=task
    root=safe(ROOT/"runs"/name/op/core)
    case=safe(root/ARM)
    dirs=[case]+[safe(ROOT/k/str(card)) for k in ("tmp","home","cache")]
    for p in dirs:p.mkdir(parents=True,exist_ok=True)
    # Only read old reference arms through links into the read-only archived mount.
    for arm in ("pure","memory"):
        target=BASE/"runs"/name/op/core/arm
        assert target.resolve()==target and (target/"verified.json").is_file()
        dest=root/arm
        if not dest.is_symlink():dest.symlink_to(target,target_is_directory=True)
        assert dest.resolve()==target
    tmp,home,cache=map(str,dirs[1:])
    rt=read(dispatch.OLD/"runtime.json")
    env=dict(os.environ,HOME=home,TMPDIR=tmp,TMP=tmp,TEMP=tmp,XDG_CACHE_HOME=cache,
             CUDA_VISIBLE_DEVICES=gpu["uuid"],CUDA_DEVICE_ORDER="PCI_BUS_ID",NVIDIA_TF32_OVERRIDE="0",
             PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1",CUDA_CACHE_PATH=cache+"/cuda",
             TRITON_CACHE_DIR=cache+"/triton",TORCH_HOME=cache+"/torch",TORCH_EXTENSIONS_DIR=cache+"/extensions",
             HF_HOME=cache+"/hf",HF_HUB_OFFLINE="1",PIP_CACHE_DIR=cache+"/pip",
             CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for k in ("CPATH","CUDA_HOME","MKL_CBWR"):env[k]=rt[k]
    for k in ("PYTHONPATH","PYTHONHOME"):env.pop(k,None)
    cmd=["bwrap","--die-with-parent","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc"]
    for p in [root,*dirs[1:]]:cmd+=["--bind",str(p),str(p)]
    cmd+=["--chdir",str(ROOT),rt["python"],"-B","-u",str(ROOT/"worker.py"),name,op,core,ARM,"--data-dir",str(BASE/"raw")]
    with safe(ROOT/"logs"/("--".join(task)+".log")).open("ab") as log:
        proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=log,stdin=subprocess.DEVNULL)
    return dict(proc=proc,pid=proc.pid,owned={proc.pid},uuid=gpu["uuid"],card=card,task=task,start=time.time())


def compare(task):
    name,op,core=task
    base=BASE/"runs"/name/op/core
    current=ROOT/"runs"/name/op/core/ARM
    vals=[]
    for p,arm in ((base/"pure","pure"),(base/"memory","memory"),(current,ARM)):
        v=read(p/"verified.json")
        f=p/core/arm
        result=read(f/"result.json")
        assert v["sha"]==digest(f/"best.pt")==result["sha"]
        assert v["test"]==result["test"] and v["val"]==result["val"]
        assert [v[k] for k in ("dataset","task","core","arm","seed")]==[name,op,core,arm,2021]
        vals.append(result)
    pure,old,new=vals
    assert pure["sha"]==old["parent_sha"]==new["parent_sha"]
    assert old["frozen_hash"]==new["frozen_hash"]
    manifest=read(ROOT/"src/forecast282/graphs"/(name+".json"))
    for arm, directory in (("memory",base/"memory"),(ARM,current)):
        assert read(directory/core/arm/"identity.json")["groups"]==manifest["graph"]["members"]
    if op=="impute":
        for split in (1,2):
            file=f"{split}_0.json"
            assert read((base/"pure/masks")/file)==read((base/"memory/masks")/file)==read((current/"masks")/file)
    folder=current/core/ARM
    checks=read(folder/"inner_checks.json")
    assert checks["common"]==old["branch_init"] and checks["additional_parameters"]==768
    replay=read(folder/"inner_replay.json")
    out=dict(dataset=name,graph_sha=digest(ROOT/"src/forecast282/graphs"/(name+".json")),task=op,core=core,seed=2021,pure_sha=pure["sha"],old_sha=old["sha"],new_sha=new["sha"],parameters_added=768)
    for split in ("val","test"):
        a,b=old[split],new[split]
        assert a["count"]==b["count"]==pure[split]["count"]
        out[split]=dict(pure=pure[split]["mse"],old=a["mse"],new=b["mse"],old_mae=a["mae"],new_mae=b["mae"],
                        change_pct=100*(b["mse"]/a["mse"]-1),count=a["count"],
                        revision_blocked=replay[split]["mse"]["revision_blocked"])
    changes=[out[s]["change_pct"] for s in ("val","test")]
    out["judge"]="improved" if max(changes)<=-1 else "degraded" if min(changes)>=1 else "inconclusive"
    additive=ADDITIVE/"reports-six"/("--".join(task)+".json")
    out["interaction"]="elementwise_product"
    out["additive"]=None
    if additive.exists():
        other=read(additive)
        assert all(other[k]==out[k] for k in ("dataset","task","core","seed","graph_sha","pure_sha","old_sha"))
        plus_dir=ADDITIVE/"runs"/name/op/core/"write_from_history"/core/"write_from_history"
        assert read(plus_dir/"inner_checks.json")["full"]==checks["full"]
        assert digest(plus_dir/"best.pt")==other["new_sha"]
        out["additive"]={"sha":other["new_sha"],"same_full_initialization":True}
        for split in ("val","test"):
            plus=other[split]
            assert plus["count"]==out[split]["count"]
            out["additive"][split]={"mse":plus["new"],"mae":plus["new_mae"],
                "product_change_pct":100*(out[split]["new"]/plus["new"]-1)}
    return out


def main():
    lock=safe(ROOT/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guard_stop=threading.Event();active={}
    guard=threading.Thread(target=guard_loop,args=(active,guard_stop),daemon=True);guard.start()
    errors={}
    try:
        while not (ROOT/"pause").exists():
            if not guard.is_alive():raise RuntimeError("guard exited")
            for card,j in list(active.items()):
                rc=j["proc"].poll()
                if rc is None:continue
                reason=j.get("guard_reason","")
                if (rc or not (ROOT/"runs"/j["task"][0]/j["task"][1]/j["task"][2]/ARM/"verified.json").exists()) and (not reason or "22528" in reason):errors["/".join(j["task"])]=[rc,reason]
                del active[card]
            scope=read(ROOT/"protocol.json")
            tasks=[(n,t,c) for n in scope["datasets"] for c in CORES for t in ("forecast","impute")]
            busy={j["task"] for j in active.values()}
            completed=[];pending=[]
            for t in tasks:
                if (ROOT/"runs"/t[0]/t[1]/t[2]/ARM/"verified.json").exists():
                    report=safe(ROOT/"reports-six"/("--".join(t)+".json"))
                    if not report.is_file():write(report,compare(t))
                    completed.append(t)
                elif t not in busy and "/".join(t) not in errors:pending.append(t)
            try:cards=inventory()
            except Exception:cards={}
            for c in (4,5,6,7):
                if not pending:break
                if c in active or c not in cards:continue
                g=cards[c]
                if g["processes"] or g["free"]<22528:continue
                again=inventory()[c]
                if again["uuid"]==g["uuid"] and not again["processes"] and again["free"]>=22528:
                    active[c]=launch(pending.pop(0),c,again)
            write(ROOT/"status-six.json",dict(time=time.time(),completed=completed,errors=errors,active=[
                {k:v for k,v in j.items() if k not in ("proc","owned")} for j in active.values()]))
            if len(completed)==len(tasks):
                rows=[read(ROOT/"reports-six"/("--".join(t)+".json")) for t in tasks]
                write(ROOT/"paired_summary_six.json",dict(parent_commit="9efc418d529e183405506940fdba0a2b2b513dae",interaction="elementwise_product",rows=rows))
                break
            time.sleep(2)
    finally:
        guard_stop.set()
        for j in active.values():terminate(j)


if __name__=="__main__":
    main()
