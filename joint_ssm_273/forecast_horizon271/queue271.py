"""Run from joint_ssm_273 on the experiment machine. No GPU selected implicitly."""
import argparse
import csv
import os
import queue
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from protocol import (CORES, DISCOVERY, FOLLOWUP, HERE, Case, check_data, check_parent,
                      code_id, decision_lock, discovery, followup, load, manifest, require,
                      save, sha, table, test_lock, test_record, validation)
from report import write_reports


def devices(value):
    gpus = value.split(",")
    require(all(x.isdecimal() and x == str(int(x)) for x in gpus) and len(set(gpus)) == len(gpus),
            "Supply unique physical GPU indices, e.g. --gpus 1,3")
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited is not None:
        require(set(gpus) <= set(inherited.split(",")), "Respect inherited CUDA_VISIBLE_DEVICES")
    return gpus


def idle(gpu):
    command = ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
    active = subprocess.check_output(command, text=True).strip()
    require(not active, f"GPU {gpu} already in use. Resume with exclusive GPUs only.")


def done(stage, c, out):
    if stage == "smoke":
        return False
    if (c.path(out)/f"{'val' if stage == 'fit' else 'test'}.json").exists():
        rec = validation(out, c)
        if stage == "test":
            test_record(out, c, rec)
        else:
            for arm, result in rec["arms"].items():
                require(sha(c.path(out)/arm/c.core/arm/"best.pt") == result["sha"],
                        f"{c.key}: damaged checkpoint")
        return True
    return False


def dispatch(stage, cases, args):
    pending = queue.Queue()
    for c in cases:
        if not done(stage, c, args.out):
            pending.put(c)
    print(f"{stage}: {pending.qsize()} pending / {len(cases)} triplets", flush=True)
    stop = threading.Event()

    def work(gpu):
        while not stop.is_set():
            try:
                c = pending.get_nowait()
            except queue.Empty:
                break
            try:
                idle(gpu)
                log = args.out/"logs"/f"{c.key}--{stage}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-u", str(HERE/"worker.py"), stage, c.key,
                           "--raw", str(args.raw), "--out", str(args.out)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
                print(f"GPU {gpu} {stage} {c.key}", flush=True)
                with log.open("a", encoding="utf-8") as f:
                    proc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=env)
                require(proc.returncode == 0, f"{c.key} failed. Inspect {log}")
                if stage != "smoke":
                    require(done(stage, c, args.out), f"{c.key}: worker returned no receipt")
            except BaseException:
                stop.set()
                raise

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(work, args.gpus))


def execute(args):
    import fcntl
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commit = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"],
                                         text=True).strip()
        save(args.out/"run.json", dict(commit=commit, parent=load(HERE/"parent.json")["commit"],
                                       code=code_id(), screen_sha256=sha(HERE/"screen.csv")), True)
        check_data(args.raw, DISCOVERY)
        # The trainer checks SHA, entry equality, gradients and epoch orders for every case.
        smoke = [Case("ETTh2", k, 720) for k in CORES] + [Case("ETTh1", "lru", 1)]
        if args.command == "smoke" or not (args.out/"smoke.json").exists():
            dispatch("smoke", smoke, args)
            save(args.out/"smoke.json", dict(code=code_id(), checked=[c.key for c in smoke]), True)
        if args.command == "smoke":
            return
        dispatch("fit", discovery(), args)
        decision = decision_lock(args.out)
        print("VAL locked. Selected H =", decision["chosen"], flush=True)
        extra = followup(decision["chosen"])
        if extra:
            check_data(args.raw, FOLLOWUP)
            table(args.out/"replication.csv", manifest(extra))
            dispatch("fit", extra, args)
        cases = test_lock(args.out, decision)
        dispatch("test", cases, args)
        write_reports(args.out, cases, decision)
        print("Complete:", args.out/"summary/report.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "check", "smoke", "run", "report"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--gpus")
    args = parser.parse_args()
    require(__debug__, "Run without -O to keep original protocol checks enabled")
    check_parent()
    with (HERE/"screen.csv").open(encoding="utf-8", newline="") as stream:
        require(list(csv.DictReader(stream)) == [
            {k: str(v) for k, v in row.items()} for row in manifest(discovery())
        ], "screen.csv no longer matches the protocol")
    if args.command == "plan":
        print("ETTh1/2:", len(discovery()), "triplets (including paper96)")
        print("Other four datasets: 0, 20 or 40 triplets. No training started.")
        return
    if args.command == "check":
        require(args.raw is not None, "Supply --raw")
        check_data(args.raw, DISCOVERY + FOLLOWUP)
        print("Verified original code, graphs and six CSVs. No training started.")
        return
    require(args.out is not None, "Supply a persistent output directory via --out")
    args.out = args.out.resolve()
    if args.command == "report":
        decision = load(args.out/"decision.json")
        cases = discovery() + followup(decision["chosen"])
        write_reports(args.out, cases, decision)
        return
    require(args.gpus and args.raw, "Supply --raw and exclusive physical --gpus")
    args.raw = args.raw.resolve()
    args.gpus = devices(args.gpus)
    execute(args)


if __name__ == "__main__":
    main()
