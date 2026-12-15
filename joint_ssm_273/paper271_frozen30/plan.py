"""Build the UEA30 Pure -> frozen original 271 ledger. No CUDA or training.
Run from joint_ssm_273 with Python 3.9+. Only explicitly supplied outputs are written.
"""
import argparse
import csv
import hashlib
import itertools
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = "triplet271-snapshot-20261209-152511"
COMPARE = "classify271-full-interaction-27"
CORES = {"LRU": "lru", "Mamba-2": "mamba2", "LinOSS-IM": "linoss_im",
         "LrcSSM": "lrc_real", "Mamba-3": "mamba3"}
SEEDS = (2021, 0, 1, 2, 42)
SCOPE = "pure_frozen271_no_feedback"
NOTICE = "TEST accuracy used for checkpoint selection"


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False).encode()).hexdigest()


def validate_hash(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Bad SHA-256")
    return value


def count_pair(cell):
    if cell == "—":
        return None
    match = re.fullmatch(r"(\d+)/(\d+)\s*·\s*(\d+)/(\d+)", cell)
    require(match, cell)
    count, n, best, epochs = map(int, match.groups())
    require(0 <= count <= n and n > 0 and 1 <= best <= epochs <= 100, cell)
    return count, n


def result_counts(item):
    n, c = item["n"], item["correct"]
    require(type(n) is int and type(c) is int and n > 0 and 0 <= c <= n, item)
    require(abs(c / n - item["accuracy"]) < 1e-10, item)
    return c, n


def configs(root):
    datasets = read(root / "configs/uea30.json")
    require(len(set(datasets)) == len(datasets) == 30, "UEA30 list")
    archive = read(root / "frozen271/archive.json")
    data = {}
    for name in datasets:
        cfg = read(root / "configs" / (name + ".json"))
        require(cfg["dataset"] == name, name)
        for core in CORES.values():
            require(archive[name + "/" + core]["config"] == digest(cfg), (name, core))
        groups = cfg["members"]
        require(bool(groups) == (name != "Libras"), name)
        for group in groups:
            require(len(set(group)) == len(group) >= 2 and
                    all(0 <= i < cfg["model"]["enc_in"] for i in group), (name, group))
        data[name] = cfg
    return data


def collect(root=ROOT):
    cfg = configs(root)
    records = {}
    n_by_set = {}
    for seed in SEEDS:
        path = root / "results" / SNAP / ("seed-%s.md" % seed)
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        header = "| 数据集 | 骨干 | Pure | Frozen | Joint | 状态 |"
        require(header in lines and lines[0].strip() == "# 种子 %s · 阶段快照" % seed, str(path))
        for line_no, line in enumerate(lines, 1):
            if not line.startswith("| ") or line == header or line.startswith("| ---"):
                continue
            name, label, p, f, _, status = [v.strip() for v in line.strip("|").split("|")]
            key = name, CORES[label], seed
            require(name in cfg and key not in records, key)
            pure, frozen = count_pair(p), count_pair(f)
            fallback = not cfg[name]["members"]
            if status == "完成":
                require(pure and frozen and pure[1] == frozen[1] and not fallback, key)
            elif status == "仅 Pure（空图）":
                require(pure and frozen is None and fallback, key)
            else:
                require(status in ("尚未收齐", "回写数值核验失败") and not pure and not frozen, key)
            if pure:
                require(n_by_set.setdefault(name, pure[1]) == pure[1], key)
            records[key] = dict(dataset=name, core=CORES[label], seed=seed,
                                groups=len(cfg[name]["members"]), members_sha=digest(cfg[name]["members"]),
                                base_config_sha256=digest(cfg[name]),
                                n=pure[1] if pure else None, pure=pure[0] if pure else None,
                                original271=frozen[0] if frozen else None, snapshot_status=status,
                                source="%s:%s" % (path.name, line_no), pure_sha="", original_sha="",
                                status=("fallback" if fallback else "paired") if pure else "pending")
    require(set(records) == set(itertools.product(cfg, CORES.values(), SEEDS)), "Incomplete matrix")
    matched, added, seen = 0, 0, set()
    # Only the named original271 and pure columns. full, fixed, harmed, best_epoch
    # and epochs in this directory describe a different arm.
    names = set(cfg) - {"Libras", "InsectWingbeat", "EthanolConcentration"}
    for name in sorted(names):
        path = root / "results" / COMPARE / (name + ".json")
        for i, obj in enumerate(read(path)):
            key = obj["dataset"], obj["core"], obj["seed"]
            require(key in records and key not in seen and name == key[0], key)
            seen.add(key)
            require(NOTICE in obj["notice"], key)
            p, n = result_counts(obj["pure"])
            g, gn = result_counts(obj["original271"])
            require(n == gn == n_by_set[name], key)
            row = records[key]
            if row["status"] == "paired":
                require((row["pure"], row["original271"], row["n"]) == (p, g, n),
                        ("Conflict between sources", key))
                matched += 1
            else:
                require(row["status"] == "pending", key)
                added += 1
            row.update(n=n, pure=p, original271=g, status="paired",
                       source=row["source"] + " & " + path.name + "[" + str(i) + "]",
                       pure_sha=validate_hash(obj["pure_sha"]),
                       original_sha=validate_hash(obj["original_sha"]))
    require(len(seen) == 675 and (matched, added) == (631, 44), "Changed source snapshot")
    for row in records.values():
        row["n"] = n_by_set[row["dataset"]]
    require(Counter(r["status"] for r in records.values()) ==
            {"paired": 702, "fallback": 24, "pending": 24}, "Re-audit the base ledger")
    return records


def tasks(records):
    # Preserve lane ids even when a verified result removes another item.
    missing = [r for r in records.values() if r["status"] == "pending"]
    require(Counter(r["dataset"] for r in missing) == {
            "InsectWingbeat": 19, "EthanolConcentration": 4, "Libras": 1}, "Changed scope")
    # Allocate once from the pinned ledger, before applying any receipts.
    result = []
    for ds, start in (("EthanolConcentration", 0), ("Libras", 4), ("InsectWingbeat", 5)):
        work = sorted([r for r in missing if r["dataset"] == ds],
                      key=lambda r: (SEEDS.index(r["seed"]), list(CORES.values()).index(r["core"])))
        for i, row in enumerate(work):
            todo = ("pure_only" if row["groups"] == 0 else
                    "audit_first" if row["snapshot_status"] == "回写数值核验失败" else "check_or_complete")
            result.append(dict(lane=(i+start) % 7, action=todo, dataset=ds, core=row["core"],
                               seed=row["seed"], n=row["n"], groups=row["groups"],
                               members_sha=row["members_sha"], scope=SCOPE))
    return sorted(result, key=lambda j: j["lane"])


def receipt(row, doc):
    """Validate an experimental-side export after its local checkpoint audit."""
    key = row["dataset"], row["core"], row["seed"]
    require(row["status"] == "pending" and doc["scope"] == SCOPE, key)
    require(doc["members_sha"] == row["members_sha"] and doc["n"] == row["n"], key)
    require(doc["base_config_sha256"] == row["base_config_sha256"], key)
    require(doc["selection"] == "author_double_test_patience10" and doc["verified"] is True, key)
    for field in ["code_sha256", "config_sha256", "data_sha256", "init_sha256", "train_order_sha256"]:
        validate_hash(doc[field])
    if row["snapshot_status"] == "回写数值核验失败":
        require(isinstance(doc.get("resolution"), str) and doc["resolution"].strip(), key)
    pure, n = result_counts(doc["pure"])
    require(n == row["n"], key)
    psha = validate_hash(doc["pure_sha"])
    store = dict(pure=pure, pure_sha=psha, source=row["source"] + " & receipt:" + digest(doc))
    if row["groups"]:
        require(doc["arm"] == "no_feedback" and doc["dims"] == [16, 32, 128], key)
        require(doc["baseline"] == doc["pure_state"] == doc["final_frozen_state"], key)
        validate_hash(doc["baseline"])
        validate_hash(doc["graph_init_sha256"])
        require(doc["zero_replay"] is True and doc["common_order"] is True, key)
        require(doc["pure_sha"] != doc["original_sha"], key)
        g, m = result_counts(doc["original271"])
        require(m == n, key)
        store.update(status="paired", original271=g, original_sha=validate_hash(doc["original_sha"]))
    else:
        require(doc["arm"] == "pure" and doc.get("original271") is None and not doc.get("original_sha"), key)
        store.update(status="fallback")
    row.update(store)


def ingest(rows, exports):
    for obj in exports:
        key = obj["dataset"], obj["core"], obj["seed"]
        require(key in rows and type(obj["seed"]) is int, key)
        receipt(rows[key], obj)
    seen = {}
    for key, row in rows.items():
        for field in ("pure_sha", "original_sha"):
            signature = row[field]
            if signature:
                require(signature not in seen,
                        ("Review duplicate checkpoint", seen.get(signature), key, field))
                seen[signature] = (key, field)


def summary(rows):
    require(rows and all(r["status"] != "pending" for r in rows), "Incomplete scope")
    p = [100 * r["pure"] / r["n"] for r in rows]
    g = [100 * (r["pure"] if r["status"] == "fallback" else r["original271"]) / r["n"]
         for r in rows]
    return dict(positions=len(p), fallback=sum(r["status"] == "fallback" for r in rows),
                pure_pct=round(statistics.mean(p), 6), original271_pct=round(statistics.mean(g), 6),
                delta_pp=round(statistics.mean(b-a for a, b in zip(p, g)), 6),
                win_tie_loss=[sum(b>a for a,b in zip(p,g)), sum(b==a for a,b in zip(p,g)),
                              sum(b<a for a,b in zip(p,g))])


def write_csv(path, rows, keys):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(exports=(), root=ROOT):
    data = collect(root)
    queue = tasks(data)
    require(len(queue) == 24 and len({(q["dataset"],q["core"],q["seed"]) for q in queue}) == 24,
            "Queue mismatch")
    ingest(data, exports)
    queue = [q for q in queue if data[q["dataset"],q["core"],q["seed"]]["status"] == "pending"]
    rows = [data[key] for key in sorted(data)]
    result = {"scope": SCOPE, "counts": dict(Counter(r["status"] for r in rows)),
              "selection": NOTICE, "by_seed": {}}
    for seed in SEEDS:
        block = [r for r in rows if r["seed"] == seed]
        count = sum(r["status"] == "pending" for r in block)
        result["by_seed"][seed] = {"missing": count} if count else summary(block)
    if not queue:
        result["all_30"] = summary(rows)
        result["nonempty_29"] = summary([r for r in rows if r["groups"]])
        result["by_core"] = {k: summary([r for r in rows if r["core"] == k]) for k in CORES.values()}
        per_set = defaultdict(list)
        for r in rows:
            per_set[r["dataset"]].append(r)
        result["by_dataset"] = {k: summary(v) for k, v in per_set.items()}
    return rows, queue, result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--receipts", type=Path, help="A JSON list of verified new records")
    cli.add_argument("--out", type=Path, help="New, nonexistent export folder")
    args = cli.parse_args()
    exports = read(args.receipts) if args.receipts else []
    require(isinstance(exports, list), "Expected a JSON list of receipts")
    rows, queue, report = build(exports)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        fields = ["lane", "action", "dataset", "core", "seed", "n", "groups", "members_sha", "scope"]
        write_csv(args.out / "ledger.csv", rows, list(rows[0]))
        (args.out / "accepted_receipts.json").write_text(
            json.dumps(exports, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        write_csv(args.out / "queue.csv", queue, fields)
        for lane in range(7):
            write_csv(args.out / ("lane-%d.csv" % lane), [q for q in queue if q["lane"] == lane], fields)
        (args.out / "report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
