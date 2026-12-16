"""Fixed design, pairing checks and validation-only decision for the 271 horizon study."""
import csv
import hashlib
import json
import math
import os
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "transfer271_input"
L = 96
HORIZONS = (1, 6, 12, 24, 48, 96, 192, 336, 720)
CORES = ("lru", "mamba2", "mamba3", "linoss_im", "lrc_real")
DISCOVERY = ("ETTh1", "ETTh2")
FOLLOWUP = ("ETTm1", "ETTm2", "Weather", "Electricity")
ARMS = ("pure", "instant", "memory")
SEED = 2021


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, obj, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if immutable and path.exists():
        require(load(path) == json.loads(text), f"Existing record differs: {path}")
        return
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def graph_path(name):
    return PARENT / "src/forecast282/graphs" / (name + ".json")


def check_parent():
    manifest = load(HERE / "parent.json")
    for file, expected in manifest["sha256"].items():
        require(sha(PARENT / file) == expected, f"Parent file changed: {file}")
    cfg = load(PARENT / "protocol.json")
    require(tuple(cfg["cores"]) == CORES and tuple(cfg["arms"]) == ARMS
            and cfg["seed"] == SEED and cfg["graph_mode"] == "frozen271"
            and cfg["writeback"] == "271_per_variable_input_embedding", "Parent protocol mismatch")
    return cfg


def code_id():
    paths = ("protocol.py", "worker.py", "queue271.py", "report.py", "parent.json", "screen.csv")
    return digest({f: sha(HERE / f) for f in paths})


def raw_csv(raw, name):
    path = raw / (name + ".csv")
    if name == "Weather" and not path.exists():
        path = raw / "weather.csv"
    return path


def check_data(raw, names):
    cfg = check_parent()
    for name in names:
        md = load(graph_path(name))
        file = raw_csv(raw, name)
        require(sha(file) == md["sha256"] == cfg["data_sha"][name], f"CSV mismatch: {file}")
        require(md["graph"]["members"] and md["borders"][-1] <= md["shape"][0],
                f"Invalid TRAIN graph or split: {name}")


@dataclass(frozen=True)
class Case:
    name: str
    core: str
    h: int
    panel: str = "matched"

    def __post_init__(self):
        require(self.name in DISCOVERY + FOLLOWUP and self.core in CORES, "Unknown data/core")
        require(self.h in HORIZONS and self.panel in ("matched", "paper96"), "Unknown horizon/panel")
        if self.panel == "paper96":
            require(self.h == 96 and self.name in DISCOVERY, "paper96 is a separate replication")

    @property
    def key(self):
        return f"{self.panel}--{self.name}--{self.core}--h{self.h:03d}"

    @property
    def span(self):
        return max(HORIZONS) if self.panel == "matched" else 96

    def path(self, out):
        return out / "cases" / self.key

    def spec(self):
        md = load(graph_path(self.name))
        bounds = md["borders"]
        return dict(**asdict(self), seed=SEED, history=L, stride=1, common_span=self.span,
                    variables=md["shape"][1], graph_sha256=sha(graph_path(self.name)),
                    raw_sha256=md["sha256"], borders=bounds,
                    counts=[count(a, b, self.span) for a, b in zip(bounds, bounds[1:])])


def count(a, b, span):
    # t is the first target index. Use known history across VAL / TEST boundaries.
    n = b - span - max(a, L) + 1
    require(n > 0, "Split does not admit even one complete window")
    return n


def windows(series, case, splits=(0, 1, 2)):
    """Tensor views [N, L+H, C]. Omitted splits are never unfolded."""
    spec = case.spec()
    bounds = spec["borders"]
    blocks = [None] * 3
    for i in splits:
        first = max(L, bounds[i])
        n = spec["counts"][i]
        end = first + n - 1 + case.h
        require(end <= bounds[i+1] and end <= len(series), "Target outside split")
        block = series[first-L:end].unfold(0, L+case.h, 1).transpose(1, 2)
        require(tuple(block.shape) == (n, L+case.h, spec["variables"]), "Window layout mismatch")
        blocks[i] = block
    return blocks


def discovery():
    # The original 96-step split is excluded from the horizon decision.
    return [Case(name, core, h) for h in (96, 1, 720, 24, 192, 6, 336, 12, 48)
            for core in CORES for name in DISCOVERY] + [
        Case(name, core, 96, "paper96") for core in CORES for name in DISCOVERY]


def followup(chosen):
    if chosen is None:
        return []
    return [Case(name, core, h) for h in sorted({chosen, 96})
            for core in CORES for name in FOLLOWUP]


def manifest(cases):
    rows = []
    for idx, c in enumerate(cases):
        ntrain, nval, ntest = c.spec()["counts"]
        rows.append(dict(index=idx, case=c.key, dataset=c.name, core=c.core, panel=c.panel,
                         seed=SEED, history=L, horizon=c.h, stride=1, train=ntrain,
                         val=nval, test=ntest, phases="pure>instant+memory"))
    return rows


def cuts(h):
    return [k for k in HORIZONS if k <= h]


def validate_metrics(m, case, split):
    spec = case.spec()
    n = spec["counts"][split] * spec["variables"]
    ends = cuts(case.h)
    require(set(m["bands"]) == {str(k) for k in ends}, f"{case.key}: missing lead bands")
    for key in ("mse", "mae"):
        total, prev = 0., 0
        for hi in ends:
            part = m["bands"][str(hi)]
            require(part["count"] == (hi-prev)*n and math.isfinite(part[key]) and part[key] >= 0,
                    f"{case.key}: invalid band {hi}")
            total += part[key]*part["count"]
            prev = hi
        require(m["count"] == n*case.h and math.isfinite(m[key]) and m[key] > 0
                and math.isclose(total/m["count"], m[key], rel_tol=1e-9, abs_tol=1e-12),
                f"{case.key}: invalid overall {key}")


def gain(mem, ref):
    require(ref > 0 and math.isfinite(ref) and mem >= 0 and math.isfinite(mem), "Invalid error")
    return 100 * (1 - mem/ref)


def paired(case, metrics):
    row = dict(dataset=case.name, core=case.core, panel=case.panel, horizon=case.h)
    for key in ("mse", "mae"):
        p, i, m = (metrics[a][key] for a in ARMS)
        row.update({a+"_"+key: metrics[a][key] for a in ARMS})
        for label, val in (("memory_vs_pure", gain(m, p)), ("instant_vs_pure", gain(i, p)),
                           ("memory_vs_instant", gain(m, i))):
            row[label+"_"+key+"_pct"] = val
    return row


def aggregate(rows, names, horizons):
    stats = []
    for h in horizons:
        group = [r for r in rows if r["panel"] == "matched" and r["horizon"] == h]
        expected = {(n, k) for n in names for k in CORES}
        actual = [(r["dataset"], r["core"]) for r in group]
        require(set(actual) == expected and len(actual) == len(expected), f"H={h} incomplete or duplicate")
        for name in (*names, "macro"):
            sub = [r for r in group if name == "macro" or r["dataset"] == name]
            result = dict(horizon=h, dataset=name, pairs=len(sub))
            for item in ("memory_vs_pure", "instant_vs_pure", "memory_vs_instant"):
                v = [r[item+"_mse_pct"] for r in sub]
                result[item+"_mean_pct"] = statistics.mean(v)
                result[item+"_median_pct"] = statistics.median(v)
                result[item+"_wins"] = sum(x > 0 for x in v)
                result[item+"_mae_pct"] = statistics.mean(r[item+"_mae_pct"] for r in sub)
            stats.append(result)
    return stats


def decide(val_rows):
    stats = aggregate(val_rows, DISCOVERY, HORIZONS)
    def eligible(item):
        return [h for h in HORIZONS
                if all(r[item+"_mean_pct"] > 0 and r[item+"_wins"] >= 3
                       for r in stats if r["horizon"] == h and r["dataset"] != "macro")]
    whole, history = eligible("memory_vs_pure"), eligible("memory_vs_instant")
    return dict(chosen=max(whole, default=None), whole_pass=whole, history_pass=history,
                both_pass=sorted(set(whole) & set(history)), val=stats)


def validation(out, c):
    record = load(c.path(out)/"val.json")
    require(record["spec"] == c.spec() and record["code"] == code_id(),
            f"{c.key}: validation provenance mismatch")
    arms = record["arms"]
    require(set(arms) == set(ARMS), f"{c.key}: missing arm")
    for arm, r in arms.items():
        require(r["test"] is None and 1 <= r["epoch"] <= r["epochs"] <= 30,
                f"{c.key}: unexpected TEST or epochs")
        validate_metrics(r["val"], c, 1)
        if arm != "pure":
            require(r["parent_sha"] == arms["pure"]["sha"]
                    and r["entry_audit"]["zero_read_exact"]
                    and r["entry_audit"]["tail_replay_exact"]
                    and r["entry_audit"]["initial_graph_read_gradient"] > 0,
                    f"{c.key}: graph and Pure do not match")
    for key in ("branch_init", "frozen_hash"):
        require(arms["instant"][key] == arms["memory"][key], f"{c.key}: {key} differs")
    return record


def bundle(out, cases):
    rows, signatures, references = [], {}, {}
    anchor_init = {}
    for c in cases:
        rec = validation(out, c)
        pair = (c.name, c.core)
        require(anchor_init.setdefault(pair, rec["base_init"]) == rec["base_init"],
                f"{c.key}: original 96-step initialization differs across panels")
        shared = [rec["base_init"], rec["epoch1_ids"], rec["arms"]["memory"]["branch_init"]]
        if c.panel == "matched":
            require(references.setdefault(pair, shared) == shared,
                    f"{c.key}: matched initialization or origins changed")
        if c.h == 96:
            require(rec["native_init"] == rec["base_init"], "H96 initialization drift")
        rows.append(paired(c, {a: r["val"] for a, r in rec["arms"].items()}))
        signatures[c.key] = digest(rec)
    return rows, signatures


def decision_lock(out):
    rows, signatures = bundle(out, discovery())
    data = dict(code=code_id(), signatures=signatures, **decide(rows))
    save(out/"decision.json", data, immutable=True)
    table(out/"val_discovery.csv", rows)
    table(out/"val_discovery_macro.csv", data["val"])
    return data


def test_lock(out, decision):
    cases = discovery() + followup(decision["chosen"])
    val_rows, signed = bundle(out, cases)
    require(all(signed[k] == v for k, v in decision["signatures"].items()),
            "Validation records changed since decision")
    save(out/"test_lock.json", dict(code=code_id(), decision=digest(decision),
                                    signatures=signed), immutable=True)
    table(out/"val_all.csv", val_rows)
    return cases


def check_lock(out, c, record):
    lock = load(out/"test_lock.json")
    require(lock["code"] == code_id() and lock["decision"] == digest(load(out/"decision.json"))
            and lock["signatures"].get(c.key) == digest(record), "Missing or modified TEST lock")


def test_record(out, c, rec):
    check_lock(out, c, rec)
    result = load(c.path(out)/"test.json")
    require(result["val_sha256"] == digest(rec) and set(result["scores"]) == set(ARMS),
            f"{c.key}: stale TEST record")
    for arm in ARMS:
        validate_metrics(result["scores"][arm], c, 2)
    return result["scores"]
