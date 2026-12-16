"""Summaries for locked checkpoints. No model calls or TEST-based selection."""
from protocol import (ARMS, DISCOVERY, FOLLOWUP, HORIZONS, aggregate, cuts, gain,
                      paired, require, table, test_record, validation)


def prefixes(s):
    totals = {"mse": 0., "mae": 0.}
    count, out = 0, {}
    for end in sorted(map(int, s["bands"])):
        band = s["bands"][str(end)]
        count += band["count"]
        for metric in totals:
            totals[metric] += band[metric]*band["count"]
        out[end] = {key: val/count for key, val in totals.items()}
    return out


def compare_tail(rows):
    # Different target lengths have different raw MSE. Compare the same initial leads.
    pairs = []
    for c, scores in rows.items():
        if c.panel != "matched":
            continue
        for other, longer in rows.items():
            if (other.panel != c.panel or other.name != c.name or other.core != c.core
                    or other.h <= c.h or other.h not in (96, 720)):
                continue
            row = dict(dataset=c.name, core=c.core, dedicated_h=c.h, long_h=other.h)
            head = {arm: prefixes(longer[arm])[c.h] for arm in ARMS}
            for arm in ARMS:
                for metric in ("mse", "mae"):
                    a, b = scores[arm][metric], head[arm][metric]
                    row[f"{arm}_direct_{metric}"] = a
                    row[f"{arm}_prefix_{metric}"] = b
                    row[f"{arm}_direct_vs_prefix_{metric}_pct"] = gain(a, b)
            for comparison in ("memory_vs_pure_mse_pct", "memory_vs_instant_mse_pct"):
                row[f"direct_minus_prefix_{comparison}_points"] = (
                    paired(c, scores)[comparison] - paired(c, head)[comparison])
            pairs.append(row)
    return pairs


def write_reports(out, cases, decision):
    records = {c: validation(out, c) for c in cases}
    chosen = decision["chosen"]
    root = out/"summary"
    for split in ("val", "test"):
        if split == "val":
            data = {c: {a: r["arms"][a]["val"] for a in ARMS} for c, r in records.items()}
        else:
            data = {c: test_record(out, c, r) for c, r in records.items()}
        rows, leads, audit = [], [], []
        for c, scores in data.items():
            rows.append(paired(c, scores))
            for arm, s in scores.items():
                r = records[c]["arms"][arm]
                audit.append(dict(case=c.key, arm=arm, epoch=r["epoch"], epochs=r["epochs"],
                                  best_sha256=r["sha"], parent_sha256=r.get("parent_sha", ""),
                                  native_init=records[c]["native_init"], graph=c.spec()["graph_sha256"],
                                  raw=c.spec()["raw_sha256"], code=records[c]["code"],
                                  n=s["count"], mse=s["mse"], mae=s["mae"]))
            for lo, hi in zip([0]+cuts(c.h), cuts(c.h)):
                band = {a: scores[a]["bands"][str(hi)] for a in ARMS}
                leads.append(dict(**paired(c, band), lead_start=lo+1, lead_end=hi))
        table(root/f"{split}_paired.csv", rows)
        table(root/f"{split}_checkpoints.csv", audit)
        table(root/f"{split}_leads.csv", leads)
        table(root/f"{split}_same_targets.csv", compare_tail(data))
        first = [r for r in rows if r["dataset"] in DISCOVERY]
        stats = aggregate(first, DISCOVERY, HORIZONS)
        table(root/f"{split}_screen.csv", stats)
        # Only the locked H and H96 are allowed into external replication.
        if chosen is not None:
            horizons = sorted({96, chosen})
            rest = [r for r in rows if r["dataset"] in FOLLOWUP]
            table(root/f"{split}_replication.csv", aggregate(rest, FOLLOWUP, horizons))
            table(root/f"{split}_six.csv", aggregate(rows, DISCOVERY+FOLLOWUP, horizons))
        elif any(c.name in FOLLOWUP for c in cases):
            raise ValueError("Unscheduled replication")
        require(len(rows) == len(cases), "Incomplete report")
    # Explicit absence of a candidate is a valid result.
    lines = ["# 271 预测跨度实验", "",
             f"验证集选出的跨度为 {chosen if chosen else '无'}。原论文 96 步单列，不参与选择。",
             f"整体结构通过的跨度为 {decision['whole_pass']}，"
             f"关系历史相对仅当步通过的跨度为 {decision['history_pass']}。",
             "正数表示原 271 的 MSE 相对参照降低。前两集每档等权汇总 10 组。",
             "", "|跨度|VAL 相对纯主干 %|TEST 相对纯主干 %|TEST 胜 / 10|TEST 相对仅当步 %|",
             "|---:|---:|---:|---:|---:|"]
    val = {r["horizon"]: r for r in decision["val"] if r["dataset"] == "macro"}
    for r in stats:
        if r["dataset"] == "macro":
            h = r["horizon"]
            lines.append(f"|{h}|{val[h]['memory_vs_pure_mean_pct']:+.2f}|"
                         f"{r['memory_vs_pure_mean_pct']:+.2f}|{r['memory_vs_pure_wins']}|"
                         f"{r['memory_vs_instant_mean_pct']:+.2f}|")
    if chosen is not None:
        lines.extend(["", "## 另外四集的锁定跨度复核", "",
                      "|跨度|TEST 相对纯主干 %|TEST 胜 / 20|TEST 相对仅当步 %|",
                      "|---:|---:|---:|---:|"])
        for r in aggregate(rest, FOLLOWUP, sorted({96, chosen})):
            if r["dataset"] == "macro":
                lines.append(f"|{r['horizon']}|{r['memory_vs_pure_mean_pct']:+.2f}|"
                             f"{r['memory_vs_pure_wins']}|{r['memory_vs_instant_mean_pct']:+.2f}|")
    lines.extend(["", "跨度由验证集预先锁定。测试方向反转时报告未复现，保留原 96 步论文结果。",
                  "仅一个种子。各步代表不同数据集的采样间隔。相邻窗口重叠。",
                  "具体数据集、MAE、相同目标对照及单列的 paper96 见同目录 CSV。"])
    (root/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
