"""Maintain only this forecast queue's section of ../SYNC.md. No git operations."""
import argparse
import re
from pathlib import Path

from protocol import HERE, code_id, discovery, followup, load, require, test_record, validation


def progress(out, alias):
    require(re.fullmatch(r"h271-[A-Za-z0-9_.-]{1,54}", alias), "Use a unique h271-... run name")
    run = load(out/"run.json")
    require(run["code"] == code_id(), "Different experiment code")
    decision = load(out/"decision.json") if (out/"decision.json").is_file() else None
    extra = followup(decision["chosen"]) if decision else []
    n, t = 0, 0
    for c in discovery()+extra:
        if (c.path(out)/"val.json").exists():
            rec = validation(out, c)
            n += 1
            if (c.path(out)/"test.json").exists():
                test_record(out, c, rec)
                t += 1
    selected = ("待筛选" if not decision else
                ("无达标跨度" if decision["chosen"] is None else f"H={decision['chosen']}"))
    total = len(discovery()) + len(extra)
    return (f"### {alias} · 原 271 预测跨度\n\n"
            f"代码 {run['commit'][:12]}。单种子 2021，先训练 Pure，再冻结嵌入、主干和预测头。"
            f"按 Pure、仅当步、累积记忆三者全部完成计组。已排 {total} 组，"
            f"VAL {n}/{total}，TEST {t}/{total}。验证集选择结果为{selected}。"
            "以验证 MSE 选优。TEST 不参与选优。")


def merge(text, alias, body):
    start, end = (f"<!-- {tag} {alias} -->" for tag in ("begin", "end"))
    section = f"{start}\n{body}\n{end}"
    if start in text or end in text:
        require(text.count(start) == text.count(end) == 1 and text.index(start) < text.index(end),
                "Conflicting markers")
        return text[:text.index(start)] + section + text[text.index(end)+len(end):]
    return text.rstrip()+"\n\n"+section+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    body = progress(args.out, args.run)
    print(body)
    if args.write:
        target = HERE.parent/"SYNC.md"
        original = target.read_text(encoding="utf-8")
        tmp = target.with_suffix(".h271.tmp")
        tmp.write_text(merge(original, args.run, body), encoding="utf-8")
        require(original == target.read_text(encoding="utf-8"), "SYNC changed. Merge first.")
        tmp.replace(target)
