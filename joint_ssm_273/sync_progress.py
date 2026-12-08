"""Update only one machine/run section in SYNC.md from local, completed checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, help='Unique machine and trial alias, e.g. serverA-273-v1')
    p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--write', action='store_true', help='Update local SYNC.md. No automatic git operations.')
    a = p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}', a.run):
        p.error('Use a short, non-sensitive run identifier')
    datasets = set(read(ROOT / 'configs/uea30.json'))
    rows = []
    paired = {}
    done = 0
    for path in sorted(a.out.glob('*/*/*/manifest.json')):
        folder = path.parent
        name, core, arm = folder.relative_to(a.out).parts
        m = read(path)
        if name not in datasets or (core, arm) != (m['kind'], m['arm']):
            raise ValueError(f'Invalid result folder {folder}')
        key = (name, core)
        conditions = (m['source'], m['config'], m['initial'], m['seed'], m['micro'], m['data'])
        if paired.setdefault(key, conditions) != conditions:
            raise ValueError(f'Unmatched control for {key}')
        entry = folder / 'metrics.json'
        history = read(folder / 'history.json') if (folder / 'history.json').exists() else []
        result = '未完成'
        epochs = f'—/{len(history)}'
        if entry.exists():
            r = read(entry)
            if not all(r[k] == v for k, v in m.items()):
                raise ValueError(f'Manifest mismatch {folder}')
            if hashlib.sha256((folder / 'best.pt').read_bytes()).hexdigest() != r['sha256']:
                raise ValueError(f'Checkpoint mismatch {folder}')
            b = r['best']
            if len(history) != r['epochs'] or history[r['best_epoch'] - 1]['report'] != b:
                raise ValueError(f'History mismatch {folder}')
            result = f"{b['correct']}/{b['n']} ({b['accuracy']:.2%})"
            epochs = f"{r['best_epoch']}/{r['epochs']}"
            done += 1
        dims = '/'.join(map(str, m['dims'])) if m['dims'] else '—'
        rows.append(f"| {name} | {core} | {arm} | {dims} | {m['seed']} | {m['micro']} | "
                    f"{epochs} | {result} | {m['source'][:10]} | {m['config'][:10]} |")
    if not rows:
        p.error('No manifests found. Specify the --out directory used by run.py.')
    start, end = [f'<!-- {tag} {a.run} -->' for tag in ('begin', 'end')]
    body = '\n'.join([start, '### ' + a.run, '',
                      f'已完成 {done}/{len(rows)} 个已建档任务。未派发的任务不计入分母。TEST 参与选优。', '',
                      '| 数据集 | 骨干 | 组 | 宽度 | 种子 | 微批 | 最佳/总轮 | 正确数与准确率 | 源码摘要 | 配置摘要 |',
                      '|---|---|---|---|---:|---:|---:|---|---|---|', *rows, end])
    print(body)
    if a.write:
        target = ROOT / 'SYNC.md'
        doc = target.read_text(encoding='utf-8-sig')
        if start in doc or end in doc:
            if doc.count(start) != 1 or doc.count(end) != 1 or doc.index(start) >= doc.index(end):
                raise ValueError('Conflicting synchronization markers')
            doc = doc[:doc.index(start)] + body + doc[doc.index(end) + len(end):]
        else:
            doc = doc.rstrip() + '\n\n' + body + '\n'
        tmp = target.with_suffix('.tmp')
        tmp.write_text(doc, encoding='utf8')
        tmp.replace(target)


if __name__ == '__main__':
    main()
