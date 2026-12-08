"""Batch 273, joint training from scratch and matched pure baselines."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from helpers import capture_rng, digest, reset, restore_rng, state_hash
from model import ARMS, Classifier, Extended, Joint, check
from preprocess import _rows, moments, transform
from selection import AuthorSelector, NOTICE

ROOT = Path(__file__).resolve().parent
CORES = ('lru', 'mamba2', 'linoss_im', 'lrc_real', 'mamba3')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    if path.suffix == '.pt':
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_data(cfg, root, tmp):
    name, model = cfg['dataset'], cfg['model']
    data, hashes = [], {}
    for split in ('TRAIN', 'TEST'):
        path = root / name / f'{name}_{split}.ts'
        hashes[split] = file_hash(path)
        if cfg['original_sha'] and cfg['original_sha'][split] != hashes[split]:
            raise ValueError(f'Check dataset version, split and line endings: {path}')
        labels, lengths = zip(*[(label, n) for _, label, n in _rows(path)])
        if split == 'TRAIN':
            classes = sorted(set(labels))
            if len(classes) != model['num_class']:
                raise ValueError(f'Unexpected class count in {path}')
        if max(lengths) > model['seq_len']:
            raise ValueError(f'Sequence too long in {path}')
        # Read decimal text in float64. Only cast after per-split normalization.
        x = np.memmap(Path(tmp) / split, mode='w+', dtype=np.float64,
                      shape=(len(labels), model['seq_len'], model['enc_in']))
        for i, (row, label, n) in enumerate(_rows(path)):
            if len(row) != x.shape[-1] or (label, n) != (labels[i], lengths[i]):
                raise ValueError(f'Unexpected row {i} in {path}')
            for j, col in enumerate(row):
                values = np.fromstring(col.replace('?', 'nan'), sep=',', dtype=np.float64)
                if len(values) != n:
                    raise ValueError(f'Malformed row {i} in {path}')
                x[i, :n, j] = values
            x[i, n:] = 0
        stats = moments(x, lengths)
        raw = x
        x = np.memmap(Path(tmp) / (split + '.f32'), mode='w+', dtype=np.float32, shape=raw.shape)
        for i, n in enumerate(lengths):
            x[i, :n] = transform(raw[i, :n], stats, name == 'EthanolConcentration')
            x[i, n:] = 0
        del raw
        data.append(TensorDataset(torch.from_numpy(x), torch.tensor(lengths),
                                  torch.tensor([classes.index(y) for y in labels]), torch.arange(len(x))))
    return data, hashes


def batches(loader):
    for x, n, y, idx in loader:
        mask = (torch.arange(x.shape[1])[None, :] < n[:, None]).float()
        yield x.cuda(), mask.cuda(), y, idx


@torch.no_grad()
def evaluate(net, loader, micro):
    net.eval()
    losses, labels, logits = [], [], []
    for x, m, y, _ in batches(loader):
        z = torch.cat([net(a, b).cpu() for a, b in zip(x.split(micro), m.split(micro))])
        logits.append(z)
        labels.append(y)
        losses.append(F.cross_entropy(z, y))
    z, y = torch.cat(logits), torch.cat(labels)
    correct = int((z.softmax(-1).argmax(-1) == y).sum())
    return dict(accuracy=correct / len(y), loss=torch.stack(losses).mean().item(),
                correct=correct, n=len(y)), z


def build(cfg, kind, arm):
    reset(cfg['train']['seed'])
    cls = Classifier if kind in ('lru', 'mamba2') else Extended
    base = cls(cfg['model'], kind).cuda()
    init = state_hash(base.state_dict())
    if init != cfg['initial'][kind]:
        raise RuntimeError(f'{kind} initialization mismatch: {init}. Check versions and configuration.')
    net = base if arm == 'pure' else Joint(base, cfg['members'], ARMS[arm]).cuda()
    assert all(p.requires_grad for p in net.parameters())
    return net, init


def experiment(args, cfg, data, hashes, kind, arm):
    name, opt = cfg['dataset'], cfg['train']
    if arm != 'pure' and not cfg['members']:
        print(name, kind, arm, 'no groups; identical to pure, skipped')
        return
    net, init = build(cfg, kind, arm)
    size = opt['batch_size']
    micro = args.micro or size
    assert opt['patience'] == 10 and opt['seed'] == 2021 and micro > 0
    source = digest({p.name: file_hash(p) for p in ROOT.glob('*.py') if p.name != 'sync_progress.py'})
    identity = dict(source=source, config=digest(cfg), data=hashes, kind=kind, arm=arm, dims=ARMS.get(arm),
                    seed=opt['seed'], initial=init, whole_init=state_hash(net.state_dict()),
                    trainable=sum(p.numel() for p in net.parameters()), micro=micro, notice=NOTICE)
    folder = args.out / name / kind / arm
    print(name, kind, arm, identity['trainable'], 'parameters', flush=True)
    if args.check:
        if arm != 'pure':
            print(check(net, data, arm))
        else:
            x, n, y, _ = next(iter(DataLoader(data[0], batch_size=2)))
            m = (torch.arange(x.shape[1])[None, :] < n[:, None]).float()
            loss = F.cross_entropy(net(x.cuda(), m.cuda()), y.cuda())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4., error_if_nonfinite=True)
        print('OK', init[:16], flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    best, resume, result = (folder / f for f in ('best.pt', 'resume.pt', 'metrics.json'))
    manifest = folder / 'manifest.json'
    if manifest.exists() and digest(read(manifest)) != digest(identity):
        raise ValueError(f'Different experiment in {folder}. Use a new --out.')
    save(manifest, identity)
    if result.exists():
        if file_hash(best) != read(result)['sha256']:
            raise RuntimeError('Invalid best checkpoint')
        print('Completed', read(result)['best'])
        return
    train, test = [DataLoader(ds, batch_size=size, shuffle=(i == 0), num_workers=0,
                              drop_last=False) for i, ds in enumerate(data)]
    optimizer = torch.optim.RAdam(net.parameters(), lr=opt['learning_rate'],
                                  weight_decay=opt['weight_decay'])
    selector = AuthorSelector(patience=10)
    orders = read(ROOT / 'pilot_orders.json').get(name + '/' + kind, [])
    hist = []
    reset(opt['seed'])
    if resume.exists():
        ck = torch.load(resume, map_location='cpu', weights_only=True)
        net.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        selector.__dict__.update(ck['selector'])
        hist = ck['history']
        restore_rng(ck['rng'])
        del ck
    for epoch in range(len(hist) + 1, opt['epochs'] + 1):
        if selector.stopped:
            break
        net.train()
        order = []
        for x, m, y, idx in batches(train):
            order.append(idx.tolist())
            optimizer.zero_grad(set_to_none=True)
            for a, b, label in zip(x.split(micro), m.split(micro), y.split(micro)):
                loss = F.cross_entropy(net(a, b), label.cuda())
                (loss if len(label) == len(y) else loss * (len(label) / len(y))).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), opt['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
        sig = digest(order)
        if epoch <= len(orders) and sig != orders[epoch - 1]:
            raise RuntimeError(f'TRAIN order mismatch at {epoch}')
        first, _ = evaluate(net, test, micro)
        second, _ = evaluate(net, test, micro)
        if selector.observe(first['accuracy'], first['loss'], epoch):
            save(best, net.state_dict())
        hist.append(dict(epoch=epoch, order=sig, selection=first, report=second))
        save(resume, dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                          selector=vars(selector), history=hist, rng=capture_rng()))
        save(folder / 'history.json', hist)
        if epoch == 1 or epoch % 10 == 0:
            print(epoch, second['correct'], selector.best_epoch, flush=True)
    net.load_state_dict(torch.load(best, map_location='cpu', weights_only=True))
    measured, logits = evaluate(net, test, micro)
    reported = hist[selector.best_epoch - 1]['report']
    if measured['correct'] != reported['correct'] or abs(measured['loss'] - reported['loss']) > 1e-5:
        raise RuntimeError('Checkpoint replay failed')
    save(folder / 'logits.pt', logits)
    save(result, dict(**identity, best=reported, best_epoch=selector.best_epoch,
                      epochs=len(hist), sha256=file_hash(best)))
    print('DONE', name, kind, arm, selector.best_epoch, reported, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', default=['RacketSports'])
    p.add_argument('--cores', nargs='+', choices=CORES, default=['lru'])
    p.add_argument('--arms', nargs='+', choices=['pure', *ARMS], default=['pure', 'ref'])
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--micro', type=int, help='Optional per-forward cap. Changes floating point and dropout.')
    p.add_argument('--check', action='store_true', help='No training or checkpoint writes')
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error('Linux CUDA GPU required')
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    print(NOTICE, flush=True)
    names = read(ROOT / 'configs/uea30.json')
    for name in (names if args.datasets == ['all'] else args.datasets):
        if name not in names:
            p.error('Unknown dataset ' + name)
        cfg = read(ROOT / 'configs' / (name + '.json'))
        assert cfg['dataset'] == name
        with tempfile.TemporaryDirectory() as tmp:
            data, hashes = load_data(cfg, args.data_root, tmp)
            for kind in args.cores:
                for arm in args.arms:
                    experiment(args, cfg, data, hashes, kind, arm)
                    gc.collect()
                    torch.cuda.empty_cache()
            del data


if __name__ == '__main__':
    main()
