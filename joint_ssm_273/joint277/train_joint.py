"""Joint training of 273/ref and the two relation277 controllers."""
from adapter import HERE, ROOT, ARMS, build, check, run
from run import (argparse,gc,tempfile,Path,torch,F,DataLoader,read,save,file_hash,digest,
                 state_hash,AuthorSelector,NOTICE,CORES,load_data,batches,reset,evaluate,
                 restore_rng,capture_rng)


def experiment(args, cfg, data, hashes, kind, arm):
    name, opt = cfg['dataset'], cfg['train']
    if arm != 'pure' and not cfg['members']:
        print(name, kind, arm, 'no groups; identical to pure, skipped')
        return
    net, init = build(cfg, kind, arm, args.replay)
    size = opt['batch_size']
    micro = args.micro or size
    assert opt['patience'] == 10 and opt['seed'] == 2021 and micro > 0
    source = digest({str(p.relative_to(ROOT)): file_hash(p) for p in [*ROOT.glob('*.py'),*HERE.glob('*.py'),ROOT/'relation277'/'relation.py'] if p.name != 'sync_progress.py'})
    identity = dict(source=source, config=digest(cfg), data=hashes, kind=kind, arm=arm, dims=(16,32,128), replay=args.replay,
                    shared_init=state_hash({k:v for k,v in net.state_dict().items() if not k.startswith('control.')}),
                    seed=opt['seed'], initial=init, whole_init=state_hash(net.state_dict()),
                    trainable=sum(p.numel() for p in net.parameters()), micro=micro, notice=NOTICE)
    folder = args.out / name / kind / arm
    print(name, kind, arm, identity['trainable'], 'parameters', flush=True)
    if args.check:
        if arm=='ref':
            print(run.check(net,data,arm))
        else:
            check(cfg,kind,arm,data,args.replay)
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
        print(name,kind,arm,epoch, second['correct'], selector.best_epoch, flush=True)
    net.load_state_dict(torch.load(best, map_location='cpu', weights_only=True))
    measured, logits = evaluate(net, test, micro)
    reported = hist[selector.best_epoch - 1]['report']
    if measured['correct'] != reported['correct'] or abs(measured['loss'] - reported['loss']) > 1e-5:
        raise RuntimeError('Checkpoint replay failed')
    save(folder / 'logits.pt', logits)
    probe = None
    if arm!='ref':
        x,lengths,*_=data[0].tensors
        x=x[:16].cuda()
        mask=(torch.arange(x.size(1))[None,:]<lengths[:16,None]).cuda().float()
        probe=dict(n=len(x),**net.inspect(x,mask))
    save(result, dict(**identity, train_probe=probe, best=reported, best_epoch=selector.best_epoch,
                      epochs=len(hist), sha256=file_hash(best)))
    print('DONE', name, kind, arm, selector.best_epoch, reported, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', default=['RacketSports'])
    p.add_argument('--cores', nargs='+', choices=CORES, default=['lru'])
    p.add_argument('--arms', nargs='+', choices=['ref', *ARMS], default=['ref', *ARMS])
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('runs/joint277'))
    p.add_argument('--replay', action='store_true', help='CUDA graph for the controller only')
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
