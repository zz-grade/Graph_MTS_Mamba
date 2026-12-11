"""Replay one of the two documented forecast pairs from a checked-out release."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT.parent / 'triplet271-1208/src/joint_ssm_273')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['ETTh1', 'ETTh2'])
    parser.add_argument('core', choices=['lru', 'mamba2'])
    parser.add_argument('--pure-weights', required=True, type=Path)
    parser.add_argument('--branch-weights', required=True, type=Path)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'raw')
    args = parser.parse_args()
    os.environ['ETT_DATA_DIR'] = str(args.data_dir.resolve())
    import torch
    from torch import nn
    from forecast282 import data
    from forecast285.models import backbone
    from forecast286.run import run_epoch
    from frozen271 import model271
    from helpers import state_hash
    from scalar_history import ScalarHistory271
    from scalar_history.model import outputs

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    info = data.read(args.branch_weights.parent / 'result.json')
    assert data.sha(args.pure_weights) == info['parent_sha']
    assert data.sha(args.branch_weights) == info['sha']
    series, borders, groups = data.load(args.dataset)
    windows = data.windows(series.cuda(), borders, 'forecast')
    data.seed()
    pure = nn.Module()
    pure.native = (data.Regressor(7, 'forecast', 'mamba2') if args.core == 'mamba2'
                   else backbone(args.core)).cuda()
    pure.load_state_dict(torch.load(args.pure_weights, weights_only=True, map_location='cpu'))
    assert state_hash(pure.native.state_dict()) == info['frozen_hash']
    model = ScalarHistory271(pure.requires_grad_(False).eval(), 'forecast', args.core, groups, 'scalar_history').cuda()
    graph = model.graph_model
    assert state_hash(model271.trainable(graph)) == info['branch_init']
    model271.restore(graph, torch.load(args.branch_weights, weights_only=True, map_location='cpu'))
    x = windows[0][:3, :96]
    mask = torch.ones_like(x[:, :, 0])
    graph.train()
    signal, reader, writer, current = outputs(graph, x, mask, credit=True)
    params = (graph.graph.delayed_read.gate.weight, graph.graph.inner_write.revision.weight, current)
    probe = torch.linspace(-1, 1, reader.numel(), device=x.device).reshape_as(reader)
    rd = torch.autograd.grad((reader * probe).sum(), params, allow_unused=True)
    wr = torch.autograd.grad((writer * probe).sum(), params, allow_unused=True)
    assert rd[0].norm() > 0 and rd[1] is None and rd[2] is None
    assert wr[0] is None and wr[1].norm() > 0 and wr[2][:, :-1].norm() > 0
    assert wr[2][:, -1].count_nonzero() == 0
    with torch.no_grad():
        torch.testing.assert_close(signal, outputs(graph.eval(), x, mask)[0])
        scores = {key: run_epoch(model, windows[i], i)['mse'] for key, i in [('val', 1), ('test', 2)]}
    for key, score in scores.items():
        if abs(score - info[key]['mse']) > 1e-5:
            raise ValueError(f'{key} MSE differs: {score} vs {info[key]["mse"]}')
    print(json.dumps(dict(dataset=args.dataset, core=args.core, gradient_paths_verified=True, **scores)))


if __name__ == '__main__':
    main()
