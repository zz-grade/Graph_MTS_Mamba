"""Run from joint_ssm_273 with python -m general_memory271.check --device cuda."""
import argparse
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from . import RelationMemory


def check(task, device):
    # Use the actual archived 271 backbone and task heads, with synthetic data.
    from model import Classifier
    from forecast282.data import Regressor

    torch.manual_seed(2021)
    variables, steps = 4, 96 if task == 'forecast' else 11
    cfg = dict(enc_in=variables, dropout=0., num_class=3, num_kernels=3, seq_len=steps)
    native = (Classifier(cfg, 'lru') if task == 'classify' else Regressor(variables, task, 'lru'))
    net = RelationMemory(native, [[0, 1], [1, 2, 3]], task).to(device).eval()
    net.load_state_dict(net.state_dict())
    x = torch.randn(2, steps, variables, device=device)
    valid = torch.ones_like(x[:, :, 0], dtype=torch.bool)
    if task == 'classify':
        valid[-1, -2:] = False
    visible = torch.ones_like(x, dtype=torch.bool) & valid.unsqueeze(-1)
    if task == 'impute':
        visible[:, 1::3, 1:] = False
        visible[:, 5] = False
        x[:, 1, 0] = 0  # a genuine, visible zero
    mask = visible if task == 'impute' else None
    clean = torch.where(visible, x, 0.)
    with torch.no_grad():
        expected = native(clean, valid)
        initial = net(x, valid, observed=mask)
        torch.testing.assert_close(expected, initial, atol=0, rtol=0)
        empty = RelationMemory(native, [], task).to(device).eval()
        torch.testing.assert_close(empty(x, valid, observed=mask), expected, atol=0, rtol=0)
    # Let a real optimizer step open the initially zero graph residual.
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    target = (torch.tensor([1, 0], device=device) if task == 'classify'
              else torch.randn_like(initial))

    def loss(y):
        if task == 'classify':
            return F.cross_entropy(y, target)
        if task == 'impute':
            return F.mse_loss(y[~visible], target[~visible])
        return F.mse_loss(y, target)

    net.train()
    loss(net(x, valid, observed=mask)).backward()
    assert net.graph_read.weight.grad.norm() > 0
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss(net(x, valid, observed=mask)).backward()
    for layer in (net.revision, net.gain, net.fields, native.embedding.value_embedding.tokenConv):
        norm = layer.weight.grad.norm()
        assert torch.isfinite(norm) and norm > 0
    net.eval()
    xt = x.detach().requires_grad_()
    if task == 'impute':
        # Held-out values must be invisible to both the memory and native paths.
        y = net(xt, valid, observed=visible)
        contaminated = torch.where(visible, x, torch.full_like(x, float('nan')))
        torch.testing.assert_close(net(contaminated, valid, observed=visible), y, atol=0, rtol=0)
        grad = torch.autograd.grad(y.square().mean(), xt)[0]
        assert grad[~visible].count_nonzero() == 0 and grad[:, 1, 0].abs().sum() > 0
        try:
            net(x, valid)
        except ValueError as exc:
            assert 'observed' in str(exc)
        else:
            raise AssertionError('imputation accepted a missing observation mask')
    # A middle-position read must differentiate into old inputs and both heads.
    x0, v, obs = net._inputs(xt[:, :8], valid[:, :8], visible[:, :8])
    signals = net._signals(x0, v, obs, native.embedding.value_embedding.tokenConv)
    if task == 'impute':
        assert not obs[:, 5].any() and signals[:, 5].norm() > 0
    probe = (signals[:, 4] * torch.randn_like(signals[:, 4])).sum()
    dx, gate, writer = torch.autograd.grad(probe, (xt, net.gain.weight, net.revision.weight))
    assert gate.norm() > 0 and writer.norm() > 0 and dx[:, :4].norm() > 0
    assert dx[:, 5:].count_nonzero() == 0
    print(f'{task}: {tuple(initial.shape)} | neutral and empty exact | task backward and intermediate read OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    src = Path(__file__).resolve().parents[1] / 'transfer271_input' / 'src'
    sys.path.insert(0, str(src))
    torch.set_num_threads(1)
    for task in ('classify', 'forecast', 'impute'):
        check(task, args.device)


if __name__ == '__main__':
    main()
