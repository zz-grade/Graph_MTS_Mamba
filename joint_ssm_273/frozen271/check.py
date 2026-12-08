"""No data, pretrained weights, fitting, or TEST access required. Run from joint_ssm_273."""
from pathlib import Path
import sys
import argparse
import json
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import read, ROOT, CORES, digest
from model271 import backbone, attach, trainable
from model import Joint, ARMS


def probe(net, cfg, compare=None):
    # An asymmetric deterministic input with right padding and an active graph read.
    count = cfg['model']['enc_in']
    t = 13
    x = torch.arange(2*t*count, dtype=torch.float32).reshape(2,t,count)
    x = (((x*17+11) % 43)-21).cuda() / 16
    valid = torch.ones(2,t,device='cuda')
    valid[1,-3:] = 0
    x = x*valid[...,None]
    net.train()
    assert not net.native.training and not net.embedding.training and net.graph.training
    assert net.graph.mode == 'no_feedback'
    assert not any(p.requires_grad for mod in (net.native,net.embedding) for p in mod.parameters())
    tokens = []
    hook = net.native.register_forward_pre_hook(lambda mod, args: tokens.append(args[0].detach()))
    with torch.no_grad():
        off = net(x,valid)
        torch.testing.assert_close(tokens.pop(),net.embedding(x),atol=0,rtol=0)
        w = net.read_pair.weight[:,128:]
        w.copy_(torch.eye(128,device=w.device)*0.25)
        r = net.graph.signals(x,valid)
        assert not r[:,0].count_nonzero() and not r[1,-3:].count_nonzero()
    logits = net(x,valid)
    hook.remove()
    delta = tokens.pop() - net.embedding(x)
    assert delta.norm() > 0 and not torch.equal(logits,off)
    (logits*torch.arange(1,logits.numel()+1,device=x.device).view_as(logits)).sum().backward()
    assert all(p.grad is None for mod in (net.native,net.embedding) for p in mod.parameters())
    assert not net.graph.fields.weight.grad.view(5,-1)[3].count_nonzero()
    if compare is not None:
        # Bind ref to the *same* reader, without changing the live experiment.
        with torch.no_grad():
            compare.eval()
            compare.node.weight.copy_(net.graph.node_weight)
            compare.fields.load_state_dict(net.graph.fields.state_dict())
            compare.ports.load_state_dict(net.outputs.state_dict())
            wt,wg=net.read_pair.weight.chunk(2,dim=1)
            compare.time_read.weight.copy_(wt)
            compare.graph_read.weight.copy_(wg)
            states=compare.signals(x,valid,compare.native.embedding.value_embedding.tokenConv)
            tok=compare.tokens(x,valid)
            scores=compare(x,valid)
            torch.testing.assert_close(states,r,atol=3e-5,rtol=2e-4)
            torch.testing.assert_close(tok,delta+net.embedding(x),atol=3e-5,rtol=2e-4)
            torch.testing.assert_close(scores,logits,atol=3e-5,rtol=2e-4)
            print('273/ref eval, mapped weights, max logit error',float((scores-logits).abs().max()))
    def sample(a):
        a = a.detach().float().flatten()
        return a[torch.linspace(0,len(a)-1,31).long()].cpu().tolist()
    return dict(states=sample(r),delta=sample(delta),logits=logits.detach().cpu().tolist(),
                fields_grad=sample(net.graph.fields.weight.grad),read_grad=sample(net.read_pair.weight.grad))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='Verify all 150 starts, including upstream Mamba kernels')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    archive = read(HERE/'archive.json')
    golden = read(HERE/'probe.json')
    assert len(archive)==150
    tested=0
    for key,spec in archive.items():
        name,k = key.split('/')
        cfg = read(ROOT/'configs'/f'{name}.json')
        if digest(cfg)!=spec['config'] or k!=spec['kind']:
            raise ValueError(f'Configuration or membership mismatch at {key}')
        if not args.all and key not in golden:
            continue
        base=backbone(cfg,k)
        if cfg['members']:
            net=attach(base,cfg['members'],spec)
            if key in golden:
                compare=Joint(backbone(cfg,k),cfg['members'],ARMS['ref']).cuda()
                got=probe(net,cfg,compare)
                del compare
                for field,ref in golden[key].items():
                    try:
                        torch.testing.assert_close(torch.tensor(got[field]),torch.tensor(ref),
                                                   rtol=3e-4,atol=5e-5)
                    except AssertionError as e:
                        raise AssertionError(f'{key} {field} differs from 271') from e
                print('Original nonzero readout and backward probe OK',key,flush=True)
            del net
        else:
            assert name=='Libras' and spec['branch'] is None
        del base
        tested+=1
    print(f'OK: 150 configuration checks, {tested} model starts, {len(golden)} numeric probes')


if __name__=='__main__':
    main()
