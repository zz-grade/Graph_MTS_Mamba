"""Paired interface, nonzero-readout, history intervention, mask and gradient checks."""
import torch
from train277 import (ARMS, FROZEN, ROOT, read, backbone, attach, upgrade, frozen_hash,
                      trainable, state_hash, reset)


def check_step(model):
    d = model.width
    x = torch.randn(2,8,3,d,device='cuda')
    ell = torch.randn_like(x)
    valid = torch.ones(2,8,device=x.device)
    valid[:,3] = 0
    valid[1,-2:] = 0
    with torch.no_grad():
        # Deliberately enable the learned correction; a zero head cannot test history use.
        model.step_head.weight.uniform_(-.15,.15)
        model.log_rate.uniform_(-.3,.3)
        if model.write_head is not None:
            model.write_head.weight.uniform_(-.15,.15)
        raw, info = model(x,ell,valid,True)
        assert torch.isfinite(raw).all()
        assert torch.equal(raw[:,3],raw[:,2]) and torch.equal(raw[1,-1],raw[1,-3])
        assert ((info['keep']>=0)&(info['keep']<=1)).all()
        diff = (info['blank_keep'][:,1:]-info['keep'][:,1:]).abs().max()
        assert diff>1e-5
        changed = x.clone()
        changed[:,:,0] *= -1
        changed[:,5:] *= 3
        other = model(changed,ell,valid)
        torch.testing.assert_close(raw[:,:5,1:],other[:,:5,1:],atol=0,rtol=0)
        if model.write_head is None:
            torch.testing.assert_close(info['keep']+info['write'],torch.ones_like(x))
        else:
            q = model.current(torch.nn.functional.layer_norm(x[:,1],(d,)))
            args = (q,raw[:,0],ell[:,1],model.log_rate.exp())
            keep,write,_ = model.gates(*args)
            assert (write+keep-1).abs().max()>1e-5
            model.write_head.weight.mul_(2)
            keep2,write2,_ = model.gates(*args)
            assert torch.equal(keep,keep2) and (write-write2).abs().max()>1e-5
    # Check differentiable history, including the path through the control network.
    x.requires_grad_()
    raw=model(x,ell,valid)
    raw[:,-1].square().mean().backward()
    assert x.grad[:,0].norm()>0 and x.grad[:,3].count_nonzero()==0
    for name,p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0, name
    return float(diff)


def main():
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    archive=read(FROZEN/'archive.json')
    for name in ['RacketSports','Handwriting','NATOPS','FingerMovements']:
        cfg=read(ROOT/'configs'/f'{name}.json')
        spec=archive[name+'/lru']
        reset()
        x=torch.randn(3,19,cfg['model']['enc_in'],device='cuda')
        valid=torch.ones(3,19,device='cuda')
        valid[-1,-3:]=0
        x=x*valid[...,None]
        net=attach(backbone(cfg,'lru'),cfg['members'],spec)
        base=frozen_hash(net)
        with torch.no_grad():
            net.read_pair.weight[:,128:].copy_(torch.eye(128,device='cuda')*.25)
            r0=net.graph.signals(x,valid)
            z0=net(x,valid)
            assert (z0-net.native(net.embedding(x),valid)).norm()>0
        init=None
        for arm in ARMS:
            model=upgrade(attach(backbone(cfg,'lru'),cfg['members'],spec),arm)
            model.train()
            graph=model.graph
            assert frozen_hash(model)==base and not model.native.training and not model.embedding.training
            common=state_hash({k:v for k,v in trainable(model).items() if 'write_head' not in k})
            if init is not None:
                assert init==common
            init=common
            with torch.no_grad():
                model.read_pair.weight.copy_(net.read_pair.weight)
                r=graph.signals(x,valid)
                z=model(x,valid)
                torch.testing.assert_close(r,r0,atol=3e-5,rtol=3e-5)
                torch.testing.assert_close(z,z0,atol=3e-5,rtol=3e-5)
                assert not r[-1,-3:].count_nonzero() and not r[:,0].count_nonzero()
            diff=check_step(graph.control)
            model.zero_grad(set_to_none=True)
            # A reference scan independent of the fused h-to-s path.
            s,ell=graph.observations(x,valid)
            sr,er=graph.observations(x,valid,reference=True)
            torch.testing.assert_close(s,sr,atol=3e-6,rtol=3e-5)
            outputs=[graph.control(a,b,valid) for a,b in ((s,ell),(sr,er))]
            params=list(graph.parameters())
            grads=[torch.autograd.grad(y.square().sum(),params) for y in outputs]
            for u,w in zip(*grads):
                torch.testing.assert_close(u,w,atol=5e-4,rtol=3e-3)
            assert graph.inspect(x,valid)['history_gate_mae']>0
            print(name,arm,'max state/logits error',float((r-r0).abs().max()),
                  float((z-z0).abs().max()),'history sensitivity (forced)',diff,flush=True)
    print('PASS: initialization, masked causal scan, group isolation, feedback off, gradients and gates')


if __name__=='__main__':
    main()
