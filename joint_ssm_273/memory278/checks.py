"""Numerical checks for the two native backbones and their extra traces."""
from conditional import *


def check(net,donor,data):
    x,n,y,_=data[0].tensors
    x=x[:3,:17].cuda().contiguous()
    m=torch.ones(x.shape[:2],device='cuda')
    m[-1,-2:]=0
    x=x*m[:,:,None]
    net.train()
    run.reset()
    with torch.no_grad(): baseline=net.native(x,m)
    run.reset()
    with torch.no_grad():
        trace={}
        z=net(x,m,trace=trace)
        torch.testing.assert_close(z,baseline,rtol=0,atol=0)
        conv=net.native.embedding.value_embedding.tokenConv
        ref=donor.graph.signals(x,m) if net.frozen else donor.signals(x,m,conv)
        torch.testing.assert_close(trace['r'],ref,rtol=0,atol=0)
        assert not trace['w'][-1,-2:].any() and not trace['q'][-1,-2:].any()
        u,w,q=trace['u'],trace['w'],trace['q']
        core=net.native.seq[0]
        if net.kind=='lru':
            drive=torch.complex(F.linear(u,core.B[0]),F.linear(u,core.B[1]))*core.gamma.exp()
            A=torch.complex(-core.nu.exp(),core.theta.exp()).exp()
            state=torch.zeros_like(w[:,0],dtype=drive.dtype)
            rows=[]
            for i in range(x.size(1)):
                state=A*state+w[:,i]*drive[:,i,None]
                val=(q[:,i]*state).mean(1)
                rows.append(F.linear(val.real,core.C[0])-F.linear(val.imag,core.C[1]))
        else:
            from mamba_ssm.modules.mamba2 import causal_conv1d_fn
            z,xbc,dt=core.in_proj(u).split([256,384,8],-1)
            xbc=core.act(core.conv1d(xbc.transpose(1,2)).transpose(1,2)[:,:x.size(1)])
            val,B,C=xbc.split([256,64,64],-1)
            dt=F.softplus(dt+core.dt_bias)
            state=torch.zeros((*w[:,0].shape,32,64),device='cuda')
            rows=[]
            for i in range(x.size(1)):
                A=(-core.A_log.exp()*dt[:,i]).exp()
                drive=(dt[:,i,:,None]*val[:,i].reshape(len(x),8,32))[...,None]*B[:,i,None,None,:]
                state=A[:,None,:,None,None]*state+w[:,i,:,:,None,None]*drive[:,None]
                rows.append(torch.einsum('bghpn,bgh,bn->bhp',state,q[:,i],C[:,i])/w.size(2))
        exact=torch.stack(rows,1)
        rel=float((trace['extra']-exact).norm()/exact.norm().clamp_min(1e-8))
        print('serial relative error',rel,flush=True)
        if net.kind=='mamba2':
            # Compare the packed group dimension to separately scanning each group
            # with the identical native Triton dot precision. The reference above uses FP32.
            singles=[]
            for i in range(w.size(2)):
                t1={}
                mamba(core,u,w[:,:,i:i+1],q[:,:,i:i+1],net.controls.alpha,t1)
                singles.append(t1['extra'])
            torch.testing.assert_close(trace['extra'],torch.stack(singles).mean(0),atol=2e-5,rtol=3e-5)
            assert rel<.003
        else:
            torch.testing.assert_close(trace['extra'],exact,atol=2e-5,rtol=3e-4)
        net.controls.alpha.fill_(.25)
    F.cross_entropy(net(x,m),y[:3].cuda()).backward()
    for p in (net.graph.node,net.graph.fields.weight,net.controls.alpha,
              net.controls.query.weight,net.controls.write[0].weight,net.controls.read[0].weight):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0
    assert all(not p.requires_grad and p.grad is None for p in net.native.parameters()) if net.frozen else conv.weight.grad.norm()>0
    assert net.native.training!=net.frozen
    print('PASS',net.kind,net.frozen,'native identity, relations, serial recurrence, padding, gradients',flush=True)
