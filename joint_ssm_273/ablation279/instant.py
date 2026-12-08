"""Only ablate the graph's independent temporal accumulation in frozen271."""
import torch
from torch.nn import functional as F
import relational_scan_266 as scan

def signals(self, x, valid):
    bs,t = x.shape[:2]
    mask = valid[:,:,None,None]
    raw = (x*valid.unsqueeze(-1)).index_select(-1,self.ids).transpose(1,2)
    weights = torch.einsum('cd,dvk->vck',self.node_weight,self.kernels)
    padded = F.pad(raw,(weights.size(-1)-1,0),mode='replicate')
    value = F.conv1d(padded,weights.flatten(0,1).unsqueeze(1),groups=raw.size(1))
    value = value.unflatten(1,(-1,16)).permute(0,3,1,2)
    # No constant signal for a missing member. Each channel has its own decay.
    value = F.layer_norm(value,(16,),eps=1e-5)
    v,k,a,f,b = self.fields(value).chunk(5,-1)
    m = self.incidence
    assert self.mode == 'no_feedback'
    # The scan sees zero feedback and zero relation carry at all valid steps.
    # Invalid steps retain their old states. Keep a unchanged.
    b = b.new_zeros(bs,t,m.shape[0],self.width)
    f = torch.zeros_like(f)
    def pack(u):
        return u.permute(0,3,1,2).reshape(bs*self.width,t,-1).contiguous()
    r = scan.Coupled.apply(pack(v.tanh()),pack(k.tanh()),pack(1-mask*(1-a.sigmoid())),
                           pack(f),pack(1-mask*(1-b)),m)
    r = r.reshape(bs,self.width,t,-1).permute(0,2,3,1)
    return F.layer_norm(r,(self.width,),eps=1e-5)*mask


def install(net):
    assert net.graph.mode == 'no_feedback'
    net.graph.signals = signals.__get__(net.graph)
    return net


def check_equations():
    """Compare CUDA outputs and variable-history gradients to explicit ordered pairs."""
    torch.manual_seed(2021)
    v,k,a = [torch.randn(4,6,3,device='cuda',requires_grad=True) for _ in range(3)]
    a = a.sigmoid()
    m = v.new_tensor([[1,1,1],[1,0,1]])
    b = v.new_zeros(4,6,2)
    r = scan.Coupled.apply(v,k,a,torch.zeros_like(v),b,m)
    h = torch.zeros_like(v[:,0])
    expected = []
    for t in range(6):
        observed = []
        for group in ((0,1,2),(0,2)):
            observed.append(torch.stack([h[:,i]*k[:,t,j] for i in group for j in group if i!=j]).mean(0))
        expected.append(torch.stack(observed,1))
        h = a[:,t]*h+(1-a[:,t])*v[:,t]
    y = torch.stack(expected,1)
    torch.testing.assert_close(r,y,rtol=1e-5,atol=1e-6)
    grad = torch.randn_like(y)
    for g,q in zip(torch.autograd.grad(r,(v,k,a),grad),torch.autograd.grad(y,(v,k,a),grad)):
        torch.testing.assert_close(g,q,rtol=1e-5,atol=1e-6)
        assert g.norm()>0
    assert (scan.reference(v,k,a,torch.zeros_like(v),b+0.5,m)-r).abs().max()>0.01
    print('CHECK OK: no relation carry or feedback, explicit pairs and variable gradients',flush=True)
