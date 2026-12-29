"""Two equal requests. Only the pairing of prior values changes within a pair.
An algebraic example for the reader, with no model fit or time-series data.
"""
import torch
from .paired_value import PartnerValue


@torch.no_grad()
def example():
    # One 8-D channel is enough. Choose unit length for all three projections.
    eq = PartnerValue().double()
    for layer in (eq.local, eq.group, eq.content):
        layer.weight.zero_()
        layer.weight[0,0] = 1.
    p = torch.tensor([[.7,.1,.1,.1], [.1,.7,.1,.1]])
    c = p / p.sum(0)
    alpha = torch.ones(2) / 3   # one third goes to the original empty choice
    incidence = torch.ones(2,1)
    value = torch.zeros(2,8)
    value[0,0] = 1.
    def evaluate(bg, local_a=1., local_c=0., swap=False):
        r = torch.zeros(2,32)
        r[:,0] = torch.tensor([local_a,local_c])
        g = torch.zeros(1,32)
        g[0,0] = bg
        old = c.T @ (.5 * (value.flip(0) if swap else value))
        h = p @ old
        z = eq.background(r,g,incidence)
        original = alpha @ h
        mass = alpha.sum()
        pooled = mass * eq.value(original/mass, (alpha @ z)/mass)
        proposed = eq(r,g,incidence,old,p,alpha)
        return dict(partner_reads=h[:,0].tolist(), original=float(original[0]),
                    same_params_pooled=float(pooled[0]), paired=float(proposed[0]))
    results=[]
    for bg in (0., 1., -1.):
        same = evaluate(bg)
        swapped = evaluate(bg, swap=True)
        for col in ('original','same_params_pooled'):
            assert abs(same[col]-swapped[col]) < 1e-12
        gap = same['paired'] - swapped['paired']
        repeated = evaluate(bg,.5,.5)['paired']-evaluate(bg,.5,.5,swap=True)['paired']
        assert abs(repeated)<1e-12
        assert abs(gap)>1e-6
        results.append(dict(group=bg,first=same,exchanged=swapped,
                            paired_gap=gap, equal_local_gap=repeated))
    assert abs(results[0]['paired_gap']-results[1]['paired_gap'])>1e-5
    return results


if __name__=='__main__':
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    records = example()
    print(records)
