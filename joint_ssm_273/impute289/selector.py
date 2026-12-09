"""Batch 253 constrained proposals and per-center two-coordinate AdaGrad update."""
import itertools
import math
import random

import torch
from impute288.bridge import Bridge, routes


def overlaps(groups):
    return tuple(len(set(a)&set(b)) for a,b in itertools.combinations(groups,2))


class Selector:
    def __init__(self, graph):
        self.groups=[list(g) for g in graph["members"]]
        self.overlap=overlaps(self.groups)
        self.cover=set().union(*self.groups)
        self.edges=[r["open_edges"] for r in graph["draws"]]
        self.pools=[]
        for group,edges in zip(self.groups,self.edges):
            pool=set(group)
            for a,b in edges:
                if a in group or b in group:
                    pool.update((a,b))
            self.pools.append(sorted(pool))
        self.score=[{v:0. for v in pool} for pool in self.pools]
        self.square=[d.copy() for d in self.score]
        self.rng=random.Random(2021)
        self.cycle=[]

    def moves(self,g):
        current=self.groups[g]
        for old,new in itertools.product(current[1:], sorted(set(self.pools[g])-set(current))):
            nodes=[current[0],*sorted(set(current[1:])-{old}|{new})]
            trial=self.groups.copy()
            trial[g]=nodes
            if set().union(*trial)!=self.cover or overlaps(trial)!=self.overlap:
                continue
            seen={nodes[0]}
            for _ in nodes:
                for a,b in self.edges[g]:
                    if a in seen and b in nodes:
                        seen.add(b)
                    if b in seen and a in nodes:
                        seen.add(a)
            if len(seen)==len(nodes):
                yield old,new,trial

    def propose(self):
        options=[list(self.moves(g)) for g in range(len(self.groups))]
        self.cycle=[g for g in self.cycle if options[g]]
        if not self.cycle:
            self.cycle=[g for g,moves in enumerate(options) if moves]
            self.rng.shuffle(self.cycle)
        if not self.cycle:
            raise ValueError("No admissible roster change")
        g=self.cycle.pop()
        return (g,*options[g][int(self.rng.random()*len(options[g]))])

    def update(self,proposal,gap):
        g,old,new,trial=proposal
        s,ss=self.score[g],self.square[g]
        p=1/(1+math.exp(s[old]-s[new]))
        grad=p*(1-p)*gap
        for v,d in ((new,grad),(old,-grad)):
            ss[v]+=d*d
            s[v]-=.25*d/(math.sqrt(ss[v])+1e-8)
        self.rng.random()  # 253 draws the random-control coin on every proposal.
        accept=s[new]>s[old]
        if accept:
            self.groups=trial
        return dict(group=g,old=old,new=new,gap=gap,new_score=s[new],old_score=s[old],accepted=accept)

    def state(self):
        return dict(groups=self.groups,score=self.score,square=self.square,cycle=self.cycle,rng=self.rng.getstate())

    def restore(self, state):
        self.groups,self.score,self.square,self.cycle=[state[k] for k in ("groups","score","square","cycle")]
        self.rng.setstate(state["rng"])


@torch.no_grad()
def install(model, groups):
    device=model.inc.device
    ids=model.ids.tolist()
    assert ids==sorted(set().union(*groups))
    inc=torch.tensor([[v in group for v in ids] for group in groups],device=device,dtype=model.inc.dtype)
    model.inc.copy_(inc)
    if isinstance(model,Bridge):
        d,s,i,p=torch.tensor(routes(groups),device=device,dtype=torch.long).T
        model.dest_slot.copy_(d*len(ids)+i)
        model.true_slot.copy_(s*len(ids)+i)
        model.sham_slot.copy_(s*len(ids)+p)
        count=torch.nn.functional.one_hot(d,len(groups)).T.float()
        model.route_mean.copy_(count/count.sum(1,keepdim=True).clamp_min(1))
