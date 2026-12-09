"""Dataset-level, fixed controls. Sampling is isolated from the training RNG."""
import hashlib, json, random
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PANEL=['NATOPS','HandMovementDirection','Heartbeat','PhonemeSpectra']
ARMS=['perm1','perm2','global']
def read(path):
    return json.loads(path.read_bytes())

def routing(groups,n):
    ids=sorted(set().union(*groups))
    return dict(ids=ids,incidence=[[int(i in g) for i in ids] for g in groups],
                slots=[[g for g,s in enumerate(groups) if i in s] for i in range(n)],
                channels=32,attributes=None,feedback=0,carry=0,schedule='fixed_all_valid_times')

def topology(groups):
    return sorted(tuple(sorted(g)) for g in groups)

def design(name):
    cfg=read(ROOT/'configs'/(name+'.json'))
    orig=cfg['members']
    n=cfg['model']['enc_in']
    base=routing(orig,n)
    pools=defaultdict(list)
    for i in base['ids']:pools[len(base['slots'][i])].append(i)
    variants={}
    seen=[topology(orig)]
    for arm in ARMS[:2]:
        seed=int(hashlib.sha256(('280/'+name+'/'+arm).encode()).hexdigest()[:16],16)
        rng=random.Random(seed)
        for draw in range(1,1001):
            mapping={}
            for _,ids in sorted(pools.items()):
                mapping.update(zip(ids,rng.sample(ids,len(ids))))
            trial=[[mapping[i] for i in g] for g in orig]
            # Ignore permutations that only change member order or rename identical slots.
            if topology(trial) not in seen:break
        else:raise RuntimeError('No distinct matched permutation: '+name)
        seen.append(topology(trial))
        r=routing(trial,n)
        assert r['ids']==base['ids']
        assert [len(g) for g in trial]==[len(g) for g in orig]
        assert list(map(len,r['slots']))==list(map(len,base['slots']))
        assert r['incidence']!=base['incidence'] and r['slots']!=base['slots']
        for g,h in zip(orig,trial):
            assert len(h)==len(set(h))
            assert [len(set(h)&set(k)) for k in trial]==[len(set(g)&set(k)) for k in orig]
        variants[arm]=dict(members=trial,readers=trial,seed=seed,draw=draw)
    # The original output ports remain in place. Every port now sees the same global signal.
    variants['global']=dict(members=[base['ids'][:] for _ in orig],readers=orig)
    for arm,entry in variants.items():
        entries=entry['members']
        inc=routing(entries,n)
        inc['slots']=routing(entry['readers'],n)['slots']
        entry['routing']=inc
        assert inc!=base and inc['ids']==base['ids']
        entry['changed_slots']=sum(int(set(g)!=set(h)) for g,h in zip(orig,entries))
        entry['replaced_memberships']=sum(len(set(g)-set(h)) for g,h in zip(orig,entries))
        entry['added_memberships']=sum(len(set(h)-set(g)) for g,h in zip(orig,entries))
        entry['affected_readers']=sum(sorted(tuple(sorted(orig[g])) for g in a)!=
            sorted(tuple(sorted(entries[g])) for g in b) for a,b in zip(base['slots'],inc['slots']))
        assert entry['affected_readers']>0
    return dict(original=orig,base=base,variants=variants)

if __name__=='__main__':
    for name in PANEL:
        obj=design(name)
        print(name, len(obj['base']['ids']),[(a,t['changed_slots'],t['replaced_memberships'],
              t['added_memberships'],t['affected_readers']) for a,t in obj['variants'].items()])
