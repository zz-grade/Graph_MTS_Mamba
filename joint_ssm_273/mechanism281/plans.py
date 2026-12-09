"""Fixed matched edge budgets on data selected for historical gain."""
import hashlib
import random
from itertools import permutations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "controls280"))
from plan import design

PANEL = {"RacketSports": "lrc_real", "NATOPS": "lrc_real", "PhonemeSpectra": "linoss_im"}


def plans(name, groups):
    ids = sorted(set().union(*groups))
    base = dict(readers=groups, groups=groups)
    arms = {"self_group": dict(**base, mode="self_group"), "self_variable": dict(**base, mode="self_variable")}
    if name == "RacketSports":
        return arms
    variants = design(name)["variants"]
    arms["global"] = dict(readers=groups, groups=[ids for _ in groups], mode="full")
    edges = [set(permutations(g, 2)) for g in groups]
    union = set.union(*edges)
    rng = random.Random(int(hashlib.sha256(("281/" + name).encode()).hexdigest()[:16], 16))
    order = sorted(union)
    # One nested ordering shared across budgets. Stratify only to avoid a silent slot at 10%.
    while True:
        rng.shuffle(order)
        smallest = set(order[:round(.1 * len(ids) * (len(ids) - 1))])
        if all(smallest & s for s in edges):
            break
    for arm in ("original", "perm1", "perm2"):
        readers = groups if arm == "original" else variants[arm]["readers"]
        mapping = {i:j for g,h in zip(groups,readers) for i,j in zip(g,h)}
        assert len(mapping) == len(set(mapping.values())) == len(ids)
        assert all([mapping[i] for i in g] == h for g,h in zip(groups,readers))
        if arm != "original":
            arms[arm] = dict(readers=readers, groups=readers, mode="full")
        for rate in (50,25,10):
            count = round(rate / 100 * len(ids) * (len(ids)-1))
            assert 0 < count <= len(order)
            selected = set(order[:count])
            masks = [sorted((mapping[i],mapping[j]) for i,j in selected & e) for e in edges]
            assert len(set().union(*map(set,masks))) == count and all(masks)
            arms[f"{arm}_{rate}"] = dict(readers=readers, groups=readers, mode="masked", edges=masks)
    return arms
