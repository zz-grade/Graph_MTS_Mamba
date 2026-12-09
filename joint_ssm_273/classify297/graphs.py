import hashlib
from collections import Counter
from itertools import product
import json

import numpy as np

from classify296.compare import candidate_pool, clique, members


def select_arms(record, old):
    universe = set(map(tuple, record["universe"]))
    pools = [candidate_pool(group, universe, np.random.default_rng(296 + k))
             for k, group in enumerate(old)]
    encoded = json.dumps([[sorted(g) for g in p] for p in pools]).encode()
    assert hashlib.sha256(encoded).hexdigest() == record["pool_sha"]
    arms = {key: tuple(frozenset(map(tuple, slot[key]["edges"])) for slot in record["groups"])
            for key in ("original", "compatible291", "selected")}
    assert arms["original"] == tuple(clique(g) for g in old)
    selected = arms["selected"]
    for groups in arms.values():
        assert all(g in p for g, p in zip(groups, pools))
    # Use only the fixed 296 proposals. Match all membership intersections,
    # including triple intersections; do not use selection/audit scores.
    def signature(groups):
        counts = Counter()
        for k, group in enumerate(groups):
            for vertex in endpoints[group]:
                counts[vertex] += 1 << k
        return Counter(counts.values())
    endpoints = {group: members(group) for pool in pools for group in pool}
    shape = signature(selected)
    choices = [[g for g in pool if len(endpoints[g]) == len(endpoints[s])]
               for pool, s in zip(pools, selected)]
    eligible = [groups for groups in product(*choices) if groups != selected and signature(groups) == shape]
    if not eligible:
        raise ValueError("No distinct control with matching membership structure")
    arms["random"] = eligible[np.random.default_rng(297).integers(len(eligible))]
    return {arm: [sorted(g) for g in groups] for arm, groups in arms.items()}, len(eligible)
