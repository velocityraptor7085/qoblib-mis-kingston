"""Permute order-2 Pauli slots to reduce shared support on MIS conflicts."""
import hashlib
from pathlib import Path
import random

import numpy as np
import solver as s


STRATEGY = 'spread'


def fingerprint():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def groups(slot):
    # Every incident edge sharing a physical site adds 1. Same-axis sharing
    # adds another 2 because the two parities reuse the same measured bit.
    axis, i, j = slot
    return i, j, (axis, i), (axis, j)


def cost(neighbors, slot_groups, masks):
    i, j, bi, bj = slot_groups
    return ((neighbors & masks[i]).bit_count() + (neighbors & masks[j]).bit_count()
            + 2 * ((neighbors & masks[bi]).bit_count() + (neighbors & masks[bj]).bit_count()))


def spread(adj, seed, passes=3, alternatives=8):
    """Start at the paired random mapping; accept only strict decreases in overlap."""
    n = len(adj)
    base = s.assignment(n, seed)
    slots = [groups(t) for t in base.T.tolist()]
    bits = [1 << v for v in range(n)]
    masks = {}
    for v, keys in enumerate(slots):
        for key in keys:
            masks[key] = masks.get(key, 0) | bits[v]
    order = list(range(n))
    permutation = list(order)
    rng = random.Random(seed + 300000)
    before = sum(cost(adj[v], slots[v], masks) for v in order) // 2
    current = before
    swaps = 0
    for _ in range(passes):
        if not current:
            break
        rng.shuffle(order)
        for v in order:
            if not cost(adj[v], slots[v], masks):
                continue
            best, other = 0, None
            for _ in range(alternatives):
                u = rng.randrange(n)
                if u == v:
                    continue
                # The edge (v,u), if present, has the same cost after swapping.
                nv, nu = adj[v] & ~bits[u], adj[u] & ~bits[v]
                gain = (cost(nv, slots[v], masks) + cost(nu, slots[u], masks)
                        - cost(nv, slots[u], masks) - cost(nu, slots[v], masks))
                if gain > best:
                    best, other = gain, u
            if other is not None:
                u = other
                for key in slots[v] + slots[u]:
                    masks[key] ^= bits[v] | bits[u]  # shared groups toggle twice
                slots[v], slots[u] = slots[u], slots[v]
                permutation[v], permutation[u] = permutation[u], permutation[v]
                current -= best
                swaps += 1
    if sum(cost(adj[v], slots[v], masks) for v in order) != 2 * current:
        raise ArithmeticError('Incremental overlap mismatch')
    return base[:, permutation], dict(strategy=STRATEGY, permutation=permutation,
                                      before=before, after=current, swaps=swaps)


def restore(plan, cfg):
    """Use the saved vertex order for all replay paths, including hardware collection."""
    n = plan['residual']
    base = s.assignment(n, plan['seed'])
    saved = plan.get('encoding')
    if cfg.get('mapping','random') == 'random' and saved is None:
        return base
    if not saved or saved.get('strategy') != STRATEGY or cfg.get('mapping') != STRATEGY:
        raise ValueError('Missing or inconsistent mapping metadata')
    perm = np.asarray(saved['permutation'])
    if perm.dtype.kind not in 'iu' or not np.array_equal(np.sort(perm), np.arange(n)):
        raise ValueError('Invalid saved slot permutation')
    return base[:, perm]
