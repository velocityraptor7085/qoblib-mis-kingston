"""MIS-PCE. No Runtime access. All graph IDs here are zero-based except on disk."""
import hashlib
import math
import random
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

ROOT = Path(__file__).resolve().parent
BASES = 'XYZ'
PILOT = ['brock200-2', 'brock400-1', 'C500-9', 'R_500_005_1', 'frb45-21-3']


def hashes():
    return dict(line.split() for line in (ROOT / 'graphs.sha256').read_text().splitlines())


def read_graph(name):
    digest = hashes()[name]
    path = ROOT / 'graphs' / name / (name + '.gph')
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'{name}: graph checksum mismatch')
    adj = None
    count = 0
    with path.open('rb') as f:
        for line in f:
            row = line.split()
            if not row or row[0] == b'c':
                continue
            if row[:2] == [b'p', b'edge'] and adj is None:
                n, m = map(int, row[2:])
                if not 1 <= n <= 4000:
                    raise ValueError(name)
                adj = [0] * n
                bits = [1 << i for i in range(n)]
                continue
            if row[0] != b'e' or adj is None:
                raise ValueError(f'{name}: bad graph record {row[:3]}')
            u, v = (int(x) - 1 for x in row[1:])
            if not (0 <= u < n and 0 <= v < n) or u == v or adj[u] & bits[v]:
                raise ValueError(f'{name}: invalid edge {u+1} {v+1}')
            adj[u] |= bits[v]
            adj[v] |= bits[u]
            count += 1
    if adj is None or count != m:
        raise ValueError(f'{name}: header mismatch')
    return adj


def vertices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def valid(adj, s):
    return 0 < s < 1 << len(adj) and all(not adj[i] & s for i in vertices(s))


def kernel(adj):
    """Exact simplicial and closed-neighborhood domination reductions, bounded scans."""
    active = (1 << len(adj)) - 1
    forced = 0
    while active:
        before = active
        for i in list(vertices(active)):
            if not active >> i & 1:
                continue
            nb = adj[i] & active
            if nb.bit_count() > 32:
                continue
            closed = nb | (1 << i)
            dominated = 0
            for j in vertices(nb):
                if not closed & ~(adj[j] | (1 << j)):
                    dominated |= 1 << j
            if dominated == nb:
                forced |= 1 << i
                active &= ~closed
            else:
                active &= ~dominated
        if active == before:
            break
    # Keep a uniform quantum benchmark even if a presolver could solve it entirely.
    if not active:
        return adj, 0, list(range(len(adj)))
    ids = list(vertices(active))
    if len(ids) == len(adj):
        return adj, 0, ids
    index = {old: new for new, old in enumerate(ids)}
    return [sum(1 << index[j] for j in vertices(adj[i] & active)) for i in ids], forced, ids


def lift(s, forced, ids):
    return forced | sum(1 << ids[i] for i in vertices(s))


def width(n):
    return math.ceil((1 + math.sqrt(1 + 8 * n / 3)) / 2)


def assignment(n, seed):
    q = width(n)
    # Interleave bases before shuffling, including for tiny graphs.
    triples = [(b, i, j) for i, j in combinations(range(q), 2) for b in range(3)]
    rng = np.random.default_rng(seed)
    return np.array(triples[:n])[rng.permutation(n)].T


def circuits(params):
    """Ry,Rz preparation, nearest-neighbor CZ chain, Ry,Rz readout, three bases."""
    q = len(params[0])
    qc = QuantumCircuit(q)
    for i in range(q):
        qc.ry(float(params[0][i]), i)
        qc.rz(float(params[1][i]), i)
    for parity in (0, 1):
        for i in range(parity, q - 1, 2):
            qc.cz(i, i+1)
    for i in range(q):
        qc.ry(float(params[2][i]), i)
        qc.rz(float(params[3][i]), i)
    out = []
    for b in BASES:
        c = qc.copy()
        if b == 'Y':
            c.sdg(range(q))
        if b != 'Z':
            c.h(range(q))
        c.measure_all()
        out.append(c)
    return out


def moments(theta):
    """Exact singles and adjacent/distance-two same-axis pairs; batch axis first.

    CZ conjugates X_i and Y_i by attaching Z on both neighbors. For longer
    distances the cones are disjoint, so the expectation is a product.
    """
    a, b, c, d = (theta[:, i, None, :] for i in range(4))
    x, y, z = np.sin(a)*np.cos(b), np.sin(a)*np.sin(b), np.cos(a)
    cc, sc, cd, sd = np.cos(c), np.sin(c), np.cos(d), np.sin(d)
    cat = lambda *args: np.concatenate(args, axis=1)
    X = cat(cd*cc, sd*cc, -sc)
    Y = cat(-sd, cd, 0*sd)
    Z = cat(cd*sc, sd*sc, cc)
    t, cross = X*x + Y*y, Y*x - X*y
    left = np.pad(z[:, :, :-1], ((0,0),(0,0),(1,0)), constant_values=1)
    right = np.pad(z[:, :, 1:], ((0,0),(0,0),(0,1)), constant_values=1)
    single = Z*z + t*left*right
    pair1 = ((Z*z)[:, :, :-1]*(Z*z)[:, :, 1:] + (t*left)[:, :, :-1]*Z[:, :, 1:]
             + Z[:, :, :-1]*(t*right)[:, :, 1:]
             + (cross*left)[:, :, :-1]*(cross*right)[:, :, 1:])
    pair2 = (single[:, :, :-2]*single[:, :, 2:] + (t*left)[:, :, :-2]
             * (t*right)[:, :, 2:] * (1-z[:, :, 1:-1]**2))
    return single, pair1, pair2


def scores(theta, mapping):
    h, p1, p2 = (v[0] for v in moments(theta[None]))
    b, i, j = mapping
    result = h[b,i]*h[b,j]
    for gap, p in [(1,p1), (2,p2)]:
        take = j-i == gap
        result[take] = p[b[take],i[take]]
    return result


def score_gradient(theta, mapping, weights):
    """Vector-Jacobian product via parameter shifts sharing disjoint cones."""
    q = theta.shape[1]
    h, p1, p2 = (v[0] for v in moments(theta[None]))
    b, i, j = mapping
    dh = np.zeros_like(h)
    far = j-i > 2
    u, v, w = b[far], i[far], j[far]
    np.add.at(dh, (u,v), weights[far]*h[u,w])
    np.add.at(dh, (u,w), weights[far]*h[u,v])
    adjoints = [dh]
    for gap, p in [(1,p1), (2,p2)]:
        take = j-i == gap
        dp = np.zeros_like(p)
        dp[b[take],i[take]] = weights[take]
        adjoints.append(dp)
    # A local expectation depends on at most five consecutive sites. Shift
    # sites of the same color together, then scatter derivatives to each site.
    delta = np.zeros((4,5,4,q))
    for k in range(4):
        delta[k,np.arange(q)%5,k,np.arange(q)] = np.pi/2
    delta = delta.reshape(20,4,q)
    grad = np.zeros_like(theta)
    shifted = moments(np.concatenate((theta+delta,theta-delta)))
    for gap, (a, batch) in enumerate(zip(adjoints, shifted)):
        deriv = ((batch[:20]-batch[20:])*a).sum(axis=1).reshape(4,5,q-gap)/2
        for offset in range(-1,gap+2):
            idx = np.arange(max(0,-offset), min(q-gap,q-offset))
            grad[:,idx+offset] += deriv[:,(idx+offset)%5,idx]
    return grad


def adjacency(adj):
    n = len(adj)
    stride = (n+7)//8
    packed = b''.join(row.to_bytes(stride, 'little') for row in adj)
    matrix = np.unpackbits(np.frombuffer(packed, dtype=np.uint8).reshape(n,stride), axis=1, bitorder='little')[:,:n]
    if matrix.mean() > 0.15:
        return np.ascontiguousarray(matrix, dtype=float)
    return csr_matrix(matrix, dtype=float)


def train(matrix, mapping, seed, steps=45):
    """Minimize relaxed -sum(x)+2*sum_edges(x_i*x_j); no reference or QPU."""
    q = width(matrix.shape[0])
    def objective(flat):
        theta = flat.reshape(4,q)
        z = np.tanh(q*scores(theta, mapping))
        x = (1-z)/2
        ax = np.einsum('ij,j->i',matrix,x) if isinstance(matrix,np.ndarray) else matrix @ x
        reg = np.mean(z*z)
        loss = (x*ax).sum() - x.sum() + 0.5*reg**2
        slope = (0.5-ax + 2*reg*z/len(z))*q*(1-z*z)
        return loss, score_gradient(theta, mapping, slope).ravel()
    initial = np.random.default_rng(seed+100000).uniform(-np.pi,np.pi,4*q)
    fit = minimize(objective, initial, jac=True, method='L-BFGS-B', options={'maxiter':steps,'maxcor':5})
    if not np.isfinite(fit.fun) or not np.all(np.isfinite(fit.x)):
        raise ArithmeticError(fit.message)
    return fit.x.reshape(4,q), dict(loss=float(fit.fun), iterations=int(fit.nit), status=str(fit.message))


def simulate(params, shots, seed):
    # No truncation cap. The CZ chain has bond dimension at most two.
    sim = AerSimulator(method='matrix_product_state', max_parallel_threads=1,
                       mps_sample_measure_algorithm='mps_apply_measure')
    return sim.run(circuits(params), shots=shots, seed_simulator=seed).result().get_counts()


def measured(counts, mapping, q, shots):
    if len(counts) != 3:
        raise ValueError('Expected X, Y, Z counts')
    corrs = []
    for c in counts:
        if sum(c.values()) != shots or any(len(s)!=q or set(s)-set('01') for s in c):
            raise ValueError('Count register or shot mismatch')
        bits = np.array([[1.0 if x=='0' else -1.0 for x in s[::-1]] for s in c])
        corrs.append((bits.T * np.array(list(c.values()))) @ bits / shots)
    return np.array(corrs)[tuple(mapping)]


def polish(adj, selected, order):
    """Maximal completion and strict 1-out/2-in improvements until stable."""
    while True:
        for v in order:
            if not selected & adj[v]:
                selected |= 1 << v
        buckets = {}
        for v in order:
            blockers = adj[v] & selected
            if blockers.bit_count() == 1:
                group = buckets.get(blockers,0)
                pair = group & ~adj[v]
                if pair:
                    selected = (selected ^ blockers) | (pair & -pair) | (1 << v)
                    break
                buckets[blockers] = group | (1 << v)
        else:
            return selected


def decode(adj, signal, seed, method='soft', draws=35):
    """Feasible hard-core Gibbs variant. A transition never adds a blocked vertex.

    Signal and both nulls have identical initialization, sweep counts, local
    search and seed streams. Sign rounding is a separate cheap diagnostic.
    """
    t0 = perf_counter()
    n = len(adj)
    if method == 'shuffle':
        signal = np.random.default_rng(seed+777).permutation(signal)
    elif method == 'zero':
        signal = np.zeros(n)
    elif method not in ('soft','sign','uniform'):
        raise ValueError(method)
    rng = random.Random(seed)
    order = list(range(n))
    bits = [1 << i for i in order]
    deg = [x.bit_count() for x in adj]
    weight = -np.tanh(width(n)*signal)
    probs = [(1/(1+np.exp(-bias-1.5*weight))).tolist() for bias in (0.3,1.5,3.0)]
    incumbent = state = 0
    history = []
    for draw in range(1 if method=='sign' else draws):
        rng.shuffle(order)
        if method in ('sign','uniform'):
            state = 0
            raw = rng.getrandbits(n) if method=='uniform' else sum(bits[i] for i in order if signal[i]<0)
            for i in sorted(order,key=deg.__getitem__):
                if raw & bits[i] and not state & adj[i]:
                    state |= bits[i]
        else:
            state = incumbent if draw % 5 else 0
            for prob in probs:
                rng.shuffle(order)
                for i in order:
                    r = rng.random()
                    if r < prob[i] and not state & adj[i]:
                        state |= bits[i]
                    elif state & bits[i]:
                        state ^= bits[i]
        state = polish(adj,state,sorted(order,key=deg.__getitem__))
        if state.bit_count() > incumbent.bit_count():
            incumbent = state
            history.append([perf_counter()-t0,state.bit_count()])
    return incumbent, history, perf_counter()-t0
