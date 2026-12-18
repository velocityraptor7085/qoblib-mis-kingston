"""Reproduce both hardware decoders and matched controls from numerical histograms, offline."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from benchmark import integer_measured, s
from refine import refine

METHODS = ('sign', 'soft', 'uniform_one', 'zero', 'permuted_sign', 'uniform')


def require(ok, label):
    if not ok:
        raise ValueError(label)


def measurements():
    with gzip.open(ROOT/'measurements.jsonl.gz', 'rt') as stream:
        for line in stream:
            yield json.loads(line)


def run_trial(trial, graph, methods):
    original, adj, forced, ids = graph
    seed = trial['seed']
    width = s.width(len(adj))
    require(trial['width'] == width and trial['shots'] == 1024, 'Wrong circuit width or shots')
    params = np.asarray(trial['params'])
    require(params.shape == (4, width) and np.isfinite(params).all(), 'Invalid circuit parameters')
    mapping = s.assignment(len(adj), seed)
    signal = integer_measured(trial['counts'], mapping, width, trial['shots'])
    results = {}
    for method in methods:
        scores, decoder, draws = signal, method, 35
        if method == 'permuted_sign':
            scores = np.random.default_rng(seed+777).permutation(signal)
            decoder = 'sign'
        elif method == 'uniform_one':
            decoder, draws = 'uniform', 1
        if decoder in ('zero', 'uniform'):
            scores = np.zeros_like(signal)
        initial = s.decode(adj, scores, seed, decoder, draws=draws)[0]
        solution = s.lift(refine(adj, initial, seed, 5000)[0], forced, ids)
        require(s.valid(original, solution), f'Infeasible {method} result')
        results[method] = [v+1 for v in s.vertices(solution)]
    return results


def check_sign(draft, name, solutions, charge):
    prefix = draft/name
    nodes = [int(x) for x in (prefix/f'{name}_solution.sol').read_text().split()]
    sizes = list(map(len, solutions))
    require(sorted(nodes) == max(solutions, key=len), f'{name}: witness mismatch')
    with (prefix/f'{name}_summary.csv').open(encoding='utf-8-sig') as f:
        row, = csv.DictReader(f)
    require(row['Problem'] == name and int(row['Best Objective Value']) == max(sizes)
            and int(row['# Runs']) == int(row['# Feasible Runs']) == 5
            and int(row['# Successful Runs']) == sizes.count(max(sizes))
            and math.isclose(float(row['QPU Runtime'])*5, charge), f'{name}: summary mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft', type=Path, help='Also check the primary sign submission directory')
    parser.add_argument('--instance', choices=list(s.hashes()), help='Check only this graph')
    parser.add_argument('--sign-only', action='store_true', help='Skip the secondary decoder and controls')
    args = parser.parse_args()
    canonical = list(s.hashes())
    with (ROOT/'kingston-50.csv').open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(canonical) == 50 and {r['instance'] for r in rows} == set(canonical), 'Unexpected suite')
    methods = ('sign',) if args.sign_only else METHODS
    runs = iter(measurements())
    cost, refs, results = 0, [], {m: [] for m in methods}
    for row in rows:
        name = row['instance']
        trials = [next(runs) for _ in range(5)]
        if args.instance and name != args.instance:
            continue
        original = s.read_graph(name)
        graph = (original, *s.kernel(original))
        charge = 0
        decodes = []
        for i, trial in enumerate(trials):
            require((trial['instance'], trial['trial'], trial['seed']) == (name, i, 42+1000*canonical.index(name)+i), 'Wrong trial order or seed')
            require(0 < trial['charge_s'] < math.inf, 'Invalid shared usage')
            charge += trial['charge_s']
            decodes.append(run_trial(trial, graph, methods))
        require(math.isclose(charge, float(row['qpu_charge_s'])), 'Charge mismatch')
        cost += charge
        if args.draft:
            check_sign(args.draft, name, [d['sign'] for d in decodes], charge)
        # Neither the published reference nor the saved results enter the search.
        refs.append(int(row['reference']))
        for m in methods:
            sizes = [len(d[m]) for d in decodes]
            require(sizes == list(map(int, row[m+'_sizes'].split())) and max(sizes) == int(row[m+'_best'])
                    and sum(sizes)/5 == float(row[m+'_mean']), f'{name}: {m} sizes differ')
            results[m].append(sizes)
    require(next(runs, None) is None, 'Extra measurements')
    print('Verified', len(refs), 'graphs;', 5*len(refs)*len(methods), 'feasible results;', round(cost, 6), 'recorded QPU seconds. No QPU used for replay.')
    for m, sizes in results.items():
        values = np.asarray(sizes)
        pct = 100*values/np.asarray(refs)[:,None]
        print(m, 'matches', int((values.max(axis=1)==refs).sum()), 'mean best %', round(float(pct.max(axis=1).mean()),4),
              'mean trial %', round(float(pct.mean()),4))


if __name__ == '__main__':
    main()
