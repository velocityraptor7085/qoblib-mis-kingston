"""Run independent local experiments or prepare a measurement-only workload."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import solver as s
import feasible
import encoding

METHODS = ('soft','sign','zero','shuffle','uniform')


def dump(path, obj):
    data = json.dumps(obj, allow_nan=False, sort_keys=True, indent=2)
    with path.open('x') as f:
        f.write(data+'\n')


def machine():
    return dict(platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                packages={k:version(k) for k in ('numpy','scipy','qiskit','qiskit-aer')},
                solver_sha256=hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest())


def prepare(name, run, seed, shots, steps, objective='qubo', strategy='random'):
    start = perf_counter()
    original = s.read_graph(name)
    adj, f, ids = s.kernel(original)
    info = None
    if strategy == encoding.STRATEGY:
        mapping, info = encoding.spread(adj, seed)
    elif strategy == 'random':
        mapping = s.assignment(len(adj), seed)
    else:
        raise ValueError('Unknown Pauli mapping')
    if objective == 'survivors':
        params, training = feasible.train(s.adjacency(adj), mapping, seed, steps, s)
    else:
        params, training = s.train(s.adjacency(adj), mapping, seed, steps)
    plan = dict(instance=name, trial=run, seed=seed, shots=shots, n=len(original),
                m=sum(x.bit_count() for x in original)//2, residual=len(adj),
                graph_sha256=s.hashes()[name], params=params.tolist(), training=training,
                width=len(params[0]), prepare_s=perf_counter()-start)
    if info is not None:
        plan['encoding'] = info
    return plan, (original,adj,f,ids,mapping)


def integer_measured(counts, mapping, q, shots):
    """Evaluate the same parity scores exactly on raw, fixed-shot X/Y/Z counts."""
    if len(counts) != 3 or not 0 < shots < 2**31:
        raise ValueError('Bad shot count or measurement bases')
    pairs = []
    for c in counts:
        if (any(type(v) is not int or v < 0 for v in c.values()) or sum(c.values()) != shots
                or any(len(key) != q or set(key)-set('01') for key in c)):
            raise ValueError('Bad counts')
        bits = np.array([[1 if x=='0' else -1 for x in key[::-1]] for key in c], dtype=np.int64)
        pairs.append((bits.T * np.array(list(c.values()), dtype=np.int64)) @ bits)
    return np.array(pairs)[tuple(mapping)]/shots


def evaluate(plan, graph, counts, measurement_s):
    original,adj,f,ids,mapping = graph
    seed = plan['seed']
    start = perf_counter()
    signal = integer_measured(counts, mapping, plan['width'], plan['shots'])
    shared = plan['prepare_s'] + measurement_s + (perf_counter()-start)
    records = {}
    for method in METHODS:
        t = perf_counter()
        sol, history, _ = s.decode(adj,signal,seed,method)
        lifted = s.lift(sol,f,ids)
        if not s.valid(original,lifted):
            raise ValueError(f'{method}: infeasible solution')
        nodes = [i+1 for i in s.vertices(lifted)]
        elapsed = perf_counter()-t
        records[method] = dict(nodes=nodes, size=len(nodes), decoder_s=elapsed,
                               history=[[shared+dt,size+f.bit_count()] for dt,size in history],
                               total_s=shared+elapsed)
    return dict(plan=plan, measurement_s=measurement_s, results=records)


def run(args):
    if min(args.runs, args.shots, args.steps)<1:
        raise ValueError('Positive runs, shots and steps required')
    names = list(s.hashes()) if args.suite=='all' else s.PILOT
    if args.instances:
        names = args.instances
    if len(set(names)) != len(names) or not set(names) <= s.hashes().keys():
        raise ValueError('Specify unique, canonical instance IDs')
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    cfg = dict(names=names, runs=args.runs, shots=args.shots, steps=args.steps, seed=args.seed,
               mode=args.mode, machine=machine())
    if args.mapping == encoding.STRATEGY:
        cfg.update(mapping=args.mapping, mapper_sha256=encoding.fingerprint())
    if args.objective == 'survivors':
        cfg.update(objective=args.objective, trainer_sha256=hashlib.sha256(Path(feasible.__file__).read_bytes()).hexdigest())
    if not (out/'config.json').exists():
        dump(out/'config.json',cfg)
    elif cfg != json.loads((out/'config.json').read_text()):
        raise ValueError('Different configuration; use a fresh output directory')
    for name in names:
        folder = out/name
        folder.mkdir(exist_ok=True)
        for trial in range(args.runs):
            file = folder/f'{trial}.json'
            if file.exists():
                continue
            seed = args.seed+trial+1000*list(s.hashes()).index(name)
            plan, graph = prepare(name,trial,seed,args.shots,args.steps,args.objective,args.mapping)
            if args.mode == 'prepare':
                dump(file, plan)
                continue
            start = perf_counter()
            counts = s.simulate(plan['params'],args.shots,seed)
            result = evaluate(plan,graph,counts,perf_counter()-start)
            result['counts'] = counts
            dump(file, result)
        print(name,'complete',flush=True)
    if args.mode == 'simulate':
        summarize(out)


def summarize(out):
    cfg = json.loads((out/'config.json').read_text())
    # Only this post-run reporting stage sees reference values.
    with (s.ROOT/'targets.csv').open() as f:
        refs = {row['instance']:int(row['reference_size']) for row in csv.DictReader(f)}
    methods = cfg.get('methods', METHODS)
    rows = []
    for name in cfg['names']:
        trials = [json.loads((out/name/f'{i}.json').read_text()) for i in range(cfg['runs'])]
        plan = trials[0]['plan']
        row = dict(instance=name, vertices=plan['n'], residual=plan['residual'], qubits=plan['width'],
                   reference=refs[name], trials=len(trials))
        for method in methods:
            sizes = [t['results'][method]['size'] for t in trials]
            row[method+'_best'] = max(sizes)
            row[method+'_mean'] = sum(sizes)/len(sizes)
        row['soft_mean_seconds'] = round(sum(t['results']['soft']['total_s'] for t in trials)/len(trials),5)
        rows.append(row)
    with (out/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    for method in methods:
        print(method,'best matches:',sum(x[method+'_best']==x['reference'] for x in rows),
              'mean trial/reference:',round(sum(x[method+'_mean']/x['reference'] for x in rows)/len(rows),4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('simulate','prepare'))
    p.add_argument('out',type=Path)
    p.add_argument('--suite',choices=('pilot','all'),default='pilot')
    p.add_argument('--instances',nargs='+')
    p.add_argument('--shots',type=int,default=1024)
    p.add_argument('--runs',type=int,default=5)
    p.add_argument('--mapping',choices=('random',encoding.STRATEGY),default='random')
    p.add_argument('--objective',choices=('qubo','survivors'),default='qubo')
    p.add_argument('--steps',type=int,default=45)
    p.add_argument('--seed',type=int,default=42)
    run(p.parse_args())
