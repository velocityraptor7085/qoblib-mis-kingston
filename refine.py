"""Re-decode local trial artifacts. Preserves raw trials; never runs a circuit."""
import argparse
import hashlib
import json
import numpy as np
from pathlib import Path
import sys
from time import perf_counter
import random

sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmark import dump, summarize, machine, s, integer_measured, encoding


GUIDED_METHODS = ('soft','init_only','late_shuffle','zero','shuffle')


def guidance(signal, seed, shots, method):
    """Return decoder name and vertex preference. Larger means more desirable."""
    if method not in GUIDED_METHODS:
        raise ValueError(method)
    decoder = 'soft' if method in ('late_shuffle', 'init_only') else method
    if method in ('zero','init_only'):
        return decoder, None
    if method in ('late_shuffle','shuffle'):
        # Same permutation as solver.decode(..., method='shuffle').
        signal = np.random.default_rng(seed+777).permutation(signal)
    # Negative PCE means favor inclusion. Round to bins twice the maximum
    # single-observable shot standard error; these are not significance tests.
    return decoder, np.rint(-signal*np.sqrt(shots)/2).astype(int).tolist()


def refine(adj, initial, seed, iterations, preference=None):
    """Budgeted perturb-and-exchange. Alternate blind and score-guided moves."""
    rng = random.Random(seed+900000)
    n = len(adj)
    all_nodes = (1<<n)-1
    bits = [1<<i for i in range(n)]
    closed = [a|b for a,b in zip(adj,bits)]
    deg = [a.bit_count() for a in adj]

    def random_node(mask):
        # Choose a nonempty half in proportion to population, then a single bit.
        rank = rng.randrange(mask.bit_count())
        lo = 0
        while mask.bit_count() > 12:
            pivot = mask.bit_length()//2
            left = mask & ((1<<pivot)-1)
            count = left.bit_count()
            if rank < count:
                mask = left
            else:
                lo += pivot
                mask >>= pivot
                rank -= count
        for _ in range(rank):
            mask &= mask-1
        return lo+(mask & -mask).bit_length()-1

    def improve(state, guided):
        # Prefix/suffix unions expose every vertex blocked only by v in O(|S|) bitsets.
        while True:
            members = list(s.vertices(state))
            rng.shuffle(members)
            prefix = [0]
            for i in members:
                prefix.append(prefix[-1] | closed[i])
            free = all_nodes ^ prefix[-1]
            if free:
                while free:
                    i = random_node(free)
                    if free.bit_count() > 4:
                        j = random_node(free)
                        di, dj = (free & adj[i]).bit_count(), (free & adj[j]).bit_count()
                        if dj < di or (guided and di == dj and preference[j] > preference[i]):
                            i = j
                    state |= bits[i]
                    free &= ~closed[i]
                continue
            suffix = 0
            for idx in reversed(range(len(members))):
                v = members[idx]
                tight = adj[v] & ~(prefix[idx] | suffix)
                suffix |= closed[v]
                if tight.bit_count() < 2:
                    continue
                order = s.vertices(tight)
                if guided:
                    order = sorted(order, key=preference.__getitem__, reverse=True)
                for u in order:
                    candidates = tight & ~closed[u]
                    if candidates:
                        second = (bits[max(s.vertices(candidates),key=preference.__getitem__)]
                                  if guided else candidates & -candidates)
                        state = (state ^ bits[v]) | bits[u] | second
                        break
                else:
                    continue
                break
            else:
                return state

    state = best = initial
    t0 = perf_counter()
    history = []
    for step in range(iterations):
        outside = all_nodes ^ state
        if not outside:
            break
        trial = state
        # Four steps of each eight: keep both one- and two-injection moves in each regime.
        guided = preference is not None and step % 8 < 4
        # Escape maximal sets by injecting one or two mutually compatible vertices.
        for _ in range(1+int(step%4==0)):
            if not outside:
                break
            choices = [random_node(outside) for _ in range(3)]
            v = min(choices,key=lambda i:((trial & adj[i]).bit_count(),
                                          -preference[i] if guided else 0,deg[i]))
            trial = (trial & ~adj[v]) | bits[v]
            outside &= ~closed[v]
        trial = improve(trial, guided)
        if trial.bit_count()>best.bit_count():
            best = trial
            history.append([perf_counter()-t0,best.bit_count()])
        if trial.bit_count()>=state.bit_count() or rng.random()<.04:
            state = trial
        if step%50==49:
            state = best
    return best, history


def replay(source, out, iterations, guided=False):
    cfg = json.loads((source/'config.json').read_text())
    if (cfg['machine']['solver_sha256'] != machine()['solver_sha256'] or
            cfg['mode'] not in ('simulate','hardware') or 'refinement_steps' in cfg):
        raise ValueError('Expected original measurement records from the same solver')
    if iterations <= 0:
        raise ValueError('Positive iteration count required')
    out.mkdir(parents=True,exist_ok=False)
    if guided:
        cfg.update(methods=list(GUIDED_METHODS), guided=True)
    cfg['refiner_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cfg['refinement_steps']=iterations
    dump(out/'config.json',cfg)
    for name in cfg['names']:
        original = s.read_graph(name)
        a,forced,ids=s.kernel(original)
        (out/name).mkdir()
        for trial in range(cfg['runs']):
            file=source/name/f'{trial}.json'
            record=json.loads(file.read_text())
            p=record['plan']
            if p['instance']!=name or p['trial']!=trial or p['graph_sha256']!=s.hashes()[name]:
                raise ValueError('Trial mismatch')
            # Redo decoding from stored shots, not pooled incumbents. The physical run
            # and its training time are charged once per candidate pipeline.
            start=perf_counter()
            signal=integer_measured(record.pop('counts'),encoding.restore(p,cfg),p['width'],p['shots'])
            shared=p['prepare_s']+record['measurement_s']+(perf_counter()-start)
            record['source_counts']=str(file)
            methods=cfg.get('methods',list(record['results']))
            record['results']={}
            for method in methods:
                t=perf_counter()
                decoder, preference = (guidance(signal,p['seed'],p['shots'],method)
                                       if guided else (method, None))
                initial,hist,_=s.decode(a,signal,p['seed'],decoder)
                split=perf_counter()-t
                sol,more=refine(a,initial,p['seed'],iterations,preference)
                hist.extend([[split+dt,size] for dt,size in more])
                full=s.lift(sol,forced,ids)
                if not s.valid(original,full):
                    raise ValueError('Invalid set')
                elapsed=perf_counter()-t
                record['results'][method]=dict(size=full.bit_count(),nodes=[i+1 for i in s.vertices(full)],
                    decoder_s=elapsed,total_s=shared+elapsed,history=[[shared+dt,size+forced.bit_count()] for dt,size in hist])
            dump(out/name/file.name,record)
        print(name,flush=True)
    summarize(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--guided',action='store_true',help='Pair ongoing PCE guidance with initialization-only and permuted controls')
    args=parser.parse_args()
    replay(args.source,args.output,args.steps,args.guided)
