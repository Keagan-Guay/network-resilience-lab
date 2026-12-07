"""Resilient design B: local search on the exact expected cost over the design scenarios.

A monolithic two-stage MILP (75 scenario blocks) did not close any gap in ~17 minutes in a smoke run, and a
Benders decomposition converged far too slowly (see README, 'what did not work'). So B is a heuristic:
start from good designs, then repeatedly try adding, dropping and (at the end) swapping one site, scoring every
candidate exactly (LP recourse for every design scenario plus N-1 outages). No optimality certificate.
Scenario sets are rebuilt in each worker process from the seeds, so nothing large is pickled.
"""
import copy, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

_W = {}


def _init(P):
    from .data import build_instance
    from .experiments import scenario_sets
    I = build_instance(P)
    _, sampled, _, q = scenario_sets(I)
    _W.update(I=I, sampled=sampled, q=q)


def _score(key):
    from .model import score_design
    I = _W['I']
    m = np.zeros(I.nc, bool); m[list(key)] = True
    return key, score_design(I, m, _W['sampled'], _W['q'])['exp_total']


def local_search(P, starts, time_limit=1800, workers=7, swaps=True, log=print):
    """P: protocol dict (possibly modified, e.g. event probabilities). starts: list of boolean masks."""
    t0 = time.time()
    cache = {}
    nc = len(starts[0])
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(P,)) as ex:
        def evaluate(keys):
            todo = [k for k in keys if k not in cache]
            for k, v in ex.map(_score, todo):
                cache[k] = v
            return [cache[k] for k in keys]
        best_key, best = None, np.inf
        for s in starts:
            k = tuple(int(j) for j in np.where(s)[0])
            v = evaluate([k])[0]
            log(f'  start K={len(k)} cost {v/1e6:.3f}M')
            if v < best: best_key, best = k, v
        phase = 'addrop'
        while time.time() - t0 < time_limit:
            cur = set(best_key)
            nbr = [tuple(sorted(cur | {j})) for j in range(nc) if j not in cur] + \
                  [tuple(sorted(cur - {j})) for j in cur if len(cur) > 1]
            if phase == 'swap':
                nbr = [tuple(sorted((cur - {a}) | {b})) for a in cur for b in range(nc) if b not in cur]
            vals = evaluate(nbr)
            i = int(np.argmin(vals))
            if vals[i] < best - 1e-6 * best:
                best_key, best = nbr[i], vals[i]
                log(f'  {phase}: K={len(best_key)} cost {best/1e6:.3f}M  ({time.time()-t0:.0f}s)')
            elif phase == 'addrop' and swaps:
                phase = 'swap'; log('  switching to swap neighbourhood')
            else:
                break
            if phase == 'swap' and vals[i] >= best:    # unreachable guard
                break
    m = np.zeros(nc, bool); m[list(best_key)] = True
    return m, best, len(cache)
