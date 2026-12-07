"""Optimality check for design B inside a restricted pool of sites.

The full scenario MILP (40 sites x 75 scenarios) does not solve. Restricting the pool to the 26 sites that appear in any
design or in any cost-optimal design for K=8..14 gives a monolithic MILP HiGHS can solve to a 0.2% gap. If it returns B,
then B is optimal within that pool (not necessarily among all 40 sites). Objective uses the secant safety-stock term.
"""
import json
import numpy as np
import pandas as pd
from .data import ROOT, Instance, build_instance
from .experiments import RES, scenario_sets, sha256_file
from .model import design_milp, score_design
from .scenarios import normal, site_outage, sample_set


def _sub(I, idx):
    idx = np.array(idx)
    return Instance(zones=I.zones, cand=I.cand[idx], d=I.d, dist=I.dist[:, idx], lead=I.lead[:, idx], arc=I.arc[:, idx],
                    ontime=I.ontime[:, idx], F=I.F[idx], C=I.C, P=I.P)


def run(time_limit=1500):
    I = build_instance(); P = I.P; q = P['scenarios']['site_out_prob_per_site']
    des = json.load(open(RES / 'designs.json'))
    sw = pd.read_csv(RES / 'design_sweep_cost_optimal.csv')
    names = list(I.zones.name[I.cand])
    pool = set(j for d in des.values() for j in d['open'])
    for s in sw[(sw.K >= 8) & (sw.K <= 14)].sites:
        pool |= {names.index(n) for n in s.split('; ')}
    pool = sorted(pool)
    J = _sub(I, pool)
    def cut(s):
        s.cm, s.delay, s.tm = s.cm[pool], s.delay[pool], s.tm[pool]; return s
    design = [normal(J)] + [site_outage(J, j, q) for j in range(J.nc)] + [cut(s) for s in sample_set(I, P['scenarios']['design_seed'], P['scenarios'])]
    r = design_milp(J, design, min_k=1, time_limit=time_limit, mip_gap=0.002)
    sel = sorted(pool[j] for j in np.where(r.open)[0])
    _, sampled, _, _ = scenario_sets(I)
    mask = lambda ids: np.isin(np.arange(I.nc), ids)
    out = dict(pool_size=len(pool), pool_sites=[names[j] for j in pool], milp_status=r.status, milp_gap=r.gap, milp_seconds=r.seconds,
               milp_sites=[names[j] for j in sel], design_B_sites=[names[j] for j in sorted(des['resilient_B']['open'])],
               same_as_B=sel == sorted(des['resilient_B']['open']),
               exp_cost_design_scenarios_milp=score_design(I, mask(sel), sampled, q)['exp_total'],
               exp_cost_design_scenarios_B=score_design(I, mask(des['resilient_B']['open']), sampled, q)['exp_total'])
    (RES / 'resilient_B_pool_check.json').write_text(json.dumps(out, indent=1))
    mp = RES / 'manifest.json'; m = json.loads(mp.read_text())
    m['output_sha256']['resilient_B_pool_check.json'] = sha256_file(RES / 'resilient_B_pool_check.json')
    mp.write_text(json.dumps(m, indent=1, default=str))
    return out
