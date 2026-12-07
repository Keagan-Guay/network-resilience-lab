"""All experiments, in the order PROTOCOL.md lists them. Run: python project.py run (tens of minutes).

Design scenarios (seed A) pick the designs. Held-out scenarios (seed B, three times as many, plus compound
events never seen at design time) judge them. Nothing is tuned after looking at held-out numbers.
"""
from pathlib import Path
import copy, hashlib, json, platform, sys, time
import numpy as np
import pandas as pd
import scipy
from .data import ROOT, build_instance, load_protocol
from .model import (recourse, nearest_allocation, design_milp, greedy_path, top_population, score_design,
                    fixed_cost, ss_cost_true, ss_kappa, ss_secant)
from .scenarios import normal, site_outage, sample_set, named_suite, scripted_events
from . import pooling
from .local import local_search

RES = ROOT / 'results'
SWEEP_K = list(range(3, 31))


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scenario_sets(I):
    P = I.P['scenarios']; q = P['site_out_prob_per_site']
    design_sampled = sample_set(I, P['design_seed'], P)
    design_all = [normal(I)] + [site_outage(I, j, q) for j in range(I.nc)] + design_sampled
    spec = {**P, 'types': {k: {**v, 'n': v['n'] * P['heldout_n_scale']} for k, v in P['types'].items()}}
    held = sample_set(I, P['heldout_seed'], spec, compound=P['compound_heldout'])
    return design_all, design_sampled, held, q


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


# ------------------------------------------------------------------ designs
def build_designs(I, design_all, tl_stoch):
    """Return dict name -> dict(open=mask, alloc='lp'|'nearest', note). Free K unless stated."""
    R = I.P['resilient_a']
    designs, meta = {}, {}
    # (1) sweep of cost-optimal designs for each K (nominal week only)
    sweep = []
    for K in SWEEP_K:
        r = design_milp(I, [normal(I)], K=K, time_limit=120, mip_gap=0.001)
        sweep.append(r)
        log(f'cost-optimal K={K}: {r.status} obj={r.objective/1e6:.3f}M gap={r.gap:.4f} {r.seconds:.1f}s')
    ok = [r for r in sweep if r.status == 'optimal' or r.status.startswith('limit')]
    best = min(ok, key=lambda r: r.objective)
    kstar = best.k
    designs['cost_optimal'] = dict(open=best.open, alloc='lp', note=f'nominal MILP, best K over sweep (K={kstar})')
    designs['cost_optimal_nearest'] = dict(open=best.open, alloc='nearest', note='same sites, static nearest-site rule')
    # (2) baselines
    g = greedy_path(I, max(SWEEP_K))
    gcost = []
    a, b = ss_secant(I)
    for m in g:
        o = recourse(I, m); gcost.append((I.F[m] + a).sum() + b * o.served + o.var_cost)
    gk = int(np.argmin(gcost))
    designs['greedy'] = dict(open=g[gk], alloc='lp', note=f'greedy add, stops at lowest normal-week cost (K={gk+1})')
    designs['top_population_nearest'] = dict(open=top_population(I, kstar), alloc='nearest',
                                             note=f'K={kstar} most populous metros, nearest-site rule')
    # (3) buffer by simply opening more sites
    for extra in (2,):
        r = next(x for x in sweep if x.k == kstar + extra)
        designs[f'cost_optimal_plus{extra}'] = dict(open=r.open, alloc='lp', note=f'nominal-optimal with K*+{extra} sites')
    # (4) resilient A: headroom + dual coverage constraints
    ra = design_milp(I, [normal(I)], min_k=1, headroom=R['headroom'],
                     dual_cover=dict(radius_km=R['cover_radius_km'], share=R['cover_share']),
                     time_limit=300, mip_gap=0.002)
    log(f'resilient A: K={ra.k} {ra.status} {ra.seconds:.0f}s')
    designs['resilient_A'] = dict(open=ra.open, alloc='lp',
                                  note=f"min cost s.t. capacity >= {1+R['headroom']:.2f}x demand and {R['cover_share']:.0%} of demand has 2 sites within {R['cover_radius_km']:.0f} km")
    # (5) resilient B: local search on exact expected cost over the design scenarios
    t1 = time.time()
    starts = [best.open, ra.open, designs['cost_optimal_plus2']['open']]
    mb, cb, nev = local_search(I.P, starts, time_limit=tl_stoch, log=log)
    log(f'resilient B: K={int(mb.sum())} cost {cb/1e6:.3f}M, {nev} designs scored, {time.time()-t1:.0f}s')
    designs['resilient_B'] = dict(open=mb, alloc='lp',
                                  note=f'local search (add/drop/swap) on expected cost over {len(design_all)-1-I.nc} sampled design scenarios + N-1 outages; heuristic, no optimality certificate')
    sweep = ok
    meta['sweep'] = sweep; meta['kstar'] = kstar
    meta['solver'] = {'cost_optimal_sweep': [dict(K=r.k, status=r.status, gap=r.gap, seconds=r.seconds) for r in ok],
                      'resilient_A': dict(status=ra.status, gap=ra.gap, seconds=ra.seconds),
                      'resilient_B': dict(status='heuristic', designs_scored=nev, seconds=time.time() - t1)}
    return designs, meta


def names(I, mask):
    return [str(I.zones.name[I.cand[j]]) for j in np.where(mask)[0]]


def alloc_fn(kind):
    return recourse if kind == 'lp' else nearest_allocation


# ------------------------------------------------------------------ evaluation
def evaluate_all(I, designs, scens, q, label):
    rows, summ = [], []
    for nm, d in designs.items():
        s = score_design(I, d['open'], scens, q, alloc=alloc_fn(d['alloc']))
        df = pd.DataFrame(s['rows']); df.insert(0, 'design', nm); df.insert(1, 'set', label); rows.append(df)
        sc = df[df.scenario != 'normal']
        ev = sc[sc.kind != 'site_out']
        summ.append(dict(design=nm, set=label, k=int(d['open'].sum()), fixed_ss_week=s['fixed'], normal_var=s['normal_var'],
                         normal_total=s['normal_total'], expected_var=s['exp_var'], expected_total=s['exp_total'],
                         resilience_premium=s['normal_total'] - 0 , mean_fill_events=ev.fill.mean(),
                         worst_fill=sc.fill.min(), mean_ontime_events=ev.ontime.mean(),
                         mean_fill_n1=df[df.kind == 'site_out'].fill.mean(), worst_fill_n1=df[df.kind == 'site_out'].fill.min(),
                         mean_unmet_events=ev.unmet.mean()))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(summ)


def paired_bootstrap(per, base, other, col, n=4000, seed=3):
    """Mean paired difference (other - base) over event scenarios, with a 95% bootstrap interval."""
    sel = lambda d: per[(per.design == d) & (per.kind != 'base') & (per.kind != 'site_out')][col].values   # same scenario order for every design
    diff = sel(other) - sel(base)
    rng = np.random.default_rng(seed)
    bs = rng.choice(diff, (n, len(diff)), replace=True).mean(1)
    return float(diff.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), len(diff)


# ------------------------------------------------------------------ stress / sensitivity / pooling
def stress_tests(I, designs):
    rows = []
    rng = np.random.default_rng(11)
    for nm, d in designs.items():
        if nm in ('cost_optimal_nearest',): continue
        m = d['open']; fn = alloc_fn(d['alloc'])
        for f in np.round(np.arange(1.0, 0.29, -0.1), 2):
            s = normal(I); s.cm[:] = f; o = fn(I, m, s)
            rows.append(dict(design=nm, test='capacity_factor', level=f, fill=o.fill, ontime=o.ontime_share, var_cost=o.var_cost))
        for f in np.round(np.arange(1.0, 2.01, 0.1), 2):
            s = normal(I); s.dm[:] = f; o = fn(I, m, s)
            rows.append(dict(design=nm, test='demand_factor', level=f, fill=o.fill, ontime=o.ontime_share, var_cost=o.var_cost))
        op = np.where(m)[0]
        for k in (1, 2, 3):
            if k > len(op) - 1: continue
            combos = [tuple(rng.choice(op, k, replace=False)) for _ in range(40)]
            fills, costs, ont = [], [], []
            for c in combos:
                s = normal(I); s.cm[list(c)] = 0.0; o = fn(I, m, s)
                fills.append(o.fill); costs.append(o.var_cost); ont.append(o.ontime_share)
            rows.append(dict(design=nm, test='sites_down_random', level=k, fill=float(np.mean(fills)), ontime=float(np.mean(ont)),
                             var_cost=float(np.mean(costs)), worst_fill=float(np.min(fills))))
    return pd.DataFrame(rows)


def sensitivity(I, base_designs, design_sampled, q, tl):
    """Re-solve under changed parameters. Reports how the optimal network changes and the regret of
    keeping the base design (nominal-week cost under the new parameters)."""
    rows = []
    base_open = base_designs['cost_optimal']['open']
    names0 = set(names(I, base_open))
    cases = [('base', {})]
    for key, sec in [('fixed_site_cost_week', 'costs'), ('transport_per_order_km', 'costs'), ('unmet_penalty_per_order', 'costs'),
                     ('late_penalty_per_order', 'costs')]:
        for m in (0.5, 2.0):
            cases.append((f'{key} x{m}', {(sec, key): I.P[sec][key] * m}))
    for m in (0.85, 0.95):
        cases.append((f'min_ontime_share={m}', {('network', 'min_ontime_share'): m}))
    for m in (0.10, 0.18):
        cases.append((f'site capacity share={m}', {('network', 'site_capacity_share_of_demand'): m}))
    for nm, ch in cases:
        P = copy.deepcopy(I.P)
        for (sec, key), v in ch.items(): P[sec][key] = v
        J = build_instance(P)
        r = design_milp(J, [normal(J)], min_k=1, time_limit=120, mip_gap=0.002)
        keep = score_design(J, base_open, [], 0.0)['normal_total']       # base design under new parameters
        new = score_design(J, r.open, [], 0.0)['normal_total']
        n2 = set(names(J, r.open))
        rows.append(dict(case=nm, k_reopt=r.k, k_base=int(base_open.sum()), sites_shared=len(n2 & names0),
                         jaccard=len(n2 & names0) / len(n2 | names0), normal_total_reopt=new, normal_total_keep_base=keep,
                         regret_pct=100 * (keep / new - 1)))
        log(f'sensitivity {nm}: K={r.k} regret={rows[-1]["regret_pct"]:.2f}%')
    # event-frequency sensitivity for the resilient designs
    P0 = I.P['scenarios']
    for mult in (0.5, 2.0, 4.0):
        P = copy.deepcopy(I.P); 
        P['scenarios']['site_out_prob_per_site'] *= mult
        for v in P['scenarios']['types'].values(): v['prob'] *= mult
        mb, cb, _ = local_search(P, [base_designs['resilient_B']['open'], base_designs['cost_optimal']['open']], time_limit=tl, swaps=False, log=log)
        J = build_instance(P)
        r = type('R', (), {'open': mb, 'k': int(mb.sum()), 'status': 'heuristic'})
        rows.append(dict(case=f'event probabilities x{mult} (resilient B re-solved)', k_reopt=r.k, k_base=int(base_designs['resilient_B']['open'].sum()),
                         sites_shared=len(n2 & set(names(I, base_designs['resilient_B']['open']))),
                         jaccard=len(n2 & set(names(I, base_designs['resilient_B']['open']))) / len(n2 | set(names(I, base_designs['resilient_B']['open']))),
                         normal_total_reopt=np.nan, normal_total_keep_base=np.nan, regret_pct=np.nan))
        log(f'sensitivity event x{mult}: K={r.k} ({r.status})')
    return pd.DataFrame(rows)


def pooling_study(I, sweep):
    rows = []
    for r in sweep:
        if r.k not in (3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 30): continue
        o = recourse(I, r.open, keep_flows=True)
        loads = np.asarray(o.flows.sum(0)).ravel()
        analytic = float(ss_cost_true(I, loads[r.open]).sum())
        row = dict(k=r.k, analytic_ss_cost_week=analytic)
        for th in (0.0, 0.10):
            u, nopen = pooling.mc_safety_stock(I, o.flows, theta=th, weeks=500, n_sku=40)
            row[f'mc_ss_units_theta{th}'] = u
        rows.append(row)
        log(f'pooling K={r.k}')
    df = pd.DataFrame(rows)
    for col in ('analytic_ss_cost_week', 'mc_ss_units_theta0.0', 'mc_ss_units_theta0.1'):
        df[col + '_rel'] = df[col] / df[col].iloc[0]
    return df


# ------------------------------------------------------------------ added checks (disclosed in PROTOCOL.md)
def scripted_table(I, designs):
    rows = []
    for nm, d in designs.items():
        o = (alloc_fn(d['alloc']))(I, d['open'], normal(I), keep_flows=True)
        fx = fixed_cost(I, d['open'], np.asarray(o.flows.sum(0)).ravel())
        for sc in scripted_events(I):
            r = alloc_fn(d['alloc'])(I, d['open'], sc)
            rows.append(dict(design=nm, event=sc.name, fill=r.fill, ontime=r.ontime_share, var_cost=r.var_cost, total_cost=fx + r.var_cost))
    return pd.DataFrame(rows)


def b_multistart(P, designs, n_starts=6, time_limit=300, seed=5):
    """Diagnostic for the local-search design B: restart from random site sets and see where each run ends."""
    rng = np.random.default_rng(seed)
    nc = len(designs['resilient_B']['open'])
    rows = []
    for t in range(n_starts):
        k = int(rng.integers(8, 15))
        start = np.zeros(nc, bool); start[rng.choice(nc, k, replace=False)] = True
        m, c, ne = local_search(P, [start], time_limit=time_limit, log=lambda *_: None)
        rows.append(dict(run=t, start_k=k, end_k=int(m.sum()), expected_cost_design_scenarios=c, designs_scored=ne,
                         same_sites_as_B=bool((m == designs['resilient_B']['open']).all())))
        log(f'multistart {t}: start K={k} -> K={int(m.sum())} cost {c/1e6:.3f}M')
    return pd.DataFrame(rows)


def robustness_demand(P0, tl):
    """Repeat the main comparison on three other synthetic demand shapes (rebuilt designs, fresh held-out)."""
    out = []
    cases = {'noisier demand (sigma 0.6, other seed)': dict(propensity_sigma=0.6, seed=777),
             'concentrated in big metros (pop^1.3)': dict(pop_exponent=1.3),
             'spread out (pop^0.7)': dict(pop_exponent=0.7)}
    for nm, ch in cases.items():
        P = copy.deepcopy(P0); P['data'].update(ch)
        J = build_instance(P)
        _, sampled, held, q = scenario_sets(J)
        base = design_milp(J, [normal(J)], min_k=1, time_limit=120, mip_gap=0.002)
        plus2 = design_milp(J, [normal(J)], K=base.k + 2, time_limit=120, mip_gap=0.002)
        R = P['resilient_a']
        ra = design_milp(J, [normal(J)], min_k=1, headroom=R['headroom'], dual_cover=dict(radius_km=R['cover_radius_km'], share=R['cover_share']),
                         time_limit=300, mip_gap=0.002)
        mb, cb, _ = local_search(P, [base.open, ra.open, plus2.open], time_limit=tl, log=lambda *_: None)
        ds = {'cost_optimal': base.open, 'cost_optimal_plus2': plus2.open, 'resilient_A': ra.open, 'resilient_B': mb}
        for d, m in ds.items():
            s = score_design(J, m, held, q)
            df = pd.DataFrame(s['rows']); ev = df[(df.kind != 'base') & (df.kind != 'site_out')]
            out.append(dict(demand_case=nm, design=d, k=int(m.sum()), normal_total=s['normal_total'], expected_total=s['exp_total'],
                            mean_fill_events=ev.fill.mean(), worst_fill=df[df.kind != 'base'].fill.min()))
        log(f'robustness: {nm} done')
    return pd.DataFrame(out)


# ------------------------------------------------------------------ orchestration
def run(quick=False):
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    lock = ROOT / 'protocol.lock'
    P = load_protocol()
    if not lock.exists() or json.loads(lock.read_text())['protocol_sha256'] != sha256_file(ROOT / 'protocol.json'):
        raise SystemExit('protocol.json does not match protocol.lock. Run `python project.py freeze` only before experiments.')
    if quick:   # smoke run: different held-out seed so the real held-out scenarios stay unseen
        P['scenarios']['heldout_seed'] = 999
    I = build_instance(P)
    design_all, design_sampled, held, q = scenario_sets(I)
    log(f'instance {I.nz} zones, {I.nc} candidates, demand {I.D:,.0f}/wk; {len(design_all)} design scenarios, {len(held)} held-out')
    tl = 90 if quick else P['solver']['stochastic_time_limit_s']
    designs, meta = build_designs(I, design_all, tl)
    sweep = meta['sweep']
    # sweep table
    rows = []
    for r in sweep:
        o = recourse(I, r.open, keep_flows=True); loads = np.asarray(o.flows.sum(0)).ravel()
        a, b = ss_secant(I)
        rows.append(dict(K=r.k, status=r.status, gap=r.gap, seconds=r.seconds, fixed=float(I.F[r.open].sum()),
                         safety_stock_true=float(ss_cost_true(I, loads[r.open]).sum()),
                         safety_stock_linearised=float((a + b * loads[r.open]).sum()),
                         transport_late_unmet=o.var_cost, total=fixed_cost(I, r.open, loads) + o.var_cost,
                         fill=o.fill, ontime=o.ontime_share, utilisation=I.D / (r.k * I.C), sites='; '.join(names(I, r.open))))
    pd.DataFrame(rows).to_csv(RES / 'design_sweep_cost_optimal.csv', index=False)
    pd.DataFrame([dict(design=n, k=int(d['open'].sum()), alloc=d['alloc'], note=d['note'], sites='; '.join(names(I, d['open'])))
                  for n, d in designs.items()]).to_csv(RES / 'designs.csv', index=False)
    json.dump({n: dict(open=[int(j) for j in np.where(d['open'])[0]], alloc=d['alloc'], note=d['note']) for n, d in designs.items()},
              open(RES / 'designs.json', 'w'), indent=1)
    # evaluation: in-sample and held-out
    per_d, sum_d = evaluate_all(I, designs, design_sampled, q, 'design_scenarios')
    per_h, sum_h = evaluate_all(I, designs, held, q, 'held_out')
    per = pd.concat([per_d, per_h], ignore_index=True)
    per.to_csv(RES / 'scenario_results.csv', index=False)
    summ = pd.concat([sum_d, sum_h], ignore_index=True)
    summ.drop(columns=['resilience_premium']).to_csv(RES / 'summary_by_design.csv', index=False)
    # by type on held-out
    h = per_h[(per_h.kind != 'base')]
    h.groupby(['design', 'kind']).agg(n=('fill', 'size'), mean_fill=('fill', 'mean'), worst_fill=('fill', 'min'),
                                       mean_ontime=('ontime', 'mean'), mean_var_cost=('var_cost', 'mean'),
                                       mean_unmet=('unmet', 'mean')).reset_index().to_csv(RES / 'heldout_by_event_type.csv', index=False)
    # paired differences vs cost-optimal on held-out event scenarios
    pr = []
    for nm in ('resilient_A', 'resilient_B', 'cost_optimal_plus2', 'greedy', 'top_population_nearest', 'cost_optimal_nearest'):
        for col in ('fill', 'var_cost', 'ontime'):
            m, lo, hi, n = paired_bootstrap(per_h, 'cost_optimal', nm, col)
            pr.append(dict(design=nm, vs='cost_optimal', metric=col, mean_diff=m, ci95_lo=lo, ci95_hi=hi, n=n))
        x = per_h[(per_h.kind.isin(['regional_out', 'cap_cut', 'surge', 'lane_delay', 'supplier_delay', 'compound']))]
        a = x[x.design == 'cost_optimal'].reset_index(drop=True); b = x[x.design == nm].reset_index(drop=True)
        pr.append(dict(design=nm, vs='cost_optimal', metric='share_of_scenarios_with_lower_var_cost',
                       mean_diff=float((b.var_cost < a.var_cost - 1e-6).mean()), ci95_lo=np.nan, ci95_hi=np.nan, n=len(b)))
        pr.append(dict(design=nm, vs='cost_optimal', metric='share_of_scenarios_with_lower_fill',
                       mean_diff=float((b.fill < a.fill - 1e-9).mean()), ci95_lo=np.nan, ci95_hi=np.nan, n=len(b)))
    for nm in ('resilient_A', 'resilient_B'):       # protocol rule 4: do the resilient designs beat simply adding sites?
        for col in ('fill', 'var_cost', 'ontime'):
            m, lo, hi, n = paired_bootstrap(per_h, 'cost_optimal_plus2', nm, col)
            pr.append(dict(design=nm, vs='cost_optimal_plus2', metric=col, mean_diff=m, ci95_lo=lo, ci95_hi=hi, n=n))
    pd.DataFrame(pr).to_csv(RES / 'heldout_paired_vs_cost_optimal.csv', index=False)
    log('evaluation done')
    # named suite for charts and dashboard
    rows = []
    for nm, d in designs.items():
        o = (alloc_fn(d['alloc']))(I, d['open'], normal(I), keep_flows=True)
        loads = np.asarray(o.flows.sum(0)).ravel()
        for sc in named_suite(I, d['open'], loads):
            oo = alloc_fn(d['alloc'])(I, d['open'], sc)
            rows.append(dict(design=nm, scenario=sc.name, fill=oo.fill, ontime=oo.ontime_share, var_cost=oo.var_cost,
                             unmet_orders=oo.demand - oo.served))
    pd.DataFrame(rows).to_csv(RES / 'named_disruptions.csv', index=False)
    stress_tests(I, designs).to_csv(RES / 'stress_tests.csv', index=False)
    log('stress done')
    pooling_study(I, sweep).to_csv(RES / 'risk_pooling.csv', index=False)
    log('pooling done')
    sens = sensitivity(I, designs, design_sampled, q, 120 if quick else P['solver']['sensitivity_time_limit_s'])
    sens.to_csv(RES / 'sensitivity.csv', index=False)
    scripted_table(I, designs).to_csv(RES / 'scripted_events.csv', index=False)
    b_multistart(I.P, designs, time_limit=60 if quick else 300).to_csv(RES / 'resilient_B_multistart.csv', index=False)
    robustness_demand(I.P, 60 if quick else 300).to_csv(RES / 'robustness_demand_shapes.csv', index=False)
    write_manifest(P, time.time() - t0, meta)
    log(f'all done in {(time.time()-t0)/60:.1f} min')


def write_manifest(P, seconds, meta):
    files = {p.name: sha256_file(p) for p in sorted(RES.glob('*')) if p.is_file() and p.name != 'manifest.json'}
    src = ROOT / 'data' / 'raw' / 'SOURCE.json'
    m = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), runtime_seconds=round(seconds), python=sys.version.split()[0],
             numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__, platform=platform.platform(),
             protocol_sha256=sha256_file(ROOT / 'protocol.json'), protocol_md_sha256=sha256_file(ROOT / 'PROTOCOL.md'),
             data_source=json.loads(src.read_text()) if src.exists() else None,
             solver=meta['solver'], output_sha256=files)
    (RES / 'manifest.json').write_text(json.dumps(m, indent=1, default=str))
