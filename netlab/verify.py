"""verify: check the saved evidence is intact and (if the raw data is present) re-compute headline numbers."""
import json
import numpy as np
import pandas as pd
from .data import ROOT, build_instance, load_protocol
from .experiments import sha256_file, RES
from .model import recourse, score_design, nearest_allocation
from .scenarios import normal


def verify():
    ok = True
    def check(cond, msg):
        nonlocal ok
        print(('PASS ' if cond else 'FAIL ') + msg); ok &= bool(cond)
    man = json.loads((RES / 'manifest.json').read_text())
    for name, h in man['output_sha256'].items():
        check(sha256_file(RES / name) == h, f'results/{name} matches manifest hash')
    lock = json.loads((ROOT / 'protocol.lock').read_text())
    check(lock['protocol_sha256'] == sha256_file(ROOT / 'protocol.json') == man['protocol_sha256'], 'protocol.json unchanged since freeze and since the run')
    check(man['protocol_md_sha256'] == sha256_file(ROOT / 'PROTOCOL.md'), 'PROTOCOL.md unchanged since the run')
    raw = ROOT / 'data' / 'raw' / 'cities15000.txt'
    src = man.get('data_source') or {}
    if not raw.exists():
        print('SKIP recomputation: raw data absent (run python download_data.py)'); return ok
    same = sha256_file(raw) == src.get('file_sha256')
    print(('PASS ' if same else 'NOTE ') + 'raw data hash ' + ('matches the run manifest' if same else 'differs from the run manifest (GeoNames refreshes this file; numbers may shift slightly)'))
    I = build_instance(load_protocol())
    des = json.load(open(RES / 'designs.json'))
    summ = pd.read_csv(RES / 'summary_by_design.csv'); summ = summ[summ.set == 'held_out']
    for nm, d in des.items():
        m = np.zeros(I.nc, bool); m[d['open']] = True
        fn = recourse if d['alloc'] == 'lp' else nearest_allocation
        s = score_design(I, m, [], 0.0, alloc=fn)
        saved = summ[summ.design == nm].iloc[0]
        tol = 1e-6 if same else 0.02
        check(abs(s['normal_total'] - saved.normal_total) <= tol * saved.normal_total, f'{nm}: normal-week cost recomputes ({s["normal_total"]/1e6:.3f}M)')
        check(m.sum() == saved.k, f'{nm}: site count {int(m.sum())}')
    # structural checks
    nom = {n: np.isin(np.arange(I.nc), d['open']) for n, d in des.items()}
    c = score_design(I, nom['cost_optimal'], [], 0.0)['normal_total']
    for n in ('greedy', 'top_population_nearest', 'cost_optimal_nearest'):
        fn = recourse if des[n]['alloc'] == 'lp' else nearest_allocation
        check(score_design(I, nom[n], [], 0.0, alloc=fn)['normal_total'] >= c - 1e-6 * c, f'cost_optimal is no worse than {n} on the normal week')
    return ok
