"""Entry point. python project.py --help

  data      download the public GeoNames file (needs internet, no account)
  test      unit tests (no raw data needed)
  freeze    write protocol.lock (run once, before `run`)
  run       all experiments (tens of minutes); writes results/*.csv and results/manifest.json
  charts    PNG charts from saved results
  dashboard build docs/index.html (re-solves a few dozen small MILPs, a few minutes)
  verify    check saved results against the manifest and recompute headline numbers
  bcheck    prove design B optimal within a 26-site pool (about 15 minutes)
  demo      quick re-evaluation of the saved designs (about a minute) and a summary table
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys, time

ROOT = Path(__file__).resolve().parent


def need_data():
    if not (ROOT / 'data' / 'raw' / 'cities15000.txt').exists():
        raise SystemExit('Raw data missing. Run: python project.py data')


def demo():
    import numpy as np, pandas as pd
    from netlab.data import build_instance
    from netlab.model import recourse, nearest_allocation
    from netlab.scenarios import named_suite, normal
    need_data()
    res = ROOT / 'results'
    if not (res / 'designs.json').exists():
        raise SystemExit('No saved designs. Run: python project.py run')
    I = build_instance()
    des = json.load(open(res / 'designs.json'))
    saved = pd.read_csv(res / 'named_disruptions.csv')
    print(f'{I.nz} demand zones, {I.nc} candidate sites, {I.D:,.0f} synthetic orders/week\n')
    rows = []
    for nm in ('cost_optimal', 'cost_optimal_plus2', 'resilient_A', 'resilient_B'):
        m = np.zeros(I.nc, bool); m[des[nm]['open']] = True
        o = recourse(I, m, keep_flows=True); loads = np.asarray(o.flows.sum(0)).ravel()
        for sc in named_suite(I, m, loads):
            r = recourse(I, m, sc)
            old = saved[(saved.design == nm) & (saved.scenario == sc.name)].fill.iloc[0]
            rows.append(dict(design=nm, K=int(m.sum()), scenario=sc.name, fill_pct=round(100 * r.fill, 1), ontime_pct=round(100 * r.ontime_share, 1),
                             var_cost_M=round(r.var_cost / 1e6, 2), matches_saved=abs(r.fill - old) < 1e-6))
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 100)
    print(df.pivot(index='scenario', columns='design', values='fill_pct').to_string())
    print('\nAll re-computed fill rates match the saved results:', bool(df.matches_saved.all()))
    print('Full tables: results/summary_by_design.csv, results/heldout_by_event_type.csv')


def main():
    p = argparse.ArgumentParser(description='Network Resilience Lab (simulation only)')
    p.add_argument('command', choices=['data', 'test', 'freeze', 'run', 'charts', 'dashboard', 'verify', 'demo', 'bcheck'])
    p.add_argument('--quick', action='store_true', help='run: short solver limits (smoke test, results not publishable)')
    a = p.parse_args()
    sys.path.insert(0, str(ROOT))
    if a.command == 'data':
        subprocess.run([sys.executable, str(ROOT / 'download_data.py')], check=True)
    elif a.command == 'test':
        sys.exit(subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-t', '.'], cwd=ROOT).returncode)
    elif a.command == 'freeze':
        h = hashlib.sha256((ROOT / 'protocol.json').read_bytes()).hexdigest()
        (ROOT / 'protocol.lock').write_text(json.dumps({'protocol_sha256': h, 'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
        print('protocol.lock written', h)
    elif a.command == 'run':
        need_data()
        from netlab import experiments; experiments.run(quick=a.quick)
    elif a.command == 'charts':
        from netlab import charts; charts.all_charts()
    elif a.command == 'dashboard':
        need_data()
        from netlab.data import build_instance, load_protocol
        from netlab import dashboard
        I = build_instance(); des = json.load(open(ROOT / 'results' / 'designs.json'))
        import numpy as np
        designs = {n: dict(open=np.isin(np.arange(I.nc), d['open'])) for n, d in des.items()}
        dashboard.write_html(dashboard.build_data(I, designs, load_protocol()['resilient_a']))
        print('docs/index.html written')
    elif a.command == 'verify':
        from netlab.verify import verify
        sys.exit(0 if verify() else 1)
    elif a.command == 'demo':
        demo()
    elif a.command == 'bcheck':
        need_data()
        from netlab import bcheck; print(json.dumps(bcheck.run(), indent=1))


if __name__ == '__main__':
    main()
