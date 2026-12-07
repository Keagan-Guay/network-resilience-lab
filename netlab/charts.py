"""matplotlib PNGs from the saved result CSVs (no recomputation)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import ROOT, build_instance

RES, OUT = ROOT / 'results', ROOT / 'charts'
COL = {'top_population_nearest': '#999999', 'greedy': '#56B4E9', 'cost_optimal_nearest': '#CC79A7',
       'cost_optimal': '#0072B2', 'cost_optimal_plus2': '#009E73', 'resilient_A': '#E69F00', 'resilient_B': '#D55E00'}
LAB = {'top_population_nearest': 'Top-metros, nearest rule', 'greedy': 'Greedy add', 'cost_optimal_nearest': 'Cost-optimal, nearest rule',
       'cost_optimal': 'Cost-optimal', 'cost_optimal_plus2': 'Cost-optimal +2 sites', 'resilient_A': 'Resilient A (headroom + dual cover)',
       'resilient_B': 'Resilient B (scenario-based)'}
plt.rcParams.update({'figure.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, bbox_inches='tight'); plt.close(fig)


def map_designs(I):
    des = json.load(open(RES / 'designs.json'))
    show = ['cost_optimal', 'resilient_A', 'resilient_B']
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.4), sharex=True, sharey=True)
    z = I.zones
    for ax, nm in zip(axs, show):
        ax.scatter(z.lon, z.lat, s=np.sqrt(z.demand) / 6, c='#cccccc', alpha=.8, linewidths=0)
        o = np.array(des[nm]['open'])
        ax.scatter(z.lon.values[I.cand[o]], z.lat.values[I.cand[o]], s=90, c=COL[nm], edgecolor='k', marker='s', zorder=3)
        ax.set_title(f'{LAB[nm]}\n{len(o)} sites', fontsize=10)
        ax.set_aspect(1.25, adjustable='box'); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle('Open sites (squares) over demand zones (grey, sized by synthetic weekly demand)', y=1.02)
    save(fig, 'map_designs.png')


def cost_vs_k():
    s = pd.read_csv(RES / 'design_sweep_cost_optimal.csv')
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.stackplot(s.K, s.fixed / 1e6, s.safety_stock_true / 1e6, s.transport_late_unmet / 1e6,
                 labels=['Fixed site cost', 'Safety-stock carrying', 'Transport + late + unmet'],
                 colors=['#0072B2', '#E69F00', '#999999'], alpha=.85)
    ax2 = ax.twinx(); ax2.plot(s.K, 100 * s.ontime, 'k--', lw=1.2, label='On-time share (right)')
    ax2.set_ylim(50, 101); ax2.set_ylabel('% orders on time')
    kb = s.loc[s.total.idxmin(), 'K']; ax.axvline(kb, color='k', lw=.8); ax.text(kb + .2, 0.4, f'K*={kb}', fontsize=9, color='w')
    ax.set_xlabel('Number of open sites (cost-optimal design at each K)'); ax.set_ylabel('Weekly cost, $M (assumed rates)')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
    ax.set_title('Normal-week cost against number of sites')
    save(fig, 'cost_vs_sites.png')


def named_fill():
    n = pd.read_csv(RES / 'named_disruptions.csv')
    ds = ['cost_optimal', 'cost_optimal_plus2', 'resilient_A', 'resilient_B']
    sc = list(n.scenario.unique())
    fig, ax = plt.subplots(figsize=(11, 4.2)); w = .2
    for i, d in enumerate(ds):
        v = [100 * n[(n.design == d) & (n.scenario == s)].fill.mean() for s in sc]
        ax.bar(np.arange(len(sc)) + (i - 1.5) * w, v, w, label=LAB[d], color=COL[d])
    ax.set_xticks(range(len(sc))); ax.set_xticklabels([s.replace(' ', '\n', 1) if len(s) > 14 else s for s in sc], fontsize=7.5)
    ax.set_ylim(60, 101); ax.set_ylabel('Fill rate, % of orders served'); ax.legend(fontsize=8, ncol=2, frameon=False, loc='lower left')
    ax.set_title('Named disruptions: share of orders served after re-allocating (re-optimised allocation)')
    save(fig, 'named_disruptions_fill.png')


def tradeoff():
    s = pd.read_csv(RES / 'summary_by_design.csv'); s = s[s.set == 'held_out']
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ycol, yl in [(axs[0], 'mean_fill_events', 'Mean fill rate over held-out events, %'), (axs[1], 'worst_fill', 'Worst fill rate over held-out scenarios, %')]:
        for _, r in s.iterrows():
            ax.scatter(r.expected_total / 1e6, 100 * r[ycol], s=90, color=COL[r.design], edgecolor='k', linewidth=.5, zorder=3,
                       label=f'{LAB[r.design]} (K={r.k})' if ax is axs[0] else None)
        ax.set_xlabel('Expected weekly total cost, $M (held-out)'); ax.set_ylabel(yl)
    axs[0].legend(fontsize=7, frameon=False, loc='lower right')
    fig.suptitle('Cost of resilience against service kept (held-out scenarios; overlapping dots are identical designs)', y=1.0)
    save(fig, 'heldout_cost_vs_service.png')


def stress():
    st = pd.read_csv(RES / 'stress_tests.csv')
    ds = ['cost_optimal', 'cost_optimal_plus2', 'resilient_A', 'resilient_B']
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, t, xl in [(axs[0], 'capacity_factor', 'Capacity left at every site'), (axs[1], 'demand_factor', 'Demand multiplier'),
                      (axs[2], 'sites_down_random', 'Sites down at once (mean of 40 random draws)')]:
        for d in ds:
            x = st[(st.design == d) & (st.test == t)].sort_values('level')
            ax.plot(x.level, 100 * x.fill, marker='o', ms=3, color=COL[d], label=LAB[d])
        ax.set_xlabel(xl); ax.set_ylabel('Fill rate, %')
        if t == 'capacity_factor': ax.invert_xaxis()
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle('Stress tests: where each design starts to lose orders', y=1.02)
    save(fig, 'stress_tests.png')


def pooling():
    p = pd.read_csv(RES / 'risk_pooling.csv')
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(p.k, p.analytic_ss_cost_week_rel, 'o-', label='Formula, independent demand', color='#0072B2')
    ax.plot(p.k, p['mc_ss_units_theta0.0_rel'], 's--', label='Monte Carlo, independent', color='#009E73')
    ax.plot(p.k, p['mc_ss_units_theta0.1_rel'], '^--', label='Monte Carlo, 10% shared swing', color='#D55E00')
    ax.plot(p.k, np.sqrt(p.k / p.k.iloc[0]), 'k:', label='sqrt(K) law')
    ax.set_xlabel('Open sites K'); ax.set_ylabel('Network safety stock relative to the smallest K shown')
    ax.legend(fontsize=8, frameon=False); ax.set_title('Risk pooling: safety stock against number of sites')
    save(fig, 'risk_pooling.png')


def sensitivity():
    s = pd.read_csv(RES / 'sensitivity.csv'); s = s[s.regret_pct.notna() & (s.case != 'base')]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(s.case, s.regret_pct, color='#0072B2')
    for y, (r, k) in enumerate(zip(s.regret_pct, s.k_reopt)): ax.text(r + .05, y, f'K→{k}', va='center', fontsize=7)
    ax.set_xlabel('Extra normal-week cost of keeping the base design, % (vs re-optimising)')
    ax.set_title('Sensitivity: how much does the optimal network move?'); ax.invert_yaxis()
    save(fig, 'sensitivity_regret.png')


def all_charts():
    I = build_instance()
    map_designs(I); cost_vs_k(); named_fill(); tradeoff(); stress(); pooling(); sensitivity()
