"""Facility-location MILP (design), allocation LP (recourse), baselines and cost accounting.

Weekly cost of a design in a scenario s:
    fixed + safety-stock carrying (fixed per design) + transport + late-delivery penalty + unmet-demand penalty
Design = which candidate sites are open (capacity C each). Recourse = how orders are allocated
after the disruption is known (an LP), so a design is judged on the best it can do once it opens.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from .scenarios import Scenario, normal, site_outage


# ---------------------------------------------------------------- costs
def arc_cost(I, sc):
    """Per-order delivered cost on every (zone, site) pair for scenario sc (inf where not allowed)."""
    c = I.P['costs']; T = I.P['network']['ontime_days']
    cost = c['transport_per_order_km'] * I.dist * sc.tm[None, :]
    late = (I.lead + sc.delay[None, :]) > T + 1e-9
    cost = cost + c['late_penalty_per_order'] * late
    return np.where(I.arc, cost, np.inf), late


def ss_kappa(I):
    """Weekly carrying cost of safety stock at a site with weekly load L, independent demand:
    z * sqrt(LT * phi * N_sku * L) units * unit value * weekly holding rate   ==  kappa * sqrt(L)."""
    s = I.P['safety_stock']
    return (s['z'] * np.sqrt(s['lead_time_weeks'] * s['overdispersion'] * s['n_skus'])
            * s['unit_value'] * s['holding_rate_year'] / 52.0)


def ss_cost_true(I, loads):
    return ss_kappa(I) * np.sqrt(np.maximum(loads, 0))


def ss_secant(I, lo=0.25):
    """Linear stand-in a + b*L for the concave kappa*sqrt(L), exact at L = lo*C and L = C."""
    k = ss_kappa(I); l1, l2 = lo * I.C, I.C
    b = k * (np.sqrt(l2) - np.sqrt(l1)) / (l2 - l1)
    return k * np.sqrt(l1) - b * l1, b


# ---------------------------------------------------------------- recourse LP
@dataclass
class Outcome:
    scenario: str
    transport: float; late: float; unmet_cost: float
    demand: float; served: float; ontime: float
    flows: object = None     # sparse zones x candidates (orders) when requested

    @property
    def var_cost(self): return self.transport + self.late + self.unmet_cost
    @property
    def fill(self): return self.served / self.demand
    @property
    def ontime_share(self): return self.ontime / self.demand


def _arcs(I, open_mask):
    ok = I.arc & open_mask[None, :]
    return np.nonzero(ok)


def recourse(I, open_mask, sc=None, keep_flows=False):
    """Best allocation of this scenario's orders over the open sites (LP, HiGHS)."""
    sc = sc or normal(I)
    open_mask = np.asarray(open_mask, bool)
    cp = I.P['costs']
    ia, ja = _arcs(I, open_mask)
    cost, late = arc_cost(I, sc)
    na, nz, nc = len(ia), I.nz, I.nc
    dem = I.d * sc.dm
    if na == 0:
        return Outcome(sc.name, 0, 0, cp['unmet_penalty_per_order'] * dem.sum(), dem.sum(), 0, 0)
    cvec = np.concatenate([cost[ia, ja], np.full(nz, cp['unmet_penalty_per_order'])])
    rows = np.concatenate([ia, np.arange(nz)])
    A_eq = sp.csr_matrix((np.ones(na + nz), (rows, np.concatenate([np.arange(na), na + np.arange(nz)]))), shape=(nz, na + nz))
    A_ub = sp.csr_matrix((np.ones(na), (ja, np.arange(na))), shape=(nc, na + nz))
    b_ub = sc.cm * I.C * open_mask
    r = linprog(cvec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=dem, bounds=(0, None), method='highs')
    if r.status != 0:
        raise RuntimeError(f'recourse LP failed: {r.message}')
    x, u = r.x[:na], r.x[na:]
    transport = float(np.sum(x * (cost[ia, ja] - np.where(late[ia, ja], cp['late_penalty_per_order'], 0.0))))
    lt = float(np.sum(x * np.where(late[ia, ja], cp['late_penalty_per_order'], 0.0)))
    out = Outcome(sc.name, transport, lt, float(u.sum() * cp['unmet_penalty_per_order']), float(dem.sum()),
                  float(x.sum()), float(x[~late[ia, ja]].sum()))
    if keep_flows:
        out.flows = sp.csr_matrix((x, (ia, ja)), shape=(nz, nc))
        out.unmet = u
    return out


def nearest_allocation(I, open_mask, sc=None, keep_flows=False):
    """Static rule: each zone (largest first) ships to its nearest open site; if that site is
    full or down, to the next nearest. No optimisation, no look-ahead."""
    sc = sc or normal(I)
    open_mask = np.asarray(open_mask, bool)
    cp = I.P['costs']; cost, late = arc_cost(I, sc)
    rem = sc.cm * I.C * open_mask
    dem = I.d * sc.dm
    tr = lt = served = ont = 0.0
    flows = sp.lil_matrix((I.nz, I.nc)) if keep_flows else None
    for i in np.argsort(-dem):
        need = dem[i]
        for j in np.argsort(I.dist[i]):
            if need <= 1e-9: break
            if not (open_mask[j] and I.arc[i, j]) or rem[j] <= 1e-9: continue
            q = min(need, rem[j]); rem[j] -= q; need -= q
            lc = cp['late_penalty_per_order'] if late[i, j] else 0.0
            tr += q * (cost[i, j] - lc); lt += q * lc; served += q
            ont += 0 if late[i, j] else q
            if keep_flows: flows[i, j] = flows[i, j] + q
    out = Outcome(sc.name, tr, lt, cp['unmet_penalty_per_order'] * (dem.sum() - served), float(dem.sum()), served, ont)
    if keep_flows: out.flows = flows.tocsr()
    return out


# ---------------------------------------------------------------- design MILP
@dataclass
class DesignResult:
    open: np.ndarray
    status: str
    objective: float
    gap: float
    seconds: float
    label: str = ''

    @property
    def k(self): return int(self.open.sum())


def design_milp(I, scens, K=None, ontime_share=None, min_k=None, max_k=None, headroom=None,
                dual_cover=None, time_limit=300, mip_gap=0.002, label=''):
    """Choose open sites y. `scens[0]` must be the normal week; every scenario gets its own recourse
    flows (two-stage stochastic program, probabilities = scenario .prob, normal-week gets the rest).
    Optional: fixed K, bounds on K, capacity headroom (sum capacity >= (1+h) demand),
    dual coverage: dict(radius_km, share) -> share of demand with >= 2 open sites within radius."""
    import time
    cp = I.P['costs']; nz, nc = I.nz, I.nc
    ia, ja = np.nonzero(I.arc); na = len(ia)
    S = len(scens)
    probs = np.array([s.prob for s in scens], float)
    probs[0] = 1.0 - probs[1:].sum()
    assert probs[0] > 0
    n_cov = nz if dual_cover else 0
    nv = nc + n_cov + S * (na + nz)
    off = lambda s: nc + n_cov + s * (na + nz)
    sa, sb = ss_secant(I)
    c = np.zeros(nv); c[:nc] = I.F + sa
    for s, sc in enumerate(scens):
        cost, _ = arc_cost(I, sc)
        o = off(s); w = probs[s]
        c[o:o + na] = w * cost[ia, ja] + (w * sb if s == 0 else 0.0)  # secant slope on normal-week load
        c[o + na:o + na + nz] = w * cp['unmet_penalty_per_order']
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    def add(rr, cc, vv, l, h):
        nonlocal r
        rows.extend([r + x for x in rr]); cols.extend(cc); vals.extend(vv); lo.append(l); hi.append(h); r += 1
    # Constraint blocks built with arrays for speed
    blocks = []
    for s, sc in enumerate(scens):
        o = off(s); dem = I.d * sc.dm
        # demand balance: sum_j x_ij + u_i = dem_i
        A = sp.csr_matrix((np.ones(na + nz), (np.concatenate([ia, np.arange(nz)]), np.concatenate([o + np.arange(na), o + na + np.arange(nz)]))), shape=(nz, nv))
        blocks.append(LinearConstraint(A, dem, dem))
        # capacity: sum_i x_ij - cm_j*C*y_j <= 0
        A = sp.csr_matrix((np.ones(na), (ja, o + np.arange(na))), shape=(nc, nv)) + \
            sp.csr_matrix((-sc.cm * I.C, (np.arange(nc), np.arange(nc))), shape=(nc, nv))
        blocks.append(LinearConstraint(A, -np.inf, 0))
        # strong linking x_ij <= dem_i y_j (tightens the LP relaxation)
        A = sp.csr_matrix((np.concatenate([np.ones(na), -dem[ia]]), (np.concatenate([np.arange(na)] * 2), np.concatenate([o + np.arange(na), ja]))), shape=(na, nv))
        blocks.append(LinearConstraint(A, -np.inf, 0))
    # normal-week service: on-time share
    sel = I.ontime[ia, ja]
    a = np.zeros(nv); a[off(0) + np.nonzero(sel)[0]] = 1.0
    share = ontime_share if ontime_share is not None else I.P['network']['min_ontime_share']
    blocks.append(LinearConstraint(sp.csr_matrix(a), share * I.D, np.inf))
    ya = np.zeros(nv); ya[:nc] = 1.0
    if K is not None:
        blocks.append(LinearConstraint(sp.csr_matrix(ya), K, K))
    if min_k is not None or max_k is not None:
        blocks.append(LinearConstraint(sp.csr_matrix(ya), min_k or 0, max_k or nc))
    if headroom is not None:
        a = np.zeros(nv); a[:nc] = I.C
        blocks.append(LinearConstraint(sp.csr_matrix(a), (1 + headroom) * I.D, np.inf))
    integrality = np.zeros(nv); integrality[:nc] = 1
    lb = np.zeros(nv); ub = np.full(nv, np.inf); ub[:nc] = 1
    if dual_cover:
        near = (I.dist <= dual_cover['radius_km']).astype(float)
        A = sp.lil_matrix((nz, nv))
        A[np.arange(nz), nc + np.arange(nz)] = 2.0
        A[:, :nc] = -near
        blocks.append(LinearConstraint(A.tocsr(), -np.inf, 0))
        a = np.zeros(nv); a[nc:nc + nz] = I.d
        blocks.append(LinearConstraint(sp.csr_matrix(a), dual_cover['share'] * I.D, np.inf))
        integrality[nc:nc + nz] = 1; ub[nc:nc + nz] = 1
    t0 = time.time()
    res = milp(c, constraints=blocks, integrality=integrality, bounds=Bounds(lb, ub),
               options={'time_limit': time_limit, 'mip_rel_gap': mip_gap, 'disp': False})
    secs = time.time() - t0
    if res.x is None:
        return DesignResult(np.zeros(nc, bool), f'no_solution:{res.status}', np.nan, np.nan, secs, label)
    y = res.x[:nc] > 0.5
    gap = getattr(res, 'mip_gap', np.nan)
    return DesignResult(y, 'optimal' if res.status == 0 else f'limit:{res.status}', float(res.fun), gap, secs, label)


# ---------------------------------------------------------------- baselines
def greedy_path(I, kmax, alloc=recourse):
    """Greedy-add heuristic: open the site that lowers normal-week cost (fixed+SS+recourse) the most,
    one at a time. Returns the list of open masks for K=1..kmax."""
    a, b = ss_secant(I)
    mask = np.zeros(I.nc, bool); path = []
    for _ in range(kmax):
        best, bj = np.inf, None
        for j in np.where(~mask)[0]:
            m = mask.copy(); m[j] = True
            o = recourse(I, m)
            cst = (I.F[m] + a).sum() + b * o.served + o.var_cost
            if cst < best: best, bj = cst, j
        mask[bj] = True; path.append(mask.copy())
    return path


def top_population(I, k):
    m = np.zeros(I.nc, bool); m[:k] = True       # candidates are sorted by population
    return m


# ---------------------------------------------------------------- scoring
def fixed_cost(I, open_mask, loads=None):
    """Weekly fixed site cost + safety-stock carrying (true sqrt formula at normal-week loads)."""
    if loads is None:
        loads = np.asarray(recourse(I, open_mask, keep_flows=True).flows.sum(0)).ravel()
    return float(I.F[open_mask].sum() + ss_cost_true(I, loads[open_mask]).sum())


def score_design(I, open_mask, scens, site_prob, alloc=recourse):
    """Expected weekly cost and service of a design over scenarios `scens` plus N-1 site outages.
    Returns dict with per-scenario table rows and aggregates. Normal week gets the leftover probability."""
    open_mask = np.asarray(open_mask, bool)
    rows = []
    base = alloc(I, open_mask, normal(I), keep_flows=True)
    loads = np.asarray(base.flows.sum(0)).ravel()
    fx = fixed_cost(I, open_mask, loads)
    rows.append(dict(scenario='normal', kind='base', prob=np.nan, var_cost=base.var_cost, fill=base.fill,
                     ontime=base.ontime_share, unmet=base.demand - base.served))
    ev = []
    for j in np.where(open_mask)[0]:
        sc = site_outage(I, j, site_prob); o = alloc(I, open_mask, sc)
        ev.append((sc, o))
    for sc in scens:
        ev.append((sc, alloc(I, open_mask, sc)))
    for sc, o in ev:
        rows.append(dict(scenario=sc.name, kind=sc.kind, prob=sc.prob, var_cost=o.var_cost, fill=o.fill,
                         ontime=o.ontime_share, unmet=o.demand - o.served))
    pr = np.array([r['prob'] for r in rows[1:]]); p0 = 1 - pr.sum()
    var = p0 * base.var_cost + sum(r['prob'] * r['var_cost'] for r in rows[1:])
    return dict(rows=rows, fixed=fx, normal_var=base.var_cost, exp_var=var, exp_total=fx + var,
                normal_total=fx + base.var_cost, p0=p0)
