"""Disruption scenarios. A scenario changes demand, site capacity, lane lead time/cost.

Types: site_out (one site down), regional_out (all sites inside a hazard circle down),
cap_cut (every site loses some capacity), surge (national or regional demand spike),
lane_delay (outbound lanes from a region slower and dearer), supplier_delay (sites fed by one
inbound supply hub lose capacity), and, for held-out testing only, compound (two at once).
`prob` is the assumed chance the event happens in a given week; the rest is 'normal week'.
The probabilities are assumptions, not estimates (see METHODS.md); the sensitivity study varies them.
"""
from dataclasses import dataclass, field
import numpy as np
from .data import haversine_km

HUBS = ['New York City', 'Los Angeles', 'Houston']   # illustrative inbound supply hubs


@dataclass
class Scenario:
    name: str
    kind: str
    prob: float
    dm: np.ndarray          # demand multiplier per zone
    cm: np.ndarray          # capacity multiplier per candidate site
    delay: np.ndarray       # extra lead-time days on lanes leaving each candidate site
    tm: np.ndarray          # transport-cost multiplier on lanes leaving each candidate site
    info: dict = field(default_factory=dict)


def normal(I):
    return Scenario('normal', 'base', 1.0, np.ones(I.nz), np.ones(I.nc), np.zeros(I.nc), np.ones(I.nc))


def site_outage(I, j, prob=0.0):
    s = normal(I); s.cm[j] = 0.0
    s.name, s.kind, s.prob = f'site_out_{I.zones.name[I.cand[j]]}', 'site_out', prob
    return s


def hub_of_candidates(I):
    hz = [int(np.where(I.zones.name.values == h)[0][0]) for h in HUBS]
    la, lo = I.zones.lat.values, I.zones.lon.values
    d = haversine_km(la[I.cand][:, None], lo[I.cand][:, None], la[hz][None, :], lo[hz][None, :])
    return d.argmin(1)


def _circle(I, rng, rmin, rmax, pool=100):
    z = int(rng.integers(0, min(pool, I.nz))); r = float(rng.uniform(rmin, rmax))
    la, lo = I.zones.lat.values, I.zones.lon.values
    in_sites = haversine_km(la[z], lo[z], la[I.cand], lo[I.cand]) <= r
    in_zones = haversine_km(la[z], lo[z], la, lo) <= r
    return z, r, in_sites, in_zones


def sample_event(I, kind, rng, idx=0):
    s = normal(I); s.kind = kind
    if kind == 'regional_out':
        z, r, ins, _ = _circle(I, rng, 250, 450)
        s.cm[ins] = 0.0; s.info = {'centre': I.zones.name[z], 'radius_km': round(r)}
        s.name = f'regional_out_{idx}_{I.zones.name[z]}'
    elif kind == 'cap_cut':
        f = float(rng.uniform(0.6, 0.85)); s.cm[:] = f; s.info = {'factor': round(f, 2)}
        s.name = f'cap_cut_{idx}_{f:.2f}'
    elif kind == 'surge':
        if rng.random() < 0.5:
            f = float(rng.uniform(1.2, 1.5)); s.dm[:] = f; s.info = {'scope': 'national', 'factor': round(f, 2)}
            s.name = f'surge_national_{idx}_{f:.2f}'
        else:
            z, r, _, inz = _circle(I, rng, 400, 800)
            f = float(rng.uniform(1.5, 2.2)); s.dm[inz] = f
            s.info = {'scope': 'regional', 'centre': I.zones.name[z], 'factor': round(f, 2)}
            s.name = f'surge_regional_{idx}_{I.zones.name[z]}'
    elif kind == 'lane_delay':
        z, r, ins, _ = _circle(I, rng, 400, 800)
        s.delay[ins] = 2.0; s.tm[ins] = 1.5; s.info = {'centre': I.zones.name[z], 'radius_km': round(r)}
        s.name = f'lane_delay_{idx}_{I.zones.name[z]}'
    elif kind == 'supplier_delay':
        h = idx % len(HUBS); f = float(rng.uniform(0.4, 0.7))
        s.cm[hub_of_candidates(I) == h] = f; s.info = {'hub': HUBS[h], 'factor': round(f, 2)}
        s.name = f'supplier_delay_{HUBS[h]}_{f:.2f}'
    else:
        raise ValueError(kind)
    return s


def combine(a, b, name):
    return Scenario(name, 'compound', 0.0, a.dm * b.dm, a.cm * b.cm, a.delay + b.delay,
                    np.maximum(a.tm, b.tm), {'parts': [a.name, b.name]})


def sample_set(I, seed, P_sc, compound=0):
    """Sample a scenario set. `P_sc` gives events per type and the weekly probability of each type.
    Probability of a type is split evenly over its sampled scenarios.
    Site outages are not sampled here: they are enumerated (N-1) over candidate or open sites."""
    rng = np.random.default_rng(seed)
    out = []
    for kind, spec in P_sc['types'].items():
        for k in range(spec['n']):
            s = sample_event(I, kind, rng, k)
            s.prob = spec['prob'] / spec['n']
            out.append(s)
    if compound:
        kinds = ['regional_out', 'cap_cut', 'surge', 'lane_delay', 'supplier_delay']
        for k in range(compound):
            a, b = rng.choice(len(kinds), 2, replace=False)
            sa, sb = sample_event(I, kinds[a], rng, k), sample_event(I, kinds[b], rng, k)
            c = combine(sa, sb, f'compound_{k}_{sa.kind}+{sb.kind}')
            c.prob = P_sc['compound_prob'] / compound
            out.append(c)
    return out


def scale_probs(scs, m):
    for s in scs:
        s.prob *= m
    return scs


def _near(I, name, r):
    z = int(np.where(I.zones.name.values == name)[0][0])
    la, lo = I.zones.lat.values, I.zones.lon.values
    return (haversine_km(la[z], lo[z], la[I.cand], lo[I.cand]) <= r,
            haversine_km(la[z], lo[z], la, lo) <= r)


def named_suite(I, open_mask=None, loads=None):
    """Fixed, human-readable stress scenarios used in the dashboard and charts.
    'Largest site down' depends on the design (its busiest open site); everything else is geographic."""
    out = [normal(I)]
    if open_mask is not None and loads is not None:
        j = int(np.argmax(np.where(open_mask, loads, -1)))
        s = site_outage(I, j); s.name = 'Largest site down'; out.append(s)
    for nm, city, r in [('Gulf Coast regional outage', 'Houston', 450), ('California regional outage', 'Los Angeles', 400),
                        ('Northeast regional outage', 'New York City', 350)]:
        s = normal(I); s.cm[_near(I, city, r)[0]] = 0.0; s.name, s.kind = nm, 'regional_out'; out.append(s)
    s = normal(I); s.cm[:] = 0.7; s.name, s.kind = 'Capacity cut 30%', 'cap_cut'; out.append(s)
    s = normal(I); s.dm[:] = 1.4; s.name, s.kind = 'Demand surge +40%', 'surge'; out.append(s)
    s = normal(I); ins = _near(I, 'Chicago', 600)[0]; s.delay[ins] = 2.0; s.tm[ins] = 1.5
    s.name, s.kind = 'Lane delay: Chicago region', 'lane_delay'; out.append(s)
    s = normal(I); s.cm[hub_of_candidates(I) == 1] = 0.5; s.name, s.kind = 'Supplier delay: LA hub 50%', 'supplier_delay'; out.append(s)
    return out


def scripted_events(I):
    """Seven hand-written, stylised compound events. Invented for this project (not historical data):
    each stacks several effects the random generator draws separately, so they are a harder, differently
    shaped test than the sampled scenarios."""
    def region(c, r): return _near(I, c, r)
    out = []
    a = normal(I); a.cm[region('Houston', 450)[0]] = 0.0
    z = region('Dallas', 600)[0]; a.delay[z] = 2.0; a.tm[z] = 1.5
    a.name = 'Gulf hurricane: Houston area down, Dallas lanes slow'; out.append(a)
    a = normal(I); a.cm[region('Chicago', 400)[0]] = 0.0
    z = region('Denver', 600)[0]; a.delay[z] = 2.0; a.tm[z] = 1.5
    a.name = 'Midwest winter storm: Chicago area down, Denver lanes slow'; out.append(a)
    a = normal(I); a.cm[hub_of_candidates(I) == 1] = 0.4
    z = region('Los Angeles', 500)[0]; a.delay[z] = 2.0; a.tm[z] = 1.5
    a.name = 'West-coast port disruption: LA hub at 40%, LA lanes slow'; out.append(a)
    a = normal(I); a.dm[:] = 1.6; a.cm[:] = 0.8; a.name = 'Pandemic-style surge: demand 1.6x, capacity 0.8x'; out.append(a)
    a = normal(I); a.cm[region('New York City', 350)[0]] = 0.0; a.dm[region('New York City', 500)[1]] = 1.5
    a.name = 'Northeast grid failure: NYC area down, nearby demand 1.5x'; out.append(a)
    a = normal(I); a.dm[:] = 1.4; a.cm[:] = 0.7; a.name = 'Peak season with labour action: demand 1.4x, capacity 0.7x'; out.append(a)
    a = normal(I); a.cm[region('Los Angeles', 400)[0]] = 0.0; a.cm[region('Atlanta', 300)[0]] = 0.0
    a.name = 'Two coasts at once: LA area and Atlanta area down'; out.append(a)
    for s in out: s.kind = 'scripted'
    return out
