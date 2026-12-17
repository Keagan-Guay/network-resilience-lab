"""Build the demand zones and candidate sites from the public GeoNames city file.

Real: city names, coordinates, populations (GeoNames, CC BY 4.0).
Synthetic: order demand. Demand = population x a fixed rate x a seeded lognormal "propensity".
No real order data is used anywhere in this project.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
COLS = ['id', 'name', 'ascii', 'alt', 'lat', 'lon', 'fc', 'fcode', 'cc', 'cc2', 'a1', 'a2', 'a3', 'a4',
        'pop', 'elev', 'dem', 'tz', 'mod']


def txt_to_csv(txt, out):
    """GeoNames ships a tab-separated file. Save it once as an ordinary CSV with a header; values are not changed."""
    df = pd.read_csv(txt, sep='\t', header=None, names=COLS, quoting=3, dtype=str, keep_default_na=False)
    df.to_csv(out, index=False)


def load_protocol(path=None):
    return json.loads(Path(path or ROOT / 'protocol.json').read_text())


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance, broadcasting over arrays (km)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def merge_cities(df, merge_km):
    """Greedy merge: walk cities from largest to smallest; a city within merge_km of an
    existing zone is absorbed into it (population summed, centre kept at the largest city).
    This stops e.g. the five New York boroughs counting as five separate demand points."""
    df = df.sort_values('pop', ascending=False).reset_index(drop=True)
    lat, lon, pop = df.lat.values, df.lon.values, df['pop'].values
    zone_of = -np.ones(len(df), int)
    centres = []
    for k in range(len(df)):
        if centres:
            d = haversine_km(lat[k], lon[k], lat[centres], lon[centres])
            m = int(np.argmin(d))
            if d[m] <= merge_km:
                zone_of[k] = m
                continue
        zone_of[k] = len(centres)
        centres.append(k)
    out = df.iloc[centres][['name', 'a1', 'lat', 'lon']].copy().reset_index(drop=True)
    out['pop'] = np.bincount(zone_of, weights=pop, minlength=len(centres))
    out['n_cities_merged'] = np.bincount(zone_of, minlength=len(centres))
    return out.sort_values('pop', ascending=False).reset_index(drop=True)


@dataclass
class Instance:
    """Everything the models need. Arrays are indexed zones i (demand) and candidates j."""
    zones: pd.DataFrame          # demand zones (all rows), with 'demand' (orders / week)
    cand: np.ndarray             # zone index of each candidate site
    d: np.ndarray                # weekly demand per zone
    dist: np.ndarray             # road km, zones x candidates
    lead: np.ndarray             # lead time in days, zones x candidates
    arc: np.ndarray              # bool, arc allowed (road km <= max_arc_km)
    ontime: np.ndarray           # bool, lead <= ontime_days (no disruption)
    F: np.ndarray                # fixed cost per open site per week
    C: float                     # weekly capacity of one site (orders)
    P: dict                      # protocol parameters

    @property
    def nz(self): return len(self.d)
    @property
    def nc(self): return len(self.cand)
    @property
    def D(self): return float(self.d.sum())


def build_instance(P=None, raw=None):
    P = P or load_protocol()
    raw = Path(raw or ROOT / 'data' / 'raw' / 'cities15000.csv')
    if not raw.exists() and raw.with_suffix('.txt').exists():
        txt_to_csv(raw.with_suffix('.txt'), raw)
    if not raw.exists():
        raise FileNotFoundError('Run `python download_data.py` first (raw data is not in the repository).')
    dp, npar, cp = P['data'], P['network'], P['costs']
    df = pd.read_csv(raw, keep_default_na=False, dtype={'name': str, 'cc': str, 'a1': str},
                     usecols=['name', 'lat', 'lon', 'cc', 'a1', 'pop'])
    df = df[(df.cc == dp['country']) & (~df.a1.isin(dp['exclude_admin1'])) & (df['pop'] > 0)]
    zones = merge_cities(df, dp['merge_km']).head(dp['n_zones']).copy()
    rng = np.random.default_rng(dp['seed'])
    propensity = rng.lognormal(-dp['propensity_sigma'] ** 2 / 2, dp['propensity_sigma'], len(zones))
    zones['propensity'] = propensity
    zones['demand'] = zones['pop'] / 1000 * dp['orders_per_1000_pop_week'] * propensity
    e = dp.get('pop_exponent', 1.0)          # robustness study only: >1 concentrates demand in big metros, <1 spreads it
    if e != 1.0:
        raw = zones['pop'] ** e * propensity
        zones['demand'] = raw * (zones['demand'].sum() / raw.sum())
    cand = np.arange(dp['n_candidates'])          # zones are sorted by population: biggest metros first
    la, lo = zones.lat.values, zones.lon.values
    dist = haversine_km(la[:, None], lo[:, None], la[cand][None, :], lo[cand][None, :]) * npar['road_circuity']
    lead = npar['handling_days'] + dist / npar['km_per_day']
    arc = dist <= npar['max_arc_km']
    # Site cost index: bigger metros cost more to operate in (land/labour proxy), 0.8 to 1.2.
    lp = np.log(zones['pop'].values[cand])
    idx = 0.8 + 0.4 * (lp - lp.min()) / (lp.max() - lp.min())
    d = zones['demand'].values
    return Instance(zones=zones, cand=cand, d=d, dist=dist, lead=lead, arc=arc,
                    ontime=lead <= npar['ontime_days'] + 1e-9, F=cp['fixed_site_cost_week'] * idx,
                    C=npar['site_capacity_share_of_demand'] * d.sum(), P=P)
