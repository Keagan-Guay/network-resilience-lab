"""A tiny hand-made instance (real city coordinates, made-up demand) so tests never need the raw download."""
import copy
import itertools
import numpy as np
import pandas as pd
from netlab.data import Instance, haversine_km, load_protocol

CITIES = [('New York City', 40.71, -74.01, 8e6), ('Chicago', 41.88, -87.63, 3e6), ('Houston', 29.76, -95.37, 2e6),
          ('Los Angeles', 34.05, -118.24, 4e6), ('Atlanta', 33.75, -84.39, 1.5e6), ('Seattle', 47.61, -122.33, 1e6),
          ('Denver', 39.74, -104.99, 1e6), ('Miami', 25.76, -80.19, 1.2e6)]


def toy_instance(n_cand=5, cap_share=0.4):
    P = copy.deepcopy(load_protocol())
    P['network']['site_capacity_share_of_demand'] = cap_share
    z = pd.DataFrame(CITIES, columns=['name', 'lat', 'lon', 'pop'])
    z['demand'] = z['pop'] / 1000.0
    d = z.demand.values
    cand = np.arange(n_cand)
    n = P['network']
    dist = haversine_km(z.lat.values[:, None], z.lon.values[:, None], z.lat.values[cand][None], z.lon.values[cand][None]) * n['road_circuity']
    lead = n['handling_days'] + dist / n['km_per_day']
    return Instance(zones=z, cand=cand, d=d, dist=dist, lead=lead, arc=dist <= n['max_arc_km'],
                    ontime=lead <= n['ontime_days'] + 1e-9, F=np.full(n_cand, 3000.0), C=cap_share * d.sum(), P=P)
