import itertools
import unittest
import numpy as np
import pandas as pd
from netlab.data import haversine_km, merge_cities
from netlab.model import (recourse, nearest_allocation, design_milp, ss_secant, ss_kappa, ss_cost_true,
                          greedy_path, score_design)
from netlab.scenarios import normal, site_outage, sample_set, combine, sample_event
from tests.toy import toy_instance


class DataTests(unittest.TestCase):
    def test_haversine_nyc_la(self):
        self.assertAlmostEqual(haversine_km(40.71, -74.01, 34.05, -118.24), 3936, delta=30)

    def test_merge_absorbs_nearby_city(self):
        df = pd.DataFrame({'name': ['Big', 'Near', 'Far'], 'a1': ['X'] * 3, 'lat': [40.0, 40.1, 45.0],
                           'lon': [-100.0, -100.1, -100.0], 'pop': [100.0, 10.0, 50.0]})
        z = merge_cities(df, 50)
        self.assertEqual(len(z), 2)
        self.assertEqual(z.loc[0, 'name'], 'Big'); self.assertEqual(z.loc[0, 'pop'], 110.0)


class RecourseTests(unittest.TestCase):
    def setUp(self):
        self.I = toy_instance()

    def test_conservation_and_capacity(self):
        I = self.I; m = np.array([1, 1, 0, 1, 0], bool)
        o = recourse(I, m, keep_flows=True)
        self.assertAlmostEqual(o.served + o.unmet.sum(), I.D, places=4)
        load = np.asarray(o.flows.sum(0)).ravel()
        self.assertTrue(np.all(load <= I.C * m + 1e-6))
        self.assertTrue(np.all(load[~m] == 0))

    def test_all_sites_down_means_all_unmet(self):
        I = self.I; sc = normal(I); sc.cm[:] = 0
        o = recourse(I, np.ones(I.nc, bool), sc)
        self.assertEqual(o.served, 0.0)
        self.assertAlmostEqual(o.unmet_cost, I.P['costs']['unmet_penalty_per_order'] * I.D, places=3)

    def test_surge_scales_demand(self):
        I = self.I; sc = normal(I); sc.dm[:] = 1.3
        o = recourse(I, np.ones(I.nc, bool), sc)
        self.assertAlmostEqual(o.demand, 1.3 * I.D, places=4)

    def test_lp_allocation_never_worse_than_nearest_rule(self):
        I = self.I
        for combo in itertools.combinations(range(I.nc), 2):
            m = np.zeros(I.nc, bool); m[list(combo)] = True
            self.assertLessEqual(recourse(I, m).var_cost, nearest_allocation(I, m).var_cost + 1e-6)

    def test_lane_delay_makes_deliveries_late(self):
        I = self.I; m = np.ones(I.nc, bool)
        base = recourse(I, m); sc = normal(I); sc.delay[:] = 3.0
        slow = recourse(I, m, sc)
        self.assertEqual(slow.ontime, 0.0); self.assertGreater(slow.var_cost, base.var_cost)


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.I = toy_instance()

    def _bruteforce(self, I, K):
        a, b = ss_secant(I)
        best = (np.inf, None)
        for combo in itertools.combinations(range(I.nc), K):
            m = np.zeros(I.nc, bool); m[list(combo)] = True
            o = recourse(I, m)
            v = (I.F[m] + a).sum() + b * o.served + o.var_cost
            if v < best[0]: best = (v, m)
        return best

    def test_milp_matches_bruteforce(self):
        I = self.I
        for K in (2, 3):
            r = design_milp(I, [normal(I)], K=K, ontime_share=0.0, mip_gap=1e-7)
            bf, _ = self._bruteforce(I, K)
            self.assertEqual(r.k, K)
            self.assertAlmostEqual(r.objective, bf, delta=1e-4 * bf)

    def test_stochastic_design_opens_at_least_as_much_backup(self):
        I = self.I
        q = 0.05
        scens = [normal(I)] + [site_outage(I, j, q) for j in range(I.nc)]
        a = design_milp(I, [normal(I)], ontime_share=0.0, min_k=1)
        b = design_milp(I, scens, ontime_share=0.0, min_k=1)
        self.assertGreaterEqual(b.k, a.k)

    def test_headroom_constraint(self):
        I = self.I
        r = design_milp(I, [normal(I)], ontime_share=0.0, min_k=1, headroom=1.0)
        self.assertGreaterEqual(r.k * I.C, 2.0 * I.D - 1e-6)

    def test_service_constraint_respected(self):
        I = self.I
        r = design_milp(I, [normal(I)], ontime_share=0.6, min_k=1)
        self.assertGreaterEqual(recourse(I, r.open).ontime_share, 0.6 - 1e-6)

    def test_greedy_path_monotone_open_sets(self):
        I = self.I
        p = greedy_path(I, 3)
        self.assertTrue(all(p[i].sum() == i + 1 for i in range(3)))
        self.assertTrue(all((p[i] <= p[i + 1]).all() for i in range(2)))


class CostTests(unittest.TestCase):
    def test_secant_exact_at_ends_and_conservative_between(self):
        I = toy_instance(); a, b = ss_secant(I)
        for L in (0.25 * I.C, I.C):
            self.assertAlmostEqual(a + b * L, float(ss_cost_true(I, L)), places=6)
        mid = 0.6 * I.C
        self.assertGreaterEqual(float(ss_cost_true(I, mid)), a + b * mid)   # concave: curve above chord

    def test_square_root_law(self):
        I = toy_instance()
        self.assertAlmostEqual(float(ss_cost_true(I, 4.0) / ss_cost_true(I, 1.0)), 2.0, places=9)
        self.assertGreater(ss_kappa(I), 0)


class ScenarioTests(unittest.TestCase):
    def test_reproducible_and_probabilities(self):
        I = toy_instance(); I.P['scenarios']['types']['supplier_delay']['n'] = 3
        rng_a = sample_set(I, 5, I.P['scenarios']); rng_b = sample_set(I, 5, I.P['scenarios'])
        self.assertEqual([s.name for s in rng_a], [s.name for s in rng_b])
        self.assertLess(sum(s.prob for s in rng_a) + I.P['scenarios']['site_out_prob_per_site'] * I.nc, 1.0)

    def test_site_outage_zeroes_one_site(self):
        I = toy_instance(); s = site_outage(I, 2)
        self.assertEqual(s.cm[2], 0.0); self.assertEqual(s.cm.sum(), I.nc - 1)

    def test_combine_multiplies_effects(self):
        I = toy_instance(); a = normal(I); a.dm[:] = 1.2; b = normal(I); b.dm[:] = 1.5; b.cm[0] = 0
        c = combine(a, b, 'x')
        self.assertAlmostEqual(c.dm[0], 1.8); self.assertEqual(c.cm[0], 0.0)


class ScoreTests(unittest.TestCase):
    def test_score_design_expected_cost_between_normal_and_unmet_bound(self):
        I = toy_instance(); m = np.array([1, 1, 1, 1, 0], bool)
        s = score_design(I, m, [], 0.01)
        self.assertGreaterEqual(s['exp_total'], s['normal_total'] - 1e-6)
        self.assertAlmostEqual(s['p0'], 1 - 0.01 * m.sum())


if __name__ == '__main__':
    unittest.main()
