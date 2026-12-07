import json
import unittest
import numpy as np
import scipy.sparse as sp
from netlab import pooling, dashboard
from netlab.model import recourse
from netlab.scenarios import named_suite, normal
from tests.toy import toy_instance


class PoolingTests(unittest.TestCase):
    def test_pooling_reduces_safety_stock_and_shared_swing_removes_the_benefit(self):
        I = toy_instance(n_cand=4)
        one = np.zeros((I.nz, I.nc)); one[:, 0] = I.d                       # all orders through one site
        four = np.zeros((I.nz, I.nc))
        for i in range(I.nz): four[i, i % 4] = I.d[i]                       # split over four sites
        kw = dict(weeks=600, n_sku=20, seed=1)
        a1, _ = pooling.mc_safety_stock(I, sp.csr_matrix(one), theta=0.0, **kw)
        a4, _ = pooling.mc_safety_stock(I, sp.csr_matrix(four), theta=0.0, **kw)
        self.assertGreater(a4, 1.3 * a1)          # more sites -> more safety stock in total (independent demand)
        b1, _ = pooling.mc_safety_stock(I, sp.csr_matrix(one), theta=0.3, **kw)
        b4, _ = pooling.mc_safety_stock(I, sp.csr_matrix(four), theta=0.3, **kw)
        self.assertLess(b4 / b1, a4 / a1)         # a shared swing is not pooled away, so the penalty for splitting shrinks


class SuiteTests(unittest.TestCase):
    def test_named_suite_runs_and_regional_outage_hurts(self):
        I = toy_instance(); m = np.ones(I.nc, bool)
        base = recourse(I, m)
        for sc in named_suite(I, m, np.ones(I.nc)):
            o = recourse(I, m, sc)
            self.assertLessEqual(o.fill, 1 + 1e-9)
        sc = [s for s in named_suite(I) if 'Gulf' in s.name][0]
        self.assertGreaterEqual(recourse(I, m, sc).var_cost, base.var_cost - 1e-6)

    def test_dashboard_pack_is_json_serialisable(self):
        I = toy_instance(); m = np.array([1, 1, 1, 0, 0], bool)
        d = dashboard._pack(I, m)
        json.dumps(d)
        self.assertIn('normal', d['scen']); self.assertEqual(len(d['scen']['normal']['assign']), I.nz)


if __name__ == '__main__':
    unittest.main()


class ScriptedTests(unittest.TestCase):
    def test_scripted_events_run_and_are_compound(self):
        from netlab.scenarios import scripted_events
        from netlab.data import build_instance
        raw = __import__('pathlib').Path(__file__).resolve().parent.parent / 'data' / 'raw' / 'cities15000.txt'
        if not raw.exists(): self.skipTest('raw data absent')
        I = build_instance(); m = np.zeros(I.nc, bool); m[:12] = True
        evs = scripted_events(I)
        self.assertEqual(len(evs), 7)
        for e in evs:
            self.assertLessEqual(recourse(I, m, e).fill, 1 + 1e-9)

    def test_pop_exponent_keeps_total_demand(self):
        import copy
        from netlab.data import build_instance, load_protocol
        raw = __import__('pathlib').Path(__file__).resolve().parent.parent / 'data' / 'raw' / 'cities15000.txt'
        if not raw.exists(): self.skipTest('raw data absent')
        P = load_protocol(); a = build_instance(P); P2 = copy.deepcopy(P); P2['data']['pop_exponent'] = 1.3
        b = build_instance(P2)
        self.assertAlmostEqual(a.D, b.D, delta=1e-6 * a.D)
        self.assertGreater(b.d.max() / b.D, a.d.max() / a.D)
