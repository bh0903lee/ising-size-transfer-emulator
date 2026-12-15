"""I8: geometry/field consistency, folding, interface fit, clamp, profile runs, LEA helpers."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import inh  # noqa: E402
from h2hlib.kernels import ParamKernel  # noqa: E402
from h2hlib.sim import DEV, coarse  # noqa: E402


class TestGeometry(unittest.TestCase):
    def test_fields_consistent(self):
        geo = dict(name='g', L=16, T_lo=2.0, T_hi=2.6, clamp=True)
        TX = inh.column_T(geo); self.assertEqual(len(TX), 8)
        self.assertTrue(np.allclose(TX, TX[::-1]))                      # mirror symmetric
        self.assertLess(TX[0], TX[3])
        tc, tm, cc, cm = inh.fields(geo, 3)
        self.assertEqual(tuple(tc.shape), (3, 8, 8)); self.assertEqual(tm.shape, (16, 16))
        # micro map coarse-grained (block mean) equals the coarse map: same T on both micro columns of a coarse column
        self.assertTrue(np.allclose(tm.reshape(8, 2, 8, 2).mean((1, 3)), tc[0].cpu().numpy()))
        mm = torch.as_tensor(cm[0], dtype=torch.float32)[None]
        self.assertTrue(torch.equal(coarse(mm)[0] == 1, cc[0].cpu()))

    def test_fold(self):
        p = np.array([1., 2., 3., 4., 5., 6.]); self.assertTrue(np.allclose(inh.fold(p), [3.5, 3.5, 3.5]))

    def test_interface_fit(self):
        x = np.arange(16.); a = inh.tanh_prof(x, .8, 6.3, 1.7, .02) + np.random.RandomState(0).randn(16) * 1e-3
        f = inh.fit_interface(a); self.assertAlmostEqual(f['X0'], 6.3, places=1); self.assertAlmostEqual(f['W'], 1.7, places=1)

    def test_half_clamp_not_folded(self):
        p = np.arange(8.)
        self.assertTrue(np.allclose(inh.half(p, dict()), [3.5, 3.5, 3.5, 3.5]))
        self.assertTrue(np.allclose(inh.half(p, dict(clamp=True)), [1, 2, 3, 4]))   # wall column 0 excluded, no folding

    def test_interface_free(self):
        h = np.array([1., 1., .9, .5, .1, 0., 0.])
        f = inh.interface_free(h); self.assertAlmostEqual(f['X50'], 3.); self.assertAlmostEqual(f['W1090'], 2.)
        self.assertTrue(np.isnan(inh.interface_free(np.zeros(5))['X50']))
        # model-free metrics stay finite and sensible where tanh would be unconstrained (flat tail)
        e = inh.prof_errors(h, h); self.assertEqual(e['E_a'], 0.); self.assertEqual(e['dX50'], 0.)

    def test_xi_lea(self):
        geo = dict(name='g', L=48, T_lo=1.8, T_hi=2.8); a = np.r_[np.ones(6), np.zeros(12), np.ones(6)]
        s, sig = inh.lea_xi(a, geo, 2.27, 1., .5)
        self.assertTrue(np.all(sig > 0)); self.assertTrue(np.all(sig <= 24 / 4 + 1e-9))
        self.assertTrue(np.all((s >= -1e-9) & (s <= 1 + 1e-9)))
        self.assertGreater(s[5], s[6]); self.assertLess(s[5], 1.)          # smoothed, still monotone across the step
        self.assertAlmostEqual(inh.lea_xi(a, geo, 2.27, 1., 1e-6)[0][0], 1., places=3)   # xi0 -> 0: no smoothing

    def test_xi_second_moment_disordered(self):
        rs = np.random.RandomState(0)
        fr = torch.as_tensor(rs.randint(0, 5, (400, 12, 12, 12)), dtype=torch.int8)   # independent sites: xi ~ 0 (+ sampling noise)
        xi = inh.xi_second_moment(fr, 6, [3.0, 3.5], every=1); self.assertTrue(np.all(xi < 1.))

    def test_lea_oracle(self):
        hom = dict(Ts=np.array([2.0, 2.5]), mabs=np.array([[.8, .8], [.1, .1]]), m2=np.array([[.64, .64], [.04, .04]]))
        a, r = inh.oracle_lea(hom, np.array([2.0, 2.5, 2.0]))
        self.assertTrue(np.allclose(a, [.8, .1, .8])); self.assertTrue(np.allclose(r, [.8, .2, .8]))


class TestProfileRun(unittest.TestCase):
    def test_runs_and_clamp(self):
        geo = dict(name='g', L=16, T_lo=1.8, T_hi=3.0, clamp=True)
        t = inh.profile_run('truth', None, geo, 6, 5, 10, 'x')
        self.assertTrue(np.allclose(t['a'][:, 0], 1.)); self.assertEqual(t['a'].shape, (6, 8))
        k = ParamKernel(4).to(DEV)
        e = inh.profile_run('emu', k, geo, 6, 5, 10, 'x')
        self.assertTrue(np.allclose(e['a'][:, 0], 1.)); self.assertTrue(np.all(e['q'] >= e['a'] ** 2 - 1e-5))

    def test_cold_strip_orders(self):
        geo = dict(name='g', L=32, T_lo=1.5, T_hi=3.5)
        t = inh.profile_run('truth', None, geo, 8, 300, 300, 'y')
        h = inh.fold(t['a'].mean(0)); self.assertGreater(h[0], .8); self.assertLess(abs(h[-1]), .3)


if __name__ == '__main__':
    unittest.main()


class TestAuditAuditI8(unittest.TestCase):
    """A07 (half profiles + stationarity), A09 (sigma cap, envelope labelling), A10 (paired deltas, rank stability)."""

    def test_half_profiles_stored_and_transient_detected(self):
        from h2hlib.stationarity import profile_diagnostics
        geo = dict(name='g', L=16, T_lo=1.8, T_hi=3.0)
        st = inh.profile_run('truth', None, geo, 36, 300, 600, 'stat')
        for k in ('a_h1', 'a_h2', 'q_h1', 'q_h2'):
            self.assertEqual(st[k].shape, (36, 8))
        self.assertTrue(np.allclose(.5 * (st['a_h1'] + st['a_h2']), st['a'], atol=1e-5))
        tr = inh.profile_run('truth', None, dict(geo, T_lo=3.0, T_hi=3.5), 36, 0, 4, 'tran')   # ordered starts, hot, no burn
        self.assertEqual(profile_diagnostics(tr)['status'], 'nonstationary')
        self.assertNotEqual(profile_diagnostics(st)['status'], 'nonstationary')

    def test_sigma_cap_is_l_over_4(self):
        geo = dict(name='g', L=48, T_lo=2.2699, T_hi=2.2701)   # nearly flat at Tc: xi huge -> capped
        _, sig = inh.lea_xi(np.ones(24), geo, 2.27, 1., .5)
        self.assertAlmostEqual(float(sig.max()), 6.0)            # l/4 = 6 coarse columns at L48 (Audit A09)

    def test_score_geometry_paired_and_envelope(self):
        geo = dict(name='g', L=16, T_lo=1.8, T_hi=3.0)
        t = inh.profile_run('truth', None, geo, 36, 100, 200, 'tt')
        e = inh.profile_run('truth', None, geo, 36, 100, 200, 'ee')            # a 'perfect' kernel
        hom = dict(Ts=np.unique(np.round(inh.column_T(geo), 7)), mabs=np.full((4, 6), .5), m2=np.full((4, 6), .3))
        pts = dict(lea_fair=np.full(8, .5), lea_xi=np.full(8, .4), lea_selected=np.full(8, .5))
        summ, floor, deltas, rstab, pvc = inh.score_geometry(geo, t, dict(emu=e), pts, hom, 30, np.random.RandomState(0))
        self.assertAlmostEqual(pvc['lea_fair']['emu']['delta'], deltas['lea_fair']['E_a']['delta']); self.assertEqual(len(pvc['lea_fair']['emu']['ci95']), 2)
        self.assertIn('lea_envelope', summ)
        self.assertAlmostEqual(summ['lea_envelope']['E_a']['point'], min(summ['lea_fair']['E_a']['point'], summ['lea_xi']['E_a']['point']))
        self.assertGreater(deltas['lea_fair']['E_a']['delta'], 0); self.assertEqual(len(deltas['lea_fair']['E_a']['ci95']), 2)
        self.assertNotIn('lea_envelope', rstab); self.assertAlmostEqual(sum(rstab.values()), 1.); self.assertGreater(rstab['emu'], .5)

    def test_expected_sets(self):
        cfg = dict(geometries=[dict(name='a'), dict(name='b')], kernels=dict(emu={}), truth_modes=['site', 'bond'])
        self.assertIn('pred/lea_selected_b.npz', inh.expected_predictions(cfg))
        self.assertEqual(len(inh.expected_truth(cfg)), 6)
