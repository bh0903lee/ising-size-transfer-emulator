"""I9: protocol discretisation / time mapping (A01), loop areas, periodic stationarity (A02, incl. the Audit
counterexample), relaxational baseline, per-time FSS extrapolation."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import proto  # noqa: E402
from h2hlib.contract import Contract  # noqa: E402
from h2hlib.sim import TAU  # noqa: E402

SMOKE_CONTRACT = HERE.parent / 'headtohead' / 'smoke' / 'contract'
HYST = dict(name='h', kind='periodic', T_mid=2.27, amp=.25, period=200, n_periods=8, rec_every=2)
PC = dict(delta_phase=.10)   # tests keep the old tolerance explicitly; the smoke/main configs use .15 (power-based)


class Recorder(torch.nn.Module):
    """Dummy kernel: returns its input frame unchanged and records the temperature it was given."""
    hist = 1

    def __init__(s):
        super().__init__(); s.seen = []

    def step(s, ys, T, g):
        s.seen.append(float(T[0])); return ys[:, 0]


def synth(p, curve_m2, curve_e, B=60, noise=.02, seed=0):
    """Per-chain synthetic records whose chain means follow the given curves."""
    rs = np.random.RandomState(seed); n = len(curve_m2)
    m2 = np.clip(curve_m2[:, None] * (1 + noise * rs.randn(n, B)), 1e-6, None)
    return np.sqrt(m2) * np.where(rs.rand(n, B) < .5, -1, 1), curve_e[:, None] + noise * .1 * rs.randn(n, B)


class TestA01Timing(unittest.TestCase):
    def test_linear_block_temperatures_and_records(self):
        p = dict(name='r', kind='linear', T_start=3.0, T_end=2.0, ramp_sweeps=20, hold_sweeps=4, rec_every=3)
        Tk, rec, ts = proto.schedule(p)
        self.assertEqual(len(Tk), 12); self.assertAlmostEqual(Tk[0], 3.0 - 1.0 * (1 / 20)); self.assertAlmostEqual(Tk[-1], 2.0)
        self.assertEqual(rec.tolist(), [2, 5, 8, 11]); self.assertEqual(ts.tolist(), [6, 12, 18, 24])

    def test_kernel_time_mapping_and_applied_T_pairing(self):
        p = dict(name='r', kind='pulse', T_base=2.5, T_pulse=3.5, s_on=4, width=4, total_sweeps=12)
        k = Recorder(); r = proto.run_protocol('emu', k, 8, p, 2, 3, 'x')
        self.assertEqual(k.seen, [2.5] * 3 + [2.5, 2.5, 3.5, 3.5, 2.5, 2.5])   # burn at declared T_0 = T_k[0], then T_k
        self.assertEqual(r['T'].tolist(), [2.5, 2.5, 3.5, 3.5, 2.5, 2.5])       # recorded state paired with APPLIED T
        self.assertNotIn('T_obs', r)

    def test_audit_zero_lag_control_has_zero_area(self):
        Tk, rec, ts = proto.schedule(HYST); T = Tk[rec]
        for a, b in ((0., 1.), (.3, -2.)):
            self.assertLess(max(proto.cycle_areas(ts, T, a + b * T, HYST)), 1e-12)
        endpoint = proto.T_of_s(HYST, ts)    # the old (wrong) pairing reproduces the Audit 0.00615
        self.assertAlmostEqual(proto.cycle_areas(ts, endpoint, T, HYST)[0], 0.00615127, places=6)

    def test_known_phase_lag(self):
        p = dict(HYST, rec_every=1); Tk, rec, ts = proto.schedule(p); s = TAU * rec + TAU / 2; w = 2 * math.pi / p['period']
        for phi in (.2, .7):
            y = .5 * np.sin(w * s - phi); A = proto.cycle_areas(ts, Tk[rec], y, p)
            N = p['period'] // TAU; exact = N / 2 * p['amp'] * .5 * math.sin(phi) * math.sin(2 * math.pi / N)   # polygon of N vertices
            self.assertTrue(np.allclose(A, exact, rtol=1e-9)); self.assertAlmostEqual(A[0], math.pi * p['amp'] * .5 * math.sin(phi), delta=.002)

    def test_cycle_alignment_and_record_interval(self):
        res = {}
        for re in (1, 2, 5):
            p = dict(HYST, rec_every=re); Tk, rec, ts = proto.schedule(p); s = TAU * rec + TAU / 2
            A = proto.cycle_areas(ts, Tk[rec], .5 * np.sin(2 * math.pi * s / p['period'] - .5), p)
            self.assertEqual(len(A), p['n_periods']); self.assertTrue(np.allclose(A, A[0]))   # every cycle same phases
            res[re] = A[0]
            cyc = proto.cycle_of(ts, p); self.assertEqual(np.bincount(cyc).tolist(), [p['period'] // (TAU * re)] * p['n_periods'])
        self.assertAlmostEqual(res[1], res[2], delta=.003); self.assertAlmostEqual(res[1], res[5], delta=.01)
        with self.assertRaises(ValueError):
            proto.schedule(dict(HYST, rec_every=3))      # 200 not a multiple of 2*3: cycles would not align

    def test_micro_follows_protocol(self):
        p = dict(name='r', kind='linear', T_start=3.0, T_end=1.0, ramp_sweeps=40, hold_sweeps=200)
        r = proto.run_protocol('truth', None, 16, p, 16, 20, 'x')
        self.assertLess(np.mean(r['m'][0] ** 2), .2); self.assertGreater(np.mean(r['m'][-1] ** 2), .5)


class TestA02PeriodicStationarity(unittest.TestCase):
    def curves(self, amp_per_cycle, phase_shift=None):
        Tk, rec, ts = proto.schedule(HYST); s = TAU * rec + TAU / 2; cyc = proto.cycle_of(ts, HYST); w = 2 * math.pi / HYST['period']
        ph = np.zeros(len(ts)) if phase_shift is None else np.asarray(phase_shift)[cyc]
        a = np.asarray(amp_per_cycle)[cyc]
        m2 = .3 + a * np.sin(w * s - .6 - ph); e = -1 + .5 * a * np.sin(w * s - .4 - ph)
        return ts, Tk[rec], m2, e

    def test_audit_counterexample_monotone_drift_large_se_rejected(self):
        """Audit: areas 0.1..0.4 with SE 0.1 were accepted. Same drift with very noisy chains must now be REJECTED."""
        ts, T, m2, e = self.curves(np.linspace(.05, .2, 8))
        m, ec = synth(HYST, m2, e, B=30, noise=.6)
        r = proto.periodic_test(ts, T, m, ec, HYST, list(range(8)), PC)
        self.assertFalse(r['passed'])

    def test_exact_stationary_passes_and_selection(self):
        ts, T, m2, e = self.curves(np.full(8, .1)); m, ec = synth(HYST, m2, e, B=90, noise=.01)
        self.assertTrue(proto.periodic_test(ts, T, m, ec, HYST, list(range(8)), PC)['passed'])
        ts, T, m2, e = self.curves(np.r_[.2, .15, np.full(6, .1)]); m, ec = synth(HYST, m2, e, B=90, noise=.01)
        W, tried = proto.select_window(ts, T, m, ec, HYST, PC); self.assertEqual(W, list(range(2, 8)))

    def null_chains(self, B, noise, seed, shift=0.):
        """Per-chain records of an exactly periodic state (same curve every cycle) plus iid noise; `shift` adds a
        constant to the second-half cycles' m2 (known theta = shift^2)."""
        ts, T, m2, e = self.curves(np.full(8, .1)); rs = np.random.RandomState(seed); cyc = proto.cycle_of(ts, HYST)
        m2c = m2[:, None] + noise * rs.randn(len(ts), B) + shift * (cyc[:, None] >= 4)
        ec = e[:, None] + noise * .2 * rs.randn(len(ts), B)
        return ts, T, m2c, ec

    def test_phase_u_unbiased_and_calibrated(self):
        """Round-3 N1 regression: on exactly stationary nulls the U-statistic is unbiased (mean ~ 0, unlike the old
        'subtract once then bootstrap' form) and the phase check's pass rate rises with the chain count; under a known
        alternative the jackknife interval covers theta ~95%."""
        W = list(range(8)); Us, olds = [], []
        for r in range(40):
            ts, T, m2c, ec = self.null_chains(40, .3, r)
            u = proto.phase_u(ts, m2c.mean(1), m2c, HYST, W); Us.append(u['U'] / u['se'])
            raw = proto.phase_u(ts, m2c.mean(1), None, HYST, W); olds.append(raw['U'])
        self.assertLess(abs(np.mean(Us)), .5)                    # standardised U centred at 0
        self.assertGreater(np.mean(olds), 0)                       # the raw mean square is biased upward
        rate = {}
        for B in (40, 320, 1280):
            ok = []
            for r in range(30):
                ts, T, m2c, ec = self.null_chains(B, .3, 100 + r)
                u = proto.phase_u(ts, m2c.mean(1), m2c, HYST, W)
                ok.append(u['U'] + 1.96 * u['se'] <= (.10 * u['scale']) ** 2)
            rate[B] = np.mean(ok)
        self.assertLessEqual(rate[40], .1); self.assertLessEqual(rate[320], rate[1280]); self.assertGreaterEqual(rate[1280], .9)
        cover = []
        for r in range(60):
            ts, T, m2c, ec = self.null_chains(60, .3, 300 + r, shift=.04)
            u = proto.phase_u(ts, m2c.mean(1), m2c, HYST, W); th = .04 ** 2   # every phase shifted by .04
            cover.append(u['U'] - 1.96 * u['se'] <= th <= u['U'] + 1.96 * u['se'])
        self.assertGreater(np.mean(cover), .85)

    def test_delta_phase_required(self):
        ts, T, m2, e = self.curves(np.full(8, .1)); m, ec = synth(HYST, m2, e, B=30)
        with self.assertRaises(ValueError):
            proto.periodic_test(ts, T, m, ec, HYST, list(range(8)))
        with self.assertRaises(ValueError):
            proto.select_window(ts, T, m, ec, HYST)

    def test_two_cycles_rejected_small_area_floor(self):
        ts, T, m2, e = self.curves(np.full(8, .1)); m, ec = synth(HYST, m2, e, B=90, noise=.01)
        self.assertFalse(proto.periodic_test(ts, T, m, ec, HYST, [6, 7], PC)['passed'])
        ts, T, m2, e = self.curves(np.full(8, 1e-4)); m, ec = synth(HYST, m2, e, B=90, noise=.01)   # near-zero area
        r = proto.periodic_test(ts, T, m, ec, HYST, list(range(8)), PC)
        self.assertTrue(r['checks']['slope_m'] and r['checks']['half_change_m'])                 # floor prevents blow-up

    def test_same_area_but_phase_curve_changes_rejected(self):
        # m2 lag .6 -> pi - .6 after 4 cycles: sin(lag) and hence the m2 loop AREA are unchanged, the curve is not
        ts, T, m2, e = self.curves(np.full(8, .1), phase_shift=np.r_[np.zeros(4), np.full(4, math.pi - 1.2)])
        A = proto.cycle_areas(ts, T, m2, HYST); self.assertTrue(np.allclose(A, A[0], rtol=1e-9))
        r = proto.periodic_test(ts, T, None, None, HYST, list(range(8)), PC, point=(m2, e))
        self.assertTrue(r['checks']['slope_m'] and r['checks']['half_change_m'])
        self.assertFalse(r['checks']['phase_change_m']); self.assertFalse(r['passed'])

    def test_method_only_nonstationary_flagged(self):
        ts, T, m2, e = self.curves(np.full(8, .1)); mt, et = synth(HYST, m2, e, B=90, noise=.01, seed=1)
        _, _, m2d, ed = self.curves(np.linspace(.05, .2, 8)); md, edd = synth(HYST, m2d, ed, B=90, noise=.01, seed=2)
        truth = dict(t=ts, T=T, m=mt, ec=et); pilot = dict(truth, m=synth(HYST, m2, e, B=90, noise=.01, seed=3)[0])
        K = dict(good=dict(m=synth(HYST, m2, e, B=90, noise=.01, seed=4)[0], ec=et), drifting=dict(m=md, ec=edd))
        Q = dict(relax=dict(m2=m2, ec=e))
        r = proto.cycles_report(HYST, truth, pilot, K, Q, np.random.RandomState(0), 50, PC)
        self.assertIsNotNone(r['pilot_window']); self.assertTrue(r['truth_test']['passed'])
        self.assertIn('rel_A_m', r['methods']['good']); self.assertEqual(len(r['methods']['good']['rel_A_m_ci95']), 2)
        lo, hi = r['methods']['good']['dA_m_ci95']; self.assertLess(lo, 0); self.assertGreater(hi, 0)      # signed, covers 0
        self.assertNotIn('rel_A_m', r['methods']['drifting']); self.assertIn('transient', r['methods']['drifting']['status'])

    def test_N5_primary_paired_signed(self):
        """Round-3 N5: the prespecified primary (|rel_a| - |rel_b|, same truth resample) is signed and can exclude 0."""
        ts, T, m2, e = self.curves(np.full(8, .1)); mt, et = synth(HYST, m2, e, B=150, noise=.01, seed=1)
        truth = dict(t=ts, T=T, m=mt, ec=et); pilot = dict(truth, m=synth(HYST, m2, e, B=150, noise=.01, seed=3)[0])
        _, _, m2w, ew = self.curves(np.full(8, .14))                                       # 40% too large loop
        K = dict(emu=dict(m=synth(HYST, m2, e, B=150, noise=.01, seed=4)[0], ec=et)); Q = dict(fss_t=dict(m2=m2w, ec=ew), relax=dict(m2=m2w, ec=ew))
        pr = dict(protocol='h', L=48, metric='A_m_rel', pair=['emu', 'fss_t'])
        r = proto.cycles_report(HYST, truth, pilot, K, Q, np.random.RandomState(0), 100, PC, pr)
        self.assertIn('ci95', r['primary']); self.assertLess(r['primary']['point'], 0); self.assertLess(r['primary']['ci95'][1], 0)
        r2 = proto.cycles_report(HYST, truth, pilot, dict(emu=dict(m=mt[:, ::-1], ec=et)), dict(relax=Q['relax']), np.random.RandomState(0), 20, PC, pr)
        self.assertIn('not available', r2['primary']['status'])

    def test_prespecified_window_start(self):
        """Protocol 'window_start': W = window_start..n-1 without selection; pilot test recorded; a truth that is
        stationary only on that window is compared, while the earliest-suffix rule would differ."""
        amp = np.r_[np.linspace(.2, .1, 3), np.full(5, .1)]
        ts, T, m2, e = self.curves(amp); mt, et = synth(HYST, m2, e, B=150, noise=.01, seed=1)
        truth = dict(t=ts, T=T, m=mt, ec=et); pilot = dict(truth, m=synth(HYST, m2, e, B=150, noise=.01, seed=3)[0])
        K = dict(emu=dict(m=synth(HYST, m2, e, B=150, noise=.01, seed=4)[0], ec=et)); Q = dict(relax=dict(m2=m2, ec=e))
        r = proto.cycles_report(dict(HYST, window_start=3), truth, pilot, K, Q, np.random.RandomState(0), 50, PC)
        self.assertEqual(r['pilot_window'], [3, 4, 5, 6, 7]); self.assertEqual(len(r['pilot_tried']), 1)
        self.assertIn('prespecified', r['pilot_tried'][0]['rule']); self.assertTrue(r['truth_test']['passed'])
        self.assertIn('rel_A_m', r['methods']['emu'])
        for bad in (8, 9, -1):   # out of range -> clear ValueError (round-6 memo b), not an IndexError
            with self.assertRaisesRegex(ValueError, 'window_start'):
                proto.cycles_report(dict(HYST, window_start=bad), truth, pilot, K, Q, np.random.RandomState(0), 5, PC)

    def test_primary_distribution_over_units(self):
        """User decision (c): the primary statistic per replication unit, paired on the same truth resamples; the unit
        equal to the headline method reproduces the primary exactly; a non-stationary unit stays in the denominator."""
        ts, T, m2, e = self.curves(np.full(8, .1)); mt, et = synth(HYST, m2, e, B=150, noise=.01, seed=1)
        truth = dict(t=ts, T=T, m=mt, ec=et); pilot = dict(truth, m=synth(HYST, m2, e, B=150, noise=.01, seed=3)[0])
        _, _, m2w, ew = self.curves(np.full(8, .14))
        K = dict(emu=dict(m=synth(HYST, m2, e, B=150, noise=.01, seed=4)[0], ec=et), emu_s2=dict(m=synth(HYST, m2, e, B=150, noise=.01, seed=5)[0], ec=et),
                 emu_s3=dict(zip(('m', 'ec'), synth(HYST, *self.curves(np.linspace(.05, .2, 8))[2:], B=150, noise=.01, seed=6))))   # drifting
        Q = dict(fss_t=dict(m2=m2w, ec=ew), relax=dict(m2=m2w, ec=ew))
        pr = dict(protocol='h', L=48, metric='A_m_rel', pair=['emu', 'fss_t'])
        r = proto.cycles_report(HYST, truth, pilot, K, Q, np.random.RandomState(0), 100, PC, pr, replication=['emu', 'emu_s2', 'emu_s3'])
        d = r['primary_distribution']; self.assertEqual(d['n_units'], 3); self.assertEqual(d['n_available'], 2)
        u = {x['method']: x for x in d['units']}
        self.assertAlmostEqual(u['emu']['delta'], r['primary']['point']); self.assertEqual(u['emu']['ci95'], r['primary']['ci95'])
        self.assertLess(u['emu_s2']['ci95'][1], 0); self.assertIsNone(u['emu_s3']['delta']); self.assertEqual(d['frac_unit_better'], 1.)
        r0 = proto.cycles_report(HYST, truth, pilot, K, Q, np.random.RandomState(0), 100, PC, pr)
        self.assertNotIn('primary_distribution', r0); self.assertEqual(r0['primary']['point'], r['primary']['point'])


class TestBaselines(unittest.TestCase):
    def test_relax_exponential(self):
        p = dict(name='c', kind='linear', T_start=2.5, T_end=2.5, ramp_sweeps=40)

        class Eq:
            def __init__(s): s.calls = iter([.5] + [.1] * 1000)
            def m2(s, t): return next(s.calls)
            def fallback(s, t): return False
        r = proto.relax_predict(p, 32, Eq(), lambda t, L: 10., lambda t: -1.)
        k = np.arange(1, 21); self.assertTrue(np.allclose(r['m2'], .1 + .4 * np.exp(-TAU * k / 10.)))
        self.assertEqual(r['fallback_fraction'], 0.)

    def test_relax_quasi_static_energy_zero_area_if_linear(self):
        Tk, rec, ts = proto.schedule(HYST)

        class Eq:
            def m2(s, t): return .3
            def fallback(s, t): return False
        r = proto.relax_predict(HYST, 32, Eq(), lambda t, L: 1., lambda t: -2 + .5 * t)
        self.assertLess(max(proto.cycle_areas(r['t'], r['T'], r['ec'], HYST)), 1e-12)

    def test_error_split(self):
        p = dict(kind='linear'); T = np.array([3., 2.5, 2.0, 1.8]); t = np.ones(4)
        e = proto.errors(p, T, np.array([1., 1., np.e, np.e]), np.zeros(4), t, np.zeros(4), 2.27)
        self.assertAlmostEqual(e['E_m2_dis'], 0.); self.assertAlmostEqual(e['E_m2_ord'], 1.); self.assertAlmostEqual(e['E_m2'], .5)

    def test_fss_t_power_law(self):
        small = {}
        for L in (8, 16, 24):
            small[L] = dict(m=np.sqrt(2. * L ** -.25)[None, None].repeat(5, 0).repeat(3, 1), ec=np.full((5, 3), -1. + 2. / L ** 2))
        r = proto.fss_t_predict(small, 128)
        self.assertTrue(np.allclose(r['m2'], 2 * 128 ** -.25)); self.assertTrue(np.allclose(r['ec'], -1 + 2 / 128 ** 2))

    @unittest.skipUnless((SMOKE_CONTRACT / 'contract.json').exists(), 'I5 smoke contract (headtohead smoke output) not released')
    def test_tau_fit_on_contract(self):
        C = Contract(SMOKE_CONTRACT); tau, info = proto.fit_tau(C, 2.269, 1.0)
        self.assertTrue(1.5 <= info['z'] <= 2.8); self.assertIn('n_skipped_not_closed', info)
        self.assertGreater(tau(2.269, 64), tau(2.269, 16)); self.assertGreater(tau(3.5, 64), 0)

    def test_expected_sets(self):
        cfg = dict(kernels=dict(emu={}), eval=dict(sizes=[32, 48]), protocols=[dict(HYST), dict(name='s', kind='linear', sizes=[32])])
        self.assertIn('pred/fss_t_s_L32.npz', proto.expected_predictions(cfg)); self.assertNotIn('pred/emu_s_L48.npz', proto.expected_predictions(cfg))
        self.assertIn('truth/pilot_h_L48.npz', proto.expected_truth(cfg))


if __name__ == '__main__':
    unittest.main()


class TestN4QuasiStaticArea(unittest.TestCase):
    def test_smooth_single_valued_response_has_zero_area_piecewise_does_not(self):
        """Round-3 N4: the residual quasi-static area is interpolation discretisation (piecewise interpolant), not dynamics."""
        Tk, rec, ts = proto.schedule(HYST); T = Tk[rec]
        for f in (lambda t: np.tanh(3 * (t - 2.27)), lambda t: (t - 2.27) ** 2, lambda t: np.sin(5 * t)):
            self.assertLess(max(proto.cycle_areas(ts, T, f(T), HYST)), 1e-11)
        grid = np.linspace(1.6, 3.6, 21); vals = np.tanh(3 * (grid - 2.27))
        self.assertGreater(max(proto.cycle_areas(ts, T, np.interp(T, grid, vals), HYST)), 1e-6)
