"""GP-FSS input schema / prefilter / support helpers, M4 recovery, EqCurve continuity, lock create/verify incl. the
verifier's tampering cases (v4_lock_tamper.py), scorer sanity (per-size grids, stratification, floors, NaN rates)."""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h2hlib import dynscale, fssw, lock, score  # noqa: E402
from h2hlib.eqcurve import EqCurve  # noqa: E402
from h2hlib.stats import U4, crossing, split_rhat, tau_int  # noqa: E402


class TestFSSW(unittest.TestCase):
    def test_tsm_roundtrip(self):
        rs = np.random.RandomState(0); Tf = np.linspace(2.2, 2.34, 6); cells = {}
        for L in (8, 16, 24):
            m2 = rs.uniform(.1, .5, (6, 24)); cells[('fine', L)] = dict(T=Tf, m2c=m2, m4c=m2 ** 2 * 1.2,
                                                                      rhat_m2=np.ones(6), ess_m2=np.full(6, 500.))
        with tempfile.TemporaryDirectory() as d:
            p = fssw.write_tsm(Path(d) / 'tsm_X.npz', cells, Tf)
            groups = fssw.import_fss().load_small(p)
            self.assertEqual(sorted(g['L'] for g in groups), [8, 16, 24])
            with self.assertRaises(ValueError):
                fssw.write_tsm(Path(d) / 'bad.npz', cells, Tf)
            with self.assertRaises(ValueError):
                fssw.write_tsm(Path(d) / 'tsm_Y.npz', {('fine', 32): cells[('fine', 8)]}, Tf)

    def test_prefilter_mirrors_gate(self):
        Tf = np.linspace(2.2, 2.34, 6); Tw = np.array([1.6, 2.1, 2.2, 2.3, 2.4, 3.0])
        good = dict(T=Tf, rhat_m2=np.ones(6), ess_m2=np.full(6, 500.))
        bad_mix = dict(T=Tw, rhat_m2=np.array([1, 1.2, 1.2, 1.2, 1, 1.]), ess_m2=np.full(6, 500.))  # only 1 passes in window
        kept, dropped = fssw.prefilter({('fine', 8): good, ('wide', 16): bad_mix}, Tf, .08)
        self.assertIn(('fine', 8), kept); self.assertEqual(dropped[0]['group'], 'wide_L16'); self.assertEqual(dropped[0]['n_pass'], 1)
        kept, _ = fssw.prefilter({('wide', 16): dict(bad_mix, rhat_m2=np.ones(6))}, Tf, .08)
        self.assertIn(('wide', 16), kept)   # 2.1, 2.2, 2.3, 2.4 inside the window once mixing passes

    def test_table_support_pick(self):
        res = dict(predictions=[dict(L=64., T=t, status='ok', U4=.6, logm2=-2.) for t in (2.25, 2.26, 2.27, 2.28)]
                   + [dict(L=64., T=2.3, status='abstain')])
        tab = fssw.table(res); v = fssw.lookup(tab, 64, [2.27, 2.3], 'm2')
        self.assertAlmostEqual(v[0], np.exp(-2.)); self.assertTrue(np.isnan(v[1]))
        ok = fssw.ok_temperatures(tab, 64); self.assertEqual(ok.tolist(), [2.25, 2.26, 2.27, 2.28])
        self.assertEqual(fssw.pick_inside(ok, 2), [2.25, 2.28]); self.assertEqual(len(fssw.pick_inside(ok, 9)), 4)


class FakeContract:
    sizes = [8, 16, 24]

    def eq_cells(self, tag, L):
        T = np.linspace(1.6, 3.6, 21) if tag == 'wide' else np.linspace(2.2, 2.34, 8)
        m2 = np.where(T < 2.27, .8 - .1 * (T - 1.6), .3 * np.exp(-(T - 2.27) * 3))[:, None] * np.ones((1, 12))
        return dict(T=T, m2c=m2, mabsc=np.sqrt(m2) * .95)


class TestEqCurve(unittest.TestCase):
    def test_continuous_at_support_edges(self):
        tab = {(64, round(t, 7)): dict(m2=.5 * np.exp(-(t - 2.2) * 4)) for t in np.round(np.linspace(2.2, 2.34, 15), 6)}
        e = EqCurve(FakeContract(), tab, 64)
        for edge in (e.T_lo, e.T_hi):
            self.assertAlmostEqual(e.m2(edge - 1e-9), e.m2(edge + 1e-9), places=6)
        self.assertAlmostEqual(e.a(e.T_lo - 1e-9), e.a(e.T_lo + 1e-9), places=3)
        self.assertTrue(e.fallback(3.0)); self.assertFalse(e.fallback(2.27))
        Ts = np.linspace(1.8, 2.9, 400); a = np.array([e.a(t) for t in Ts])
        self.assertLess(np.max(np.abs(np.diff(a))), .02)   # no step


class TestM4(unittest.TestCase):
    def test_recovers_synthetic(self):
        F = dynscale.fits(); th = [.25, 2.15, 1., -.5, np.log(2.), .3, 1.]
        t = np.unique(np.round(2 * np.logspace(0, 3.3, 20) / 2) * 2); rs = np.random.RandomState(1); cur = {}
        for L in (8, 16, 24):
            lm = F.m4q1_logm2(th, t, np.full(len(t), float(L)), 1.)
            cur[L] = np.sqrt(np.exp(lm))[:, None] * rs.randn(len(t), 4000)
        res = dynscale.fit(t, cur, 1.)
        self.assertFalse(res.get('failed', False))
        pred = dynscale.predict(res, 64, t); true = F.m4q1_logm2(th, t, np.full(len(t), 64.), 1.)
        self.assertLess(np.mean(np.abs(pred - true)), .15)


class TestLock(unittest.TestCase):
    """The six manipulations of verification/h2h_inh_proto/v4_lock_tamper.py must now all be caught."""

    def setUp(self):
        self.td = Path(tempfile.mkdtemp()); self.base = self.td / 'run'; self.glob_ledger = self.td / 'GLOBAL_LEDGER.txt'
        (self.base / 'pred').mkdir(parents=True); (self.base / 'pred' / 'p.npz').write_bytes(b'prediction')
        (self.base / 'cfg.json').write_text(json.dumps(dict(methods=['emu', 'gpfss'], score_ref='emu')))
        (self.base / 'code.py').write_text('x = 1\n')

    def tearDown(self):
        shutil.rmtree(self.td)

    def mk(self):
        return lock.create(self.base / 'LOCK.json', self.base, ['pred/**'], [str(self.base / 'code.py')], str(self.base / 'cfg.json'),
                           ['truth/**'], task_ledger=self.glob_ledger)

    def truth(self, sha=None):
        (self.base / 'truth').mkdir(exist_ok=True)
        np.savez(self.base / 'truth' / 't.npz', x=np.ones(2), lock_sha=sha or lock.current_sha(self.base / 'LOCK.json'))

    def v(self):
        return lock.verify(self.base / 'LOCK.json', self.base)

    def test_1_baseline_ok(self):
        self.mk(); time.sleep(.05); self.truth(); self.assertTrue(self.v()['ok'])

    def test_2_config_changed(self):
        self.mk(); time.sleep(.05); self.truth()
        (self.base / 'cfg.json').write_text(json.dumps(dict(methods=['emu'], score_ref='emu')))
        with self.assertWarns(UserWarning):   # config hash pin: reported with a warning, not fatal
            v = self.v()
        self.assertTrue(v['ok']); self.assertTrue(v['config_changed'])

    def test_3_pregenerated_truth_copied(self):
        self.mk(); time.sleep(.05)
        (self.base / 'truth').mkdir(); np.savez(self.base / 'truth' / 't.npz', x=np.ones(2), lock_sha='0' * 64)   # made elsewhere
        v = self.v(); self.assertFalse(v['ok']); self.assertTrue(v['truth_without_lock_sha'])

    def test_3b_old_mtime(self):
        self.mk(); time.sleep(.05); self.truth(); old = time.time() - 3600
        os.utime(self.base / 'truth' / 't.npz', (old, old)); self.assertFalse(self.v()['ok'])

    def test_4_relock(self):
        self.mk(); os.remove(self.base / 'LOCK.json')
        with self.assertRaises(RuntimeError):          # creation refuses: ledger already has this lock path
            self.mk()
        # forced re-creation by hand (bypassing create) is detected by verify through the ledgers
        rec = dict(schema='h2h_lock_v2', created_utc='x', created_epoch=time.time(), pred_globs=['pred/**'],
                   predictions={'pred/p.npz': lock.sha256(self.base / 'pred' / 'p.npz')}, code={}, config={},
                   truth_globs=['truth/**'], ledgers=[str(self.base / 'LOCK_LEDGER.txt'), str(self.glob_ledger)])
        (self.base / 'LOCK.json').write_text(json.dumps(rec)); time.sleep(.05); self.truth()
        v = self.v(); self.assertFalse(v['ok']); self.assertTrue(v['ledger_problems'])

    def test_5_code_drift(self):
        self.mk(); time.sleep(.05); self.truth(); (self.base / 'code.py').write_text('x = 2\n')
        with self.assertWarns(UserWarning):   # code hash pin: reported with a warning, not fatal
            v = self.v()
        self.assertTrue(v['ok']); self.assertTrue(v['code_changed'])

    def test_6_unlocked_prediction(self):
        self.mk(); time.sleep(.05); self.truth(); (self.base / 'pred' / 'late_method.npz').write_bytes(b'late')
        v = self.v(); self.assertFalse(v['ok']); self.assertEqual(v['unlocked_predictions'], ['pred/late_method.npz'])

    def test_changed_prediction_and_locked_reader(self):
        self.mk(); time.sleep(.05); self.truth()
        P = lock.Locked(self.base / 'LOCK.json', self.base)
        self.assertEqual(P.path('pred/p.npz'), self.base / 'pred' / 'p.npz')
        with self.assertRaises(PermissionError):
            P.path('pred/other.npz')
        (self.base / 'pred' / 'p.npz').write_bytes(b'tuned')
        self.assertFalse(self.v()['ok'])
        with self.assertRaises(RuntimeError):
            P.path('pred/p.npz')

    def test_refuse_truth_before_lock_and_names(self):
        (self.base / 'truth').mkdir(); (self.base / 'truth' / 'early.npz').write_bytes(b'x')
        with self.assertRaises(RuntimeError):
            self.mk()
        for bad in ('truth', 'truth2', 'hom_x', 'gpfss', 'relax'):
            with self.assertRaises(ValueError):
                lock.check_method_names([bad])
        lock.check_method_names(['emu', 'm3c4'])


class TestScore(unittest.TestCase):
    def _fake(self, rs, nT, C, scale=1.):
        m2 = np.abs(rs.uniform(.05, .3, (nT, 1)) * scale * (1 + .05 * rs.randn(nT, C)))
        return dict(m2=m2, m4=m2 ** 2 * 1.3, mabs=np.sqrt(m2) * .9)

    def test_identity_support_coverage_crossing(self):
        rs = np.random.RandomState(0)
        Ts = {16: [2.2, 2.27, 2.35], 32: [2.2, 2.25, 2.27, 2.35]}
        tr = {16: self._fake(rs, 3, 42), 32: self._fake(rs, 4, 42)}
        pt = {L: dict(U4=U4(tr[L]['m2'], tr[L]['m4']), m2=tr[L]['m2'].mean(1)) for L in tr}
        pt[32]['m2'] = pt[32]['m2'].copy(); pt[32]['m2'][0] = np.nan
        prom = {'gpfss': {16: np.ones(3, bool), 32: np.array([False, True, True, True])}}   # cell 0 outside support
        r = score.score_eq(Ts, tr, dict(emu=tr, gpfss=pt), {(16, 32): [2.2, 2.27, 2.35]}, focus=2.27, nb=50, promised=prom,
                           broad=[2.2, 2.35])
        s = r['summary']
        self.assertAlmostEqual(s['emu']['E_m2_L16']['point'], 0.); self.assertAlmostEqual(s['gpfss']['E_U4_L32']['point'], 0.)
        self.assertEqual(s['gpfss']['coverage']['L32'], 1.); self.assertEqual(s['gpfss']['promised_cells']['L32'], 3)
        self.assertEqual(s['emu']['n_cells_L32']['point'], 4)                 # emu keeps its whole grid
        self.assertIn('E_m2_broad_L32', s['emu']); self.assertNotIn('E_m2_broad_L32', s['gpfss'])
        self.assertIn('nan_rate', s['emu']['dTx_16_32']); self.assertTrue(r['stratified'])
        self.assertEqual(r['deltas_vs_ref']['gpfss']['E_m2_L32']['n_cells'], 3)
        f = r['noise_floor']['gpfss']['L16']['E_m2']; self.assertAlmostEqual(f['rollout'], f['half_split'] / np.sqrt(2))
        self.assertAlmostEqual(f['point'], f['half_split'] / 2); self.assertEqual(f['applies'], 'point')
        json.dumps(r, default=str)
        with self.assertRaises(ValueError):
            score.score_eq(Ts, tr, dict(emu=tr), {(16, 32): [2.3]}, nb=2)

    def test_stratified_resample(self):
        rs = np.random.RandomState(0); idx = score.strat_resample(rs, 12)
        self.assertTrue(np.all(idx % 3 == np.arange(12) % 3))
        a, b = score.strat_halves(rs, 12); self.assertEqual(len(set(a) & set(b)), 0)
        self.assertEqual(sorted(np.r_[a, b] % 3), sorted(np.arange(12) % 3))

    def test_quench_identity(self):
        rs = np.random.RandomState(1); m = {64: rs.randn(5, 30)}
        r = score.score_quench(m, dict(emu=m, m4={64: np.log((m[64] ** 2).mean(1))}), nb=20)
        self.assertAlmostEqual(r['summary']['emu']['Eq_L64']['point'], 0.); self.assertAlmostEqual(r['summary']['m4']['Eq_L64']['point'], 0.)
        self.assertAlmostEqual(r['noise_floor']['L64']['point'], r['noise_floor']['L64']['half_split'] / 2)

    def test_floor_scaling_is_sqrt_n(self):
        """The 1/sqrt(n) scaling the floor conversion relies on: half-split vs quarter-split error ratio ~ 1/sqrt(2)."""
        rs = np.random.RandomState(3); x = rs.randn(1, 4800) ** 2
        e = lambda n: np.mean([abs(x[0, p[:n]].mean() / x[0, p[n:2 * n]].mean() - 1) for p in (rs.permutation(4800) for _ in range(400))])
        self.assertAlmostEqual(e(2400) / e(1200), 1 / np.sqrt(2), delta=.08)

    def test_stats(self):
        self.assertAlmostEqual(crossing([1, 2, 3], [0, 0, 0], [1, -1, -2]), 1.5)
        self.assertTrue(np.isnan(crossing([1, 2, 3], [0, 0, 0], [1, np.nan, -1])))   # never bridges a missing value (A06)
        self.assertTrue(np.isnan(crossing([1, 2], [0, 0], [1, 1])))
        rs = np.random.RandomState(2); x = rs.randn(400, 8)
        self.assertLess(abs(split_rhat(x) - 1), .05); self.assertLess(tau_int(x)[0], 1.5)


if __name__ == '__main__':
    unittest.main()
