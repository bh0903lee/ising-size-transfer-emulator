"""Unit tests of the TDGL baseline (run on CPU: ISEMU_DEVICE=cpu python -m unittest discover -s tests/baseline_tdgl -t .)."""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402

isingemu.use('baseline_tdgl')
SCRIPT = isingemu.path('studies/baseline_tdgl/tdgl_pipeline.py')
SMOKE_CFG = isingemu.REPO / 'experiments' / 'baseline_tdgl' / 'configs' / 'smoke.json'
# Optional: a finished TDGL smoke run directory and its driven-protocols reference run (enable two output checks).
SMOKE_RUN = Path(os.environ.get('ISEMU_TDGL_SMOKE', '/nonexistent'))
SMOKE_REF = Path(os.environ.get('ISEMU_TDGL_SMOKE_REF', '/nonexistent'))
import fit  # noqa: E402
import proto  # noqa: E402
import tdgl  # noqa: E402
from h2hlib.sim import DEV, TAU, coarse_energy, gen  # noqa: E402

PY = sys.executable
CPU_ENV = dict(os.environ, H2H_DEVICE='cpu', ISEMU_DEVICE='cpu',
               PYTHONPATH=os.pathsep.join([str(isingemu.REPO)] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else [])))
TC = 2.2691853


def exact_single_site(A, b):
    """<phi^2>, <phi^4> of exp(-A phi^2 - b phi^4) by quadrature."""
    x = np.linspace(-6, 6, 200001); w = np.exp(-A * x ** 2 - b * x ** 4)
    return (w * x ** 2).sum() / w.sum(), (w * x ** 4).sum() / w.sum()


class TestModel(unittest.TestCase):
    def test_force_is_minus_gradient(self):
        g = torch.Generator(device=DEV); g.manual_seed(0)
        th = dict(a0=.7, a1=.4, b=1.3, K=1.1); T = torch.tensor([2.0, 2.6], device=DEV)
        phi = torch.randn(2, 6, 6, device=DEV, generator=g, dtype=torch.float64).requires_grad_(True)
        E = tdgl.energy(phi, th, T.double(), TC).sum(); E.backward()
        A, b, Kc = tdgl.coeffs(th, T.double(), TC)
        self.assertTrue(torch.allclose(tdgl.force(phi.detach(), A, b, Kc), -phi.grad, atol=1e-10))

    def test_metropolis_local_delta_equals_energy_difference(self):
        """The local dE used by metropolis_sweep equals the global beta F difference for a one-site change."""
        g = torch.Generator(device=DEV); g.manual_seed(1); th = dict(a0=.3, a1=-.2, b=.9, K=1.7); T = torch.tensor([2.1], device=DEV, dtype=torch.float64)
        phi = torch.randn(1, 5, 5, device=DEV, generator=g, dtype=torch.float64); A, b, Kc = tdgl.coeffs(th, T, TC)
        new = phi.clone(); new[0, 2, 3] += .37
        dE_glob = float(tdgl.energy(new, th, T, TC) - tdgl.energy(phi, th, T, TC))
        n = tdgl.nn_sum(phi)[0, 2, 3]; p, q = phi[0, 2, 3], new[0, 2, 3]
        dE_loc = float(A[0, 0, 0] * (q ** 2 - p ** 2) + b * (q ** 4 - p ** 4) - Kc[0, 0, 0] * (q - p) * n)
        self.assertAlmostEqual(dE_glob, dE_loc, places=10)

    def test_metropolis_exact_single_site(self):
        """K = 0: every site is an independent exp(-A phi^2 - b phi^4) variable; the sampler must reproduce it."""
        th = dict(a0=-.5, a1=0., b=1.2, K=0.); g = gen('test_metro')
        o = tdgl.static_sample(th, [2.5], 8, 64, 200, 400, g, TC)
        q2, _ = exact_single_site(-.5, 1.2)
        self.assertAlmostEqual(float(o['q2'].mean()), q2, delta=.01)

    def _single_site_q2(self, step, h, nsub, label):
        A, b = .8, 1.0; g = gen(label)
        phi = torch.zeros(256, 8, 8, device=DEV); At = torch.full((256, 1, 1), A, device=DEV); Kc = torch.zeros(256, 1, 1, device=DEV)
        phi = step(phi, At, b, Kc, h, 300, g); acc = 0.
        for _ in range(100):
            phi = step(phi, At, b, Kc, h, nsub, g); acc += float((phi ** 2).mean())
        return acc / 100, exact_single_site(A, b)[0]

    def test_mala_statics_exact_at_large_h(self):
        """The production integrator keeps exp(-beta F) exactly stationary even at a step where Euler is visibly biased."""
        q_m, q2 = self._single_site_q2(tdgl.langevin, .3, 3, 'mala')
        q_e, _ = self._single_site_q2(tdgl.euler, .3, 3, 'eul')
        self.assertAlmostEqual(q_m, q2, delta=.006)
        self.assertFalse(abs(q_e - q2) <= .02)       # Euler biased or divergent (nan) here: the counterexample MALA removes

    def test_euler_statics_converge(self):
        q_e, q2 = self._single_site_q2(tdgl.euler, .005, 20, 'eul_small')
        self.assertAlmostEqual(q_e, q2, delta=.01)

    def test_mala_acceptance_to_one(self):
        g = gen('acc'); th = dict(a0=1., a1=0., b=1., K=1.5); T = torch.full((16,), 2.3, device=DEV); A, b, Kc = tdgl.coeffs(th, T, TC)
        phi = torch.zeros(16, 8, 8, device=DEV); rates = []
        for h in (.2, .02):
            tdgl.ACC.update(n=0, acc=0.); tdgl.langevin(phi, A, b, Kc, h, 50, g); rates.append(float(tdgl.ACC['acc']) / tdgl.ACC['n'])
        self.assertLess(rates[0], rates[1]); self.assertGreater(rates[1], .97)

    def test_kernel_block_time_and_substeps(self):
        th = dict(a0=1., a1=0., b=1., K=1.5, gamma0=.3, g1=1.); k = tdgl.TDGLKernel(th, TC, .05); g = gen('t')
        ys = torch.zeros(4, 1, 6, 6, device=DEV)
        for T in (2.0, 3.0):
            k.n_substeps = 0; k.step(ys, torch.full((4,), T, device=DEV), g)
            gam = .3 * math.exp(1. * (TC / T - 1)); self.assertEqual(k.n_substeps, math.ceil(gam / .05 - 1e-6))

    def test_kernel_runs_through_frozen_run_protocol(self):
        """The baseline is scored through the frozen run_protocol: schedule, pairing and record times are the driven-protocols ones."""
        th = dict(a0=1., a1=0., b=1., K=1.5, gamma0=.2, g1=0.); p = dict(name='h', kind='periodic', T_mid=2.27, amp=.25, period=40, n_periods=2, rec_every=2)
        k = tdgl.TDGLKernel(th, TC, .05)
        r1 = proto.run_protocol('emu', k, 8, p, 6, 5, 'tdgl'); r2 = proto.run_protocol('emu', tdgl.TDGLKernel(th, TC, .05), 8, p, 6, 5, 'tdgl')
        Tk, rec, ts = proto.schedule(p)
        self.assertTrue(np.array_equal(r1['t'], ts)); self.assertTrue(np.allclose(r1['T'], Tk[rec]))
        self.assertTrue(np.array_equal(r1['m'], r2['m']))           # deterministic given the RNG label
        self.assertEqual(k.n_substeps, (5 + len(Tk)) * 4)

    def test_stable_hmax(self):
        th = dict(a0=1., a1=.5, b=2., K=3.)
        h = tdgl.stable_hmax(th, TC, np.linspace(1.8, 3., 5), 1.)
        self.assertLess(h, 1.); self.assertGreater(h, 0.)

    @unittest.skipUnless(torch.cuda.is_available() and DEV == 'cuda', 'CUDA only')
    def test_compiled_equals_eager(self):
        """The torch.compile-fused CUDA path gives the same trajectory as the eager path (same RNG stream)."""
        th = dict(a0=1., a1=0., b=1., K=1.5); T = torch.full((8,), 2.3, device=DEV); A, b, Kc = tdgl.coeffs(th, T, TC)
        phi0 = torch.randn(8, 16, 16, device=DEV, generator=gen('c0'))
        x = tdgl.langevin(phi0.clone(), A, b, Kc, .02, 2, gen('c1'))
        os.environ['B2_NO_COMPILE'] = '1'
        try:
            y = tdgl.langevin(phi0.clone(), A, b, Kc, .02, 2, gen('c1'))
        finally:
            del os.environ['B2_NO_COMPILE']
        # fused kernels round differently (FMA), so compare to tolerance over a short run (chaotic divergence later is
        # expected and harmless: same law, same RNG stream)
        close = (x - y).abs() < 1e-4
        self.assertGreater(float(close.float().mean()), .999)

    def test_predict_cost_rule(self):
        import tdgl_pipeline as b2
        cfg = dict(Tc_source=TC, eval=dict(sizes=[128], chains=1320, burn=10),
                   protocols=[dict(name='p', kind='pulse', T_base=2., T_pulse=2.5, s_on=4, width=4, total_sweeps=16)])
        c = b2.predict_cost(cfg, dict(gamma0=.2, g1=0.), .05)
        self.assertAlmostEqual(c['substeps_L128eq'], (10 + 8) * 4)


class TestCoarsening(unittest.TestCase):
    def test_represents_coarsening_limited_m2(self):
        """Ordered-phase parameters, quench from a random field: at a fixed time m^2 is much smaller on a large lattice
        (many domains) than on a small one, and the domain size grows with time - the regime the size-extrapolation
        baselines cannot represent."""
        A, b, K = -1., 1., 1.        # deep in the ordered phase (local double well + ferromagnetic coupling)
        def run(l, nsub, B=24, label='c'):
            g = gen('test_coarsen', label, l); phi = .1 * torch.randn(B, l, l, device=DEV, generator=g)
            At = torch.full((B, 1, 1), A, device=DEV); Kc = torch.full((B, 1, 1), K, device=DEV)
            out = []
            for n in nsub:
                phi = tdgl.langevin(phi, At, b, Kc, .05, n, g); out.append(phi.clone())
            return out
        small = run(8, [400])[0]; big = run(64, [400])[0]
        m2s, m2b = float((small.mean((1, 2)) ** 2).mean()), float((big.mean((1, 2)) ** 2).mean())
        self.assertLess(m2b, .1 * m2s)
        a, c = run(64, [100, 700], label='grow')
        def xi(phi):   # first zero of the radial correlation along x
            f = torch.fft.fft2(torch.sign(phi)); C = torch.fft.ifft2(f * f.conj()).real.mean(0)[0]; C = C / C[0]
            return int(torch.nonzero(C < 0)[0]) if (C < 0).any() else phi.shape[-1]
        self.assertGreater(xi(c), xi(a))


class TestFitPieces(unittest.TestCase):
    def test_group_stats(self):
        rs = np.random.RandomState(0); m2 = rs.rand(64) * .3 + .1; m4 = m2 ** 2 * 1.5; ec = -rs.rand(64); q2 = rs.rand(64)
        v, se = fit._group_stats(m2, m4, ec, q2, 8)
        self.assertAlmostEqual(v[0], math.log(m2.mean())); self.assertAlmostEqual(v[1], 1 - m4.mean() / (3 * m2.mean() ** 2))
        self.assertTrue(np.all(se > 0))

    def test_chain_means_from_frames(self):
        y = torch.tensor([[[[1., -1.], [.5, 0.]]], [[[1., 1.], [1., 1.]]]])          # [nf=2, B=1, 2, 2]
        fr = (y * 2 + 2).to(torch.int8); cm = fit.chain_means_from_frames(fr)
        m = y.mean((2, 3))[:, 0]
        self.assertAlmostEqual(cm[0, 0], float((m ** 2).mean())); self.assertAlmostEqual(cm[3, 0], float((y ** 2).mean((1, 2, 3)).mean()))
        self.assertAlmostEqual(cm[2, 0], float(torch.stack([coarse_energy(y[i]) for i in range(2)]).mean()))

    def test_box_map_roundtrip(self):
        box = dict(a0=[-4, 12], a1=[-8, 8], b=[.05, 12], K=[.1, 12]); th = dict(a0=1., a1=-2., b=3., K=4.)
        back = fit.box_map(fit.box_unmap(th, box), box)
        for k in th:
            self.assertAlmostEqual(back[k], th[k], places=6)

    def test_gamma_recovered_by_rescaling(self):
        """Synthetic data generated from a model curve at a known mobility: the grid search recovers it."""
        s = np.geomspace(1e-3, 1e4, 3000); lm = np.log(.01 + .5 * (1 - np.exp(-s / 50)))
        k = np.unique(np.round(np.geomspace(1, 2000, 40)).astype(int)); g_true = .37
        targ = dict(quench=dict(k=k, **{f'lm2_L8': np.interp(np.log(g_true * k), np.log(s), lm), 'se_L8': np.full(len(k), 1e-3)}),
                    tau=dict(L=np.array([]), T=np.array([]), ltau=np.array([])))
        mt = dict(closed=np.array([], bool), ltau_s=np.array([]))
        ck = dict(gamma_span=3., gamma_grid=241, g1_range=[-1, 1], g1_grid=3, tau_scale=.15)
        g0, g1, L_, edge = fit.kinetic_grid({8: (np.r_[0, s], np.r_[lm[0], lm])}, mt, targ, [8], TC, ck, .3, 'constant')
        self.assertAlmostEqual(g0, g_true, delta=.02 * g_true); self.assertFalse(edge['gamma0'])

    def test_tau_g1_recovered(self):
        Ts = np.linspace(1.8, 3., 12); g0, g1 = .5, 1.7; ltau_s = np.log(5.) + .3 * np.sin(Ts)
        targ = dict(tau=dict(L=np.full(12, 8), T=Ts, ltau=ltau_s - math.log(g0) - g1 * (TC / Ts - 1)))
        mt = dict(closed=np.ones(12, bool), ltau_s=ltau_s)
        r = fit.tau_resid(g0, g1, mt, targ, [8], TC, .15); self.assertLess(np.abs(r).max(), 1e-12)


class TestGuardAndLock(unittest.TestCase):
    def test_guard_blocks_reference_and_truth(self):
        """In a guarded stage, opening anything under ref_dir, a /truth/ path or score.json raises PermissionError."""
        d = Path(tempfile.mkdtemp()); (d / 'ref' / 'truth').mkdir(parents=True); (d / 'ref' / 'truth' / 'x.npz').write_bytes(b'0')
        (d / 'other' / 'truth').mkdir(parents=True); (d / 'other' / 'truth' / 'y').write_text('0'); (d / 'score.json').write_text('{}')
        (d / 'ok.txt').write_text('fine'); (d / 'out').mkdir()
        code = f"""
import sys; sys.argv = ['x']
import isingemu; isingemu.use('baseline_tdgl')
import tdgl_pipeline as b2
from pathlib import Path
b2.guard_on(dict(ref_dir={str(d / 'ref')!r}), Path({str(d / 'out')!r}), 'fit')
res = []
for p in [{str(d / 'ref' / 'truth' / 'x.npz')!r}, {str(d / 'other' / 'truth' / 'y')!r}, {str(d / 'score.json')!r}, {str(d / 'ok.txt')!r}]:
    try:
        open(p).read(); res.append('opened')
    except PermissionError:
        res.append('blocked')
print(','.join(res))
"""
        r = subprocess.run([PY, '-c', code], capture_output=True, text=True, env=CPU_ENV)
        self.assertEqual(r.stdout.strip().split('\n')[-1], 'blocked,blocked,blocked,opened', r.stderr[-2000:])
        self.assertIn(str(d / 'ok.txt'), (d / 'out' / 'access_fit.log').read_text())
        shutil.rmtree(d)

    def _fixture(self, gates_passed=True, unresolved=False, mode='main'):
        import tdgl_pipeline as b2
        d = Path(tempfile.mkdtemp()); (d / 'fit').mkdir()
        cfg = dict(Tc_source=TC, run_mode=mode, eval=dict(sizes=[8], chains=6, burn=1), predict_max_substeps_L128eq=1e6,
                   protocols=[dict(name='p', kind='periodic', period=4, n_periods=3, rec_every=2, T_mid=2.27, amp=.25)])
        fr = dict(theta=dict(a0=1., a1=0., b=1., K=1., gamma0=.1, g1=0.), h_max=.02, integrator_unresolved=unresolved,
                  gates=dict(passed=gates_passed, reasons=[] if gates_passed else ['x']))
        (d / 'fit' / 'fit.json').write_text(json.dumps(fr))
        for f in ['cfg_effective.json', 'fit/fit.ident.json', 'fit/targets.pt', 'fit/targets.ident.json', 'fit/static_history.json',
                  'access_targets.log', 'access_fit.log', 'access_predict_all.log']:
            (d / f).write_text('x')
        return b2, d, cfg, fr

    @staticmethod
    def _fake(cfg):
        p = cfg['protocols'][0]; Tk, rec, ts = proto.schedule(p); n = len(rec); B = cfg['eval']['chains']
        return dict(t=ts, T=Tk[rec], m=np.full((n, B), .5), ec=np.full((n, B), -1.))

    def test_predict_refuses_unresolved_or_failed_fit(self):
        """integrator_unresolved=true / failed gates / missing gates -> no prediction in main mode."""
        from unittest.mock import patch
        for kw in (dict(unresolved=True), dict(gates_passed=False), dict(gates_passed=False, unresolved=True)):
            b2, d, cfg, fr = self._fixture(**kw)
            with patch.object(b2.proto, 'run_protocol', return_value=self._fake(cfg)) as roll:
                with self.assertRaises(RuntimeError):
                    b2.stage_predict(cfg, d)
                self.assertEqual(roll.call_count, 0)
            self.assertFalse((d / 'pred' / 'tdgl_p_L8.npz').exists())
            with self.assertRaises((RuntimeError, FileNotFoundError)):
                b2.stage_lock(cfg, d)
            shutil.rmtree(d)
        # predictions planted next to a failed fit are not lockable either (main mode)
        b2, d, cfg, fr = self._fixture(gates_passed=False, mode='smoke')
        with patch.object(b2.proto, 'run_protocol', return_value=self._fake(cfg)):
            b2.stage_predict(cfg, d)
        cfg['run_mode'] = 'main'
        with self.assertRaises(RuntimeError):
            b2.stage_lock(cfg, d)
        shutil.rmtree(d)
        b2, d, cfg, fr = self._fixture(); del fr['gates']; (d / 'fit' / 'fit.json').write_text(json.dumps(fr))
        with self.assertRaises(RuntimeError):
            b2.stage_predict(cfg, d)
        shutil.rmtree(d)

    def test_smoke_mode_failed_fit_is_diagnostic_only(self):
        from unittest.mock import patch
        b2, d, cfg, fr = self._fixture(gates_passed=False, mode='smoke')
        with patch.object(b2.proto, 'run_protocol', return_value=self._fake(cfg)):
            b2.stage_predict(cfg, d)
        self.assertTrue(json.loads((d / 'pred' / 'tdgl_p_L8.json').read_text())['diagnostic_only'])
        b2.stage_lock(cfg, d); self.assertTrue(json.loads((d / 'LOCK.json').read_text())['diagnostic_only'])
        shutil.rmtree(d)

    def test_nonfinite_gamma_is_hard_stop(self):
        import tdgl_pipeline as b2
        cfg = dict(Tc_source=TC, eval=dict(sizes=[8], chains=6, burn=1),
                   protocols=[dict(name='p', kind='periodic', period=4, n_periods=3, rec_every=2, T_mid=2.27, amp=.25)])
        for th, h in ((dict(gamma0=float('nan'), g1=0.), .02), (dict(gamma0=.1, g1=0.), float('inf')), (dict(gamma0=-.1, g1=0.), .02)):
            with self.assertRaises(FloatingPointError):
                b2.predict_cost(cfg, th, h)

    def test_prediction_cache_identity_and_regeneration(self):
        """A changed fit regenerates the prediction (old pair preserved under pred/invalidated/); an
        unchanged identity resumes; a changed protocol definition regenerates only that protocol."""
        from unittest.mock import patch
        b2, d, cfg, fr = self._fixture()
        cfg['protocols'].append(dict(name='q', kind='pulse', T_base=2., T_pulse=2.5, s_on=4, width=4, total_sweeps=16))
        def fake(kind, k, L, p, chains, burn, tag):
            Tk, rec, ts = proto.schedule(p); return dict(t=ts, T=Tk[rec], m=np.full((len(rec), chains), .5), ec=np.full((len(rec), chains), -1.))
        with patch.object(b2.proto, 'run_protocol', side_effect=fake) as roll:
            b2.stage_predict(cfg, d); self.assertEqual(roll.call_count, 2)
            b2.stage_predict(cfg, d); self.assertEqual(roll.call_count, 2)           # same identity: resume
            fr['theta']['gamma0'] = .2; (d / 'fit' / 'fit.json').write_text(json.dumps(fr))
            b2.stage_predict(cfg, d); self.assertEqual(roll.call_count, 4)           # changed parent: both regenerated
            cfg['protocols'][1]['width'] = 6
            b2.stage_predict(cfg, d); self.assertEqual(roll.call_count, 5)           # only the changed protocol
        inv = (d / 'pred' / 'invalidated' / 'INVALIDATED.txt').read_text().strip().split('\n')
        self.assertEqual(len(inv), 3)
        self.assertEqual(b2.check_predictions(cfg, d), [])
        b2.stage_lock(cfg, d); self.assertTrue(b2.verify_own_lock(d)['ok']); b2.stage_verify(cfg, d)
        shutil.rmtree(d)

    def test_wrong_shape_prediction_rejected(self):
        from unittest.mock import patch
        b2, d, cfg, fr = self._fixture(); bad = self._fake(cfg); bad['m'] = np.ones((6, 6))
        with patch.object(b2.proto, 'run_protocol', return_value=bad):
            with self.assertRaises(ValueError):
                b2.stage_predict(cfg, d)
        self.assertFalse((d / 'pred' / 'tdgl_p_L8.npz').exists())
        shutil.rmtree(d)

    def test_lock_detects_tampering(self):
        from unittest.mock import patch
        b2, d, cfg, fr = self._fixture()
        with patch.object(b2.proto, 'run_protocol', return_value=self._fake(cfg)):
            b2.stage_predict(cfg, d)
        side = d / 'pred' / 'tdgl_p_L8.json'; good = side.read_text(); sd = json.loads(good)
        sd['fit_sha256'] = 'stale'; side.write_text(json.dumps(sd))
        with self.assertRaises(RuntimeError):          # prediction from another fit -> refused (transitive validity)
            b2.stage_lock(cfg, d)
        sd = json.loads(good); sd['identity']['rng_label'] = ['other']; side.write_text(json.dumps(sd))
        with self.assertRaises(RuntimeError):          # identity mismatch (e.g. RNG label) -> refused
            b2.stage_lock(cfg, d)
        side.write_text(good)
        b2.stage_lock(cfg, d); self.assertTrue(b2.verify_own_lock(d)['ok'])
        (d / 'pred' / 'tdgl_p_L8.npz').write_text('y'); v = b2.verify_own_lock(d)
        self.assertFalse(v['ok']); self.assertIn('pred/tdgl_p_L8.npz', v['changed'])
        with self.assertRaises(FileExistsError):
            b2.stage_lock(cfg, d)
        with self.assertRaises(RuntimeError):
            b2.stage_verify(cfg, d)
        shutil.rmtree(d)

    def test_locked_directory_refuses_production_stages(self):
        """After a lock only verify -> score; targets / fit / predict / lock are refused (also via the CLI,
        before cfg_effective or any log is written)."""
        b2, d, cfg, fr = self._fixture(); (d / 'LOCK_LEDGER.txt').write_text('x y\n')
        before = {p.name: p.stat().st_mtime_ns for p in d.rglob('*') if p.is_file()}
        for st in (b2.stage_targets, b2.stage_fit, b2.stage_predict):
            with self.assertRaises(RuntimeError):
                st(cfg, d)
        with self.assertRaises(FileExistsError):
            b2.stage_lock(cfg, d)
        for st in ('targets', 'fit', 'predict', 'lock'):
            r = subprocess.run([PY, str(SCRIPT), st, '--cfg', str(SMOKE_CFG), '--out', str(d)],
                               capture_output=True, text=True, env=CPU_ENV)
            self.assertNotEqual(r.returncode, 0); self.assertIn('locked', r.stderr)
        after = {p.name: p.stat().st_mtime_ns for p in d.rglob('*') if p.is_file()}
        self.assertEqual(before, after)
        shutil.rmtree(d)

    def test_worker_access_logs_are_separate(self):
        code = f"""
import sys; sys.argv = ['x']
import isingemu; isingemu.use('baseline_tdgl')
import tdgl_pipeline as b2
from pathlib import Path
b2.guard_on(dict(ref_dir='/nonexistent_ref'), Path(sys.argv[0]).parent if False else Path({{out!r}}), 'predict', {{tag!r}})
open({str(SCRIPT)!r}).read()
"""
        d = Path(tempfile.mkdtemp())
        for tag in ('hyst+pulse', 'pow3'):
            r = subprocess.run([PY, '-c', code.format(out=str(d), tag=tag)], capture_output=True, text=True, env=CPU_ENV)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertEqual(sorted(p.name for p in d.glob('access_*.log')), ['access_predict_hyst+pulse.log', 'access_predict_pow3.log'])
        shutil.rmtree(d)


class TestGates(unittest.TestCase):
    """Gate pass tests: h/2 truncation, no end-value extension, tau support, non-finite mobility."""
    def _runs(self, s_end_h2):
        s = np.r_[0., np.geomspace(.01, 100., 200)]; l = np.log(.01 + .5 * (1 - np.exp(-s / 10)))
        s2 = np.r_[0., np.geomspace(.005, s_end_h2, 200)]; l2 = np.log(.01 + .5 * (1 - np.exp(-s2 / 10))) + .001
        return (s, l, False), (s2, l2, s_end_h2 < 100)

    def test_integrator_compare_passes_when_covered(self):
        h, h2 = self._runs(100.); c = fit.integrator_compare(np.geomspace(.1, 90, 40), h, h2, .03)
        self.assertTrue(c['passed']); self.assertLess(c['dyn_mean_abs_dlm2_half_h'], .01)

    def test_integrator_compare_h2_truncation_fails(self):
        """h/2 run capped at s = 20: a truncated h/2 run must fail the check."""
        h, h2 = self._runs(20.); c = fit.integrator_compare(np.geomspace(.1, 90, 40), h, h2, 10.)
        self.assertFalse(c['passed']); self.assertTrue(c['capped_h_half']); self.assertFalse(c['cover_h_half']['covered'])
        self.assertTrue(any('h/2' in r for r in c['fail_reasons']))
        # plain np.interp passes this truncated case (its end-value extension hides the gap)
        s, l, _ = h; s2, l2, _ = h2; sk = np.log(np.geomspace(.1, 90, 40))
        old = np.mean(np.abs(np.interp(sk, np.log(s[1:]), l[1:]) - np.interp(sk, np.log(s2[1:]), l2[1:])))
        self.assertLess(old, 10.)

    def _kin(self, **kw):
        k = dict(integrator_check=dict(passed=True, fail_reasons=[]), gamma0=.3, g1=.5, final_loss=1.,
                 quench_cover_chosen={8: dict(covered=True)},
                 tau_support=dict(n_data_cells=10, n_model_closed=10, by_L={8: dict(n=10, n_model_closed=10)}))
        k.update(kw); return k
    TH = dict(a0=1., a1=0., b=1., K=1.)

    def test_gates_pass(self):
        self.assertTrue(fit.kinetic_gates(self._kin(), self.TH, TC, [1.8, 3.], .5)['passed'])

    def test_gates_all_tau_unclosed(self):
        g = fit.kinetic_gates(self._kin(tau_support=dict(n_data_cells=10, n_model_closed=0, by_L={8: dict(n=10, n_model_closed=0)})),
                              self.TH, TC, [1.8, 3.], .5)
        self.assertFalse(g['passed']); self.assertTrue(any('tau' in r for r in g['reasons']))

    def test_gates_unresolved_nonfinite_uncovered(self):
        for kw in (dict(integrator_check=dict(passed=False, fail_reasons=['h/2 truncated'])), dict(gamma0=float('nan')),
                   dict(g1=float('inf')), dict(gamma0=0.), dict(quench_cover_chosen={8: dict(covered=False)}),
                   dict(final_loss=float('nan'))):
            self.assertFalse(fit.kinetic_gates(self._kin(**kw), self.TH, TC, [1.8, 3.], .5)['passed'], kw)


class TestInterpretation(unittest.TestCase):
    def _e(self, lo, hi, rt=.1, rf=12.):
        return dict(cycles=dict(primary=dict(point=(lo + hi) / 2, ci95=[lo, hi], statistic='|rel_emu| - |rel_tdgl|'),
                                methods=dict(tdgl=dict(A_m_rel=rt), fss_t=dict(A_m_rel=rf))))

    def test_tokens(self):
        import tdgl_pipeline as b2
        cfg = dict(score=dict(equivalence_margin=.1))
        self.assertEqual(b2.interpret_primary(self._e(-.05, .02), cfg)['token'], 'T1')
        self.assertEqual(b2.interpret_primary(self._e(.01, .2), cfg)['token'], 'T1')      # tdgl better
        self.assertEqual(b2.interpret_primary(self._e(-.5, -.3, rt=.4), cfg)['token'], 'T2')
        self.assertEqual(b2.interpret_primary(self._e(-12, -10, rt=11.), cfg)['token'], 'T3')
        self.assertEqual(b2.interpret_primary(self._e(-.2, .0), cfg)['token'], 'INCONCLUSIVE')
        self.assertEqual(b2.interpret_primary(dict(cycles=dict(methods={})), cfg)['token'], 'NOT_ASSESSABLE')
        self.assertEqual(b2.interpret_primary(self._e(-.05, .02), dict(score={}))['token'], 'NOT_ASSESSABLE')

    def test_t1_is_one_sided_not_equivalence(self):
        """T1 = lower_CI(d) > -margin is a one-sided bound; ci95 [0.4, 0.6] is T1 and the
        label never claims equivalence (decision rule unchanged)."""
        import tdgl_pipeline as b2
        cfg = dict(score=dict(equivalence_margin=.1))
        r = b2.interpret_primary(self._e(.4, .6), cfg)
        self.assertEqual(r['token'], 'T1')
        self.assertIn('one-sided', r['meaning']); self.assertIn('not equivalence', r['meaning'])
        for tok in ('T1', 'T2', 'T3', 'INCONCLUSIVE'):
            self.assertNotIn('same', b2._T_MEANING[tok].lower().replace('same order', ''))
        self.assertEqual(b2.interpret_primary(self._e(-.0999, .5), cfg)['token'], 'T1')
        self.assertEqual(b2.interpret_primary(self._e(-.1001, .5), cfg)['token'], 'INCONCLUSIVE')


class TestFitSupport(unittest.TestCase):
    SM = SMOKE_RUN

    @unittest.skipUnless((SMOKE_RUN / 'fit' / 'fit.json').exists(), 'set ISEMU_TDGL_SMOKE to a finished smoke run')
    def test_support_counts_and_dropped_lists(self):
        """Per-loss-term support counts and the full dropped-cell lists are reported (reporting only)."""
        import torch
        import tdgl_pipeline as b2
        fr = json.loads((self.SM / 'fit' / 'fit.json').read_text())
        targ = torch.load(self.SM / 'fit' / 'targets.pt', weights_only=False)
        s = b2.fit_support(fr, targ); ts = fr['kinetic']['tau_support']
        self.assertEqual(s['static']['n_cells'], len(targ['static']['L'])); self.assertEqual(s['static']['n_observables'], 4)
        self.assertEqual(s['quench']['n_points_per_size'], len(targ['quench']['k']))
        self.assertEqual(set(s['quench']['covered_by_size']), {str(L) for L in targ['sizes']})
        self.assertEqual(s['tau']['model_unclosed_dropped'], ts['model_unclosed_dropped'])
        self.assertEqual(s['tau']['data_unclosed_dropped'], ts['data_unclosed_dropped'])
        self.assertEqual(s['tau']['n_model_unclosed_dropped'], len(ts['model_unclosed_dropped']))
        self.assertEqual(s['tau']['by_L'], ts['by_L'])
        json.dumps(s)   # serialisable into score.json
        self.assertIsNone(b2.fit_support(fr).get('static'))   # without targets: tau/quench parts only


class TestScorerEquivalence(unittest.TestCase):
    SMOKE = SMOKE_RUN

    @unittest.skipUnless(SMOKE_RUN.joinpath('score.json').exists() and SMOKE_REF.joinpath('score.json').exists(),
                         'set ISEMU_TDGL_SMOKE and ISEMU_TDGL_SMOKE_REF to finished smoke runs')
    def test_reference_methods_reproduce_frozen_smoke_scores(self):
        """The TDGL scorer, applied to the frozen reference predictions, reproduces the reference point estimates exactly
        (same estimator, same files): checked on a smoke reference run."""
        ours = json.loads((self.SMOKE / 'score.json').read_text())
        ref = json.loads((SMOKE_REF / 'score.json').read_text()); n = 0
        for key, e in ours['protocols'].items():
            for m in ('emu', 'm3', 'm3c4', 'relax', 'fss_t'):
                for k_, v in e['summary'][m].items():
                    w = ref['protocols'][key]['summary'][m][k_]['point']
                    if v['point'] is None:
                        self.assertIsNone(w)
                    else:
                        self.assertAlmostEqual(v['point'], w, places=10); n += 1
        self.assertGreaterEqual(n, 25)   # at least 5 metrics x 5 methods compared


if __name__ == '__main__':
    unittest.main()
