"""N17 unit tests (PLAN.md section 9). Run: H2H_DEVICE=cpu python -m unittest discover -s tests -t . (from sgle_baseline/)."""
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'headtohead')); sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

import sgle  # noqa: E402
import lik  # noqa: E402
import refine  # noqa: E402

F = torch.float64
needs_cluster_code = unittest.skipUnless((HERE / 'cardpolicy.py').exists() and (HERE / 'n17_seq.sh').exists(), 'cluster operations code not released')


def th_of(a2=(-.8, 1.5, 0, 0), a4=(1.2, .2, 0, 0), K1=(.6, .3, 0, 0), K2=(0, 0, 0, 0), lG=(math.log(.1), .2, 0, 0), a6=0., a8=0.):
    t = lambda x: torch.tensor(x, dtype=F)
    return dict(a2=t(a2), a4=t(a4), K1=t(K1), K2=t(K2), lG=t(lG), a6=t(a6), a8=t(a8))


def coef(th, B=4, T=2.3, Tc=2.27, dt=F):
    return sgle.coeffs(th, torch.full((B,), T, dtype=F), Tc, dt)


def synth(th, Ts, chains, l, nburn, nfr, K, seed=1, Tc=2.27):
    """Continuous sGLE frames by fine Euler-Maruyama (K substeps per block)."""
    T = torch.tensor(Ts, dtype=F).repeat_interleave(chains); g = torch.Generator().manual_seed(seed)
    c = sgle.coeffs(th, T, Tc, F); h = c['G'] / K
    p = .5 * torch.randn(len(T), l, l, dtype=F, generator=g)
    for _ in range(nburn):
        p = sgle.em(p, c, h, K, g)
    fr = [p.clone()]
    for _ in range(nfr):
        p = sgle.em(p, c, h, K, g); fr.append(p.clone())
    return torch.stack(fr), T


class TestModel(unittest.TestCase):
    def test_force_is_minus_grad(self):
        th = th_of(K2=(.2, .1, 0, 0), a6=.3, a8=.05); c = coef(th, dt=F)
        p = torch.randn(4, 6, 6, dtype=F, requires_grad=True)
        sgle.energy(p, c).sum().backward()
        self.assertTrue(torch.allclose(-p.grad, sgle.force(p.detach(), c), atol=1e-10))

    def test_local_energy_equals_global_difference(self):
        th = th_of(K2=(.2, .1, 0, 0), a6=.3, a8=.05); c = coef(th, B=1, dt=F)
        p = torch.randn(1, 6, 6, dtype=F); q = p.clone(); q[0, 2, 3] += .37
        hn = c['K1'] * sgle.nn_sum(p) + c['K2'] * sgle.dg_sum(p)
        e0, _ = sgle._loc(p, c, hn); e1, _ = sgle._loc(q, c, hn)
        self.assertAlmostEqual(float(sgle.energy(q, c) - sgle.energy(p, c)), float(e1[0, 2, 3] - e0[0, 2, 3]), places=10)

    def test_z2_symmetry(self):
        th = th_of(K2=(.2, .1, 0, 0), a6=.3, a8=.05); c = coef(th, dt=F); p = torch.randn(4, 6, 6, dtype=F)
        self.assertTrue(torch.allclose(sgle.force(-p, c), -sgle.force(p, c)))
        self.assertTrue(torch.allclose(sgle.energy(-p, c), sgle.energy(p, c)))
        cc = {k: v.reshape(1, -1, 1, 1) for k, v in c.items()}; y = torch.randn(3, 4, 6, 6, dtype=F); y1 = torch.randn(3, 4, 6, 6, dtype=F)
        for mode in ('em', 'kessler', 'mc'):
            self.assertTrue(torch.allclose(lik.site_nll(y, y1, cc, mode), lik.site_nll(-y, -y1, cc, mode), atol=1e-10), mode)

    def test_quintic_not_identifiable_on_five_points(self):
        y = torch.tensor([-1, -.5, 0, .5, 1], dtype=F); X = torch.stack([y, y ** 3], 1)
        for p in (5, 7):
            r = torch.linalg.lstsq(X, (y ** p)[:, None]).solution
            self.assertLess(float((X @ r - (y ** p)[:, None]).abs().max()), 1e-12)


class TestIntegrators(unittest.TestCase):
    def test_mala_exact_single_site_large_h(self):
        """K = 0 double well, h = 0.5: MALA <psi^2> equals the exact 1-D integral (Euler-Maruyama would be biased)."""
        th = th_of(a2=(-1, 0, 0, 0), a4=(1, 0, 0, 0), K1=(0, 0, 0, 0), lG=(0, 0, 0, 0)); B = 4000
        c = sgle.coeffs(th, torch.full((B,), 2.3, dtype=F), 2.27, torch.float32)
        g = torch.Generator().manual_seed(3); p = torch.zeros(B, 2, 2)
        p = sgle.mala(p, c, .5, 200, g); acc = []
        for _ in range(200):
            p = sgle.mala(p, c, .5, 2, g); acc.append(float((p ** 2).mean()))
        x = np.linspace(-4, 4, 20001); w = np.exp(-(-x ** 2 / 2 + x ** 4 / 4)); ex = float((x ** 2 * w).sum() / w.sum())
        self.assertLess(abs(np.mean(acc) - ex), 0.02 * ex)

    def test_h_convergence_ou(self):
        """OU (a2 = 1, a4 = 0, K = 0): EM stationary variance error halves with h; MALA variance exact at both h;
        MALA lag-1 correlation approaches exp(-1) as h -> 0."""
        th = th_of(a2=(1, 0, 0, 0), a4=(0, 0, 0, 0), K1=(0, 0, 0, 0), lG=(0, 0, 0, 0)); B = 20000
        c = sgle.coeffs(th, torch.full((B,), 2.3, dtype=F), 2.27, F)
        err_em, corr = [], []
        for h in (.2, .1):
            g = torch.Generator().manual_seed(5); p = torch.zeros(B, 2, 2, dtype=F)
            p = sgle.em(p, c, h, int(10 / h), g); err_em.append(abs(float((p ** 2).mean()) - 1))
            g = torch.Generator().manual_seed(6); q = torch.zeros(B, 2, 2, dtype=F); q = sgle.mala(q, c, h, int(10 / h), g)
            self.assertLess(abs(float((q ** 2).mean()) - 1), .03)
            q1 = sgle.mala(q.clone(), c, h, int(round(1 / h)), g); corr.append(float((q * q1).mean() / (q * q).mean()))
        self.assertLess(err_em[1], .7 * err_em[0])
        self.assertLess(abs(corr[1] - math.exp(-1)), abs(corr[0] - math.exp(-1)) + .01)

    def test_metropolis_and_mala_agree_with_couplings(self):
        th = th_of(a2=(-.5, 0, 0, 0), a4=(1, 0, 0, 0), K1=(.4, 0, 0, 0), K2=(.15, 0, 0, 0)); B = 3000
        c = sgle.coeffs(th, torch.full((B,), 2.3, dtype=F), 2.27)
        g = torch.Generator().manual_seed(7); p = torch.zeros(B, 4, 4); cols = sgle.colours(4, 'cpu'); d = torch.full((B, 1, 1), .7)
        for _ in range(300):
            p, _ = sgle.metropolis_sweep(p, c, d, cols, g)
        q = sgle.mala(torch.zeros(B, 4, 4), c, .1, 600, g)
        for f in (lambda x: (x ** 2).mean(), lambda x: (x * torch.roll(x, 1, 1)).mean(), lambda x: (x.mean((1, 2)) ** 2).mean()):
            self.assertLess(abs(float(f(p)) - float(f(q))), .03)

    def test_kernel_interface_and_determinism(self):
        from h2hlib.rollout import DEV, eq_curve, kernel_init_eq, kernel_run   # generators on the rollout device
        th = {k: v.tolist() for k, v in th_of().items()}; k = sgle.SGLEKernel(th, 2.27, 1.)
        outs = []
        for _ in range(2):
            g = torch.Generator(device=DEV).manual_seed(11); y = kernel_init_eq(6, 4, g)
            outs.append(kernel_run(k, y, 5, lambda j: torch.full((6,), 2.3, device=DEV), g, lambda j, x: None))
        self.assertTrue(torch.equal(outs[0], outs[1]))
        c = eq_curve('emu', k, 8, [2.2, 2.5], 3, 5, 10, 'test')
        self.assertTrue(np.isfinite(c['m2']).all())
        bad = sgle.SGLEKernel(dict(th, a4=[-5., 0, 0, 0], a2=[-50., 0, 0, 0], lG=[3., 0, 0, 0]), 2.27, 100., 'em', h_cap=10.)
        with self.assertRaises(FloatingPointError):
            g = torch.Generator(device=DEV).manual_seed(1); kernel_run(bad, kernel_init_eq(2, 4, g), 50, lambda j: torch.full((2,), 2.3, device=DEV), g, lambda j, x: None)


class TestSplit(unittest.TestCase):
    th = {k: v.tolist() for k, v in th_of(a2=(-1., 2., 0, 0), lG=(math.log(.3), .5, 0, 0)).items()}

    def test_split_identical_to_unsplit_at_equal_substeps(self):
        """One temperature (equal substep counts): split and unsplit kernels give bitwise identical fields."""
        outs = []
        for split in (True, False):
            k = sgle.SGLEKernel(self.th, 2.27, 1., split=split); g = torch.Generator().manual_seed(4)
            y = sgle.init_thirds(9, 4, g, 'cpu'); T = torch.full((9,), 2.3)
            for _ in range(3):
                y = k.step(y[:, None], T, g)
            outs.append(y)
        self.assertTrue(torch.equal(outs[0], outs[1]))

    def test_split_chainwise_counts(self):
        """Mixed temperatures: every chain gets exactly its own n_b = ceil(G_b / h(T_b)) substeps (site-update count),
        fewer in total than the unsplit max."""
        T = torch.tensor([1.8] * 3 + [2.3] * 3 + [3.0] * 3)
        k = sgle.SGLEKernel(self.th, 2.27, 1., split=True); _, h, nb = k._coef(T)
        self.assertGreater(int(nb.max()), int(nb.min()))
        sgle.ACC.update(n=0, acc=0.); g = torch.Generator().manual_seed(2)
        k.step(sgle.init_thirds(9, 4, g, 'cpu')[:, None], T, g)
        self.assertEqual(sgle.ACC['n'], int(nb.sum()) * 16)
        k2 = sgle.SGLEKernel(self.th, 2.27, 1., split=False); _, _, n2 = k2._coef(T)
        self.assertTrue(bool((n2 == nb.max()).all()))
        G = sgle.coeffs(self.th, T.double(), 2.27, torch.float64)['G'].reshape(-1)
        self.assertTrue(torch.allclose((h.reshape(-1).double() * nb), G.float().double(), rtol=1e-5))

    def test_split_mixed_temperature_stationary(self):
        """K = 0, two temperatures with different substep counts in one batch: each group's <psi^2> equals its exact
        single-site value (MALA is exact; the split path must not mix the groups)."""
        th = {k: v.tolist() for k, v in th_of(a2=(-1., 2., 0, 0), a4=(1, 0, 0, 0), K1=(0, 0, 0, 0), lG=(math.log(.5), 1., 0, 0)).items()}
        Ts = [1.9, 2.8]; B = 1000; T = torch.tensor([Ts[0]] * B + [Ts[1]] * B)
        k = sgle.SGLEKernel(th, 2.27, 1.); _, _, nb = k._coef(T); self.assertNotEqual(int(nb[0]), int(nb[-1]))
        g = torch.Generator().manual_seed(8); y = torch.zeros(2 * B, 2, 2); acc = []
        for i in range(170):
            y = k.step(y[:, None], T, g)
            if i >= 40:
                acc.append([float((y[:B] ** 2).mean()), float((y[B:] ** 2).mean())])
        m = np.mean(acc, 0); x = np.linspace(-4, 4, 20001)
        for j, t in enumerate(Ts):
            a2 = -1 + 2 * 8 * (1 / t - 1 / 2.27); w = np.exp(-(a2 * x ** 2 / 2 + x ** 4 / 4)); ex = float((x ** 2 * w).sum() / w.sum())
            self.assertLess(abs(m[j] - ex), .03 * ex, (t, m[j], ex))


class TestLikelihood(unittest.TestCase):
    def test_gradient_matches_finite_difference(self):
        th = th_of(lG=(math.log(.1), .2, 0, 0)); fr, T = synth(th, [2.2, 2.5], 4, 4, 20, 6, 10)
        pairs = lik.build_pairs([(fr, T, 'eq')], 1); spec = lik.pack_spec(True, 1)
        th1 = {k: (v[:2] if v.dim() else v) for k, v in th.items()}; th1['K2'] = torch.tensor([.05, .02], dtype=F)
        th1['la4'] = torch.tensor([math.log(1.2), .15], dtype=F); th1.pop('a4')
        for mode in ('em', 'kessler', 'mc'):
            v = lik.pack(th1, spec).clone().requires_grad_(True)
            lik.objective(lik.unpack(v, spec), pairs, 2.27, mode, backward=True, K=4)
            for i in (0, 3, 5, 9):
                e = torch.zeros_like(v); e[i] = 1e-6
                f = lambda w: lik.objective(lik.unpack(w, spec), pairs, 2.27, mode, K=4)[0]
                fd = (f(v.detach() + e) - f(v.detach() - e)) / 2e-6
                self.assertAlmostEqual(float(v.grad[i]), fd, delta=1e-5 * max(1, abs(fd)), msg=f'{mode} {i}')

    @unittest.skipUnless(torch.cuda.is_available(), 'GPU-sized test; runs on CUDA')
    def test_recovery_of_known_parameters(self):
        """Moment-closure likelihood recovers the generating coefficients on continuous synthetic sGLE data and is
        less biased than one-step Euler-Maruyama."""
        th = th_of(a2=(-.8, 1.5, 0, 0), K1=(.6, .3, 0, 0), lG=(math.log(.1), .2, 0, 0)); th.pop('a4')
        th['la4'] = torch.tensor([math.log(1.2), .15, 0, 0], dtype=F)
        fr, T = synth(th, [2.1, 2.3, 2.6], 48, 8, 150, 100, 30)
        pairs = lik.build_pairs([(fr, T, 'eq')], 1); spec = lik.pack_spec(False, 1)
        tr = {k: (v[:2] if v.dim() else v) for k, v in th.items()}
        rows = lik.ols_by_T(pairs, False); th0 = lik.poly_init(rows, 2.27, False, deg=1)
        q = lambda *a, **k: None
        t1, _ = lik.fit_lbfgs(th0, spec, pairs, 2.27, 'em', 60, log=q)
        t2, _ = lik.fit_lbfgs(t1, spec, pairs, 2.27, 'mc', 60, log=q, K=8)
        err = lambda t: max(float((t[k] - tr[k]).abs().max()) for k in ('a2', 'la4', 'K1', 'lG'))
        self.assertLess(err(t2), .15, {k: t2[k].tolist() for k in tr if k in spec['keys']})
        self.assertLess(err(t2), err(t1))


class TestRefine(unittest.TestCase):
    def test_compose_identity_and_kinetic(self):
        th = th_of(); th['la4'] = torch.tensor([.1, .2, 0, 0], dtype=F); th.pop('a4')
        for order, ok in ((4, True), (6, True), (8, True)):
            names = refine.static_names(dict(order=order), ok); z = [refine.ZERO[n] for n in names]
            t = refine.compose(th, z, names)
            for k in ('a2', 'la4', 'K1', 'K2', 'lG'):
                self.assertTrue(torch.allclose(t[k], th[k]))
        t = refine.compose(th, [0, 0, 0, .5], ['alpha0', 'alpha1', 'logk', 'logs4'])
        self.assertAlmostEqual(float(t['la4'][0] - th['la4'][0]), .5)
        t = refine.with_kinetic(th, 2., .5)
        self.assertAlmostEqual(float(t['lG'][0] - th['lG'][0]), math.log(2.)); self.assertAlmostEqual(float(t['lG'][1] - th['lG'][1]), .5)
        self.assertEqual(refine.static_names(dict(order=4), False)[-1], 'z4')

    def test_targets_on_synthetic_frames(self):
        fr = torch.randint(0, 5, (50, 12, 4, 4), dtype=torch.int8); T = torch.tensor([2.2] * 6 + [2.5] * 6)
        rows = refine.eq_targets((fr, T, 'eq'))
        self.assertEqual(len(rows), 2); self.assertTrue(all(np.isfinite(r['lm2']) and r['se_lm2'] > 0 for r in rows))
        q = refine.quench_targets((fr, torch.full((12,), 2.27), 'quench'), np.array([1, 3, 10]))
        self.assertEqual(q['lm2'].shape, (3,))


TH_SMOKE = dict(a2=[-3.854, -9.537, -9.753, -4.362], la4=[1.454, 2.459, -0.440, -0.009], K1=[1.302, 0.682, 0.290, 0.248],
                K2=[0., 0., 0., 0.], lG=[-1.589, -1.037, -0.275, 0.197], a6=0., a8=0.)   # smoke A1 static solution (rounded)


class TestR3(unittest.TestCase):
    def test_replica_exchange_strata_agree_at_low_T(self):
        """B1: with replica exchange the +1 / -1 / random start columns agree at T <= 1.8 (and are ordered); without it
        the strata check fails loudly (random starts stay trapped in domain states)."""
        Ts = [1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.27, 2.35, 2.5, 2.7, 3.0]
        g = torch.Generator().manual_seed(1)
        o = sgle.static_sample(TH_SMOKE, 2.2697, Ts, 8, 6, 400, 200, g, device='cpu')
        self.assertTrue(o['strata']['ok'], o['strata']['worst'])
        for i in range(3):
            mu = o['strata']['per_T'][i]['mean']; self.assertLess(max(mu) - min(mu), .05); self.assertGreater(min(mu), .7)
        g = torch.Generator().manual_seed(1)
        o0 = sgle.static_sample(TH_SMOKE, 2.2697, Ts, 8, 6, 400, 200, g, device='cpu', exchange_every=0)
        self.assertFalse(o0['strata']['ok'])

    def test_exchange_keeps_distribution_two_levels(self):
        """Replica exchange between two temperatures leaves each temperature's exact single-site <psi^2> unchanged."""
        th = {k: v.tolist() for k, v in th_of(a2=(-1., 2., 0, 0), a4=(1, 0, 0, 0), K1=(0, 0, 0, 0), lG=(0., 0, 0, 0)).items()}
        g = torch.Generator().manual_seed(3); Ts = [1.9, 2.8]
        o = sgle.static_sample(th, 2.27, Ts, 2, 600, 100, 300, g, device='cpu')
        x = np.linspace(-4, 4, 20001)
        for j, t in enumerate(Ts):
            a2 = -1 + 2 * 8 * (1 / t - 1 / 2.27); w = np.exp(-(a2 * x ** 2 / 2 + x ** 4 / 4)); ex = float((x ** 2 * w).sum() / w.sum())
            self.assertLess(abs(o['q2'][j].mean() - ex), .03 * ex)

    def test_time_mapping_quench_equals_kernel_blocks(self):
        """Kinetic time mapping: k kernel blocks at G_eff equal the unit-mobility Langevin run to s = G_eff k (same
        substeps, same random numbers)."""
        th = dict(TH_SMOKE); k = sgle.SGLEKernel(th, 2.2697, 1.); T = torch.full((5,), 2.2691853)
        c, h, nb = k._coef(T); n = int(nb[0]); hv = float(h.reshape(-1)[0])
        y0 = torch.randint(0, 5, (5, 4, 4), generator=torch.Generator().manual_seed(2), dtype=torch.int8)
        g = torch.Generator().manual_seed(9); y = ((y0.float() - 2) / 2)
        for _ in range(3):
            y = k.step(y[:, None], T, g)
        g = torch.Generator().manual_seed(9); p = ((y0.float() - 2) / 2)
        p = sgle.mala(p, c, torch.full((5, 1, 1), hv), 3 * n, g)
        self.assertTrue(torch.allclose(y, p, atol=1e-5))

    def test_noise_rule(self):
        self.assertEqual(refine.noise_tol(.1, .02), .1); self.assertAlmostEqual(refine.noise_tol(.1, .2), .4)

    def test_gate_detail_equals_rollout_val_score_and_numerical_failure(self):
        """M1: rollout_val_detail reproduces h2hlib's rollout_val_score exactly; M4: a non-finite kernel gives a gate
        record (passed false, V_eq inf) instead of an exception."""
        import gate
        from h2hlib.kernels import rollout_val_score
        fr = torch.randint(0, 5, (30, 12, 4, 4), dtype=torch.int8); T = torch.tensor([2.2] * 6 + [2.6] * 6)
        va = [(fr, T, 'eq')]; rc = dict(chains=3, burn=5, nrec=10)
        k = sgle.SGLEKernel(TH_SMOKE, 2.2697, 1.)
        a = rollout_val_score(k, va, rc, 's'); b = gate.rollout_val_detail(k, va, rc, 's')
        self.assertEqual(a['score'], b['score'])
        d = b['detail']['entry0_L8']; self.assertEqual(set(d['per_T'][0]['m2_by_start']), {'plus', 'minus', 'random'})

        class Bad:
            hist = 1

            def step(s, ys, T, g, clamp=None):
                raise FloatingPointError('sGLE field became non-finite')
        cfg = dict(gate=dict(thresholds=dict(E_U4=.02, E_m2=.05, E_q=.1, E_tau=.22), n_boot=5, rollout=rc, quench_chains=4,
                             tau=dict(chains=2, burn=2, nrec=5, rel_max=.01), min_acc=.9), kinetic=dict(kmax=10, n_k=3))
        r = gate.run_gate(Bad(), va, cfg, 2.27, 'bad', log=lambda *x: None)
        self.assertFalse(r['passed']); self.assertEqual(r['V_eq'], float('inf')); self.assertIn('non-finite', r['numerical_failure'])

    def test_exit_code_classes(self):
        import n17
        import score
        self.assertEqual(n17.classify(RuntimeError('CUDA error: an illegal memory access was encountered'), 'fit'), n17.RC_CARD)
        self.assertEqual(n17.classify(FloatingPointError('x'), 'predict'), n17.RC_CARD)
        self.assertEqual(n17.classify(FloatingPointError('x'), 'gate'), n17.RC_JOB)
        self.assertEqual(n17.classify(ValueError('bug'), 'fit'), n17.RC_JOB)
        self.assertEqual(n17.classify(score.WaitForReferences('x'), 'score'), n17.RC_WAIT)

    def test_missing_references_are_explicit(self):
        import score
        cfg = dict(eval=dict(L=128, periods=[[200, 48]]))
        ref = dict(name='x', kind='existing', dir='nonexistent_dir', scoring_cfg='cfg_effective.json', periods=[200],
                   emu={'emu_s1': {'200': dict(path='nonexistent_dir/pred/e.npz', cfg='nonexistent_dir/cfg_effective.json')}})
        m = score.missing_inputs(cfg, '/nonexistent_out', [ref])
        self.assertEqual({x['what'] for x in m}, {'scoring_cfg', 'truth', 'emulator prediction emu_s1', 'emulator cfg emu_s1'})


def tiny_cfg(d, P=(200,), status='FROZEN-TINY-TEST'):
    """A tiny production-like cfg written into d (for lineage / predict tests)."""
    base = json.loads((HERE / 'cfg_n17sgle_smoke.json').read_text())
    ev = dict(base['eval'], L=16, chains=6, truth_chains=6, burn=10, periods=[[p, 4] for p in P], window={str(p): [2, 2] for p in P},
              budget=dict(base['eval']['budget'], precheck=False), references=[])
    c = dict(base, status=status, eval=ev)
    for k in ('contract', 'emu_selection', 'classical_info'):
        c[k] = str((HERE / base[k]).resolve())
    c['emu'] = dict(base['emu'], net=str((HERE / base['emu']['net']).resolve()))
    f = Path(d) / 'cfg.json'; f.write_text(json.dumps(c, indent=1))
    import n17
    return n17.load_cfg(f)


class TestR2A(unittest.TestCase):
    """Regression tests of the Audit r2-A findings (each fails on the pre-r2a code)."""

    def _run_dir(self, P=(200, 400)):
        if not (HERE / 'tests' / 'fixtures' / 'fit_A1_smoke_r5.json').exists():
            self.skipTest('test fixture not released (smoke fit record tests/fixtures/fit_A1_smoke_r5.json)')
        import tempfile
        import n17
        import score
        d = Path(tempfile.mkdtemp()); cfg = tiny_cfg(d, P); (d / 'pred').mkdir()
        fit = json.loads((HERE / 'tests' / 'fixtures' / 'fit_A1_smoke_r5.json').read_text()); fit['lineage'] = n17.stamp(cfg)
        (d / 'fit_A1.json').write_text(json.dumps(fit))
        sel = dict(scope='final', chosen='A1', candidates={}, label='test', lineage=n17.stamp(cfg, [d / 'fit_A1.json']))
        (d / 'selection.json').write_text(json.dumps(sel))
        for p in P:
            f = score.pred_file(d, 'A1', p, 16); np.savez(f, m=np.zeros(3))
            ident = json.loads(json.dumps(n17.pred_ident(cfg, d, 'A1', p), default=str))
            Path(str(f) + '.json').write_text(json.dumps(dict(sha256=score.sha256(f), ident=ident)))
        return d, cfg

    def test_B01_lineage_refuses_foreign_completed_outputs(self):
        import n17
        import score
        d, cfg = self._run_dir()
        self.assertEqual(n17.validate_lineage(cfg, d, 'A1'), [])                      # the same run: accepted
        side = Path(str(score.pred_file(d, 'A1', 400, 16)) + '.json'); keep = side.read_text()
        s = json.loads(keep); s['ident']['fit_sha256'] = 'old-model-digest'; side.write_text(json.dumps(s))
        self.assertTrue(any('P400' in b for b in n17.validate_lineage(cfg, d, 'A1')))   # one period from an old fit
        with self.assertRaises(RuntimeError):
            score.stage_lock(cfg, cfg['_path'], d, 'A1', lambda *a: None)              # the lock refuses it
        side.unlink()
        self.assertTrue(any('without its sidecar' in b for b in n17.validate_lineage(cfg, d, 'A1')))
        side.write_text(keep); self.assertEqual(n17.validate_lineage(cfg, d, 'A1'), [])
        f = d / 'fit_A1.json'; r = json.loads(f.read_text()); r['th']['a2'][0] += 1e-3; f.write_text(json.dumps(r))   # fit changed
        bad = n17.validate_lineage(cfg, d, 'A1'); self.assertTrue(bad and any('fit' in b for b in bad))
        d, cfg = self._run_dir(); c = json.loads(Path(cfg['_path']).read_text()); c['static']['n_sobol'] += 1
        Path(cfg['_path']).write_text(json.dumps(c, indent=1)); cfg = n17.load_cfg(cfg['_path'])                # cfg changed
        with self.assertWarnsRegex(UserWarning, 'cfg_sha256'):           # config / code hashes are not pinned in the released code: a warning
            n17.validate_lineage(cfg, d, 'A1')

    def test_B01_predict_refuses_completed_foreign_prediction(self):
        import n17
        import score
        d, cfg = self._run_dir(P=(200,))
        f = score.pred_file(d, 'A1', 200, 16); side = Path(str(f) + '.json'); s = json.loads(side.read_text())
        s['ident']['cfg'] = 'other'; side.write_text(json.dumps(s))
        with self.assertRaises(SystemExit) as e:
            n17.stage_predict(cfg, d, 'A1', lambda *a: None)
        self.assertIn('predict refused', str(e.exception))

    @needs_cluster_code
    def test_B02_parallel_jobs_never_share_a_card(self):
        """Two real Bash job subshells running st() (n17_seq.sh, sourced) with a fake card list: while the first job
        runs, the second must get the other card (the claim owner must be the job subshell, not a dead substitution)."""
        import tempfile
        d = Path(tempfile.mkdtemp()); stub = d / 'stub.py'
        stub.write_text("import os, sys, time\nopen(os.environ['N17_STUB_LOG'], 'a').write(os.environ.get('CUDA_VISIBLE_DEVICES', '') + '\\n'); time.sleep(4)\n")
        out = d / 'OUT'; out.mkdir(); log = d / 'cards.log'
        sh = (f'export N17_FAKE_CARDS="0 1" N17_STUB_LOG={log} N17_N17={stub} N17_PY={sys.executable} N17_BUSY_WAIT_S=1; '
              f'N17_SEQ_LIB=1 source {HERE}/n17_seq.sh {out} {d}/cfg.json "0 1"; '
              f'( st "" gpu jobA x ) & ( sleep 1; st "" gpu jobB x ) & wait')
        r = subprocess.run(['bash', '-c', sh], capture_output=True, text=True, timeout=120)
        cards = log.read_text().split()
        self.assertEqual(len(cards), 2, r.stdout + r.stderr); self.assertNotEqual(cards[0], cards[1])

    @needs_cluster_code
    def test_B02_release_only_by_owner(self):
        import tempfile
        import cardpolicy as cp
        out = tempfile.mkdtemp(); self.assertTrue(cp.claim(out, 'h', 0, os.getpid()))
        self.assertFalse(cp.release(out, 'h', 0, 12345)); self.assertTrue(cp.release(out, 'h', 0, os.getpid()))

    def test_M01_cache_key_covers_Tc_source_and_contract(self):
        import copy
        import tempfile
        import n17
        cfg = n17.load_cfg(HERE / 'cfg_main.json'); man = [dict(val_idx_sha256='a'), dict(val_idx_sha256='b')]
        if not n17.rel(cfg, cfg['classical_info']).exists():
            self.skipTest('job records not released (head-to-head classical_info.json)')
        d = Path(tempfile.mkdtemp()); other = d / 'ci.json'
        ci = json.loads(n17.rel(cfg, cfg['classical_info']).read_text()); ci['note_test'] = 'different GP-FSS record'; other.write_text(json.dumps(ci))
        c2 = copy.deepcopy(cfg); c2['classical_info'] = str(other)
        k1 = n17.cache_key(cfg, 'lik', False, data_id=n17.data_identity(cfg, 2.2697, man))
        k2 = n17.cache_key(c2, 'lik', False, data_id=n17.data_identity(c2, 2.2697, man))
        k3 = n17.cache_key(cfg, 'lik', False, data_id=n17.data_identity(cfg, 2.2691853, man))
        k4 = n17.cache_key(cfg, 'lik', False, data_id=n17.data_identity(cfg, 2.2697, [dict(val_idx_sha256='a'), dict(val_idx_sha256='c')]))
        self.assertEqual(len({k1, k2, k3, k4}), 4)
        self.assertIn('../headtohead/h2hlib/stats.py', n17.CACHE_FILES['static'])

    def test_M02_existing_reference_provenance(self):
        import tempfile
        from h2hlib import lock as hlock
        import score
        b = Path(tempfile.mkdtemp()); (b / 'pred').mkdir(); (b / 'truth').mkdir(); (b / 'cfg_effective.json').write_text('{}')
        np.savez(b / 'pred' / 'emu_s1_P200_L16.npz', m=np.zeros(3))
        dg, _ = hlock.create(b / 'LOCK.json', b, ['pred/*.npz'], [], b / 'cfg_effective.json', ['truth/*.npz'])
        np.savez(b / 'truth' / 'truth_P200_L16.npz', m=np.ones(3), lock_sha=dg)
        hlock.write_truth_manifest(b, ['truth/truth_P200_L16.npz'], dg)
        ok = score.source_provenance(b, ['pred/emu_s1_P200_L16.npz'], ['truth/truth_P200_L16.npz']); self.assertTrue(ok['ok'], ok)
        np.savez(b / 'pred' / 'emu_s1_P200_L16.npz', m=np.ones(3))                                   # tampered prediction
        self.assertFalse(score.source_provenance(b, ['pred/emu_s1_P200_L16.npz'])['ok'])
        self.assertFalse(score.source_provenance(b, ['pred/other.npz'])['ok'])                       # not a member
        np.savez(b / 'truth' / 'truth_P200_L16.npz', m=np.ones(3), lock_sha='0' * 64)                # truth changed / unbound
        self.assertFalse(score.source_provenance(b, [], ['truth/truth_P200_L16.npz'])['ok'])
        (b / 'LOCK.json').unlink(); self.assertFalse(score.source_provenance(b, [], [])['ok'])     # no LOCK

    def test_M03_convergence_is_recorded_and_decides_the_base(self):
        th = th_of(lG=(math.log(.1), .2, 0, 0)); fr, T = synth(th, [2.2, 2.5], 4, 4, 20, 6, 10)
        pairs = lik.build_pairs([(fr, T, 'eq')], 1); spec = lik.pack_spec(False, 1)
        th1 = {k: (v[:2] if v.dim() else v) for k, v in th.items()}; th1['la4'] = torch.tensor([.5, 0.], dtype=F); th1.pop('a4')
        _, h = lik.fit_lbfgs(th1, spec, pairs, 2.27, 'em', 1, log=lambda *a: None)
        self.assertFalse(h['converged']); self.assertTrue(h['budget_exhausted']); self.assertGreater(h['grad_max_abs'], h['gtol'])
        _, h2 = lik.fit_lbfgs(th1, spec, pairs, 2.27, 'em', 200, log=lambda *a: None)
        self.assertTrue(h2['converged'], h2)
        mk = lambda c: dict(opt=dict(converged=c))
        self.assertEqual(lik.choose_base(dict(L1_em=mk(True), L2_final=mk(True))), ('L2', False))
        self.assertEqual(lik.choose_base(dict(L1_em=mk(True), L2_final=mk(False))), ('L1', False))
        self.assertEqual(lik.choose_base(dict(L1_em=mk(False), L2_final=mk(False))), ('L2', True))
        self.assertEqual(lik.choose_base(dict(L1_em=mk(False))), ('L1', True))


@needs_cluster_code
class TestCardPolicy(unittest.TestCase):
    def test_retry_elsewhere_quarantine_and_exhaustion(self):
        """GPU fault policy: a failed job never returns to its card; a card with failures of 2 distinct jobs is
        quarantined (and skipped by other jobs); a job failed on 3 distinct cards is exhausted; a fit failure moves
        the job's stage checkpoints aside."""
        import tempfile
        import cardpolicy as cp
        out = tempfile.mkdtemp(); uu = {0: 'U0', 1: 'U1', 2: 'U2', 3: 'U3'}
        pk = lambda job, busy=(): cp.pick(out, job, [0, 1, 2, 3], host='h', uuid=lambda g: uu[g], is_busy=lambda g: g in busy)
        self.assertEqual(pk('fit_A1'), 0)
        Path(out, 'stage_lik_A1.pt').write_text('x')
        cp.record_fail(out, 'fit_A1', 'h', 0, 'U0', 1)
        self.assertFalse(Path(out, 'stage_lik_A1.pt').exists())
        self.assertEqual(pk('fit_A1'), 1)                     # not back on card U0
        self.assertEqual(pk('gate_A1'), 0)                    # another job may still use U0 (one failure only)
        self.assertEqual(pk('fit_A1', busy=(1,)), 2)          # busy card skipped
        self.assertIsNone(pk('fit_A1', busy=(1, 2, 3)))       # nothing usable now -> wait
        cp.record_fail(out, 'gate_A1', 'h', 0, 'U0', 1)       # second distinct job on U0 -> quarantine
        self.assertTrue(cp.quarantined(out, 'h', 'U0')); self.assertEqual(pk('predict'), 1)
        cp.record_fail(out, 'fit_A1', 'h', 1, 'U1', 1); cp.record_fail(out, 'fit_A1', 'h', 2, 'U2', 1)
        with self.assertRaises(SystemExit):
            pk('fit_A1')
        Path(out, 'pred').mkdir(); Path(out, 'pred', 'a.npz.ckpt').write_text('x'); Path(out, 'stage_lik_A2.pt').write_text('y')
        self.assertEqual([p.name for p in cp.job_artifacts(out, 'predict')], ['a.npz.ckpt'])
        self.assertEqual([p.name for p in cp.job_artifacts(out, 'fit_A2')], ['stage_lik_A2.pt']); self.assertEqual(cp.job_artifacts(out, 'gate_A2'), [])
        self.assertTrue(cp.claim(out, 'h', 1, os.getpid())); self.assertFalse(cp.claim(out, 'h', 1, os.getpid()))   # live owner: refused
        cp.release(out, 'h', 1); self.assertTrue(cp.claim(out, 'h', 1, 999999999))                               # dead owner: stale
        self.assertTrue(cp.claim(out, 'h', 1, os.getpid()))
        cp.record_done(out, 'predict', 'h', 3, 'U3')
        self.assertEqual(json.loads(Path(out, 'cards', 'done', 'predict.json').read_text())['uuid'], 'U3')


class TestM06NumericalTrials(unittest.TestCase):
    """M06 (audit 2026-12-01): a non-finite / over-budget moment-closure trial point is rejected like a non-finite
    objective; a numerical failure at the final L2 solution falls back (recorded) to L1; generic errors propagate."""

    @staticmethod
    def toy():   # the audit's float64 toy pair (1 x 1 x 2 x 2), a2 = 1, la4 = 0, K1 = K2 = 0
        y0 = torch.tensor([[[[.1, -.2], [.3, .05]]]], dtype=F); y1 = torch.tensor([[[[.15, -.1], [.2, 0.]]]], dtype=F)
        pairs = [dict(y0=y0, y1=y1, T=torch.tensor([2.3], dtype=F), kind='eq', l=2)]
        th = dict(a2=torch.tensor([1.], dtype=F), la4=torch.tensor([0.], dtype=F), K1=torch.tensor([0.], dtype=F),
                  lG=torch.tensor([math.log(.1)], dtype=F))
        return pairs, lik.pack_spec(False, 0), th

    def test_mc_steps_checks_before_int(self):
        for bad in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(lik.NumericalTrialError) as cm:
                lik.mc_steps(torch.tensor(bad, dtype=F), 8)
            self.assertEqual(cm.exception.kind, 'nonfinite_lam0')
        with self.assertRaises(lik.NumericalTrialError) as cm:   # huge finite lam0: budget gate, not a giant / truncated K
            lik.mc_steps(torch.tensor(1e300, dtype=F), 8)
        self.assertEqual(cm.exception.kind, 'substep_budget')
        self.assertEqual(lik.mc_steps(torch.tensor(3.2, dtype=F), 8), 8)
        self.assertEqual(lik.mc_steps(torch.tensor(30.2, dtype=F), 8), 61)
        self.assertEqual(lik.mc_steps(torch.tensor(30.2, dtype=F), 8, k_max=61), 61)
        with self.assertRaises(lik.NumericalTrialError):
            lik.mc_steps(torch.tensor(30.6, dtype=F), 8, k_max=61)
        self.assertTrue(issubclass(lik.NumericalTrialError, FloatingPointError))

    @staticmethod
    def wellposed():   # the M03 synthetic data set (finite optimum; the 4-site toy's quasi-NLL is unbounded in lG)
        th = th_of(lG=(math.log(.1), .2, 0, 0)); fr, T = synth(th, [2.2, 2.5], 4, 4, 20, 6, 10)
        th1 = {k: (v[:2] if v.dim() else v) for k, v in th.items()}; th1['la4'] = torch.tensor([.5, 0.], dtype=F); th1.pop('a4')
        return lik.build_pairs([(fr, T, 'eq')], 1), lik.pack_spec(False, 1), th1

    def _fit_with_injection(self, inject, mode='mc', iters=100):
        """Real fit_lbfgs; objective call number 2 (the first line-search trial) sees lG[0] (or a2[0]) replaced."""
        pairs, spec, th = self.wellposed(); real = lik.objective; n = [0]

        def obj(thx, *a, **k):
            n[0] += 1
            if n[0] == 2 and inject is not None:
                key, val = inject; thx = dict(thx); x = thx[key]
                thx[key] = x - x.detach() + torch.cat([torch.full_like(x[:1], val), x[1:].detach()])   # trial coordinate only
            return real(thx, *a, **k)
        lik.objective = obj
        try:
            return lik.fit_lbfgs(th, spec, pairs, 2.27, mode, iters, log=lambda *a: None, K=8)
        finally:
            lik.objective = real

    def test_toy_overflow_trial_is_a_numerical_trial_error(self):
        """The audit's reproduction: finite initial closure value, then lG[0] = 710 -> previously OverflowError."""
        pairs, spec, th = self.toy()
        v0, _ = lik.objective(lik.unpack(lik.pack(th, spec), spec), pairs, 2.27, 'mc', K=8)
        self.assertTrue(math.isfinite(v0))
        bad = dict(th, lG=torch.tensor([710.], dtype=F))
        with self.assertRaises(lik.NumericalTrialError) as cm:
            lik.objective(lik.unpack(lik.pack(bad, spec), spec), pairs, 2.27, 'mc', K=8)
        self.assertEqual(cm.exception.kind, 'nonfinite_lam0')

    def test_finite_init_overflow_trial_then_recovery(self):
        ref_th, ref = self._fit_with_injection(None)
        self.assertTrue(ref['converged'], ref); self.assertEqual(ref['n_rejected'], 0); self.assertEqual(ref['rejected_by_kind'], {})
        for inj, kind in ((('lG', 710.), 'nonfinite_lam0'), (('lG', float('nan')), 'nonfinite_lam0'),
                          (('lG', float('inf')), 'nonfinite_lam0'), (('a2', 1e300), 'substep_budget')):
            t, h = self._fit_with_injection(inj)
            self.assertEqual(h['rejected_by_kind'], {kind: 1}, inj)
            self.assertEqual(h['n_rejected'], 1)
            self.assertTrue(math.isfinite(h['last']), inj)                        # recovered to a finite solution
            self.assertTrue(all(torch.isfinite(x).all() for x in t.values()))
            self.assertTrue(h['converged'], (inj, h))                             # gradient criterion still decides convergence
            self.assertAlmostEqual(h['last'], ref['last'], delta=1e-6)            # same optimum as the clean run

    def test_generic_errors_are_not_swallowed(self):
        pairs, spec, th = self.toy(); real = lik.objective; n = [0]

        def obj(*a, **k):
            n[0] += 1
            if n[0] == 2:
                raise ValueError('implementation bug')
            return real(*a, **k)
        lik.objective = obj
        try:
            with self.assertRaises(ValueError):
                lik.fit_lbfgs(th, spec, pairs, 2.27, 'mc', 20, log=lambda *a: None)
        finally:
            lik.objective = real

    def _stage(self, lc_extra=None, patch=None):
        import n17
        th = th_of(lG=(math.log(.1), .2, 0, 0)); fr, T = synth(th, [2.2, 2.5, 2.8, 3.1], 2, 4, 20, 6, 10)
        pairs = lik.build_pairs([(fr, T, 'eq')], 1)
        lc = dict(w_q=.25, chunk=8, iters_em=30, iters_mc=20, iters_kcheck=5, K=4, K_check=8, K_rel_tol=.02, fit_kessler=False, gtol=1e-4)
        lc.update(lc_extra or {}); logs = []
        real = lik.fit_lbfgs
        if patch:
            lik.fit_lbfgs = patch(real)
        try:
            return n17.likelihood_stage(pairs, pairs, False, lik.pack_spec(False, 3), 2.27, lc, 'Ax', logs.append), logs
        finally:
            lik.fit_lbfgs = real

    def test_final_L2_failure_falls_back_to_recorded_L1(self):
        (rows, L, base, th), logs = self._stage(dict(K_max=1e-9))   # every L2 point over budget, incl. the solution
        self.assertTrue(base.startswith('L1_em'), base)
        self.assertEqual(L['L2_error_kind'], 'substep_budget'); self.assertIn('budget', L['L2_error'])
        self.assertNotIn('L2_final', L); self.assertIn('L1_em', L)
        self.assertEqual(lik.th_to_json(th), L['L1_em']['th'])
        self.assertTrue(any('L2 failed' in m for m in logs))

    def test_all_unfit_is_a_recorded_failure_not_a_success(self):
        import n17
        import gate

        def p(real):
            def f(th0, spec, pairs, Tc, mode, *a, **k):
                if mode in ('em', 'mc'):
                    raise lik.NumericalTrialError('injected', 'nonfinite_lam0')
                return real(th0, spec, pairs, Tc, mode, *a, **k)
            return f
        with self.assertRaises(n17.LikelihoodFailure):
            self._stage(patch=p)
        d = HERE.parent.parent / 'audit' / 'full_followups_20261201' / 'fix_scratch'
        d.mkdir(parents=True, exist_ok=True)
        import tempfile
        out = tempfile.mkdtemp(dir=d)
        rec = n17.numerical_fit_failure(out, 'Ax', dict(cand=dict(id='Ax')), 'likelihood', n17.LikelihoodFailure('L1 (em): x'), lambda *a: None)
        self.assertTrue(json.loads(Path(out, 'fit_Ax.json').read_text())['numerical_failure'].startswith('likelihood'))
        g = gate.run_gate(None, [], {}, 2.27, 'sgle|Ax', rec, log=lambda *a: None)
        self.assertFalse(g['passed']); self.assertFalse(g['G5']['ok'])
        # a generic error inside the L2 fit is NOT turned into the L1 fallback
        def q(real):
            def f(th0, spec, pairs, Tc, mode, *a, **k):
                if mode == 'mc':
                    raise RuntimeError('bug')
                return real(th0, spec, pairs, Tc, mode, *a, **k)
            return f
        with self.assertRaises(RuntimeError):
            self._stage(patch=q)
        import shutil
        shutil.rmtree(out)


class TestAudit1205(unittest.TestCase):
    """Audit final audit 2026-12-05 (FINDINGS_CODE.md sections 6, 8): N17-01 primary = fresh truth only; N17-02 study
    root of the RNG labels; section 8 budget naming; UUID card pinning (nodeA dead GPU 3)."""

    def test_N17_01_primary_block_contains_only_fresh_truth_units(self):
        import score
        fresh = dict(reference='fresh', kind='fresh', P={}); ex = [dict(reference='N12_c0', kind='existing', P={}), dict(reference='N8', kind='existing', P={})]
        prim, reev = score.split_blocks([ex[0], fresh, ex[1]])
        self.assertEqual([R['reference'] for R in prim], ['fresh']); self.assertEqual([R['reference'] for R in reev], ['N12_c0', 'N8'])
        with self.assertRaises(RuntimeError):
            score.split_blocks(ex)                                         # no fresh reference -> refused
        with self.assertRaises(RuntimeError):
            score.split_blocks([fresh, dict(reference='x', kind='other', P={})])
        md = score.render(dict(lock_sha256='0' * 64, cand='A1', selection_label='t', primary=[], reevaluation_existing_refs=[]))
        self.assertLess(md.index('# PRIMARY'), md.index('# RE-EVALUATION ON EXISTING REFERENCES'))
        import n17
        cfg = n17.load_cfg(HERE / 'cfg_main.json')
        self.assertEqual([r['kind'] for r in cfg['eval']['references']].count('fresh'), 1)

    def test_N17_02_rng_root_label_stream_and_resume(self):
        import tempfile
        import n17
        import score
        dxi = score.import_dxi()
        c1 = dict(eval=dict(rng_root='rootA')); c2 = dict(eval=dict(rng_root='rootB'))
        self.assertEqual(n17.pred_label(c1, 'A1', 200, 128), ('rootA', 'A1', 'P200', 128))
        self.assertNotEqual(n17.pred_label(c1, 'A1', 200, 128), n17.pred_label(c2, 'A1', 200, 128))
        self.assertNotEqual(score.truth_label(c1, 'f' * 64, 200, 128), score.truth_label(c2, 'f' * 64, 200, 128))
        with self.assertRaises(RuntimeError):
            score.rng_root(dict(eval={}))
        main = n17.load_cfg(HERE / 'cfg_main.json'); self.assertTrue(score.rng_root(main) not in ('', 'sgle_baseline'))
        k = sgle.SGLEKernel(TH_SMOKE, 2.2697, 1.)
        p = dict(name='P8', kind='periodic', T_mid=2.27, amp=0.25, period=8, n_periods=3, rec_every=2, burn=4, window_start=1)
        a = dxi.run_driven('emu', k, 8, p, 3, 4, n17.pred_label(c1, 'A1', 8, 8), segmented=False)
        b = dxi.run_driven('emu', k, 8, p, 3, 4, n17.pred_label(c2, 'A1', 8, 8), segmented=False)
        self.assertFalse(np.array_equal(a['m'], b['m']))                  # another root -> another stream
        d = tempfile.mkdtemp(); ck = str(Path(d) / 'c.pt')
        with self.assertRaises(dxi.Interrupted):
            dxi.run_driven('emu', k, 8, p, 3, 4, n17.pred_label(c1, 'A1', 8, 8), ckpt=ck, seg_max=3, stop_after=2, remove_ckpt=False)
        r = dxi.run_driven('emu', k, 8, p, 3, 4, n17.pred_label(c1, 'A1', 8, 8), ckpt=ck, resume=[ck], seg_max=3)
        for q in a:
            self.assertTrue(np.array_equal(np.asarray(r[q]), np.asarray(a[q]), equal_nan=True), q)   # resume with the same root: unchanged (NaN = undefined S at L = 8)

    def test_section8_budget_is_named_and_required_at_freeze(self):
        import n17
        m = json.loads((HERE / 'cfg_main.json').read_text())['eval']
        self.assertNotIn('max_gpu_h', m); self.assertIn('operator', m['budget']['note']); self.assertIn('retries', m['budget']['note'])
        for k in ('est_budget_gpu_h', 'est_predict_gpu_h'):             # preflight 12-06: filled from the measured A6000 cost
            self.assertGreater(m['budget'][k], 0)
        self.assertGreater(m['budget']['est_budget_gpu_h'], m['budget']['est_predict_gpu_h']); self.assertIs(m['budget']['precheck'], True)
        cfg = n17.load_cfg(HERE / 'cfg_main.json'); cfg['status'] = 'FROZEN'
        import copy
        import tempfile
        import score
        man = Path(tempfile.mkdtemp()) / 'm.json'; root = n17.NEXT.parent; files = n17.freeze_required(cfg)[0]   # R06: the one required set
        man.write_text(json.dumps(dict(files={f: score.sha256(root / f) for f in files})))   # a complete, matching manifest
        self.assertEqual(n17.freeze_check(cfg, man), len(files))          # filled budget + complete manifest -> accepted
        for k in ('est_budget_gpu_h', 'est_predict_gpu_h'):
            c2 = copy.deepcopy(cfg); c2['eval']['budget'][k] = None
            with self.assertRaisesRegex(RuntimeError, 'eval.budget'):    # ... refused while a budget value is unset
                n17.freeze_check(c2, man)
        c3 = copy.deepcopy(cfg); c3['eval']['budget']['precheck'] = False
        with self.assertRaisesRegex(RuntimeError, 'eval.budget'):        # ... or the predict precheck is off
            n17.freeze_check(c3, man)

    def test_R06_freezelist_output_is_the_checkers_required_set(self):
        """Audit re-audit 12-05 R06: the generated candidate manifest lists the cfg itself, the existing references'
        scoring cfgs and the emulator protocol cfgs; the checker accepts it as complete (refusing only the unset budget);
        a manifest without one of them gives a warning (code / config hashes are not pinned in the released code); a
        secondary input missing (pending) is refused."""
        import copy
        import tempfile
        import n17
        cfg = n17.load_cfg(HERE / 'cfg_main.json'); cfg['status'] = 'FROZEN'; d = Path(tempfile.mkdtemp())
        cfg['eval']['budget']['est_budget_gpu_h'] = None   # preflight 12-06: the main budget is filled; unset here so the checker's last refusal is the budget
        n17.stage_freezelist(cfg, d, lambda *a: None); cand = json.loads((d / 'FREEZE_MANIFEST.candidate.json').read_text())
        need = ['studies/sgle_baseline/cfg_main.json', 'studies/driven_short_long/OUT_c0/cfg_effective.json', 'studies/driven_xi/OUT/cfg_effective.json']
        for f in need:
            self.assertIn(f, cand['files'])                                # before: cfg_main.json and both scoring cfgs were missing
        self.assertEqual(cand['pending'], []); self.assertEqual(sorted(cand['files']), n17.freeze_required(cfg)[0])
        with self.assertRaisesRegex(RuntimeError, 'eval.budget'):        # complete for the checker; only the null budget is refused
            n17.freeze_check(cfg, d / 'FREEZE_MANIFEST.candidate.json')
        for f in need:   # code / config hashes are not pinned in the released code: an incomplete manifest gives a warning
            m = d / 'm_wo.json'; m.write_text(json.dumps(dict(files={k: v for k, v in cand['files'].items() if k != f})))
            with self.assertWarnsRegex(UserWarning, 'does not list'), self.assertRaisesRegex(RuntimeError, 'eval.budget'):
                n17.freeze_check(cfg, m)
        c2 = copy.deepcopy(cfg); c2['eval']['references'][1]['scoring_cfg'] = 'cfg_effective_MISSING.json'
        n17.stage_freezelist(c2, d, lambda *a: None); cand2 = json.loads((d / 'FREEZE_MANIFEST.candidate.json').read_text())
        self.assertEqual(cand2['pending'], ['studies/driven_short_long/OUT_c0/cfg_effective_MISSING.json'])   # recorded, not dropped
        with self.assertRaisesRegex(RuntimeError, 'pending'):
            n17.freeze_check(c2, d / 'FREEZE_MANIFEST.candidate.json')

    @needs_cluster_code
    def test_uuid_pinning_and_dead_card(self):
        """Launcher pins by UUID; the dead card (unreadable UUID) is never picked; busy is checked by index."""
        import tempfile
        d = Path(tempfile.mkdtemp()); out = d / 'OUT'; out.mkdir()
        env = dict(os.environ, N17_FAKE_CARDS='2 3 4', N17_FAKE_DEAD='3', CUDA_VISIBLE_DEVICES='')
        r = subprocess.run([sys.executable, '-B', str(HERE / 'cardpolicy.py'), 'pick', '--out', str(out), '--job', 'j', '--gpus', '3 4', '--owner', str(os.getpid())],
                           capture_output=True, text=True, env=env)
        self.assertEqual((r.returncode, r.stdout.split()), (0, ['4', 'FAKE-4']), r.stderr)   # 3 dead -> skipped; prints index + UUID
        r = subprocess.run([sys.executable, '-B', str(HERE / 'cardpolicy.py'), 'pick', '--out', str(out), '--job', 'k', '--gpus', '3', '--owner', str(os.getpid())],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 3)                                  # only the dead card -> wait, never picked
        stub = d / 'stub.py'; log = d / 'cvd.log'
        stub.write_text("import os\nopen(os.environ['N17_STUB_LOG'], 'a').write(os.environ.get('CUDA_VISIBLE_DEVICES', '') + '\\n')\n")
        sh = (f'export N17_FAKE_CARDS="2 3 4" N17_FAKE_DEAD="3" N17_STUB_LOG={log} N17_N17={stub} N17_PY={sys.executable} N17_BUSY_WAIT_S=1; '
              f'N17_SEQ_LIB=1 source {HERE}/n17_seq.sh {d}/OUT2 {d}/cfg.json "3 4"; st "" gpu jobA x')
        r = subprocess.run(['bash', '-c', sh], capture_output=True, text=True, timeout=120)
        self.assertEqual(log.read_text().split(), ['FAKE-4'], r.stdout + r.stderr)          # CUDA_VISIBLE_DEVICES = the UUID
        rec = json.loads((d / 'OUT2' / 'cards' / 'done' / 'jobA.json').read_text())
        self.assertEqual((rec['gpu'], rec['uuid']), (4, 'FAKE-4'))


class TestGuard(unittest.TestCase):
    def test_guard_blocks_truth(self):
        code = ("import sys; sys.path.insert(0, %r); import n17, tempfile; d = tempfile.mkdtemp(); n17.guard(d, 't');\n"
                "try:\n    open('/nonexistent/x/truth/a.npz')\nexcept PermissionError: print('BLOCKED')\nexcept FileNotFoundError: print('OPENED')") % str(HERE)
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=dict(os.environ, H2H_DEVICE='cpu'))
        self.assertIn('BLOCKED', r.stdout, r.stderr)


if __name__ == '__main__':
    unittest.main()
