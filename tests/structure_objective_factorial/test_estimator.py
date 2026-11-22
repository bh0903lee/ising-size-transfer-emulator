"""Gradient-estimator tests against analytically / exactly known gradients.

1. truncated_credit equals a brute-force double loop.
2. Two-state Markov chain: closed-form d pi_1 / d theta; truncated score-function estimate unbiased for long K, truncation
   bias quantified for short K.
3. Exact 625-state FEmu system (exact2x2): linear statistic, K long vs short.
4. Jackknife and the unbiased R diagnostic on synthetic chains with known moments: plug-in biased, jackknifed not.
5. R1Objective (all 7 statistics) vs the exact gradient of R on the exact system, small but production-like (C = 192,
   real stat_scales, lags 4/16, W = 32) — the long production-condition runs are in gate_estimator.py.
6. Memory plan: a tiny budget forces chain splitting; the accumulated gradient equals the unsplit one.
7. Non-finite statistics raise NonFiniteError instead of being silently replaced.
"""
import os, sys, math, unittest
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import isingemu  # noqa: E402
isingemu.use('structure_objective_factorial')
import fcore, exact2x2  # noqa: E402
from fmodel import FEmu  # noqa: E402
from rollout_stats import (truncated_credit, stationary_grad_estimate, R1Objective, MemPlan, surrogate_backward, rollout_frames,  # noqa: E402
                NonFiniteError, check_finite)

CUDA = torch.cuda.is_available() and os.environ.get('ISEMU_DEVICE', 'cuda') != 'cpu'   # the study is CUDA-only
DEV = 'cuda' if CUDA else 'cpu'
SCALES = {'U4': 0.01, 'logm2': 0.02, 'e': 0.005, 'logS1': 0.03, 'logS11': 0.03, 'rho': 0.02}


class TestCredit(unittest.TestCase):
    def test_bruteforce(self):
        torch.manual_seed(0)
        N, K, first = 17, 5, 7
        r = torch.randn(N, 3)
        c = truncated_credit(r, K, first)
        for s in range(N):
            us = [u for u in range(s + 1, min(s + K, N) + 1) if u >= first]
            ref = sum(r[u - 1] for u in us) if us else torch.zeros(3)
            self.assertTrue(torch.allclose(c[s], ref, atol=1e-6), s)


class TestTwoState(unittest.TestCase):
    """P = [[1-a, a], [b, 1-b]], a = sigmoid(th0), b = sigmoid(th1); pi_1 = a / (a + b); f = 1[state = 1]."""

    def run_est(self, th, K, W, B, seed):
        g = torch.Generator().manual_seed(seed)
        a, b = torch.sigmoid(th[0]), torch.sigmoid(th[1])
        pi1 = float(a / (a + b))
        x = (torch.rand(B, generator=g) < pi1).long()
        N = K + W
        xs, lps = [x], []
        for _ in range(N):
            p1 = torch.where(x == 0, a, 1 - b).detach()
            xn = (torch.rand(B, generator=g) < p1).long()
            lp = torch.where(x == 0, torch.where(xn == 1, torch.log(a), torch.log(1 - a)),
                             torch.where(xn == 1, torch.log(1 - b), torch.log(b)))
            lps.append(lp)
            xs.append(xn)
            x = xn
        f = torch.stack(xs[1:]).float()
        cred = truncated_credit(f - pi1, K, K + 1)
        sur = sum((torch.stack(lps)[s] * cred[s]).sum() for s in range(N)) / (B * W)
        return torch.autograd.grad(sur, th)[0]

    def test_unbiased_and_truncation_bias(self):
        th = torch.tensor([-1.0, -0.3], requires_grad=True)
        a, b = torch.sigmoid(th[0]), torch.sigmoid(th[1])
        exact = torch.autograd.grad(a / (a + b), th)[0]
        lam2 = 1 - float(a + b)
        res = {}
        for K in (1, 2, 4, 30):
            ests = torch.stack([self.run_est(th, K, 40, 20000, 100 * K + r) for r in range(20)])
            res[K] = (ests.mean(0), ests.std(0) / math.sqrt(len(ests)))
            print(f'two-state K={K:2d} est {res[K][0].numpy()} +- {res[K][1].numpy()} exact {exact.numpy()} (|lam2|^K = {abs(lam2) ** K:.2e})')
        m, se = res[30]
        self.assertTrue(bool((((m - exact) / se).abs() < 4).all()))
        err = {K: float((res[K][0] - exact).norm() / exact.norm()) for K in res}
        self.assertGreater(err[1], err[30])


class TestJackknife(unittest.TestCase):
    """Synthetic per-chain means with known expectations: E[m2] = 1, E[m4] = 2 (U4 = 1/3), so plug-in U4 is biased at small n."""

    def test_jackknife_and_unbiased_R(self):
        obs = fcore.Obs((4,))
        rs = np.random.RandomState(0)
        n, reps = 30, 4000
        mu = np.array([1.0, 2.0, 0.5, 1.0, 1.0, 0.3])
        cov = np.diag([0.5, 4.0, 0.01, 0.2, 0.2, 0.1])
        cov[0, 1] = cov[1, 0] = 1.2
        G = fcore.stats_from_moments(torch.as_tensor(mu), obs).numpy()
        plug, jk = [], []
        for _ in range(reps):
            x = torch.as_tensor(rs.multivariate_normal(mu, cov, size=n))
            plug.append(fcore.stats_from_moments(x.mean(0), obs).numpy())
            jk.append(fcore.jackknife_stats(x[None], obs)[0].numpy())
        plug, jk = np.array(plug), np.array(jk)
        se = jk.std(0) / math.sqrt(reps)
        bp, bj = plug.mean(0) - G, jk.mean(0) - G
        print('jackknife: plug-in bias', np.round(bp, 5), 'jackknife bias', np.round(bj, 5), 'SE', np.round(se, 5))
        nonlin = [0, 1, 3, 4, 5]                                  # U4, logm2, logS1, logS11, rho4
        self.assertTrue(np.all(np.abs(bj[nonlin]) < 4 * se[nonlin]))
        self.assertGreater(np.abs(bp[0]), 4 * se[0])               # plug-in U4 bias visible at n = 30
        # unbiased quadratic R from two independent groups vs plug-in squared residual (target = truth)
        ru, rp = [], []
        for _ in range(reps):
            xa = torch.as_tensor(rs.multivariate_normal(mu, cov, size=n))
            xb = torch.as_tensor(rs.multivariate_normal(mu, cov, size=n))
            ra = fcore.jackknife_stats(xa[None], obs)[0].numpy() - G
            rb = fcore.jackknife_stats(xb[None], obs)[0].numpy() - G
            ru.append(ra * rb)
            rp.append((fcore.stats_from_moments(torch.cat([xa, xb]).mean(0), obs).numpy() - G) ** 2)
        ru, rp = np.array(ru), np.array(rp)
        self.assertTrue(np.all(np.abs(ru.mean(0)) < 4 * ru.std(0) / math.sqrt(reps)))     # exact R = 0
        self.assertTrue(np.all(rp.mean(0) > 0))


@unittest.skipUnless(CUDA, 'needs CUDA (skipped when ISEMU_DEVICE=cpu or CUDA is unavailable)')
class TestEmulatorExact(unittest.TestCase):
    def setUp(self):
        torch.backends.cudnn.deterministic = True     # deterministic net and estimates
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats()
        self.S = exact2x2.all_states(DEV)

    def test_linear_statistic_repeatable(self):
        """Two estimates with the same seeds are bit-identical (no hidden nondeterminism)."""
        a = exact2x2.sticky_net(4, keep=0.85, steps=50, device=DEV)
        b = exact2x2.sticky_net(4, keep=0.85, steps=50, device=DEV)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters())))
        S = self.S
        out = []
        for net in (a, b):
            g = torch.Generator(device=DEV).manual_seed(3)
            ys0 = S[torch.randint(0, 625, (512,), device=DEV, generator=g)][:, None]
            gr, _ = stationary_grad_estimate(net, ys0, torch.full((512,), 2.4, device=DEV), lambda fr: fr.mean((2, 3)) ** 2, 8, 8, g)
            out.append(gr.clone())
        self.assertTrue(torch.equal(out[0], out[1]))

    def test_linear_statistic(self):
        net = exact2x2.sticky_net(4, keep=0.85, steps=300, device=DEV)
        S = self.S
        T = 2.4
        m2 = S.mean((1, 2)).double() ** 2
        Em2, exact, P = exact2x2.exact_grad(net, T, S, lambda P: (exact2x2.stationary(P) * m2).sum())
        exact = exact.float()
        pi = exact2x2.stationary(P)
        ev = torch.linalg.eigvals(P).abs().sort(descending=True).values
        print(f'2x2 emulator: |lambda_2| = {float(ev[1]):.3f}, E m2 = {Em2:.4f}')
        g = torch.Generator(device=DEV).manual_seed(11)
        B = 4096
        # K = 80 makes the truncation bias negligible (|lambda_2|^80 ~ 5e-4 vs 0.8 % at K = 40); 40 replicates; the
        # whole computation is seeded and runs under cudnn.deterministic, so the printed numbers are identical every run.
        res = {}
        for K in (2, 80):
            ests = []
            for r in range(40):
                idx = torch.multinomial(pi.float().clamp_min(0), B, replacement=True, generator=g)
                gr, _ = stationary_grad_estimate(net, S[idx][:, None], torch.full((B,), T, device=DEV),
                                                 lambda fr: fr.mean((2, 3)) ** 2, K, 16, g, baseline=Em2)
                ests.append(gr.clone())
            E = torch.stack(ests)
            m, se = E.mean(0), E.std(0) / math.sqrt(len(E))
            z = (m - exact) / se.clamp_min(1e-12)
            rel = float((m - exact).norm() / exact.norm())
            cos = float(torch.nn.functional.cosine_similarity(m, exact, 0))
            print(f'  K={K:2d}: rel. error {rel:.3f}, cosine {cos:.4f}, mean z^2 {float((z ** 2).mean()):.2f} over {len(z)} params; '
                  f'peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
            res[K] = (float((z ** 2).mean()), cos, E.sum().item())
            if K == 80:
                self.assertLess(float((z ** 2).mean()), 2.0)
                self.assertGreater(cos, 0.95)
        self.assertGreater(res[2][0], 10 * res[80][0])                     # truncation bias visible at K = 2

    def test_r1_objective(self):
        """Estimator near production conditions (C=192, real scales, lags 4/16, W=32, mismatch 1 scale) vs exact gradient."""
        net = exact2x2.sticky_net(1, device=DEV)
        S = self.S.double()
        obs = fcore.Obs((4, 16))
        temps = [2.3, 2.7]
        names = fcore.stat_names(obs)
        key = lambda n: 'rho' if n.startswith('rho') else n
        sc = torch.tensor([SCALES[key(n)] for n in names], dtype=torch.float64, device=DEV)
        net.double()
        with torch.no_grad():
            G0 = torch.stack([fcore.stats_from_moments(exact2x2.moments(exact2x2.full_kernel(net, T, S), S, obs), obs) for T in temps])
        ref = G0 + sc
        Rex, gex = 0., 0.
        for i, T in enumerate(temps):
            fun = lambda P, i=i: (((fcore.stats_from_moments(exact2x2.moments(P, S, obs), obs) - ref[i]) / sc) ** 2).mean() / len(temps)
            v, gr, _ = exact2x2.exact_grad(net, T, S, fun)
            Rex += v
            gex = gex + gr
        net.float()
        cfg = dict(lags=[4, 16], stat_weights={}, stat_scales=SCALES, sizes=[4], temps=temps, chains=192, K={'4': 64}, W=32,
                   burn={'4': 400}, mem_gb=0.5)
        obj = R1Objective(net, {4: dict(fnames=np.array(obs.fnames), temps=np.array(temps), stats=ref.cpu().numpy())}, cfg, 'test', DEV)
        ests, Ru = [], []
        for r in range(150):
            for p in net.parameters():
                p.grad = None
            d = obj.step(net, 1.0)
            ests.append(torch.cat([p.grad.reshape(-1) for p in net.parameters()]).double())
            Ru.append(d['R_unbiased'])
        E = torch.stack(ests)
        mu, sd = E.mean(0), E.std(0)
        z = (mu - gex) / (sd / math.sqrt(len(E))).clamp_min(1e-30)
        rel = float((mu - gex).norm() / gex.norm())
        cos = float(torch.nn.functional.cosine_similarity(mu, gex, 0))
        bias_r = (E - gex) @ gex / gex.norm() ** 2                  # per-replicate projection on the exact direction
        bias, bias_se = float(bias_r.mean()), float(bias_r.std() / math.sqrt(len(E)))
        print(f'R1Objective v2: R exact {Rex:.3f}, R_unbiased {np.mean(Ru):.3f} +- {np.std(Ru) / math.sqrt(len(Ru)):.3f}; '
              f'grad rel. error {rel:.3f}, cosine {cos:.4f}, bias along exact {bias:+.3f} +- {bias_se:.3f}, mean z^2 {float((z ** 2).mean()):.2f}, '
              f'single-update SNR {float(gex.norm() / sd.norm()):.2f}; peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
        self.assertLess(float((z ** 2).mean()), 2.0)
        self.assertLess(abs(bias), max(0.15, 2.5 * bias_se))      # gate rule (preregistration)
        self.assertLess(abs(np.mean(Ru) - Rex), 4 * np.std(Ru) / math.sqrt(len(Ru)) + 0.05)

    def test_memplan_split_equals_unsplit(self):
        torch.manual_seed(0)
        net = FEmu(hist=2, rf=5, ar=4, hidden=8).to(DEV)
        B, l, N = 24, 4, 6
        g = torch.Generator(device=DEV).manual_seed(1)
        ys0 = (torch.randint(0, 5, (B, 2, l, l), device=DEV, generator=g).float() - 2) / 2
        T = torch.full((B,), 2.3, device=DEV)
        X, _ = rollout_frames(net, ys0, T, N, g)
        w = torch.randn(N, B, device=DEV, generator=g)
        grads, vals = [], []
        for gb in (1.0, 1e-6, 1e-6):     # big budget (grouped transitions) vs tiny budget (one chain per micro-batch)
            for p in net.parameters():
                p.grad = None
            plan = MemPlan(net, gb)
            vals.append(surrogate_backward(net, X, T, w, range(N), plan, 0.5))
            grads.append(torch.cat([p.grad.reshape(-1) for p in net.parameters()]))
        # same quantity up to float32 summation order (144 partial backward passes vs 1): relative 1e-4 observed
        self.assertLess(float((grads[0] - grads[1]).norm() / grads[0].norm()), 1e-3)
        self.assertLess(abs(vals[0] - vals[1]) / abs(vals[0]), 1e-5)
        self.assertTrue(torch.equal(grads[1], grads[2]))           # deterministic


class TestCombineDesign(unittest.TestCase):
    """gate_estimator.combine must refuse anything but exactly NBLOCKS valid blocks of UPDATES_PER_BLOCK updates."""

    def make(self, d, key, nblocks=8, nupd=500, bad_id=None, bad_gex=None):
        import gate_estimator as g
        gex = torch.ones(7, dtype=torch.float64)
        fp = dict(ar=1, C=384, K=82, shift=0.2, stats='all', W=32, lags=[1, 4, 16], temps=[2.3, 2.7], scales={}, nrep=nupd)
        for b in range(nblocks):
            E = torch.ones(nupd, 7, dtype=torch.float64) + 0.01 * torch.randn(nupd, 7, dtype=torch.float64)
            rec = dict(E=E, gex=gex if bad_gex != b else gex * 2, Ru=[0.04] * nupd, Rp=[0.1] * nupd, Rex=0.04, lam2=[0.9, 0.9],
                       seconds=1.0, block=b if bad_id != b else 99, fingerprint=fp, code_hash='x')
            torch.save(rec, os.path.join(d, f'{key}_block{b}.pt'))

    def test_rejects_wrong_design(self):
        import tempfile, json
        import gate_estimator as g
        key = 'ar1_C384_K82_sh0.2_all'
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'o.jsonl')
            self.make(d, key, nupd=2)                                   # 8 blocks x 2 updates
            self.assertEqual(g.combine(out, key, blocks_dir=d)['status'], 'invalid_design')
            for f in os.listdir(d):
                if f.endswith('.pt'):
                    os.remove(os.path.join(d, f))
            self.make(d, key, nblocks=7)
            self.assertEqual(g.combine(out, key, blocks_dir=d)['status'], 'invalid_design')
            for f in os.listdir(d):
                if f.endswith('.pt'):
                    os.remove(os.path.join(d, f))
            self.make(d, key, bad_id=3)
            r = g.combine(out, key, blocks_dir=d)
            self.assertEqual(r['status'], 'invalid_design')
            self.assertTrue(any('stored id' in p for p in r['problems']))
            for f in os.listdir(d):
                if f.endswith('.pt'):
                    os.remove(os.path.join(d, f))
            self.make(d, key, bad_gex=5)
            self.assertEqual(g.combine(out, key, blocks_dir=d)['status'], 'invalid_design')
            for f in os.listdir(d):
                if f.endswith('.pt'):
                    os.remove(os.path.join(d, f))
            self.make(d, key)
            r = g.combine(out, key, blocks_dir=d)
            self.assertEqual(r['status'], 'complete')
            self.assertEqual(r['design'], dict(nblocks=8, updates_per_block=500))
            self.assertEqual(g.combine(out, 'ar4_C384_K92_sh0.2_all', blocks_dir=d)['status'], 'invalid_design')   # no files


class TestFinite(unittest.TestCase):
    def test_nonfinite_raises(self):
        with self.assertRaises(NonFiniteError):
            check_finite(torch.tensor([1.0, float('nan')]), 'x')
        obs = fcore.Obs((4,))
        G = fcore.stats_from_moments(torch.tensor([0.0, 0.0, 0.1, 0.0, 0.1, 0.0]), obs)   # m2 = S = 0 -> nan / -inf
        with self.assertRaises(NonFiniteError):
            check_finite(G, 'stats')


if __name__ == '__main__':
    unittest.main()
