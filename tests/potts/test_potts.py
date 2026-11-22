"""Unit tests of the Potts replication (CPU by default: python -m unittest discover -s tests/potts -t .).

  coarse variable    15 compositions, exact |M| identity coarse == micro, S3 category permutations
  simulator          heat-bath conditional = brute-force Gibbs conditional; per-colour update detailed-balanced and the
                     sweep stationary w.r.t. the Gibbs measure (exact enumeration, L = 2); <|M|^2>, <E> of the simulator
                     against an exact transfer-matrix calculation (L = 4, 6) within 5 SE; RNG streams reproducible/disjoint
  emulator           exact S3 equivariance (factorised and staged), staged joint likelihood normalised (exact
                     enumeration of 15^4 outputs, l = 2), transport encoding round trip, h2hlib train_kernel / heldout_nll
                     run unchanged and reduce the loss
  selection          rollout_val validation moments; contract pilot-centre rule on synthetic curves
  protocol reuse     proto.cycle_areas / periodic_test accept Potts series
"""
import itertools
import math
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault('H2H_DEVICE', 'cpu')
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isingemu  # noqa: E402

isingemu.use('potts')
from pottslib import sim as S  # noqa: E402
from pottslib.emu import PottsEmu  # noqa: E402
from pottslib.rollout import eq_curve, run_protocol  # noqa: E402
from pottslib import contract as CT  # noqa: E402

DEV = S.DEV


def exact_tm(L, beta):
    """Exact <|M|^2> and <E>/N of the L x L periodic q=3 Potts model by a row transfer matrix (3^L row states)."""
    rows = np.array(list(itertools.product(range(3), repeat=L)))                       # [R, L]
    intra = (rows == np.roll(rows, 1, 1)).sum(1).astype(float)                          # horizontal bonds within a row
    inter = (rows[:, None, :] == rows[None, :, :]).sum(2).astype(float)                 # vertical bonds between rows
    T = np.exp(beta * (inter + .5 * (intra[:, None] + intra[None, :])))
    cnt = np.stack([(rows == c).sum(1) for c in range(3)], 1).astype(float)            # [R, 3]
    Z = np.trace(np.linalg.matrix_power(T, L)); N = L * L
    Tp = [np.linalg.matrix_power(T, k) for k in range(L + 1)]
    # <sum_c N_c^2> = sum_{i,j rows} <n_c(r_i) n_c(r_j)>
    s2 = 0.
    for c in range(3):
        D = np.diag(cnt[:, c])
        for d in range(L):                                                              # row separation
            s2 += L * np.trace(D @ Tp[d] @ D @ Tp[L - d]) / Z
    rho2 = s2 / N ** 2; m2 = (3 * rho2 - 1) / 2
    e_intra = L * np.trace(np.diag(intra) @ Tp[L]) / Z
    e_inter = L * np.trace((T * inter) @ Tp[L - 1]) / Z
    return float(m2), float(-(e_intra + e_inter) / N)


class TestCoarse(unittest.TestCase):
    def test_table(self):
        self.assertEqual(S.NCAT, 15); self.assertTrue(np.all(S.COMP.sum(1) == 4)); self.assertEqual(len({tuple(c) for c in S.COMP}), 15)
        for p, po in zip(S.PERMS, S.PERM_OUT):
            self.assertEqual(sorted(po), list(range(15)))
            for k, n in enumerate(S.COMP):
                for c in range(3):
                    self.assertEqual(S.COMP[po[k]][p[c]], n[c])

    def test_exact_magnetisation(self):
        g = torch.Generator(device=DEV); g.manual_seed(0)
        x = torch.randint(0, 3, (50, 12, 12), device=DEV, generator=g); x[0] = 2
        c = S.coarse_codes(x)
        self.assertTrue(torch.allclose(S.mag_codes(c), S.mag_micro(x), atol=1e-6))
        M = torch.exp(2j * math.pi * x.double() / 3).mean((1, 2)).abs()
        self.assertTrue(torch.allclose(S.mag_micro(x).double() ** 2, M ** 2, atol=1e-6))   # squares: sqrt amplifies fp32 near 0
        self.assertAlmostEqual(float(S.mag_codes(c)[0]), 1., 6)
        f = S.frac_of(c)
        self.assertTrue(torch.allclose(f.sum(1), torch.ones_like(f[:, 0])))
        self.assertTrue(torch.equal(S.decode(S.encode(c)), c))


class TestMicro(unittest.TestCase):
    def test_conditional(self):
        g = torch.Generator(device=DEV); g.manual_seed(1); L = 6; beta = 1.3
        sm = S.PottsMicro(L, torch.full((4,), 1 / beta), g); x = torch.randint(0, 3, (4, L, L), device=DEV, generator=g)
        p = sm.cond_probs(x).cpu().numpy(); xn = x.cpu().numpy()
        for b in range(4):
            for i in range(L):
                for j in range(L):
                    nb = [xn[b, (i + 1) % L, j], xn[b, (i - 1) % L, j], xn[b, i, (j + 1) % L], xn[b, i, (j - 1) % L]]
                    w = np.exp(beta * np.array([nb.count(c) for c in range(3)])); w /= w.sum()
                    np.testing.assert_allclose(p[b, :, i, j], w, atol=1e-6)

    def test_exact_stationarity_and_detailed_balance(self):
        """L = 2 (4 sites, 81 states; each periodic neighbour pair counted with multiplicity as in the code)."""
        L = 2; beta = .9; states = np.array(list(itertools.product(range(3), repeat=4))).reshape(-1, 2, 2)
        x = torch.as_tensor(states, device=DEV)
        sm = S.PottsMicro(L, torch.full((len(states),), 1 / beta), torch.Generator(device=DEV))
        E = np.array([-((s == np.roll(s, 1, 0)).sum() + (s == np.roll(s, -1, 0)).sum() + (s == np.roll(s, 1, 1)).sum()
                        + (s == np.roll(s, -1, 1)).sum()) / 2 for s in states])
        pi = np.exp(-beta * E); pi /= pi.sum(); idx = {tuple(s.ravel()): k for k, s in enumerate(states)}
        P = sm.cond_probs(x).cpu().numpy().astype(np.float64)
        Ptot = np.eye(len(states))
        for col in (0, 1):
            mask = (np.add.outer(np.arange(2), np.arange(2)) % 2 == col)
            Pc = np.zeros((len(states), len(states)))
            sites = list(zip(*np.where(mask)))
            for a, s in enumerate(states):
                for new in itertools.product(range(3), repeat=len(sites)):
                    t = s.copy(); pr = 1.
                    for (i, j), v in zip(sites, new):
                        t[i, j] = v; pr *= P[a, v, i, j]
                    Pc[a, idx[tuple(t.ravel())]] += pr
            np.testing.assert_allclose(Pc.sum(1), 1, atol=1e-6)
            F = pi[:, None] * Pc
            self.assertLess(np.abs(F - F.T).max(), 1e-7)                 # each colour update: detailed balance
            Ptot = Ptot @ Pc
        self.assertLess(np.abs(pi @ Ptot - pi).max(), 1e-7)               # full sweep: stationary

    def test_against_exact(self):
        """Simulator <|M|^2> and <E>/N vs exact transfer matrix, L = 4 and 6, three temperatures, |z| < 5."""
        for L, T in ((4, .8), (4, 1.0), (6, 1.0), (6, 1.4)):
            m2x, ex = exact_tm(L, 1 / T)
            g = S.gen('test_exact', L, T, device=DEV); B = 600
            sm = S.PottsMicro(L, np.full(B, T), g); x = sm.init(B)
            for _ in range(300):
                x = sm.step(x)
            m2, e = [], []
            for _ in range(600):
                x = sm.step(x); m2.append((S.mag_micro(x) ** 2).cpu().numpy()); e.append(S.micro_energy(x).cpu().numpy())
            m2c, ec = np.mean(m2, 0), np.mean(e, 0)   # per-chain means -> independent chains
            for v, ref in ((m2c, m2x), (ec, ex)):
                z = (v.mean() - ref) / (v.std(ddof=1) / np.sqrt(B))
                self.assertLess(abs(z), 5, f'L={L} T={T}: {v.mean()} vs exact {ref} (z={z:.2f})')

    def test_rng_streams(self):
        a = S.gen('potts_contract', 0, 'wide', 8, device=DEV); b = S.gen('potts_contract', 0, 'wide', 8, device=DEV)
        c = S.gen('potts_contract', 0, 'fine', 8, device=DEV)
        ra, rb, rc = (torch.rand(5, generator=q, device=DEV) for q in (a, b, c))
        self.assertTrue(torch.equal(ra, rb)); self.assertFalse(torch.equal(ra, rc))
        labs = [('potts_contract', 0, 'wide', 8), ('truth|abc', ), ('roll', 'emu_s1', 64), ('selroll', 'selroll|1|0', 16)]
        self.assertEqual(len({S.seed_of(*l) for l in labs}), len(labs))


class TestEmu(unittest.TestCase):
    def _rand(self, B, l, hist, seed=0):
        g = torch.Generator(device=DEV); g.manual_seed(seed)
        return torch.randint(0, 15, (B, hist, l, l), device=DEV, generator=g)

    def test_equivariance(self):
        torch.manual_seed(0)
        for ar, rf, hist in ((1, 3, 1), (4, 5, 1), (4, 5, 2)):
            net = PottsEmu(hist=hist, rf=rf, ar=ar, hidden=16, centre=1.).to(DEV).double()
            c = self._rand(3, 4, hist); T = torch.tensor([.9, 1., 1.2], device=DEV, dtype=torch.float64)
            F = S.frac_of(c).double()
            kn = torch.zeros(1, 4, 4, device=DEV, dtype=torch.float64); kn[:, ::2] = 1
            V = S.frac_of(self._rand(3, 4, 1, 5)[:, 0]).double() * kn[:, None]
            stg = torch.zeros(ar, 1, 1, device=DEV, dtype=torch.float64); stg[0] = 1
            args = (V, kn, stg) if ar > 1 else ()
            base = net(F, T, *args)
            for g_, p in enumerate(S.PERMS):
                inv = [p.index(d) for d in range(3)]
                Fp = F[:, :, inv]; out = net(Fp, T, *((V[:, inv], kn, stg) if ar > 1 else ()))
                po = torch.tensor(S.PERM_OUT[g_], device=DEV)
                self.assertTrue(torch.allclose(out[:, po], base, atol=1e-10), f'ar={ar} perm={p}')

    def test_staged_likelihood_normalised(self):
        torch.manual_seed(1); net = PottsEmu(rf=5, ar=4, hidden=8).to(DEV).double(); l = 2
        prev = self._rand(1, l, 1); tg = torch.tensor(list(itertools.product(range(15), repeat=4)), device=DEV).view(-1, l, l)
        ys = S.encode(prev).double().expand(len(tg), -1, -1, -1); T = torch.full((len(tg),), 1.05, device=DEV, dtype=torch.float64)
        with torch.no_grad():
            nll = torch.cat([net.nll_per_chain(ys[a:a + 5000], T[a:a + 5000], tg[a:a + 5000]) for a in range(0, len(tg), 5000)])
        self.assertAlmostEqual(float(torch.exp(-nll * l * l).sum()), 1., 6)

    def test_step_and_training_reuse(self):
        from h2hlib.kernels import heldout_nll, train_kernel
        torch.manual_seed(2); net = PottsEmu(rf=5, ar=4, hidden=16).to(DEV)
        g = S.gen('t', device=DEV); sm = S.PottsMicro(8, np.full(12, 1.), g); x = sm.init(12); fr = []
        for _ in range(30):
            x = sm.step(sm.step(x)); fr.append(S.coarse_codes(x).to(torch.int8).cpu())
        fr = torch.stack(fr); T = torch.full((12,), 1.)
        before = heldout_nll(net, fr, T).mean()
        hist = train_kernel(net, [(fr, T, 'eq')], 60, 0, lr=5e-3)
        after = heldout_nll(net, fr, T).mean()
        self.assertLess(after, before); self.assertTrue(np.isfinite(hist).all())
        y = net.step(S.encode(fr[0].long().to(DEV))[:, None], T.to(DEV), S.gen('s', device=DEV))
        c = S.decode(y); self.assertTrue(((c >= 0) & (c < 15)).all())
        c2 = S.decode(net.step(S.encode(fr[0].long().to(DEV))[:, None], T.to(DEV), S.gen('s', device=DEV)))
        self.assertTrue(torch.equal(c, c2))                               # deterministic given the stream

    def test_eq_curve_shapes(self):
        net = PottsEmu(rf=3, ar=4, hidden=8).to(DEV)
        for kind in ('emu', 'truth'):
            c = eq_curve(kind, net, 8, [0.9, 1.1], 6, 3, 4, 'x')
            self.assertEqual(c['m2'].shape, (2, 6)); self.assertTrue(np.all(c['m4'] <= c['m2'] + 1e-9))
            self.assertTrue(np.all(c['m4'] >= c['m2'] ** 2 - 1e-9))


class TestPilotAndProtocol(unittest.TestCase):
    def test_pilot_centre(self):
        grid = np.linspace(.7, 1.6, 21)
        mk = lambda L: dict(grid=list(grid), chains=1)
        import pottslib.contract as C
        orig = C.binder_curve
        try:
            curves = {8: 1 / 3 + 1 / 3 / (1 + np.exp((grid - 1.0) * 8)), 16: 1 / 3 + 1 / 3 / (1 + np.exp((grid - 1.0) * 16))}
            curves[16] = curves[16] + 1e-3 * (grid < .8) * np.sin(40 * grid)   # tail noise: spurious brackets
            C.binder_curve = lambda d: (grid, curves[d['L']])
            c0, info = C.pilot_centre(dict(mk(8), L=8), dict(mk(16), L=16))
        finally:
            C.binder_curve = orig
        self.assertAlmostEqual(c0, 1.0, 2)

    def test_protocol_reuse(self):
        from pottslib.protoreuse import cycle_areas, periodic_test
        p = dict(name='hyst', kind='periodic', T_mid=1., amp=.1, period=8, n_periods=6, rec_every=1)
        net = PottsEmu(rf=3, ar=4, hidden=8).to(DEV)
        r = run_protocol('emu', net, 8, p, 9, 2, 'x'); r2 = run_protocol('truth', None, 8, p, 9, 2, 'x')
        for q in (r, r2):
            A = cycle_areas(q['t'], q['T'], (q['m'] ** 2).mean(1), p); self.assertEqual(len(A), 6)
            t = periodic_test(q['t'], q['T'], q['m'], q['ec'], p, [3, 4, 5], dict(delta_phase=.15, nb=10))
            self.assertIn('passed', t)


if __name__ == '__main__':
    unittest.main()
