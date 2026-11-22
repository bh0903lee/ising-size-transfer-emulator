"""Exactness tests. Run: python -B -m unittest tests/pilot_exact_enumeration/test_exact2d.py -v"""
import sys, os, unittest, itertools
sys.dont_write_bytecode = True
import isingemu  # noqa: E402
isingemu.use('pilot_exact_enumeration')
import numpy as np, torch
from exact2d import Lattice, Exact, stationary, TC
import families as fm

TOL = 1e-12


def brute_dense(Lr, Lc, T):
    """Independent dense construction with np.roll fields over full configurations (row-major site bits)."""
    n = Lr * Lc; N = 2 ** n; beta = 1 / T
    X = (2 * ((np.arange(N)[:, None] >> np.arange(n)) & 1) - 1).reshape(N, Lr, Lc)
    par = (np.add.outer(np.arange(Lr), np.arange(Lc)) % 2)
    logpi = beta * (X * (np.roll(X, 1, 1) + np.roll(X, 1, 2))).sum((1, 2))
    pi = np.exp(logpi - logpi.max()); pi /= pi.sum()
    H = np.roll(X, 1, 1) + np.roll(X, -1, 1) + np.roll(X, 1, 2) + np.roll(X, -1, 2)
    Ps = []
    for c in (0, 1):
        P = np.zeros((N, N)); m = (par == c)
        for a in range(N):
            for b in range(N):
                if np.any(X[a][~m] != X[b][~m]): continue
                p = 1 / (1 + np.exp(-2 * beta * H[a][m] * X[b][m]))
                P[a, b] = p.prod()
        Ps.append(P)
    lab = np.zeros(N, int)
    for a in range(N):
        k = ((X[a] + 1) // 2).reshape(Lr // 2, 2, Lc // 2, 2).sum((1, 3)).ravel()
        lab[a] = int((k * 5 ** np.arange(len(k) - 1, -1, -1)).sum())
    return X, pi, Ps[0], Ps[1], lab


def struct_dense(lat, ex):
    """Dense sweep matrix from structured A, B in the brute-force (row-major full-bit) basis."""
    N = 2 ** (lat.Lr * lat.Lc)
    full = np.zeros((2 ** lat.nE, 2 ** lat.nO), int)
    posE = [i * lat.Lc + j for i, j in lat.even]; posO = [i * lat.Lc + j for i, j in lat.odd]
    for e in range(2 ** lat.nE):
        for o in range(2 ** lat.nO):
            v = 0
            for k, p in enumerate(posE): v |= ((e >> k) & 1) << p
            for k, p in enumerate(posO): v |= ((o >> k) & 1) << p
            full[e, o] = v
    P = np.zeros((N, N)); PI = np.zeros(N)
    for e in range(2 ** lat.nE):
        for o in range(2 ** lat.nO):
            PI[full[e, o]] = ex.pi[e, o]
            for e2 in range(2 ** lat.nE):
                P[full[e, o], full[e2]] += ex.A[o, e2] * ex.B[e2]
    return P, PI, full


class TestSmallDense(unittest.TestCase):
    def test_4x2_and_2x4_against_bruteforce(self):
        for (Lr, Lc) in [(4, 2), (2, 4)]:
            for T in (1.7, TC, 3.3):
                lat = Lattice(Lr, Lc); ex = Exact(lat, T)
                X, pi, Pe, Po, lab = brute_dense(Lr, Lc, T)
                P = Pe @ Po
                Ps, PIs, full = struct_dense(lat, ex)
                self.assertLess(np.abs(Ps - P).max(), TOL); self.assertLess(np.abs(PIs - pi).max(), TOL)
                for M in (Pe, Po, P): self.assertLess(np.abs(M.sum(1) - 1).max(), TOL); self.assertLess(np.abs(pi @ M - pi).max(), TOL)
                D = np.diag(pi)
                self.assertLess(np.abs(D @ Pe - (D @ Pe).T).max(), TOL)      # half steps reversible
                self.assertLess(np.abs(D @ Po - (D @ Po).T).max(), TOL)
                self.assertGreater(np.abs(D @ P - (D @ P).T).max(), 1e-4)     # sweep is not
                self.assertLess(np.abs((D @ P).T - D @ (Po @ Pe)).max(), TOL)  # pi-adjoint = odd-then-even
                C = np.eye(25 ** 0 * 5 ** lat.nb)[lab]
                # labels: brute-force block order must equal Lattice convention
                lab_s = np.zeros(len(pi), int)
                for e in range(2 ** lat.nE):
                    for o in range(2 ** lat.nO): lab_s[full[e, o]] = lat.Ye[e] + lat.Yo[o]
                self.assertTrue(np.array_equal(lab, lab_s))
                for t in (1, 2, 3):
                    Jb = C.T @ (pi[:, None] * np.linalg.matrix_power(P, t)) @ C
                    self.assertLess(np.abs(ex.J(t) - Jb).max(), TOL)


class Test4x4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lat = Lattice(4, 4); cls.ex = Exact(cls.lat, TC)

    def test_rows_vs_bruteforce_rolls(self):
        lat, ex = self.lat, self.ex; beta = 1 / TC; rng = np.random.default_rng(0)
        par = (np.add.outer(np.arange(4), np.arange(4)) % 2)
        def cfg(e, o):
            x = np.zeros((4, 4))
            for k, (i, j) in enumerate(lat.even): x[i, j] = lat.spE[e, k]
            for k, (i, j) in enumerate(lat.odd): x[i, j] = lat.spO[o, k]
            return x
        H = lambda x: np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1)
        for _ in range(5):
            e, o = rng.integers(256), rng.integers(256); x = cfg(e, o)
            for e2 in rng.integers(256, size=4):
                x2 = cfg(e2, o); pe = np.prod(1 / (1 + np.exp(-2 * beta * H(x)[par == 0] * x2[par == 0])))
                self.assertLess(abs(pe - ex.A[o, e2]), TOL)
                for o2 in rng.integers(256, size=4):
                    x3 = cfg(e2, o2); po = np.prod(1 / (1 + np.exp(-2 * beta * H(x2)[par == 1] * x3[par == 1])))
                    self.assertLess(abs(po - ex.B[e2, o2]), TOL)
            # Boltzmann weight ratio
            e3, o3 = rng.integers(256), rng.integers(256); x3 = cfg(e3, o3)
            Eb = lambda x: (x * (np.roll(x, 1, 0) + np.roll(x, 1, 1))).sum()
            self.assertLess(abs(np.log(ex.pi[e, o] / ex.pi[e3, o3]) - beta * (Eb(x) - Eb(x3))), 1e-10)

    def test_stationarity_and_nonreversibility(self):
        ex = self.ex; pi = ex.pi
        # even half step: mu'[e',o] = (sum_e mu[e,o]) A[o,e']
        pe = pi.sum(0)[None, :] * ex.A.T          # (Ne, No)
        po = pi.sum(1)[:, None] * ex.B
        self.assertLess(np.abs(pe - pi).max(), TOL * 1e-3); self.assertLess(np.abs(po - pi).max(), TOL * 1e-3)
        rng = np.random.default_rng(1); f = rng.normal(size=pi.shape); g = rng.normal(size=pi.shape)
        def apply_P(h):   # (P h)(e,o) = sum_{e'} A[o,e'] sum_{o'} B[e',o'] h(e',o')
            inner = (ex.B * h).sum(1)            # (Ne,) function of e'
            v = ex.A @ inner                      # (No,)
            return np.broadcast_to(v[None, :], h.shape)
        def apply_Prev(h):  # odd then even
            inner = (ex.A.T * h).sum(0)          # (No,) function of o': sum_{e''} A[o',e''] h(e'',o')
            v = ex.B @ inner
            return np.broadcast_to(v[:, None], h.shape)
        lhs = (pi * f * apply_P(g)).sum(); rhs = (pi * g * apply_P(f)).sum()
        self.assertGreater(abs(lhs - rhs), 1e-6)
        self.assertLess(abs(lhs - (pi * g * apply_Prev(f)).sum()), 1e-12)
        self.assertLess(abs((pi * apply_P(f)).sum() - (pi * f).sum()), 1e-13)

    def test_projection_identities(self):
        ex, lat = self.ex, self.lat
        for t in (1, 2, 4):
            J = ex.J(t); self.assertLess(abs(J.sum() - 1), TOL)
            self.assertLess(np.abs(J.sum(0) - ex.pic).max(), TOL)   # pi_c Q = pi_c
            self.assertLess(np.abs(J.sum(1) - ex.pic).max(), TOL)
            self.assertGreater(J.min(), 0)
        J3 = ex.J3(2)
        self.assertLess(np.abs(J3.sum(2) - ex.J(2)).max(), TOL); self.assertLess(np.abs(J3.sum(0) - ex.J(2)).max(), TOL)
        self.assertLess(np.abs(J3.sum(1) - ex.J(4)).max(), TOL)
        a = ex.autocorr_exact(lat.vals.mean(1) ** 2, 3, 2)
        f = lat.vals.mean(1) ** 2
        for k in range(4): self.assertLess(abs(a[k] - f @ ex.J(2 * k) @ f if k else a[0] - ex.pic @ f ** 2), TOL)

    def test_spin_flip_and_translation_symmetry(self):
        lat, J = self.lat, self.ex.J(2)
        flip = ((4 - lat.digits) * lat.w).sum(1)
        self.assertLess(np.abs(J - J[np.ix_(flip, flip)]).max(), TOL)
        d = lat.digits.reshape(-1, 2, 2); sh = (np.roll(d, 1, 1).reshape(-1, 4) * lat.w).sum(1)
        self.assertLess(np.abs(J - J[np.ix_(sh, sh)]).max(), TOL)

    def test_infinite_temperature(self):
        ex = Exact(self.lat, 1e9); J = ex.J(2); from math import comb
        b = np.array([comb(4, k) for k in range(5)]) / 16.
        marg = np.prod(b[self.lat.digits], 1)
        self.assertLess(np.abs(J - np.outer(marg, marg)).max(), 1e-9)

    def test_families(self):
        lat, ex = self.lat, self.ex; n = lat.nb; J = ex.J(2); Jt = J.reshape((5,) * 2 * n)
        Q = J / ex.pic[:, None]
        full = fm.neighbourhood(2, 2, 'full')
        lK4 = fm.project(Jt, n, 2, fm.stages(2, 2, 4), full)
        self.assertLess(np.abs(np.exp(lK4).reshape(625, 625) - Q).max(), TOL)   # C4 full on 2x2 = exact Q
        for ar in (1, 2, 4):
            for kind in ('full', 'plus', 'site'):
                K = np.exp(fm.project(Jt, n, 2, fm.stages(2, 2, ar), fm.neighbourhood(2, 2, kind))).reshape(625, 625)
                self.assertLess(np.abs(K.sum(1) - 1).max(), TOL)
        F = np.exp(fm.project(Jt, n, 2, fm.stages(2, 2, 1), full)).reshape(625, 625)
        Ft, Qt = F.reshape((625,) + (5,) * n), Q.reshape((625,) + (5,) * n)
        for s in range(n):
            ax = tuple(1 + t for t in range(n) if t != s)
            self.assertLess(np.abs(Ft.sum(ax) - Qt.sum(ax)).max(), TOL)
        # covariance identity for a pair of distinct sites
        v = lat.vals; pair = v[:, 0] * v[:, 1]
        mu0, mu1 = Q @ v[:, 0], Q @ v[:, 1]
        cov = Q @ pair - mu0 * mu1
        drift = ex.pic @ (F @ pair) - ex.pic @ pair
        self.assertLess(abs(drift + ex.pic @ cov), TOL)
        # KL optimality: any other product kernel has lower expected log-likelihood
        rng = np.random.default_rng(3); ll = (J * np.log(F)).sum()
        for _ in range(5):
            G = F * np.exp(1e-2 * rng.normal(size=F.shape)); G /= G.sum(1, keepdims=True)
            lG = fm.project((ex.pic[:, None] * G).reshape((5,) * 2 * n), n, 2, fm.stages(2, 2, 1), full)  # its own product projection
            self.assertLess((J * lG.reshape(625, 625)).sum(), ll + 1e-15)

    def test_h2_exact_preserves_pair_law(self):
        lat, ex = self.lat, self.ex; n = lat.nb; J3 = ex.J3(2); J2 = ex.J(2)
        lK = fm.project(J3.reshape((5,) * 3 * n), n, 3, fm.stages(2, 2, 4), fm.neighbourhood(2, 2, 'full'))
        K = np.exp(lK).reshape(625, 625, 625)
        self.assertLess(np.abs(K - J3 / J2[:, :, None]).max(), TOL)
        nxt = np.einsum('ab,abc->bc', J2, K)
        self.assertLess(np.abs(nxt - J2).max(), TOL)

    def test_stationary_solver(self):
        F = np.exp(fm.project(self.ex.J(2).reshape((5,) * 8), 4, 2, fm.stages(2, 2, 1), fm.neighbourhood(2, 2, 'full'))).reshape(625, 625)
        p, r = stationary(F); self.assertLess(r, 1e-14)
        q = self.ex.pic.copy()
        for _ in range(20000): q = q @ F
        self.assertLess(np.abs(p - q).max(), 1e-10)


class Test4x6(unittest.TestCase):
    def test_4x6_projection(self):
        lat = Lattice(4, 6); ex = Exact(lat, TC); J = ex.J(1)
        self.assertEqual(J.shape, (15625, 15625))
        self.assertLess(abs(J.sum() - 1), 1e-11); self.assertLess(np.abs(J.sum(0) - ex.pic).max(), 1e-13)
        self.assertLess(np.abs(ex.pi.sum(0)[None, :] * ex.A.T - ex.pi).max(), 1e-14)
        st = fm.stages(2, 3, 4); self.assertEqual(st, [[0, 2], [1], [3, 5], [4]])
        self.assertEqual(fm.stages(2, 3, 2), [[0, 2, 4], [1, 3, 5]])


if __name__ == '__main__':
    unittest.main()


class TestHelpers(unittest.TestCase):
    def test_acf_helpers_against_bruteforce(self):
        import run_exact as RE
        rng = np.random.default_rng(5); n = 7
        K3 = rng.random((n, n, n)); K3 /= K3.sum(2, keepdims=True)
        # stationary pair law by long power iteration (einsum, independent of bmm path)
        p2 = np.full((n, n), 1 / n ** 2)
        for _ in range(3000): p2 = np.einsum('ab,abc->bc', p2, K3)
        f = rng.normal(size=n); p = p2.sum(0)
        tKp = torch.from_numpy(K3).permute(1, 0, 2).contiguous()
        a = RE.acf_pair_simple(tKp, p2, [f], 3)[:, 0]
        # brute force: joint of (Y_{t-1}, Y_t, ..., Y_{t+3})
        for k in range(1, 4):
            g = np.broadcast_to(f[None, :], (n, n)).copy()
            for _ in range(k): g = np.einsum('abc,bc->ab', K3, g)
            c = (p2 * f[None, :] * g).sum(); self.assertLess(abs(a[k] - (c - (p @ f) ** 2) / (p @ f ** 2 - (p @ f) ** 2)), 1e-12)
        K = rng.random((n, n)); K /= K.sum(1, keepdims=True); pk, _ = stationary(K)
        b = RE.acf_markov(K, pk, [f], 3)[:, 0]
        for k in range(1, 4):
            c = pk @ (f * (np.linalg.matrix_power(K, k) @ f))
            self.assertLess(abs(b[k] - (c - (pk @ f) ** 2) / (pk @ f ** 2 - (pk @ f) ** 2)), 1e-12)
