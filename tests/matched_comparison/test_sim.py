"""Microscopic simulator: bitwise agreement with the coarse-emulator reference, exact-enumeration checks (NN, J2, bond-mode field), clamps."""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402
isingemu.use('matched_comparison')
from h2hlib.kernels import import_p2  # noqa: E402
from h2hlib.sim import DEV, Micro, coarse, coarse_energy, gen, micro_energy  # noqa: E402


def exact_moments(L, beta, J2=0.):
    """Exact <m^2>, <e> on an L x L periodic lattice; beta: scalar or [L, L] field, Gibbs weight with bond couplings
    K_ij = J_ij (beta_i + beta_j)/2 (the 'bond' mode stationary law)."""
    N = L * L; beta = np.broadcast_to(np.asarray(beta, float), (L, L))
    idx = np.arange(1 << N, dtype=np.int64)
    s = (((idx[:, None] >> np.arange(N)) & 1) * 2 - 1).reshape(-1, L, L).astype(np.float64)
    logw = np.zeros(len(s)); e = np.zeros(len(s))
    shifts = [((1, 0), 1.), ((0, 1), 1.)] + ([((1, 1), J2), ((1, -1), J2)] if J2 else [])
    for (a, b), J in shifts:
        sn = np.roll(s, (a, b), (1, 2)); K = J * .5 * (beta + np.roll(beta, (a, b), (0, 1)))
        logw += (K * s * sn).sum((1, 2)); e += -J * (s * sn).sum((1, 2)) / N
    w = np.exp(logw - logw.max()); w /= w.sum(); m = s.mean((1, 2))
    return float((w * m * m).sum()), float((w * e).sum())


class TestMicro(unittest.TestCase):
    @unittest.skipUnless(DEV == 'cuda', 'p2 is cuda-only')
    def test_bitwise_p2(self):
        p2 = import_p2(); T = np.repeat([2.2, 2.6], 3)
        a = p2.Micro(8, T, p2.gen('t', 1)); b = Micro(8, T, gen('t', 1))
        xa, xb = a.init(len(T)), b.init(len(T))
        self.assertTrue(torch.equal(xa, xb))
        for _ in range(7):
            xa, xb = a.step(xa), b.step(xb)
        self.assertTrue(torch.equal(xa, xb))
        self.assertTrue(torch.equal(p2.coarse(xa), coarse(xb)))

    def _check(self, L, T, J2, mode, field=None, B=4096, burn=300, n=1500):
        Tin = np.asarray(field, np.float32) if field is not None else np.full(B, T)   # [L, L] map or one T per chain
        sm = Micro(L, Tin, gen('exact', L, T, J2, mode), J2=J2, mode=mode)
        x = sm.init(B)
        for _ in range(burn):
            x = sm.step(x)
        m2 = torch.zeros(B, device=DEV); e = torch.zeros(B, device=DEV)
        for _ in range(n):
            x = sm.step(x); m2 += x.mean((1, 2)) ** 2; e += micro_energy(x, J2)
        m2 = (m2 / n).cpu().numpy(); e = (e / n).cpu().numpy()
        beta = 1 / (np.asarray(field) if field is not None else T)
        em2, ee = exact_moments(L, beta, J2)
        for est, ex, nm in ((m2, em2, 'm2'), (e, ee, 'e')):
            se = est.std() / np.sqrt(B)
            self.assertLess(abs(est.mean() - ex), 5 * se + 1e-4, f'{nm} {mode} J2={J2}: {est.mean():.5f} vs exact {ex:.5f} (se {se:.1e})')

    def test_exact_nn(self):
        self._check(4, 2.4, 0., 'site')

    def test_exact_j2_four_colour(self):
        self._check(4, 3.6, .5, 'site')

    def test_exact_bond_field(self):
        field = np.tile(np.array([1.8, 2.2, 2.8, 3.4]), (4, 1))  # T varies along the column index
        self._check(4, None, 0., 'bond', field=field)

    def test_bond_uniform_matches_site_law(self):
        self._check(4, 2.4, 0., 'bond')

    def test_clamp_and_shapes(self):
        L = 8; m = np.zeros((L, L), bool); m[:, :2] = True
        sm = Micro(L, np.full(5, 2.0), gen('c'), clamp=(m, 1.))
        x = sm.init_random(5)
        for _ in range(5):
            x = sm.step(x)
        self.assertTrue(torch.all(x[:, :, :2] == 1))
        sm.set_T(np.full((L, L), 2.5)); x = sm.step(x)
        sm.set_T(np.full((5, L, L), 2.5)); x = sm.step(x)
        with self.assertRaises(ValueError):
            sm.set_T(np.full((3, 3), 2.5))
        self.assertEqual(tuple(coarse_energy(coarse(x)).shape), (5,))


if __name__ == '__main__':
    unittest.main()
