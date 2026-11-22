"""Simulator tests: exact stationarity by enumeration, sampler vs exact distribution, coarse graining, Onsager."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy import stats

import isingemu  # noqa: E402

isingemu.use('amortized_family')
from fam import sim  # noqa: E402
from fam.util import DEV, TC_NN, make_gen  # noqa: E402

EXACT_TOL = 1e-12


class ExactStationarity(unittest.TestCase):
    def check(self, *args, colours=4):
        r = sim.exact_stationarity(*args, colours=colours)
        self.assertLess(r['mass_error'], 1e-12)
        return r

    def test_ising_4x4_isotropic_J2(self):
        r = self.check('ising', 4, 4, 2.5, 1., 1., .5)
        self.assertLess(max(r['per_class'] + [r['sweep']]), EXACT_TOL)

    def test_ising_4x4_anisotropic_J2(self):
        for T, Jy, J2 in [(2.0, .4, .3), (3.5, .7, .9), (1.2, .5, 0.)]:
            r = self.check('ising', 4, 4, T, 1., Jy, J2)
            self.assertLess(max(r['per_class'] + [r['sweep']]), EXACT_TOL, (T, Jy, J2))

    def test_ising_rectangular_orientation(self):
        # 4 x 6 is too large to enumerate cheaply; 2 x 4 and 4 x 2 swap the roles of Jx and Jy
        for H, W in [(2, 4), (4, 2)]:
            r = self.check('ising', H, W, 1.7, 1., .6, .35)
            self.assertLess(r['sweep'], EXACT_TOL)

    def test_potts(self):
        for H, W in [(4, 2), (2, 4)]:
            r = self.check('potts', H, W, 1.0, 1., .7, .4)
            self.assertLess(max(r['per_class'] + [r['sweep']]), EXACT_TOL)

    def test_negative_control_checkerboard_with_J2(self):
        """Two colours are not independent sets with diagonal couplings: the test must detect it."""
        r = self.check('ising', 4, 4, 2.5, 1., 1., .5, colours=2)
        self.assertGreater(r['sweep'], 1e-5)
        r0 = self.check('ising', 4, 4, 2.5, 1., 1., 0., colours=2)  # valid without J2
        self.assertLess(r0['sweep'], EXACT_TOL)

    def test_checkerboard_refused(self):
        with self.assertRaises(ValueError):
            sim.LatticeModel('ising', 8, 8, T=[2.], J2=.1, colours=2)


class LocalDetailedBalance(unittest.TestCase):
    """The Potts exact stationarity test runs on 4 x 2 / 2 x 4 only (3^16 states on 4 x 4 is too
    large); on width 2 the x bond and the diagonals hit the same neighbour. Here, on 4 x 4 and 6 x 8 (Potts and
    Ising, anisotropic, J2 != 0), every heat-bath conditional equals the exact Boltzmann ratio
    P(s_i = a | rest) = exp(-beta E(a)) / sum_b exp(-beta E(b)) computed from the independent bond-sum energy, and
    no two sites of a colour class are coupled. Together these imply exact stationarity of each class update."""

    def test_conditionals_equal_energy_ratios(self):
        g = make_gen('test', 'local')
        for kind, H, W in [('potts', 4, 4), ('potts', 6, 8), ('ising', 6, 8)]:
            m = sim.LatticeModel(kind, H, W, T=[1.3], Jx=1., Jy=.6, J2=.45, device='cpu', dtype=torch.float64)
            q = m.q
            s = torch.randint(0, q, (1, H, W), generator=torch.Generator().manual_seed(5))
            s = (2 * s - 1).double() if kind == 'ising' else s
            cp = m.cond_probs(s)[0]
            for i, j in [(0, 0), (1, 2), (H - 1, W - 1), (2, 3)]:
                E = []
                for a in range(q):
                    t = s.clone()
                    t[0, i, j] = (2 * a - 1) if kind == 'ising' else a
                    E.append(float(m.energy(t)))
                w = np.exp(-1 / 1.3 * (np.array(E) - min(E)))
                self.assertLess(np.abs(cp[:, i, j].numpy() - w / w.sum()).max(), 1e-12, (kind, H, W, i, j))

    def test_colour_classes_are_independent_sets(self):
        for H, W in [(4, 4), (6, 8), (8, 6)]:
            for m in sim.colour_masks(H, W, 4, 'cpu'):
                pts = torch.nonzero(m[0]).tolist()
                ps = {tuple(p) for p in pts}
                for i, j in pts:
                    for (a, b), _ in sim.ALL_BONDS:
                        self.assertNotIn(((i + a) % H, (j + b) % W), ps)

    def test_chains_multiple_of_three(self):
        from fam import data
        from fam.systems import System
        with self.assertRaises(ValueError):
            data.coarse_block(System('x', 'train'), 'fit', 8, [2.5], 4, 1, 1)


class SamplerMatchesExact(unittest.TestCase):
    """step() (actual random sampling path, on DEV) on a 4 x 4 lattice: energy histogram of independent chains after
    burn-in vs the exact Boltzmann energy distribution (chi-square goodness of fit)."""

    def run_case(self, kind, H, W, T, Jy, J2, B=40000, burn=300):
        vals, p = sim.exact_energy_distribution(kind, H, W, T, 1., Jy, J2)
        m = sim.LatticeModel(kind, H, W, T=np.full(B, T), Jx=1., Jy=Jy, J2=J2)
        g = make_gen('test', 'sampler', kind, H, W, T, Jy, J2)
        x = m.init(g)
        for _ in range(burn):
            x = m.step(x, g)
        E = np.round(m.energy(x).double().cpu().numpy(), 3)
        idx = np.array([np.argmin(np.abs(vals - e)) for e in E])
        self.assertLess(np.max(np.abs(vals[idx] - E)), 1e-3)  # every sampled energy is an exact level
        obs = np.bincount(idx, minlength=len(vals)).astype(float)
        exp = p * B
        keep = exp >= 5
        o = np.r_[obs[keep], obs[~keep].sum()]
        e = np.r_[exp[keep], exp[~keep].sum()]
        if e[-1] < 5:
            o, e = o[:-1], e[:-1]
            o[-1] += obs[~keep].sum(); e[-1] += exp[~keep].sum()
        chi2 = ((o - e) ** 2 / e).sum()
        pval = stats.chi2.sf(chi2, len(o) - 1)
        self.assertGreater(pval, 1e-3, f'chi2 {chi2:.1f} dof {len(o) - 1}')
        return pval

    def test_ising_J2_aniso(self):
        self.run_case('ising', 4, 4, 2.3, .6, .4)

    def test_ising_iso_near_tc(self):
        self.run_case('ising', 4, 4, 2.6, 1., .2)

    def test_potts(self):
        self.run_case('potts', 4, 2, 1.0, .7, .4)


class Misc(unittest.TestCase):
    def test_onsager(self):
        self.assertAlmostEqual(sim.onsager_tc(1, 1), TC_NN, places=10)
        T = sim.onsager_tc(1, .5)
        self.assertAlmostEqual(math.sinh(2 / T) * math.sinh(1 / T), 1, places=10)

    def test_ising_coarse(self):
        g = make_gen('test', 'coarse')
        s = torch.where(torch.rand(7, 8, 8, generator=g, device=DEV) < .5, 1., -1.)
        c = sim.coarse_codes(s, 'ising')
        ref = s.view(7, 4, 2, 4, 2).mean((2, 4))
        self.assertTrue(torch.equal(sim.ising_code_to_value(c), ref))
        self.assertAlmostEqual(float((sim.ising_code_to_value(c).mean((1, 2)) - s.mean((1, 2))).abs().max()), 0, places=6)

    def test_potts_coarse(self):
        self.assertEqual(sim.n_coarse_classes('potts'), 15)
        st, _ = sim.enumerate_states('potts', 2, 2)
        c = sim.coarse_codes(st, 'potts').long().view(-1)  # one block per 2 x 2 state
        self.assertEqual(int(c.min()), 0)
        self.assertEqual(len(torch.unique(c)), 15)
        cnt = torch.stack([(st == k).sum((1, 2)) for k in range(3)], 1)
        for k in range(15):  # each class corresponds to exactly one composition
            self.assertEqual(len(torch.unique(cnt[c == k], dim=0)), 1)

    def test_sublattice_field_equals_full(self):
        """Fast-path p_up_class() equals p_up() restricted to each colour class (anisotropic, J2 != 0, L != W)."""
        g = make_gen('test', 'sublattice')
        for H, W in [(4, 4), (6, 8), (8, 6)]:
            m = sim.LatticeModel('ising', H, W, T=[1.7, 2.9, 3.3], Jx=1., Jy=[.4, .8, 1.], J2=[.3, 0., .9])
            s = torch.where(torch.rand(3, H, W, generator=g, device=DEV) < .5, 1., -1.)
            full = m.p_up(s)
            for a in (0, 1):
                for c in (0, 1):
                    self.assertLess(float((m.p_up_class(s, a, c) - full[:, a::2, c::2]).abs().max()), 1e-6)

    def test_energy_ground_state(self):
        m = sim.LatticeModel('ising', 6, 6, T=[2.], Jx=1., Jy=.5, J2=.3, device='cpu', dtype=torch.float64)
        s = torch.ones(1, 6, 6, dtype=torch.float64)
        self.assertAlmostEqual(float(m.energy(s)), -36 * (1 + .5 + 2 * .3), places=10)


if __name__ == '__main__':
    unittest.main()
