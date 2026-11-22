"""Model tests: encoder permutation / Z2 invariance, emulator Z2 equivariance, staged likelihood normalisation and
causality (no target leakage), conditioning-mode contract."""
import itertools
import sys
import unittest
from pathlib import Path

import torch

import isingemu  # noqa: E402

isingemu.use('amortized_family')
from fam.model import MODES, FamilyModel, context_view, oracle_code  # noqa: E402
from fam.util import DEV, make_gen  # noqa: E402


def rand_vals(shape, g):
    return (torch.randint(0, 5, shape, generator=g, device=DEV).float() - 2) / 2


class Encoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = FamilyModel('amortised', z_dim=4, hidden=16, enc_width=16).to(DEV).double()
        g = make_gen('test', 'enc')
        self.a = (rand_vals((10, 2, 8, 8), g).double(), 2 + torch.rand(10, generator=g, device=DEV).double())
        self.b = (rand_vals((7, 2, 12, 12), g).double(), 2 + torch.rand(7, generator=g, device=DEV).double())

    def test_permutation_invariance(self):
        z = self.m.encoder([self.a, self.b])
        p, q = torch.randperm(10), torch.randperm(7)
        z2 = self.m.encoder([(self.b[0][q], self.b[1][q]), (self.a[0][p], self.a[1][p])])
        # regroup: split group a into two groups
        z3 = self.m.encoder([(self.a[0][:3], self.a[1][:3]), self.b, (self.a[0][3:], self.a[1][3:])])
        self.assertLess(float((z - z2).abs().max()), 1e-12)
        self.assertLess(float((z - z3).abs().max()), 1e-12)

    def test_set_size_changes_z(self):
        z = self.m.encoder([self.a, self.b])
        z1 = self.m.encoder([self.a])
        self.assertGreater(float((z - z1).abs().max()), 1e-6)  # sanity: z depends on the content

    def test_z2_invariance(self):
        z = self.m.encoder([self.a, self.b])
        fl = torch.ones(10, 1, 1, 1, device=DEV, dtype=torch.float64)
        fl[::2] = -1
        z2 = self.m.encoder([(self.a[0] * fl, self.a[1]), (-self.b[0], self.b[1])])
        self.assertLess(float((z - z2).abs().max()), 1e-12)


class Emulator(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.m = FamilyModel('oracle', hidden=16).to(DEV).double()
        # non-trivial FiLM so the conditioning path is exercised
        torch.nn.init.normal_(self.m.emu.film[-1].weight, std=.3)
        self.g = make_gen('test', 'emu')

    def test_z2_equivariance(self):
        ys = rand_vals((5, 1, 8, 8), self.g).double()
        c = torch.randn(5, 3, device=DEV, dtype=torch.float64)
        for m, known, oh in self.m.emu.stages(8, DEV):
            vis = rand_vals((5, 8, 8), self.g).double() * known[0]
            a = self.m.emu(ys, c, vis, known, oh)
            b = self.m.emu(-ys, c, -vis, known, oh)
            self.assertLess(float((a - b.flip(1)).abs().max()), 1e-12)

    def test_staged_likelihood_normalised(self):
        """On a 2 x 2 coarse lattice (one site per stage) the staged model's probabilities over all 5^4 outputs sum to 1."""
        ys = rand_vals((1, 1, 2, 2), self.g).double()
        c = torch.randn(1, 3, device=DEV, dtype=torch.float64)
        tg = torch.tensor(list(itertools.product(range(5), repeat=4)), device=DEV).view(-1, 2, 2)
        nll = self.m.emu.nll_sites(ys.expand(len(tg), -1, -1, -1), c.expand(len(tg), -1), tg)  # mean over 4 sites
        self.assertAlmostEqual(float(torch.exp(-4 * nll).sum()), 1., places=10)

    def test_no_target_leakage(self):
        """Changing the targets of stage-j sites leaves the NLL of every earlier stage k < j unchanged (the staged
        likelihood only conditions on already-generated sites), and does change stage j's own NLL."""
        l = 8
        ys = rand_vals((3, 1, l, l), self.g).double()
        c = torch.randn(3, 3, device=DEV, dtype=torch.float64)
        tg = torch.randint(0, 5, (3, l, l), generator=self.g, device=DEV)
        st = self.m.emu.stages(l, DEV)

        def per_stage(t):
            yn = (t.double() - 2) / 2
            out = []
            for m, known, oh in st:
                ce = torch.nn.functional.cross_entropy(self.m.emu(ys, c, yn * known, known, oh), t, reduction='none')
                out.append(ce * m)
            return out
        base = per_stage(tg)
        for j in range(1, 4):
            t2 = tg.clone()
            mj = st[j][0][0].bool()
            t2[:, mj] = (t2[:, mj] + 2) % 5
            new = per_stage(t2)
            for k in range(j + 1):
                same = float((base[k] - new[k]).abs().max())
                if k < j:
                    self.assertLess(same, 1e-12, f'stage {k} saw stage {j} targets')
            self.assertGreater(float((base[j] - new[j]).abs().max()), 0)  # its own targets do matter

    def test_step_shapes_and_values(self):
        ys = rand_vals((4, 1, 8, 8), self.g).double()
        c = torch.randn(4, 3, device=DEV, dtype=torch.float64)
        y = self.m.emu.step(ys, c, self.g)
        self.assertEqual(tuple(y.shape), (4, 8, 8))
        self.assertTrue(set((y * 2 + 2).round().unique().tolist()) <= set(range(5)))


class ModeContract(unittest.TestCase):
    def test_oracle_rejects_context(self):
        m = FamilyModel('oracle', hidden=8).to(DEV)
        with self.assertRaises(ValueError):
            m.system_code(context=[(torch.zeros(1, 2, 4, 4, device=DEV), torch.ones(1, device=DEV))])
        self.assertIsNone(m.encoder)

    def test_amortised_rejects_couplings(self):
        m = FamilyModel('amortised', hidden=8, enc_width=8).to(DEV)
        with self.assertRaises(ValueError):
            m.system_code(oracle_code=torch.zeros(2, device=DEV))
        import inspect
        self.assertEqual(list(inspect.signature(m.encoder.forward).parameters), ['groups'])


class InformationViews(unittest.TestCase):
    """What each conditioning mode can see is decided in one place (context_view / oracle_code)."""

    def setUp(self):
        g = make_gen('test', 'views')
        self.pairs = rand_vals((6, 2, 8, 8), g)
        self.off = torch.tensor([-.05, 0., .05, -.05, 0., .05], device=DEV)

    def test_tonly_zeroes_frames(self):
        p, f = context_view('amortised_tonly', self.pairs, 3. * (1 + self.off), 3.)
        self.assertEqual(float(p.abs().max()), 0.)
        p2, f2 = context_view('amortised', self.pairs, 3. * (1 + self.off), 3.)
        self.assertTrue(torch.equal(f, f2) and torch.equal(p2, self.pairs))

    def test_framesonly_blind_to_tref(self):
        a = context_view('amortised_framesonly', self.pairs, 2.5 * (1 + self.off), 2.5)[1]
        b = context_view('amortised_framesonly', self.pairs, 4.1 * (1 + self.off), 4.1)[1]
        self.assertLess(float((a - b).abs().max()), 1e-5)
        c = context_view('amortised', self.pairs, 2.5 * (1 + self.off), 2.5)[1]
        d = context_view('amortised', self.pairs, 4.1 * (1 + self.off), 4.1)[1]
        self.assertGreater(float((c - d).abs().max()), .1)  # the absolute view does see Tref (documented)

    def test_framesonly_encoder_z_independent_of_tref(self):
        torch.manual_seed(0)
        m = FamilyModel('amortised_framesonly', hidden=8, enc_width=8).to(DEV)
        za = m.system_code(context=[context_view(m.mode, self.pairs, 2.5 * (1 + self.off), 2.5)])
        zb = m.system_code(context=[context_view(m.mode, self.pairs, 4.1 * (1 + self.off), 4.1)])
        self.assertLess(float((za - zb).abs().max()), 1e-5)

    def test_oracle_views(self):
        self.assertEqual(len(oracle_code('oracle_tref', [0., 0.], 3.)), 3)
        self.assertEqual(FamilyModel('oracle_tref', hidden=8).z_dim, 3)
        with self.assertRaises(ValueError):
            oracle_code('amortised', [0., 0.], 3.)
        with self.assertRaises(ValueError):
            context_view('oracle', self.pairs, 3. * (1 + self.off), 3.)
        self.assertEqual(set(MODES), {'oracle', 'oracle_tref', 'amortised', 'amortised_tonly', 'amortised_framesonly'})


if __name__ == '__main__':
    unittest.main()
