"""Kernels: FieldEmu == coarse_emulator.Emu for uniform fields (logits, NLL, samples), locality of the field input, ParamKernel
symmetry/size, training reduces the loss."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402
isingemu.use('matched_comparison')
from h2hlib.kernels import (FieldEmu, P2_DIR, ParamKernel, heldout_nll, import_p2, load_p2_emu,  # noqa: E402
                            new_p2_emu, train_kernel)
from h2hlib.sim import DEV, gen  # noqa: E402

CK = isingemu.data_path('pilot_output_structure/net_C4r5_s1.pt')


def rand_y(B, l, seed, hist=1):
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    return (torch.randint(0, 5, (B, hist, l, l), device=DEV, generator=g).float() - 2) / 2


@unittest.skipUnless(DEV == 'cuda', 'p2 is cuda-only')
class TestFieldEmu(unittest.TestCase):
    def setUp(self):
        self.k = load_p2_emu(CK, 'C4r5') if CK.exists() else FieldEmu(new_p2_emu('C4r5'))
        self.T = torch.tensor([2.1, 2.27, 2.6], device=DEV)

    def test_uniform_field_bitwise(self):
        e = self.k.emu; ys = rand_y(3, 8, 0); l = 8
        Tf = self.T[:, None, None].expand(-1, l, l).contiguous()
        for m, known, oh in self.k.stages(l):
            vis = (rand_y(3, l, 1)[:, 0]) * known
            a = e(ys, self.T, vis, known, oh); b = self.k(ys, self.T, vis, known, oh); c = self.k(ys, Tf, vis, known, oh)
            self.assertTrue(torch.equal(a, b)); self.assertTrue(torch.equal(a, c))
        tgt = torch.randint(0, 5, (3, l, l), device=DEV)
        self.assertTrue(torch.equal(e.nll(ys, self.T, tgt), self.k.nll(ys, Tf, tgt)))

    def test_step_bitwise(self):
        ys = rand_y(3, 8, 2)
        a = self.k.emu.step(ys, self.T, gen('s', 1)); b = self.k.step(ys, self.T, gen('s', 1))
        c = self.k.step(ys, self.T[:, None, None].expand(-1, 8, 8).contiguous(), gen('s', 1))
        self.assertTrue(torch.equal(a, b)); self.assertTrue(torch.equal(a, c))

    def test_weights_untouched(self):
        sd = torch.load(CK, map_location=DEV) if CK.exists() else None
        if sd is None:
            self.skipTest('checkpoint missing')
        for k, v in self.k.emu.state_dict().items():
            self.assertTrue(torch.equal(v, sd[k]))

    def test_field_locality(self):
        """C4r5 has two 3x3 convolutions: a temperature change at distance > 2 (circular) cannot change a logit."""
        l = 16; ys = rand_y(1, l, 3); T = torch.full((1, l, l), 2.27, device=DEV); T2 = T.clone(); T2[0, 8, 8] = 3.0
        diff = 0
        for m, known, oh in self.k.stages(l):
            vis = rand_y(1, l, 7)[:, 0] * known
            diff = diff + (self.k(ys, T, vis, known, oh) - self.k(ys, T2, vis, known, oh)).abs().amax(1)[0]
        far = torch.ones(l, l, dtype=torch.bool, device=DEV); far[6:11, 6:11] = False
        self.assertEqual(float(diff[far].max()), 0.)
        self.assertGreater(float(diff[8, 8]), 0.)

    def test_clamp(self):
        m = torch.zeros(8, 8, dtype=torch.bool, device=DEV); m[:, 0] = True
        y = self.k.step(rand_y(3, 8, 4), self.T, gen('c'), clamp=(m, 1.))
        self.assertTrue(torch.all(y[:, :, 0] == 1))


class TestParamKernel(unittest.TestCase):
    def test_sizes_and_symmetry(self):
        for ar, n in ((1, 18), (4, 22)):
            k = ParamKernel(ar).to(DEV)
            with torch.no_grad():
                for p in k.parameters():
                    p.copy_(torch.randn_like(p))
            self.assertEqual(k.n_params, n)
            ys = rand_y(2, 8, 5); T = torch.tensor([2.0, 2.5], device=DEV)
            vis = rand_y(2, 8, 6)[:, 0]; known = (torch.rand(1, 8, 8, device=DEV) < .5).float()
            a = k(ys, T, vis * known, known); b = k(-ys, T, -vis * known, known).flip(1)
            self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_training_reduces_loss(self):
        torch.manual_seed(0)
        g = torch.Generator(); g.manual_seed(0)
        fr = torch.randint(1, 4, (12, 16, 4, 4), generator=g).to(torch.int8)
        fr[:, :8] = 4  # half of the chains frozen at +1 -> learnable
        T = torch.full((16,), 2.3)
        k = ParamKernel(4).to(DEV); h = train_kernel(k, [(fr, T)], 60, 1, lr=5e-2)
        self.assertLess(np.mean(h[-10:]), h[0])
        self.assertEqual(heldout_nll(k, fr, T).shape, (16,))


class TestStagedClampVisibility(unittest.TestCase):
    def test_vis_zero_where_unknown(self):
        """With a clamp, the sampler must never see vis != 0 where known == 0."""
        k = ParamKernel(4).to(DEV); seen = []
        orig = k.forward

        def spy(ys, T, vis=None, known=None, stg=None):
            if vis is not None:
                seen.append(float(((vis != 0).float() * (1 - known)).sum()))   # visible values on unknown sites
            return orig(ys, T, vis, known, stg)
        k.forward = spy
        m = torch.zeros(8, 8, dtype=torch.bool, device=DEV); m[:, 0] = True; m[:, 3] = True
        y = k.step(rand_y(3, 8, 9), torch.full((3,), 2.3, device=DEV), gen('v'), clamp=(m, 1.))
        self.assertEqual(len(seen), 4); self.assertEqual(max(seen), 0.)
        self.assertTrue(torch.all(y[:, m] == 1))


class TestQuenchSchedule(unittest.TestCase):
    def test_fraction_and_eq_order_unchanged(self):
        g = torch.Generator(); g.manual_seed(1)
        eq = (torch.randint(0, 5, (10, 6, 4, 4), generator=g).to(torch.int8), torch.full((6,), 2.3), 'eq')
        qu = (torch.randint(0, 5, (10, 6, 4, 4), generator=g).to(torch.int8), torch.full((6,), 2.27), 'quench')
        calls = []

        class Spy(ParamKernel):
            def nll(self, ys, T, tgt):
                calls.append(float(T[0])); return super().nll(ys, T, tgt)
        torch.manual_seed(0); k = Spy(1).to(DEV); train_kernel(k, [eq, qu], 400, 1, quench_fraction=.25)
        frac = np.mean(np.isclose(calls, 2.27)); self.assertAlmostEqual(frac, .25, delta=.06)
        calls.clear(); torch.manual_seed(0); k = Spy(1).to(DEV); train_kernel(k, [eq[:2]], 5, 1)
        self.assertTrue(np.allclose(calls, 2.3))


if __name__ == '__main__':
    unittest.main()
