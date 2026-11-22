"""Deterministic forward chunk (exec.fwd_chunk): same function as the full-batch
forward. CPU float64: logits, probabilities, NLL, per-chain NLL, gradients and samples (same generator) EQUAL (tol
1e-12); Z2 and periodic translation equivariance hold for the chunked forward; a batch that is not a multiple of the
chunk is handled; sampling and training-noise corruption are not chunked (same RNG consumption). The float32 / GPU
comparison is statistical and is not part of this file.
The tests that take more than about a minute on CPU are skipped unless ISEMU_SLOW_TESTS=1."""
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402

isingemu.use('learned_backbones')
import mlblib  # noqa: E402,F401
from mlblib.models import build  # noqa: E402
from h2hlib.kernels import train_kernel  # noqa: E402
from h2hlib.rollout import eq_curve  # noqa: E402
from h2hlib.sim import DEV, gen  # noqa: E402
SLOW = unittest.skipUnless(os.environ.get('ISEMU_SLOW_TESTS') == '1', 'slow on CPU (1-4 min); set ISEMU_SLOW_TESTS=1 to run')

ARCH = {'dilres': dict(family='dilres', width=8, dilations=(1, 2, 4, 2, 1)), 'mpnn': dict(family='mpnn', width=8, steps=3)}
TOL = 1e-12


def pair(fam, chunk, double=True, noise=0.):
    torch.manual_seed(0); a = build(dict(ARCH[fam], noise=noise)); b = build(dict(ARCH[fam], noise=noise)); b.load_state_dict(a.state_dict())
    b.fwd_chunk = chunk
    if double:
        a, b = a.double(), b.double()
    return a.eval(), b.eval()


def ys_(B, l, seed, dt=torch.float64):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return ((torch.randint(0, 5, (B, 1, l, l), device=DEV, generator=g).float() - 2) / 2).to(dt)


class TestChunkEquivalence(unittest.TestCase):
    def test_logits_probs_nll_equal_all_stages(self):
        for fam in ARCH:
            for B, c in ((24, 8), (25, 8), (7, 3)):   # incl. a remainder chunk
                a, b = pair(fam, c); l = 8; ys = ys_(B, l, 1); T = torch.linspace(2., 2.6, B, device=DEV, dtype=torch.float64)
                tgt = torch.randint(0, 5, (B, l, l), device=DEV, generator=torch.Generator(device=DEV).manual_seed(2))
                with torch.no_grad():
                    for m, known, oh in a.stages(l):
                        vis = ((tgt.double() - 2) / 2) * known.double()
                        la, lb = a(ys, T, vis, known.double(), oh.double()), b(ys, T, vis, known.double(), oh.double())
                        self.assertLess(float((la - lb).abs().max()), TOL, (fam, B, c))
                        self.assertLess(float((torch.softmax(la, 1) - torch.softmax(lb, 1)).abs().max()), TOL)
                    self.assertLess(abs(float(a.nll(ys, T, tgt)) - float(b.nll(ys, T, tgt))), TOL)
                    self.assertLess(float((a.nll_per_chain(ys, T, tgt) - b.nll_per_chain(ys, T, tgt)).abs().max()), TOL)

    def test_temperature_field_input(self):
        for fam in ARCH:
            a, b = pair(fam, 4); l = 8; B = 10; ys = ys_(B, l, 3); T = 2. + .5 * torch.rand(B, l, l, device=DEV, dtype=torch.float64)
            st = a.stages(l)[2]
            with torch.no_grad():
                self.assertLess(float((a(ys, T, ys[:, 0] * st[1], st[1].double(), st[2].double()) - b(ys, T, ys[:, 0] * st[1], st[1].double(), st[2].double())).abs().max()), TOL)

    def test_gradients_equal_training_mode_with_noise(self):
        for fam in ARCH:
            a, b = pair(fam, 8, noise=.05); a.train(); b.train(); l = 8; B = 24; ys = ys_(B, l, 4); T = torch.full((B,), 2.3, device=DEV, dtype=torch.float64)
            tgt = torch.randint(0, 5, (B, l, l), device=DEV, generator=torch.Generator(device=DEV).manual_seed(5))
            torch.manual_seed(11); la = a.nll(ys, T, tgt); la.backward()
            torch.manual_seed(11); lb = b.nll(ys, T, tgt); lb.backward()   # same corruption draw (full batch, once)
            self.assertLess(abs(float(la) - float(lb)), TOL, fam)
            for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
                self.assertLess(float((pa.grad - pb.grad).abs().max()), 1e-10, (fam, n))

    def test_samples_identical_same_generator(self):
        for fam in ARCH:
            a, b = pair(fam, 5); l = 8; B = 23; ys = ys_(B, l, 6); T = torch.full((B,), 2.27, device=DEV, dtype=torch.float64)
            sa, sb = a.step(ys, T, gen('chunk', fam)), b.step(ys, T, gen('chunk', fam))
            self.assertTrue(torch.equal(sa, sb), fam)

    def test_z2_and_translation_equivariance_chunked(self):
        for fam in ARCH:
            _, b = pair(fam, 3); l = 16; B = 7; ys = ys_(B, l, 7); T = torch.linspace(2.1, 2.5, B, device=DEV, dtype=torch.float64)
            m, known, oh = b.stages(l)[1]; vis = ys_(B, l, 8)[:, 0] * known.double(); kn = known.double(); oh = oh.double()
            with torch.no_grad():
                o = b(ys, T, vis, kn, oh)
                self.assertLess(float((b(-ys, T, -vis, kn, oh) - o.flip(1)).abs().max()), 1e-10, fam)
                s = (2, 4)
                o2 = b(torch.roll(ys, s, (2, 3)), T, torch.roll(vis, s, (1, 2)), torch.roll(kn, s, (1, 2)), oh)
                self.assertLess(float((torch.roll(o, s, (2, 3)) - o2).abs().max()), 1e-10, fam)

    @SLOW
    @unittest.skipUnless(DEV == 'cpu', 'bitwise float32 equality is a CPU property; the GPU check is statistical (chunking validation)')
    def test_rollout_and_training_identical_float32_cpu(self):
        """Small-system multi-trajectory rollouts (float32, CPU): identical trajectories / moments (bitwise
        float32 equality is a CPU property; not tested on GPU)."""
        for fam in ARCH:
            a, b = pair(fam, 6, double=False)
            ca = eq_curve('emu', a, 8, [2.2, 2.4], 9, 3, 5, 'roll')
            cb = eq_curve('emu', b, 8, [2.2, 2.4], 9, 3, 5, 'roll')
            for k in ca:
                self.assertTrue(np.array_equal(ca[k], cb[k]), (fam, k))
            g = torch.Generator().manual_seed(0); fr = torch.randint(0, 5, (6, 30, 4, 4), generator=g).to(torch.int8)
            data = [(fr, torch.tensor([2.0] * 15 + [2.5] * 15), 'eq')]
            ha = train_kernel(a, data, 4, 3, lr=1e-2); hb = train_kernel(b, data, 4, 3, lr=1e-2)
            self.assertTrue(np.allclose(ha, hb, rtol=0, atol=1e-6), fam)


class TestChunkConfig(unittest.TestCase):
    def test_per_family_chunk_is_part_of_identity(self):
        import mlb
        cfg = dict(exec=dict(fwd_chunk={'dilres': 864, 'mpnn': 0}, device='cpu'))
        self.assertEqual(mlb.fwd_chunk(cfg, 'dilres'), 864); self.assertEqual(mlb.fwd_chunk(cfg, 'mpnn'), 0)
        self.assertEqual(mlb.make_kernel(dict(ARCH['dilres']), cfg).fwd_chunk, 864); self.assertEqual(mlb.make_kernel(dict(ARCH['mpnn']), cfg).fwd_chunk, 0)
        self.assertNotEqual(mlb.backend(cfg, 'dilres'), mlb.backend(cfg, 'mpnn'))
        self.assertEqual(mlb.fwd_chunk(dict(exec=dict(fwd_chunk=32)), 'mpnn'), 32)
        self.assertEqual(mlb.fwd_chunk({}, 'dilres'), 0)


if __name__ == '__main__':
    unittest.main()
