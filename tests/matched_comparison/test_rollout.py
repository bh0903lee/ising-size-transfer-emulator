"""Rollouts: eq_curve reproduces coarse_emulator.curve bitwise (emulator and truth); quench time grid; kernel run with fields."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402
isingemu.use('matched_comparison')
from h2hlib.kernels import P2_DIR, FieldEmu, ParamKernel, import_p2, load_p2_emu, new_p2_emu  # noqa: E402
from h2hlib.rollout import eq_curve, kernel_run, quench_curve, record_steps  # noqa: E402
from h2hlib.sim import DEV, TAU, gen  # noqa: E402

CK = isingemu.data_path('pilot_output_structure/net_C4r5_s1.pt')


@unittest.skipUnless(DEV == 'cuda', 'p2 is cuda-only')
class TestP2Equivalence(unittest.TestCase):
    def test_emu_curve_bitwise(self):
        p2 = import_p2(); k = load_p2_emu(CK) if CK.exists() else FieldEmu(new_p2_emu())
        a = p2.curve('emu', k.emu, 8, [2.2, 2.5], 3, 3, 4, 'tst'); b = eq_curve('emu', k, 8, [2.2, 2.5], 3, 3, 4, 'tst')
        for key in ('m2', 'm4', 'half'):
            self.assertTrue(np.array_equal(a[key], b[key]), key)
        self.assertEqual(b['mabs'].shape, (2, 3))

    def test_truth_curve_bitwise(self):
        p2 = import_p2()
        a = p2.curve('truth', None, 8, [2.2, 2.5], 3, 3, 4, 'tst'); b = eq_curve('truth', None, 8, [2.2, 2.5], 3, 3, 4, 'tst')
        for key in ('m2', 'm4', 'half'):
            self.assertTrue(np.array_equal(a[key], b[key]), key)
        self.assertTrue(np.all(b['mabs'] ** 2 <= b['m2'] + 1e-6))   # Jensen


class TestRollout(unittest.TestCase):
    def test_record_steps(self):
        self.assertEqual(record_steps([2, 4, 10]).tolist(), [0, 1, 4])
        with self.assertRaises(ValueError):
            record_steps([3])

    def test_quench_shapes_and_start(self):
        k = ParamKernel(1).to(DEV)
        q = quench_curve('emu', k, 8, 2.27, 5, [2, 6, 20], 'q'); self.assertEqual(q['m'].shape, (3, 5))
        t = quench_curve('truth', None, 8, 2.27, 5, [2, 6, 20], 'q'); self.assertEqual(t['m'].shape, (3, 5))

    def test_kernel_run_field_schedule(self):
        k = ParamKernel(4).to(DEV); l = 8; B = 2; seen = []
        Tf = torch.full((B, l, l), 2.3, device=DEV)
        y = kernel_run(k, torch.zeros(B, l, l, device=DEV), 3, lambda s: Tf * (1 + .01 * s), gen('k'), lambda s, y: seen.append(s))
        self.assertEqual(seen, [0, 1, 2]); self.assertEqual(tuple(y.shape), (B, l, l))
        self.assertTrue(set(np.unique(y.cpu().numpy()).tolist()) <= {-1., -.5, 0., .5, 1.})


if __name__ == '__main__':
    unittest.main()
