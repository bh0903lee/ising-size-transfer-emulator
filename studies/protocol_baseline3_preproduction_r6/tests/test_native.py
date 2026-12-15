"""Independent native-backend checks. Written before compile/first execution.

Only synthetic states and distributions are used. No contract, reference,
comparator, prior run, or large-system data are read. Native grids have side
at most 8 (microscopic interpretation L<=16). Build is never automatic.
Run only after independent review and separately authorized compilation.
"""
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ['H2H_DEVICE'] = 'cpu'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np
from scipy.integrate import quad
import torch
import b3_cpu as native

torch.set_num_threads(1)
needs_native = unittest.skipUnless((HERE / 'build' / 'libphi6.so').exists(), 'native library not built (separate step: '
                                 'g++ -std=c++17 -O3 -fPIC -shared cpp_phi6.cpp -o build/libphi6.so)')


def independent_energy(x, theta, temperatures, Tc, q):
    """Autograd expression built directly from the declared free energy."""
    r = temperatures[:, None, None] / Tc
    u = 1. / r - 1.
    local = ((theta['a0'] + theta['a1']*u + theta['a2']*u*u)*x*x/2
             + theta['b']*x**4/4 + theta['c6']*x**6/6) / (q*q)
    bonds = ((x - torch.roll(x, 1, 1))**2
             + (x - torch.roll(x, 1, 2))**2)
    return (local + theta['kappa']*bonds/(2*r)).sum((1, 2))


def independent_given_sweep(x, a, b, c, k, dt, normals, uniforms):
    """Scalar conditional-density derivation, separate from native helpers.

    Reverse/forward Gaussian log densities are evaluated separately and the
    local energy contains each of the site's four bonds explicitly.
    """
    y = x.copy()
    B, n, _ = y.shape
    accepted = 0
    for color in (0, 1):
        old_color = y.copy()
        for chain in range(B):
            for row in range(n):
                for col in range(n):
                    if (row + col) % 2 != color:
                        continue
                    near = np.array([old_color[chain, (row-1) % n, col],
                                     old_color[chain, (row+1) % n, col],
                                     old_color[chain, row, (col-1) % n],
                                     old_color[chain, row, (col+1) % n]])
                    def energy(v):
                        return (a[chain]*v*v/2 + b[chain]*v**4/4
                                + c[chain]*v**6/6
                                + k[chain]*np.sum((v-near)**2)/2)
                    def force(v):
                        return -(a[chain]*v + b[chain]*v**3
                                 + c[chain]*v**5
                                 + k[chain]*np.sum(v-near))
                    old = old_color[chain, row, col]
                    h = dt[chain]
                    forward_mean = old + h*force(old)
                    proposed = forward_mean + math.sqrt(2*h)*normals[color, chain, row, col]
                    backward_mean = proposed + h*force(proposed)
                    log_forward = -(proposed-forward_mean)**2/(4*h)
                    log_backward = -(old-backward_mean)**2/(4*h)
                    log_accept = energy(old)-energy(proposed)+log_backward-log_forward
                    if math.log(uniforms[color, chain, row, col]) < min(0., log_accept):
                        y[chain, row, col] = proposed
                        accepted += 1
    return y, accepted / y.size


@needs_native
class DeterministicPhysics(unittest.TestCase):
    def test_energy_force_against_autograd_both_meshes(self):
        rs = np.random.RandomState(261026)
        theta = dict(native.DEFAULT, a0=.7, a1=-1.3, a2=.4, b=-.6,
                     c6=.9, kappa=.55)
        T = torch.tensor([1.9, 2.27, 2.8], dtype=torch.float64)
        for q in (1, 2):
            with self.subTest(q=q):
                x = torch.tensor(rs.normal(0, .45, (3, 4*q, 4*q)),
                                 dtype=torch.float64, requires_grad=True)
                expected = independent_energy(x, theta, T, 2.269, q)
                force = -torch.autograd.grad(expected.sum(), x)[0]
                actual_e, actual_f = native.energy_force(x.detach().numpy(),
                                                         theta, T.numpy(), 2.269, q)
                np.testing.assert_allclose(actual_e, expected.detach().numpy(), rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(actual_f, force.numpy(), rtol=1e-12, atol=1e-12)

    def test_supplied_draw_two_color_sweep_both_meshes(self):
        rs = np.random.RandomState(9831)
        for q in (1, 2):
            with self.subTest(q=q):
                n, B = 4*q, 3
                x = rs.normal(0, .6, (B, n, n))
                before = x.copy()
                a = np.array([-.4, .6, 1.2]) / q**2
                b = np.array([-.7, .3, -.2]) / q**2
                c = np.array([.8, .5, 1.1]) / q**2
                k = np.array([.4, .7, .25])
                dt = np.array([.03, .12, .25])
                z = rs.normal(size=(2, B, n, n))
                u = rs.uniform(.001, .999, size=z.shape)
                expected, expected_acc = independent_given_sweep(x, a, b, c, k, dt, z, u)
                actual, actual_acc, rejected = native.sweep_given(x, a, b, c, k, dt, z, u)
                np.testing.assert_array_equal(x, before)
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
                self.assertEqual(actual_acc, expected_acc)
                self.assertEqual(rejected, 0)
                self.assertGreater(actual_acc, 0.)
                self.assertLess(actual_acc, 1.)


@needs_native
class NativeStreamsAndClock(unittest.TestCase):
    def test_reproducibility_and_contract_namespace(self):
        initial = torch.zeros(6, 4, 4, dtype=torch.float64)
        T = torch.full((6,), 2.3, dtype=torch.float64)
        outputs, seeds = [], []
        for contract in (0, 0, 2):
            model = native.Phi6Kernel(native.DEFAULT, 2.269, h=.03,
                                     contract_seed=contract)
            try:
                g = torch.Generator().manual_seed(831)
                x = initial.clone()
                for _ in range(4):
                    x = model.step(x[:, None], T, g)
                outputs.append(x.numpy().copy())
                seeds.append(model.rng_seed)
            finally:
                model.close()
        np.testing.assert_array_equal(outputs[0], outputs[1])
        self.assertEqual(seeds[0], seeds[1])
        self.assertNotEqual(seeds[0], seeds[2])
        self.assertFalse(np.array_equal(outputs[0], outputs[2]))

    def test_q2_projection_state_and_per_temperature_clocks(self):
        theta = dict(native.DEFAULT, gamma0=.08, g1=.7)
        Tc, h = 2.269, .03
        model = native.Phi6Kernel(theta, Tc, h=h, refinement=2, contract_seed=2)
        g = torch.Generator().manual_seed(32)
        x = torch.zeros(3, 4, 4, dtype=torch.float64)
        T = torch.tensor([2., 2.3, 2.6], dtype=torch.float64)
        try:
            projected = model.step(x[:, None], T, g)
            fine = model.state.numpy()
            self.assertEqual(fine.shape, (3, 8, 8))
            np.testing.assert_allclose(projected.numpy(), fine.reshape(3, 4, 2, 4, 2).mean((2, 4)), rtol=0, atol=1e-15)
            # Returned state is a copy, so external inspection cannot alter it.
            exposed = model.state
            exposed.zero_()
            self.assertFalse(torch.equal(model.state, exposed))
            gamma = theta['gamma0']*np.exp(theta['g1']*(Tc/T.numpy()-1))
            count = max(1, math.ceil(float((gamma*4).max())/h-1e-7))
            self.assertEqual(model.last_substeps, count)
            self.assertEqual(len(model.step_dt_table), 3)
            rows = {r['T']: r for r in model.step_dt_table.values()}
            for j, temperature in enumerate(T.numpy()):
                row = rows[temperature]
                self.assertEqual(row['n_substeps'], count)
                self.assertAlmostEqual(row['effective_dt'], gamma[j]/count, 14)
                self.assertAlmostEqual(row['fine_mala_dt'], gamma[j]*4/count, 14)
                self.assertAlmostEqual(row['physical_substep_sweeps']*count, 2., 14)
            self.assertGreater(model.acceptance_sum/model.steps, 0.)
            self.assertLessEqual(model.acceptance_sum/model.steps, 1.)
            model.step(projected[:, None], T, g)
            self.assertEqual(model.steps, 2*count)
        finally:
            model.close()

    def test_near_harmonic_first_moment_uses_gamma_clock(self):
        # With b=0 and c6,kappa=1e-10, the single-site SDE differs negligibly
        # from OU. h=.005 limits MALA dynamic-discretization error. One block
        # has mobility clock gamma=.5, hence E[x_1]=1.2*exp(-.5), not exp(-1).
        theta = dict(native.DEFAULT, a0=1., a1=0., a2=0., b=0.,
                     c6=1e-10, kappa=1e-10, gamma0=.5, g1=0.)
        model = native.Phi6Kernel(theta, 2.3, h=.005, contract_seed=9)
        try:
            x = torch.full((256, 4, 4), 1.2, dtype=torch.float64)
            y = model.step(x[:, None], torch.full((256,), 2.3, dtype=torch.float64),
                           torch.Generator().manual_seed(812))
            chain_means = y.numpy().mean((1, 2))
            se = chain_means.std(ddof=1)/math.sqrt(len(chain_means))
            target = 1.2*math.exp(-.5)
            self.assertLess(abs(chain_means.mean()-target), 6*se+.005)
            self.assertEqual(model.last_substeps, 100)
        finally:
            model.close()


class FailClosed(unittest.TestCase):
    @needs_native
    def test_shapes_temperatures_and_stable_parameters(self):
        T = np.array([2.3, 2.3])
        for bad in (np.zeros((2, 5, 5)), np.zeros((2, 4, 6)), np.zeros((0, 4, 4))):
            with self.assertRaises(ValueError):
                native.energy_force(bad, native.DEFAULT, T, 2.269)
        with self.assertRaises(ValueError):
            native.energy_force(np.zeros((2, 4, 4)), native.DEFAULT, np.array([2.3]), 2.269)
        for key in ('c6', 'kappa', 'gamma0'):
            with self.assertRaises(ValueError):
                native.Phi6Kernel(dict(native.DEFAULT, **{key:0.}), 2.269)
        model = native.Phi6Kernel(native.DEFAULT, 2.269)
        try:
            with self.assertRaises(ValueError):
                model.step(torch.zeros(2, 1, 4, 4), torch.tensor([0., 2.3]), torch.Generator())
            with self.assertRaises(ValueError):
                model.step(torch.zeros(2, 2, 4, 4), torch.tensor([2.3, 2.3]), torch.Generator())
        finally:
            model.close()

    @needs_native
    def test_active_generator_geometry_changes_and_closed_object(self):
        model = native.Phi6Kernel(native.DEFAULT, 2.269, h=.04)
        x = torch.zeros(2, 1, 4, 4, dtype=torch.float64)
        T = torch.full((2,), 2.3, dtype=torch.float64)
        try:
            model.step(x, T, torch.Generator().manual_seed(1))
            with self.assertRaises(ValueError):
                model.step(x, T, torch.Generator().manual_seed(2))
            with self.assertRaises(ValueError):
                model.step(torch.zeros(2, 1, 6, 6), T, torch.Generator().manual_seed(1))
        finally:
            model.close()
        with self.assertRaises(RuntimeError):
            model.step(x, T, torch.Generator().manual_seed(1))

    @needs_native
    def test_substep_cap_and_overflow_invalidate_native_object(self):
        T = torch.full((2,), 2.3, dtype=torch.float64)
        for case in ('cap', 'overflow'):
            with self.subTest(case=case):
                model = native.Phi6Kernel(native.DEFAULT, 2.269,
                                         h=.001 if case=='cap' else .03,
                                         max_substeps=1 if case=='cap' else 4096)
                x = torch.full((2, 1, 4, 4), 0. if case=='cap' else 1e100,
                               dtype=torch.float64)
                try:
                    with self.assertRaises((RuntimeError, FloatingPointError)):
                        model.step(x, T, torch.Generator().manual_seed(9))
                    with self.assertRaisesRegex(RuntimeError, 'invalidated/closed'):
                        model.step(torch.zeros_like(x), T, torch.Generator().manual_seed(9))
                finally:
                    model.close()

    def test_invalid_supplied_noise_rejected(self):
        x = np.zeros((2, 4, 4))
        coeff = [np.ones(2), np.zeros(2), np.ones(2), np.ones(2), np.full(2, .02)]
        z = np.zeros((2, 2, 4, 4))
        with self.assertRaises(ValueError):
            native.sweep_given(x, *coeff, z, np.zeros_like(z))
        with self.assertRaises(ValueError):
            native.sweep_given(x, *coeff, z[:1], np.full_like(z, .5))


@needs_native
class StationaryDistribution(unittest.TestCase):
    def test_native_single_site_moments_against_independent_quadrature(self):
        # Fixed, non-adaptive MC budget: 64 independent chains, each 4x4;
        # 300 burn blocks + 400 retained blocks. Site coupling is 1e-10.
        # SE is estimated across whole-chain time/site means, retaining serial
        # dependence within a chain. Six-SE + .01 is an explicit conservative
        # smoke tolerance, not a calibrated scientific coverage guarantee.
        # No equilibrium claim for critical or interacting large lattices.
        for name, a, b, c in (('near_gaussian', 1., 0., 1e-10),
                              ('anharmonic', .8, -.2, .5)):
            with self.subTest(target=name):
                def weight(v):
                    return math.exp(-(a*v*v/2+b*v**4/4+c*v**6/6))
                Z, _ = quad(weight, -np.inf, np.inf, epsabs=1e-11, epsrel=1e-11)
                targets = {power:quad(lambda v: v**power*weight(v), -np.inf, np.inf,
                                     epsabs=1e-11, epsrel=1e-11)[0]/Z for power in (2, 4)}
                theta = dict(native.DEFAULT, a0=a, a1=0., a2=0., b=b, c6=c,
                             kappa=1e-10, gamma0=.3, g1=0.)
                model = native.Phi6Kernel(theta, 2.3, h=.2, contract_seed=7)
                try:
                    x = torch.zeros(64, 4, 4, dtype=torch.float64)
                    T = torch.full((64,), 2.3, dtype=torch.float64)
                    g = torch.Generator().manual_seed(33481)
                    sums = {power:np.zeros(64) for power in (2, 4)}
                    for block in range(700):
                        x = model.step(x[:, None], T, g)
                        if block >= 300:
                            for power in sums:
                                sums[power] += (x.numpy()**power).mean((1, 2))
                    for power in sums:
                        chain_mean = sums[power]/400
                        se = chain_mean.std(ddof=1)/math.sqrt(64)
                        self.assertLess(abs(chain_mean.mean()-targets[power]), 6*se+.01,
                                        msg=f'{name} moment {power}: MC vs quadrature')
                    self.assertGreater(model.acceptance_sum/model.steps, .2)
                    self.assertLessEqual(model.acceptance_sum/model.steps, 1.)
                finally:
                    model.close()


class TimeAxisRegression(unittest.TestCase):
    def test_v2_loader_and_comparison_reject_truncated_time_arrays(self):
        # Import path setup precedes b3_data; no data-loaded globals are used.
        from b3_deps import proto
        from b3_data import load_drive
        from b3_score import compare
        p = dict(name='native_synthetic', kind='linear', T_start=2.7, T_end=2.,
                 ramp_sweeps=16, hold_sweeps=8, rec_every=1)
        Tk, rec, ts = proto.schedule(p)
        valid = dict(t=ts, T=Tk[rec], m=np.full((len(ts), 6), .5), ec=np.full((len(ts), 6), -.5))
        invalid = dict(valid, m=np.full((1, 6), .5), ec=np.full((1, 6), -.5))
        with tempfile.TemporaryDirectory(dir=HERE/'tests', prefix='native_synthetic_') as temp:
            path = Path(temp)/'small_native_synthetic_L8.npz'
            np.savez(path, **invalid)
            with self.assertRaises(ValueError):
                load_drive(path, 8, p, proto.schedule)
        with self.assertRaises(ValueError):
            compare(p, valid, dict(phi6=invalid, emu_s1=valid), 2.269, {}, nb=3)
        with self.assertRaises(ValueError):
            compare(p, invalid, dict(phi6=valid, emu_s1=valid), 2.269, {}, nb=3)


if __name__ == '__main__':
    unittest.main()
