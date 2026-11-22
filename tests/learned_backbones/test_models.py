"""Unit tests for the ML baselines (run on CPU with ISEMU_DEVICE=cpu, or on GPU:
python -m unittest discover -s tests/learned_backbones -t .).
Size transfer, translation equivariance, locality (receptive field), staged causality (no target leakage),
normalisation by exact enumeration, sample/likelihood consistency, Z2, noise injection, determinism, parameter budget,
compatibility with the FROZEN h2hlib training / selection / rollout code, provenance checks, decision helpers.
The tests that take more than about a minute on CPU are skipped unless ISEMU_SLOW_TESTS=1."""
import itertools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402
SLOW = unittest.skipUnless(os.environ.get('ISEMU_SLOW_TESTS') == '1', 'slow on CPU (1-4 min); set ISEMU_SLOW_TESTS=1 to run')

isingemu.use('learned_backbones')
import mlblib  # noqa: E402,F401
from mlblib.models import C4R5_PARAMS, DilResKernel, MPNNKernel, build, cpad  # noqa: E402
from h2hlib.kernels import select_and_train, train_kernel  # noqa: E402
from h2hlib.rollout import eq_curve, quench_curve  # noqa: E402
from h2hlib.sim import DEV, gen  # noqa: E402

torch.backends.cudnn.deterministic = True
ARCHS = {'dilres': dict(family='dilres'), 'mpnn': dict(family='mpnn')}
SMALL = {'dilres': dict(family='dilres', width=8, dilations=(1, 2, 1)), 'mpnn': dict(family='mpnn', width=8, steps=2)}


def model(arch, seed=0, double=False, **kw):
    torch.manual_seed(seed); m = build(dict(arch, **kw)).eval()
    with torch.no_grad():   # random init has small last layers; scale up so tests are sensitive
        for p in m.parameters():
            p.mul_(1.5)
    return m.double() if double else m


def rand_y(B, l, seed, hist=1, dtype=torch.float32):
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    return ((torch.randint(0, 5, (B, hist, l, l), device=DEV, generator=g).float() - 2) / 2).to(dtype)


def stage_inputs(m, ys, k, seed=5):
    l = ys.shape[-1]; st = m.stages(l)[k]; vis = rand_y(ys.shape[0], l, seed, dtype=ys.dtype)[:, 0] * st[1].to(ys.dtype)
    return vis, st[1].to(ys.dtype), st[2].to(ys.dtype)


class TestBudget(unittest.TestCase):
    def test_param_count_within_25pct_of_c4r5(self):
        import coarse_emulator as p2
        self.assertEqual(sum(p.numel() for p in p2.Emu(**p2.VARS['C4r5']).parameters()), C4R5_PARAMS)
        for n, a in ARCHS.items():
            r = build(a).n_params / C4R5_PARAMS
            self.assertTrue(.75 <= r <= 1.25, f'{n}: {r}')

    def test_same_input_channels_as_c4r5(self):
        for a in ARCHS.values():
            self.assertEqual(build(a).cin, 8)   # hist 1 + t + vis + known + 4 stage one-hot


class TestSizeTransfer(unittest.TestCase):
    def test_any_lattice_size(self):
        for n, a in ARCHS.items():
            m = model(a); T = torch.tensor([2.3], device=DEV)
            for l in (2, 4, 6, 8, 12, 16, 32):
                ys = rand_y(1, l, l); vis, kn, stg = stage_inputs(m, ys, 1)
                with torch.no_grad():
                    out = m(ys, T, vis, kn, stg)
                self.assertEqual(tuple(out.shape), (1, 5, l, l)); self.assertTrue(torch.isfinite(out).all(), n)
                y = m.step(ys, T, gen('t', l))
                self.assertEqual(tuple(y.shape), (1, l, l))
                self.assertTrue(set(torch.unique(y).tolist()) <= {-1., -.5, 0., .5, 1.})

    def test_cpad_matches_torch_circular(self):
        x = torch.randn(2, 3, 5, 7)
        for p in (1, 3, 5):
            self.assertTrue(torch.equal(cpad(x, p), torch.nn.functional.pad(x, (p, p, p, p), mode='circular')))
        y = cpad(x, 11)   # pad larger than the lattice (torch refuses): pure index wrapping
        i, j = torch.arange(-11, 16) % 5, torch.arange(-11, 18) % 7
        self.assertTrue(torch.equal(y, x[..., i, :][..., j]))

    def test_translation_equivariance_even_shifts(self):
        for n, a in ARCHS.items():
            m = model(a); T = torch.tensor([2.2, 2.5], device=DEV); l = 16
            ys = rand_y(2, l, 3)
            for k in range(4):
                vis, kn, stg = stage_inputs(m, ys, k)
                with torch.no_grad():
                    o = m(ys, T, vis, kn, stg)
                    s = (2, 4)
                    o2 = m(torch.roll(ys, s, (2, 3)), T, torch.roll(vis, s, (1, 2)), torch.roll(kn, s, (1, 2)), stg)
                self.assertTrue(torch.allclose(torch.roll(o, s, (2, 3)), o2, atol=1e-4), n)

    def test_odd_shift_equivariance_without_stages(self):
        for n, a in ARCHS.items():
            m = model(a, ar=1); T = torch.tensor([2.3], device=DEV); ys = rand_y(1, 12, 4)
            with torch.no_grad():
                self.assertTrue(torch.allclose(torch.roll(m(ys, T), (1, 3), (2, 3)), m(torch.roll(ys, (1, 3), (2, 3)), T), atol=1e-4), n)


class TestLocality(unittest.TestCase):
    def test_receptive_field_radius(self):
        """A single-site input change moves logits only within Chebyshev radius R (and does reach radius R)."""
        for n, a in SMALL.items():
            m = model(a, double=True); R = m.radius; l = 4 * R + 8; c = l // 2
            T = torch.tensor([2.3], device=DEV, dtype=torch.float64); ys = rand_y(1, l, 7, dtype=torch.float64)
            vis, kn, stg = stage_inputs(m, ys, 2)
            ys2 = ys.clone(); ys2[0, 0, c, c] = -ys2[0, 0, c, c] if ys2[0, 0, c, c] != 0 else 1.
            with torch.no_grad():
                d = (m(ys2, T, vis, kn, stg) - m(ys, T, vis, kn, stg)).abs().amax(1)[0]
            ii, jj = torch.meshgrid(torch.arange(l), torch.arange(l), indexing='ij')
            cheb = torch.maximum((ii - c).abs(), (jj - c).abs()).to(d.device)
            self.assertEqual(float(d[cheb > R].max()), 0., n)
            self.assertGreater(float(d[cheb == R].max()), 0., n)

    def test_full_size_radius(self):
        self.assertEqual(build(ARCHS['dilres']).radius, 22); self.assertEqual(build(ARCHS['mpnn']).radius, 7)

    def test_temperature_field_is_local(self):
        """[B, l, l] temperature fields (h2hlib.kernels.tfeat): uniform field == per-chain T exactly."""
        for n, a in ARCHS.items():
            m = model(a); l = 8; T = torch.tensor([2.1, 2.6], device=DEV); Tf = T[:, None, None].expand(-1, l, l).contiguous()
            ys = rand_y(2, l, 1); vis, kn, stg = stage_inputs(m, ys, 3)
            with torch.no_grad():
                self.assertTrue(torch.equal(m(ys, T, vis, kn, stg), m(ys, Tf, vis, kn, stg)), n)


class TestCausalityNormalisation(unittest.TestCase):
    def test_no_target_leakage_in_staged_nll(self):
        """Per-stage CE of stage-k sites must not depend on target values of sites in LATER stages (> k); the
        stage-k label itself is of course the CE target. Also checks that later-stage targets do change something
        when they are made visible (the test is not vacuous)."""
        for n, a in ARCHS.items():
            m = model(a, double=True); l = 6; ys = rand_y(1, l, 2, dtype=torch.float64); T = torch.tensor([2.3], device=DEV, dtype=torch.float64)
            tgt = torch.randint(0, 5, (1, l, l), device=DEV, generator=torch.Generator(device=DEV).manual_seed(0))
            for k, (msk, known, oh) in enumerate(m.stages(l)):
                later = (1 - known - msk).bool()[0]
                if not later.any():
                    continue
                tgt2 = tgt.clone(); tgt2[0][later] = (tgt2[0][later] + 2) % 5
                f = lambda t: torch.nn.functional.cross_entropy(m(ys, T, ((t.double() - 2) / 2) * known.double(), known.double(), oh.double()), t, reduction='none')
                with torch.no_grad():
                    a1, a2 = f(tgt), f(tgt2)
                self.assertTrue(torch.allclose((a1 * msk)[0][msk[0].bool()], (a2 * msk)[0][msk[0].bool()], atol=1e-12), (n, k))
            # positive control: once a stage is passed, its targets ARE visible to the next stage's logits
            st = m.stages(l); msk0, _, _ = st[0]; msk1, known1, oh1 = st[1]
            tgt3 = tgt.clone(); tgt3[0][msk0[0].bool()] = (tgt3[0][msk0[0].bool()] + 2) % 5
            g = lambda t: m(ys, T, ((t.double() - 2) / 2) * known1.double(), known1.double(), oh1.double())
            with torch.no_grad():
                self.assertGreater(float((g(tgt) - g(tgt3)).abs().amax()), 1e-6, n)

    def test_exact_normalisation_l2(self):
        """l = 2 (4 sites, one per colour): sum over all 5^4 next frames of exp(-joint NLL) == 1."""
        for n, a in ARCHS.items():
            m = model(a, double=True); l = 2; T = torch.tensor([2.27], device=DEV, dtype=torch.float64)
            tg = torch.tensor(list(itertools.product(range(5), repeat=4)), device=DEV).view(-1, 2, 2)
            ys = rand_y(1, l, 9, dtype=torch.float64).expand(len(tg), -1, -1, -1).contiguous()
            with torch.no_grad():
                lp = -m.nll_per_chain(ys, T.expand(len(tg)), tg) * (l * l)
            self.assertAlmostEqual(float(torch.exp(lp).sum()), 1., places=9, msg=n)

    @SLOW
    def test_sampler_matches_likelihood_l2(self):
        """Staged sampler (frozen Staged.step) draws from the same joint law the NLL defines (TV distance)."""
        for n, a in ARCHS.items():
            m = model(a, double=True); l = 2; T1 = torch.tensor([2.27], device=DEV, dtype=torch.float64)
            tg = torch.tensor(list(itertools.product(range(5), repeat=4)), device=DEV).view(-1, 2, 2)
            y0 = rand_y(1, l, 9, dtype=torch.float64)
            with torch.no_grad():
                p = torch.exp(-m.nll_per_chain(y0.expand(len(tg), -1, -1, -1).contiguous(), T1.expand(len(tg)), tg) * 4)
                N = 40000; s = m.step(y0.expand(N, -1, -1, -1).contiguous(), T1.expand(N), gen('samp', n))
            code = ((s * 2 + 2).round().long().view(N, 4) * torch.tensor([125, 25, 5, 1], device=DEV)).sum(1)
            emp = torch.bincount(code, minlength=625).double() / N
            self.assertLess(float(.5 * (emp - p).abs().sum()), .05, n)

    def test_z2_symmetry(self):
        for n, a in ARCHS.items():
            m = model(a); l = 8; ys = rand_y(2, l, 4); T = torch.tensor([2.2, 2.4], device=DEV); vis, kn, stg = stage_inputs(m, ys, 2)
            with torch.no_grad():
                self.assertTrue(torch.allclose(m(-ys, T, -vis, kn, stg), m(ys, T, vis, kn, stg).flip(1), atol=1e-5), n)


class TestNoiseDeterminism(unittest.TestCase):
    def test_noise_only_in_training(self):
        m = model(ARCHS['dilres'], noise=.5); l = 8; ys = rand_y(4, l, 1); T = torch.full((4,), 2.3, device=DEV)
        tgt = torch.randint(0, 5, (4, l, l), device=DEV)
        m.eval()
        with torch.no_grad():
            self.assertEqual(float(m.nll(ys, T, tgt)), float(m.nll(ys, T, tgt)))
        m.train(); torch.manual_seed(1); c = m.corrupt(ys); frac = float((c != ys).float().mean())
        self.assertTrue(.3 < frac < .5, frac)   # p * 4/5 = 0.4 (a redrawn level equals the old one with prob. 1/5)
        m.noise = 0.; self.assertTrue(torch.equal(m.corrupt(ys), ys))

    def _data(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        fr = torch.randint(0, 5, (12, 24, 4, 4), generator=g).to(torch.int8)
        return [(fr, torch.tensor([2.0] * 12 + [2.5] * 12), 'eq'), (fr[:, :3], torch.full((3,), 2.27), 'quench')]

    def test_training_and_rollout_deterministic(self):
        for n, a in SMALL.items():
            runs = []
            for _ in range(2):
                torch.manual_seed(3); m = build(dict(a, noise=.05))
                h = train_kernel(m, self._data(), 6, 3, lr=1e-2)
                c = eq_curve('emu', m, 8, [2.2, 2.5], 3, 2, 4, 'det')
                runs.append((h, {k: v.copy() for k, v in c.items()}, {k: v.clone() for k, v in m.state_dict().items()}))
            self.assertEqual(runs[0][0], runs[1][0], n)
            for k in runs[0][1]:
                self.assertTrue(np.array_equal(runs[0][1][k], runs[1][1][k]), (n, k))
            for k in runs[0][2]:
                self.assertTrue(torch.equal(runs[0][2][k], runs[1][2][k]), (n, k))


class TestFrozenPaths(unittest.TestCase):
    def test_training_reduces_loss(self):
        for n, a in SMALL.items():
            torch.manual_seed(0); m = build(a); fr = TestNoiseDeterminism._data(None)
            h = train_kernel(m, fr, 60, 0, lr=1e-2)
            self.assertLess(np.mean(h[-10:]), np.mean(h[:10]), n)

    @SLOW
    def test_select_and_train_rollout_val_and_quench(self):
        a = SMALL['mpnn']; data = TestNoiseDeterminism._data(None)
        sel = dict(lr=[1e-2], iters=[4, 8], eval_every=4, val_frac=.34, split_seed=1, expand_on_edge=True, criterion='rollout_val',
                   rollout=dict(chains=3, burn=2, nrec=4))
        with tempfile.TemporaryDirectory() as d:
            k, rec = select_and_train(lambda: build(a), data, sel, 1, cache=d)
        self.assertEqual(rec['criterion'], 'rollout_val'); self.assertIn(rec['chosen']['name'], rec['rollout_val'])
        q = quench_curve('emu', k, 8, 2.27, 3, [2, 4, 6], 'q')
        self.assertEqual(q['m'].shape, (3, 3))


class TestDriverHelpers(unittest.TestCase):
    def test_holm_and_threshold(self):
        import mlb
        adj = mlb.holm(dict(a=.01, b=.04, c=.03, d=.5))
        self.assertAlmostEqual(adj['a'], .04); self.assertAlmostEqual(adj['c'], .09); self.assertAlmostEqual(adj['b'], .09); self.assertAlmostEqual(adj['d'], .5)
        self.assertEqual(mlb.threshold(9), 7); self.assertEqual(mlb.threshold(3), 2)
        self.assertAlmostEqual(mlb._p(1.96, 1.), .05, places=3); self.assertEqual(mlb._p(None, 1.), 1.)

    def test_provenance_rejects_tampering(self):
        import mlb
        C = type('C', (), {})()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'contract').mkdir(); (d / 'contract' / 'contract.json').write_text('{}')
            C.dir = d / 'contract'; C.cfg = dict(J2=0.); C.sizes = [8, 16, 24]
            m = build(SMALL['mpnn']); torch.save(m.state_dict(), d / 'net_x.pt')
            from h2hlib import lock
            man = dict(net_sha256=lock.sha256(d / 'net_x.pt'), contract_id=lock.sha256(C.dir / 'contract.json'), contract_J2=0.,
                       train_settings=dict(train_sizes=[16, 24]), arch=dict(SMALL['mpnn'], noise=0.))
            (d / 'net_x.manifest.json').write_text(json.dumps(man))
            mlb.load_net(d, 'x', C, SMALL['mpnn'])   # ok
            with self.assertRaises(mlb.ProvenanceError):
                mlb.load_net(d, 'x', C, SMALL['dilres'])
            (d / 'contract' / 'contract.json').write_text('{"x": 1}')
            with self.assertRaises(mlb.ProvenanceError):
                mlb.load_net(d, 'x', C, SMALL['mpnn'])


@unittest.skipUnless(DEV == 'cuda', 'torch.compile path is used on GPU only')
class TestCompiledMPNN(unittest.TestCase):
    """The main MPNN config runs compiled (cost); the compiled forward must be the same function up to float rounding
    and must be deterministic in training and rollout."""

    def test_compiled_matches_eager(self):
        torch.manual_seed(0); m = build(dict(ARCHS['mpnn'], compile=True)).eval()
        e = build(dict(ARCHS['mpnn'])).eval(); e.load_state_dict(m.state_dict())
        for l in (8, 12, 32):
            ys = rand_y(3, l, l); T = torch.tensor([2.1, 2.27, 2.6], device=DEV)
            for k in range(4):
                vis, kn, stg = stage_inputs(m, ys, k)
                with torch.no_grad():
                    d = float((m(ys, T, vis, kn, stg) - e(ys, T, vis, kn, stg)).abs().max())
                self.assertLess(d, 1e-2, (l, k))
            tgt = torch.randint(0, 5, (3, l, l), device=DEV)
            with torch.no_grad():
                self.assertLess(abs(float(m.nll(ys, T, tgt)) - float(e.nll(ys, T, tgt))), 1e-3)

    def test_compiled_training_and_rollout_deterministic(self):
        runs = []
        for _ in range(2):
            torch.manual_seed(3); m = build(dict(ARCHS['mpnn'], compile=True, noise=.02))
            h = train_kernel(m, TestNoiseDeterminism._data(None), 5, 3, lr=1e-3)
            c = eq_curve('emu', m, 8, [2.2, 2.5], 3, 2, 4, 'detc')
            runs.append((h, c, {k: v.clone() for k, v in m.state_dict().items()}))
        self.assertEqual(runs[0][0], runs[1][0])
        for k in runs[0][1]:
            self.assertTrue(np.array_equal(runs[0][1][k], runs[1][1][k]), k)
        for k in runs[0][2]:
            self.assertTrue(torch.equal(runs[0][2][k], runs[1][2][k]), k)

    def test_compiled_state_dict_loads_into_eager(self):
        m = build(dict(ARCHS['mpnn'], compile=True)); e = build(dict(ARCHS['mpnn']))
        self.assertEqual(set(m.state_dict()), set(e.state_dict()))


if __name__ == '__main__':
    unittest.main()
