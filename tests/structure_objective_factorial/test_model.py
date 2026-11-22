"""Model tests: exact reproduction of the output-structure pilot variants, receptive field, staged joint likelihood normalisation."""
import os, sys, itertools, unittest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import isingemu  # noqa: E402
isingemu.use('structure_objective_factorial')
import fcore  # noqa: E402
import coarse_emulator as p2  # noqa: E402
from fmodel import FEmu, from_p2, P2_VARIANTS, stage_labels  # noqa: E402

CUDA = torch.cuda.is_available() and os.environ.get('ISEMU_DEVICE', 'cuda') != 'cpu'   # the study is CUDA-only
DEV = 'cuda' if CUDA else 'cpu'


def rand_frames(B, hist, l, g, device):
    return (torch.randint(0, 5, (B, hist, l, l), generator=g, device=device).float() - 2) / 2


@unittest.skipUnless(CUDA, 'needs CUDA (skipped when ISEMU_DEVICE=cpu or CUDA is unavailable)')
class TestP2Reproduction(unittest.TestCase):
    def test_checkpoints_identical_logits_nll_and_samples(self):
        """All 8 output-structure pilot checkpoints (asserted present) load strictly into FEmu; logits of every stage and sampled frames are
        bit-identical; NLL equal to 1e-6."""
        checked = 0
        for name, kw in P2_VARIANTS.items():
            f = os.path.join(fcore.P2DIR, f'net_{name}_s1.pt')
            self.assertTrue(os.path.exists(f), f'pilot checkpoint missing: {f}')
            checked += 1
            sd = torch.load(f, map_location='cuda')
            ref = p2.Emu(**kw).cuda()
            ref.load_state_dict(sd)
            new = from_p2(name, sd, 'cuda')
            g = torch.Generator(device='cuda')
            g.manual_seed(7)
            ys = rand_frames(24, ref.hist, 8, g, 'cuda')
            T = torch.linspace(1.8, 3.0, 24, device='cuda')
            tgt = torch.randint(0, 5, (24, 8, 8), generator=g, device='cuda')
            with torch.no_grad():
                if ref.ar == 1:
                    self.assertTrue(torch.equal(ref(ys, T), new(ys, T)), name)
                else:
                    yv = (tgt.float() - 2) / 2
                    for (m1, k1, o1), (m2, k2, o2) in zip(ref.stages(8), new.stages(8)):
                        self.assertTrue(torch.equal(m1, m2) and torch.equal(k1, k2) and torch.equal(o1, o2))
                        self.assertTrue(torch.equal(ref(ys, T, yv * k1, k1, o1), new(ys, T, yv * k2, k2, o2)), name)
                # logits are bit-identical (above); the mean-reduced CUDA cross_entropy itself is not run-to-run deterministic
                # in the last ulp (atomic adds; checked: repeated coarse_emulator calls differ by 1e-7), so the NLL is compared to 1e-6.
                self.assertTrue(torch.allclose(ref.nll(ys, T, tgt), new.nll(ys, T, tgt), rtol=1e-6, atol=0), name)
                g1, g2 = torch.Generator(device='cuda'), torch.Generator(device='cuda')
                g1.manual_seed(3)
                g2.manual_seed(3)
                self.assertTrue(torch.equal(ref.step(ys, T, g1), new.step(ys, T, g2)), name)
        self.assertEqual(checked, 8)

    def test_c4r5_named(self):
        f = os.path.join(fcore.P2DIR, 'net_C4r5_s1.pt')
        self.assertTrue(os.path.exists(f), 'pilot-2 C4r5 checkpoint missing')
        net = from_p2('C4r5', torch.load(f, map_location='cuda'), 'cuda')
        self.assertEqual((net.hist, net.rf, net.ar), (1, 5, 4))

    def test_generator_rule_equals_p2(self):
        a = fcore.gen('roll', 'x', 16).initial_seed()
        b = p2.gen('roll', 'x', 16).initial_seed()
        self.assertEqual(a, b)


class TestStructure(unittest.TestCase):
    def test_receptive_field(self):
        """Perturbing a past-frame site changes logits exactly within Chebyshev radius (rf-1)/2 (no Z2 cancellation check
        needed: we test that nothing changes outside the radius and something changes inside)."""
        torch.manual_seed(0)
        l = 12
        for rf, mode in itertools.product((3, 5, 7, 9), ('depth', 'kernel')):
            net = FEmu(hist=1, rf=rf, ar=1, hidden=16, rf_mode=mode).double()
            ys = (torch.randint(0, 5, (1, 1, l, l)).double() - 2) / 2
            T = torch.tensor([2.3], dtype=torch.float64)
            ys2 = ys.clone()
            ys2[0, 0, 6, 6] = -ys2[0, 0, 6, 6] if ys2[0, 0, 6, 6] != 0 else 1.
            d = (net(ys, T) - net(ys2, T)).abs().sum(1)[0]
            r = (rf - 1) // 2
            ii, jj = torch.meshgrid(torch.arange(l), torch.arange(l), indexing='ij')
            inside = (torch.maximum((ii - 6).abs(), (jj - 6).abs()) <= r)
            self.assertEqual(float(d[~inside].max()), 0.0, (rf, mode))
            self.assertGreater(float(d[inside].min()), 0.0, (rf, mode))

    def test_rf_modes(self):
        """fixeddepth: same depth for every rf, rf9 fixeddepth4 == rf9 depth layout; kernel and fixeddepth radii exact."""
        from fmodel import width_for_params
        a, b = FEmu(rf=9, ar=4, rf_mode='fixeddepth'), FEmu(rf=9, ar=4)
        self.assertEqual([tuple(p.shape) for p in a.parameters()], [tuple(p.shape) for p in b.parameters()])
        n = [len([m for m in FEmu(rf=r, rf_mode='fixeddepth').net if isinstance(m, torch.nn.Conv2d)]) for r in (3, 5, 7, 9)]
        self.assertEqual(len(set(n)), 1)
        t = FEmu(rf=5, ar=4).n_params()
        w = width_for_params(dict(rf=9, ar=4, hist=1), t)
        self.assertGreaterEqual(FEmu(rf=9, ar=4, hidden=w).n_params(), t)
        self.assertLess(FEmu(rf=9, ar=4, hidden=w - 1).n_params(), t)

    def test_staged_one_step_dependence_radius(self):
        """For ar > 1 the one-step MARGINAL dependence of the last stage on the past frame extends beyond (rf-1)/2: perturbing a
        past-frame site changes the sampling distribution of sites up to ar*(rf-1)/2 away (computed via the exact staged
        marginal on a small lattice with a sampled-frame average); the conditional network itself has radius (rf-1)/2."""
        torch.manual_seed(4)
        l = 12
        net = FEmu(hist=1, rf=3, ar=4, hidden=16).double()
        with torch.no_grad():                   # larger weights -> strongly coupled stages, so propagation is visible
            for p in net.parameters():
                p.mul_(4.0)
        ys = (torch.randint(0, 5, (1, 1, l, l)).double() - 2) / 2
        T = torch.tensor([2.3], dtype=torch.float64)
        ys2 = ys.clone()
        ys2[0, 0, 6, 6] = 1. if ys2[0, 0, 6, 6] != 1 else -1.
        # conditional network radius: with the same visible current frame, logits differ only within radius 1
        vis = (torch.randint(0, 5, (1, l, l)).double() - 2) / 2
        m, known, oh = net.stages(l, 'cpu')[3]
        m, known, oh = m.double(), known.double(), oh.double()
        dd = (net(ys, T, vis * known, known, oh) - net(ys2, T, vis * known, known, oh)).abs().sum(1)[0]
        ii, jj = torch.meshgrid(torch.arange(l), torch.arange(l), indexing='ij')
        cheb = torch.maximum((ii - 6).abs(), (jj - 6).abs())
        self.assertEqual(float(dd[cheb > 1].max()), 0.0)
        # marginal: with common random numbers the sampled frames differ at distance 2 (> radius 1) for some draws
        R = 2000
        g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
        diff = (net.step(ys.expand(R, -1, -1, -1), T.expand(R), g1) != net.step(ys2.expand(R, -1, -1, -1), T.expand(R), g2)).double().sum(0)
        self.assertGreater(float(diff[cheb == 2].sum()), 0.0)
        self.assertEqual(float(diff[cheb > 4].sum()), 0.0)     # bound ar * (rf-1)/2 = 4

    def test_stage_labels(self):
        for ar in (1, 2, 4, 16):
            lab = stage_labels(8, ar, 'cpu')
            self.assertEqual(int(lab.max()) + 1, ar)
            counts = torch.bincount(lab.flatten())
            self.assertTrue(bool((counts == 64 // ar).all()))
        lab = stage_labels(8, 16, 'cpu')   # same-colour sites are >= 4 apart in each direction
        self.assertTrue(bool((lab == torch.roll(lab, 4, 0)).all() and (lab != torch.roll(lab, 1, 0)).all()))
        with self.assertRaises(ValueError):
            stage_labels(6, 16, 'cpu')

    def test_staged_joint_normalised(self):
        """On a 2x2 coarse lattice the staged model defines a normalised joint over all 5^4 next frames."""
        torch.manual_seed(1)
        states = torch.tensor(list(itertools.product(range(5), repeat=4)), dtype=torch.float64).view(-1, 2, 2)
        states = (states - 2) / 2
        for ar, hist in ((1, 1), (2, 1), (4, 2)):
            net = FEmu(hist=hist, rf=5, ar=ar, hidden=8).double()
            ys = (torch.randint(0, 5, (1, hist, 2, 2)).double() - 2) / 2
            lp = net.logp(ys.expand(len(states), -1, -1, -1), torch.full((len(states),), 2.4, dtype=torch.float64), states)
            self.assertAlmostEqual(float(torch.logsumexp(lp, 0)), 0.0, places=10)

    def test_logp_matches_nll(self):
        torch.manual_seed(2)
        for ar in (1, 4, 16):
            net = FEmu(hist=3, rf=7, ar=ar, hidden=8).double()
            ys = (torch.randint(0, 5, (6, 3, 8, 8)).double() - 2) / 2
            T = torch.full((6,), 2.3, dtype=torch.float64)
            tgt = torch.randint(0, 5, (6, 8, 8))
            lp = net.logp(ys, T, (tgt.double() - 2) / 2)
            self.assertAlmostEqual(float(-lp.sum() / (6 * 64)), float(net.nll(ys, T, tgt)), places=10)
            self.assertTrue(torch.allclose(-lp / 64, net.nll_per_chain(ys, T, tgt)))

    def test_z2_symmetry(self):
        torch.manual_seed(3)
        net = FEmu(hist=2, rf=5, ar=4, hidden=8).double()
        ys = (torch.randint(0, 5, (3, 2, 4, 4)).double() - 2) / 2
        T = torch.full((3,), 2.3, dtype=torch.float64)
        y = (torch.randint(0, 5, (3, 4, 4)).double() - 2) / 2
        self.assertTrue(torch.allclose(net.logp(ys, T, y), net.logp(-ys, T, -y)))


if __name__ == '__main__':
    unittest.main()
