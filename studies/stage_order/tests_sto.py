"""Tests for stage_order (CPU). Frozen inputs (drive_structure, driven_xi, headtohead, factorial) are only read.

  CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu python -B tests_sto.py                 (a)-(f)          -> tests_sto_cpu.log
  CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu STO_SMOKE=1 python -B tests_sto.py Smoke   (g) end to end, (h) the real launcher
                                                                                     command line as a subprocess -> smoke_sto_cpu.log
Scratch output goes to $STO_SCRATCH (default: a fresh temporary directory).
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from itertools import permutations
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sto  # noqa: E402
import sto_score  # noqa: E402
from sto import dstr, fmodel, OrderedFEmu, OrderedFieldEmu  # noqa: E402
from h2hlib.kernels import FieldEmu, chain_split, validation_nll  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402

SCR = Path(os.environ.get('STO_SCRATCH') or tempfile.mkdtemp(prefix='sto_tests_'))
SCR.mkdir(parents=True, exist_ok=True)
ORDERS = list(permutations(range(4)))
REPS = [(0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1)]
TRANSPOSE = {0: 0, 1: 2, 2: 1, 3: 3}   # colour label k = (i%2)*2 + (j%2) under i <-> j


def femu(order=None, seed=0, cls=OrderedFEmu):
    torch.manual_seed(seed)
    return (cls(hist=1, rf=5, ar=4, order=order) if cls is OrderedFEmu else cls(hist=1, rf=5, ar=4)).to(DEV)


def field(order=None, seed=0):
    torch.manual_seed(seed)
    return OrderedFieldEmu(OrderedFEmu(hist=1, rf=5, ar=4, order=order).to(DEV))


def plain_field(seed=0):
    torch.manual_seed(seed)
    return FieldEmu(fmodel.FEmu(hist=1, rf=5, ar=4).to(DEV))


def batch(B=3, l=8, seed=5):
    g = torch.Generator().manual_seed(seed)
    ys = ((torch.randint(0, 5, (B, 1, l, l), generator=g).float() - 2) / 2).to(DEV)
    tgt = torch.randint(0, 5, (B, l, l), generator=g).to(DEV)
    T = torch.linspace(2.0, 2.6, B).to(DEV)
    return ys, T, tgt


def roll(x, a, b):
    return torch.roll(x, (a, b), dims=(-2, -1))


def with_order(m, order):
    m = copy.deepcopy(m); m.order = tuple(order)
    if isinstance(m, OrderedFieldEmu):
        m.emu.order = tuple(order)
    return m


def transposed(m):
    m = copy.deepcopy(m)
    for c in m.modules():
        if isinstance(c, torch.nn.Conv2d):
            c.weight.data = c.weight.data.transpose(-1, -2).contiguous()
    return m


# ------------------------------------------------------------------------------------------------ (a)-(e)

class OrderedModels(unittest.TestCase):
    def test_a_default_order_bit_identical_femu(self):
        """(a) OrderedFEmu with order (0,1,2,3) == fmodel.FEmu: same init, NLL, per-chain NLL, logp, step and generator state."""
        a, b = femu(None, 1), femu(None, 1, cls=fmodel.FEmu); ys, T, tgt = batch()
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())))
        self.assertTrue(torch.equal(a.nll(ys, T, tgt), b.nll(ys, T, tgt)))
        self.assertTrue(torch.equal(a.nll_per_chain(ys, T, tgt), b.nll_per_chain(ys, T, tgt)))
        y = (tgt.float() - 2) / 2; self.assertTrue(torch.equal(a.logp(ys, T, y), b.logp(ys, T, y)))
        g1, g2 = torch.Generator(device=DEV).manual_seed(7), torch.Generator(device=DEV).manual_seed(7)
        for _ in range(3):
            s1, s2 = a.step(ys, T, g1), b.step(ys, T, g2); self.assertTrue(torch.equal(s1, s2)); ys = s1[:, None]
        self.assertTrue(torch.equal(g1.get_state(), g2.get_state()))

    def test_a_default_order_bit_identical_fieldemu(self):
        """(a) the trained/driven class: OrderedFieldEmu(order 0123) == FieldEmu(FEmu) (init, nll, step, generator)."""
        a, b = field(None, 2), plain_field(2); ys, T, tgt = batch()
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())))
        self.assertTrue(torch.equal(a.nll(ys, T, tgt), b.nll(ys, T, tgt)))
        self.assertTrue(torch.equal(a.nll_per_chain(ys, T, tgt), b.nll_per_chain(ys, T, tgt)))
        g1, g2 = torch.Generator(device=DEV).manual_seed(8), torch.Generator(device=DEV).manual_seed(8)
        for _ in range(3):
            s1, s2 = a.step(ys, T, g1), b.step(ys, T, g2); self.assertTrue(torch.equal(s1, s2)); ys = s1[:, None]
        self.assertTrue(torch.equal(g1.get_state(), g2.get_state()))

    def test_a_same_rng_consumption_every_order(self):
        """Every order draws the same random numbers per step (generator state after a step equals the default's)."""
        ys, T, _ = batch()
        for mk in (femu, field):
            m0 = mk(None, 3); g0 = torch.Generator(device=DEV).manual_seed(9); m0.step(ys, T, g0); ref = g0.get_state()
            for o in ORDERS:
                g = torch.Generator(device=DEV).manual_seed(9); with_order(m0, o).step(ys, T, g)
                self.assertTrue(torch.equal(g.get_state(), ref), o)

    @torch.no_grad()
    def test_order_changes_the_model(self):
        """Sanity: with fixed weights a non-identity order gives a different likelihood on the same data."""
        m = femu(None, 4); ys, T, tgt = batch()
        self.assertNotAlmostEqual(float(m.nll(ys, T, tgt)), float(with_order(m, (0, 3, 1, 2)).nll(ys, T, tgt)), places=4)

    @torch.no_grad()
    def test_normalised_and_sampler_matches_logp(self):
        """Audit r1 m8 (i): on an exhaustive l = 2 lattice (5^4 = 625 frames), for identity and non-identity orders:
        sum_y exp(logp(y)) = 1; the driven class's per-chain NLL equals -logp / 4 (same weights); and the sampling
        frequencies of OrderedFieldEmu.step match exp(logp) (total variation below the 200k-sample noise level)."""
        l = 2; Y = torch.tensor(list(__import__('itertools').product(range(5), repeat=4)), device=DEV).view(-1, l, l); n = len(Y)
        g = torch.Generator().manual_seed(3); x = ((torch.randint(0, 5, (1, 1, l, l), generator=g).float() - 2) / 2).to(DEV); T = torch.tensor([2.3], device=DEV)
        idx = torch.tensor([5 ** 3, 5 ** 2, 5, 1], device=DEV)
        for o in ((0, 1, 2, 3), (0, 1, 3, 2), (0, 3, 1, 2), (2, 0, 3, 1)):
            torch.manual_seed(11); e = OrderedFEmu(hist=1, rf=5, ar=4, order=o).to(DEV); k = OrderedFieldEmu(e)
            lp = e.logp(x.expand(n, -1, -1, -1), T.expand(n), (Y.float() - 2) / 2)
            self.assertAlmostEqual(float(torch.logsumexp(lp.double(), 0)), 0., delta=1e-5, msg=o)
            nl = k.nll_per_chain(x.expand(n, -1, -1, -1), T.expand(n), Y)
            self.assertLess(float((nl + lp / 4).abs().max()), 1e-5, o)
            N = 200000; gs = torch.Generator(device=DEV).manual_seed(12); y = k.step(x.expand(N, -1, -1, -1), T.expand(N), gs)
            f = torch.bincount(((y * 2 + 2).round().long().view(N, 4) * idx).sum(1), minlength=n).double() / N
            tv = float(0.5 * (f - lp.double().exp()).abs().sum()); self.assertLess(tv, 0.035, (o, tv))

    @torch.no_grad()
    def test_b_translation_conjugacy(self):
        """(b) coarse shift S by (a, b): NLL with order S.pi on (S x, S y) == NLL with order pi on (x, y), all 24 orders,
        three parity shifts, both classes (fixed random weights). S.pi[r] = pi[r] XOR (2 (a%2) + (b%2))."""
        ys, T, tgt = batch(l=8)
        for mk in (femu, field):
            m = mk(None, 5)
            for o in ORDERS:
                base = float(with_order(m, o).nll(ys, T, tgt))
                for a, b in ((0, 1), (1, 0), (1, 1), (2, 3)):
                    s = 2 * (a % 2) + (b % 2); so = tuple(c ^ s for c in o)
                    v = float(with_order(m, so).nll(roll(ys, a, b), T, roll(tgt, a, b)))
                    self.assertAlmostEqual(v, base, delta=1e-5 * max(1., abs(base)), msg=(mk.__name__, o, a, b))

    def test_b_six_translation_classes(self):
        """The 24 orders form 6 translation classes of 4, each with exactly one representative starting with colour 0."""
        cls = {frozenset(tuple(c ^ s for c in o) for s in range(4)) for o in ORDERS}
        self.assertEqual(len(cls), 6); self.assertTrue(all(len(c) == 4 for c in cls))
        self.assertEqual(sorted(next(o for o in c if o[0] == 0) for c in cls), REPS)

    @torch.no_grad()
    def test_c_transpose_conjugacy(self):
        """(c) conv kernels transposed + order pi^T (labels 1 <-> 2) on transposed inputs == original NLL (both classes)."""
        ys, T, tgt = batch(l=8)
        for mk in (femu, field):
            m = mk(None, 6); mt = transposed(m)
            for o in REPS:
                ot = tuple(TRANSPOSE[c] for c in o)
                a = float(with_order(m, o).nll(ys, T, tgt)); b = float(with_order(mt, ot).nll(ys.transpose(-1, -2), T, tgt.transpose(-1, -2)))
                self.assertAlmostEqual(a, b, delta=1e-5 * max(1., abs(a)), msg=(mk.__name__, o))
        # the three geometric types: 1324 is the transpose of 1234, 1342 of 1243, 1432 of 1423
        self.assertEqual([tuple(TRANSPOSE[c] for c in o) for o in ((0, 1, 2, 3), (0, 1, 3, 2), (0, 3, 1, 2))], [(0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 2, 1)])

    def test_d_every_site_sampled_exactly_once(self):
        """(d) for every order: stage masks partition the lattice, known_r = union of earlier masks, one-hot = rank; and a
        sampler forced to draw value 1 everywhere returns exactly 1 on every site (each site drawn exactly once)."""
        class FF(OrderedFEmu):
            def forward(s, ys, T, vis=None, known=None, stg=None):
                lg = torch.full((ys.shape[0], 5, ys.shape[-1], ys.shape[-1]), -1e4, device=ys.device); lg[:, 4] = 1e4; return lg

        class FD(OrderedFieldEmu):
            def forward(s, ys, T, vis=None, known=None, stg=None):
                lg = torch.full((ys.shape[0], 5, ys.shape[-1], ys.shape[-1]), -1e4, device=ys.device); lg[:, 4] = 1e4; return lg
        ys, T, _ = batch(l=8)
        for o in ORDERS:
            for m in (FF(hist=1, rf=5, ar=4, order=o), FD(OrderedFEmu(hist=1, rf=5, ar=4, order=o))):
                st = m.stages(8) if isinstance(m, FieldEmu) else m.stages(8, torch.device(DEV)); acc = torch.zeros_like(st[0][0])
                for r, (mk, known, oh) in enumerate(st):
                    self.assertTrue(torch.equal(known, acc)); self.assertEqual(float((mk * known).sum()), 0.)
                    self.assertEqual(oh.flatten().tolist(), [1. if i == r else 0. for i in range(4)]); acc = acc + mk
                    self.assertTrue(torch.equal(mk, (torch.as_tensor(fmodel.stage_labels(8, 4, DEV)) == o[r]).float()[None]))
                self.assertTrue(torch.equal(acc, torch.ones_like(acc)))
                y = m.step(ys, T, torch.Generator(device=DEV).manual_seed(0)); self.assertTrue(torch.equal(y, torch.ones_like(y)), o)

    def test_e_no_future_leakage(self):
        """(e) gradient of the stage-r logits (inputs as in nll / logp / step: vis = y * known) with respect to the frame
        values y is exactly zero on every site of stages >= r, and non-zero somewhere on earlier sites (r > 0)."""
        ys, T, tgt = batch(l=8)
        for mk in (femu, field):
            m = mk(None, 10)
            for o in REPS + [(3, 2, 1, 0), (2, 0, 3, 1)]:
                mo = with_order(m, o); st = mo.stages(8) if isinstance(mo, FieldEmu) else mo.stages(8, torch.device(DEV))
                for r, (msk, known, oh) in enumerate(st):
                    y = ((tgt.float() - 2) / 2).clone().requires_grad_(True)
                    g, = torch.autograd.grad(mo(ys, T, y * known, known, oh).sum(), y, allow_unused=False)
                    fut = (known[0] == 0)
                    self.assertEqual(float(g[:, fut].abs().max()), 0., (mk.__name__, o, r))
                    if r:
                        self.assertGreater(float(g[:, ~fut].abs().max()), 0.)


# ------------------------------------------------------------------------------------------------ (f) patch

class _Stop(Exception):
    pass


_CONTRACT = {}


def tiny_contract():
    """A tiny synthetic contract (frozen h2hlib.contract.generate; the TinyPipeline parameters of tests_dstr.py)."""
    if 'dir' not in _CONTRACT:
        from h2hlib.contract import generate
        d = SCR / 'contract'
        if not (d / 'contract.json').exists():
            cc = dict(J2=0.0, sizes=[8, 16, 24], T_wide=[1.8, 2.1, 2.3, 2.6, 3.0, 3.4], fine_rel=[-0.02, 0.0, 0.02], pilot_L=16, pilot_U=0.61, chains=12,
                      burn_sweeps={'8': 200, '16': 200, '24': 300}, nframes={'8': 40, '16': 40, '24': 40}, quench=dict(Tq=2.2691853, chains=16, t_max=80))
            generate(cc, d)
        _CONTRACT['dir'] = d
    return _CONTRACT['dir']


def smoke_cfg(ref_out, rng_root='stage_order_smoke'):
    from h2hlib.contract import contract_id
    c = json.loads((HERE / 'cfg_smoke.json').read_text()); d = tiny_contract()
    c.update(contract=str(d), contract_id=contract_id(d), rng_root=rng_root); c['jobs'].update(poll_s=1, heartbeat_s=2)
    c['stage_order']['reference']['n13_out'] = str(ref_out)
    return c


class Patch(unittest.TestCase):
    def test_f_module_globals_are_patched(self):
        for n, f in sto.PATCH.items():
            self.assertIs(getattr(dstr, n), f, n)
        self.assertIn(HERE / 'sto.py', dstr.LIBS)

    def test_f_factory_and_arch(self):
        """factory_of(spec, arch_of(cfg, key)) builds OrderedFieldEmu(OrderedFEmu) with the cfg order (this is the call of
        run_train, run_train_ext, model_kernel and stage_bench); the plain arm keeps the frozen classes; same init."""
        cfg = json.loads((HERE / 'cfg.json').read_text()); s = dstr.spec(cfg, 'AR4-RF5-o1423')
        for key, want in (('AR4-RF5-o1243', (0, 1, 3, 2)), ('AR4-RF5-o1423', (0, 3, 1, 2)), ('AR4-RF5-o1423-ext', (0, 3, 1, 2))):
            a = dstr.arch_of(cfg, key); self.assertEqual(a, {'order': list(want)})
            torch.manual_seed(1); k = dstr.factory_of(s, a)()
            self.assertIsInstance(k, OrderedFieldEmu); self.assertIsInstance(k.emu, OrderedFEmu); self.assertEqual((k.order, k.emu.order), (want, want))
            b = plain_field(1); self.assertTrue(all(torch.equal(x, y) for x, y in zip(k.state_dict().values(), b.state_dict().values())))
        ncfg = json.loads((sto.NEXT / 'drive_structure' / 'OUT' / 'cfg_effective.json').read_text())
        self.assertEqual(dstr.arch_of(ncfg, 'AR4-RF5-retrain'), {}); k = dstr.factory_of(dstr.spec(ncfg, 'AR4-RF5-retrain'), {})()
        self.assertIs(type(k), FieldEmu); self.assertIs(type(k.emu), fmodel.FEmu)
        self.assertEqual(dstr.arch_of(ncfg, 'AR4-RF5-D4'), ncfg['arms']['AR4-RF5-D4']['arch'])   # N13 arms untouched

    def test_f_recipe_sha_and_keys_jobs(self):
        cfg = json.loads((HERE / 'cfg.json').read_text()); ncfg = json.loads((sto.NEXT / 'drive_structure' / 'OUT' / 'cfg_effective.json').read_text())
        self.assertNotEqual(dstr.recipe_sha(cfg, 'AR4-RF5-o1243'), dstr.recipe_sha(cfg, 'AR4-RF5-o1423'))
        self.assertEqual(dstr.recipe_sha(ncfg, 'AR4-RF5-retrain'), json.loads((sto.NEXT / 'drive_structure/OUT/pred/models/AR4-RF5-retrain_s1/net.manifest.json').read_text())['recipe_sha256'])
        self.assertEqual(dstr.keys(cfg), ['AR4-RF5-o1243', 'AR4-RF5-o1423']); self.assertIn('AR4-RF5', dstr.keys(ncfg))
        J = dstr.jobs(cfg); self.assertEqual({j['stage'] for j in J}, {'train', 'emu'}); self.assertEqual(len(J), 6 + 18)
        self.assertTrue(any(j['stage'] == 'truth' for j in dstr.jobs(ncfg)))
        e = [j for j in J if j['stage'] == 'emu']
        self.assertEqual(sorted({(j['P'], j['L'], j['chains'], j['blocks']) for j in e}), sorted({(j['P'], j['L'], j['chains'], j['blocks']) for j in dstr.jobs(ncfg) if j['stage'] == 'emu'}))

    def test_f_cfg_checks(self):
        cfg = json.loads((HERE / 'cfg.json').read_text()); sto.check_cfg(cfg); sto.recipe_check(cfg)
        for mut in (lambda c: c['train']['selection'].update(lr=[0.002]), lambda c: c.update(rng_root='x'), lambda c: c['periods'][0].update(n=10),
                    lambda c: c['arms']['AR4-RF5-o1243'].pop('order'), lambda c: c.update(extension={'flag': 'iters_max', 'min_seeds': 2}),
                    lambda c: c['stage_order']['reference'].update(A='AR4-RF5-D4')):
            c = copy.deepcopy(cfg); mut(c); self.assertRaises(RuntimeError, sto.check_cfg, c)
        for o in ([0, 1, 2], [0, 1, 1, 2], [0, 1, 2, 4]):
            c = copy.deepcopy(cfg); c['arms']['AR4-RF5-o1243']['order'] = o; self.assertRaises(RuntimeError, sto.recipe_check, c)
        c = copy.deepcopy(cfg); c['arms']['AR4-RF5-o1243']['train_sizes'] = [16]; self.assertRaises(RuntimeError, sto.recipe_check, c)

    def test_s3_production_schema(self):
        """Audit r1 S3: the three audit mutants (1243 in both arms; AR1 reference = A; study and reference seeds [1]) and
        related ones are rejected by check_cfg AND recipe_check; the smoke schema keeps its identity arm and seeds [1, 2]."""
        cfg = json.loads((HERE / 'cfg.json').read_text()); self.assertEqual(sto.schema_problems(cfg), [])

        def both_arms_1243(c):
            c['arms']['AR4-RF5-o1423']['order'] = [0, 1, 3, 2]

        def both_arms_1243_renamed(c):   # same order, consistent name: duplicate order
            a = c['arms'].pop('AR4-RF5-o1423'); a['order'] = [0, 1, 3, 2]; c['arms']['AR4-RF5-o1243b'] = a

        def same_type(c):                # 1342 = transpose of 1243 (type B twice, type C missing)
            a = c['arms'].pop('AR4-RF5-o1423'); a['order'] = [0, 2, 3, 1]; c['arms']['AR4-RF5-o1342'] = a

        def type_a(c):                   # 1324 = transpose of the identity (type A)
            a = c['arms'].pop('AR4-RF5-o1423'); a['order'] = [0, 2, 1, 3]; c['arms']['AR4-RF5-o1324'] = a

        def identity(c):
            a = c['arms'].pop('AR4-RF5-o1423'); a['order'] = [0, 1, 2, 3]; c['arms']['AR4-RF5-o1234'] = a

        def third_arm(c):
            c['arms']['AR4-RF5-o1432'] = dict(struct='AR4-RF5', order=[0, 3, 2, 1])

        muts = dict(both_arms_1243=both_arms_1243, both_arms_1243_renamed=both_arms_1243_renamed, same_type=same_type, type_a=type_a, identity=identity, third_arm=third_arm,
                    ar1_is_a=lambda c: c['stage_order']['reference'].update(AR1=c['stage_order']['reference']['A']),
                    a_is_ar1=lambda c: c['stage_order']['reference'].update(A='AR1-RF5'),
                    seeds_1=lambda c: (c.update(seeds=[1]), c['stage_order']['reference'].update(seeds=[1])),
                    seeds_dup=lambda c: (c.update(seeds=[1, 2, 2]), c['stage_order']['reference'].update(seeds=[1, 2, 2])),
                    seeds_1234=lambda c: (c.update(seeds=[1, 2, 3, 4]), c['stage_order']['reference'].update(seeds=[1, 2, 3, 4])),
                    ref_seeds_only=lambda c: c['stage_order']['reference'].update(seeds=[1, 2]),
                    wrong_struct_name=lambda c: c['arms']['AR4-RF5-o1243'].update(order=[0, 3, 1, 2]))
        for n, mut in muts.items():
            c = copy.deepcopy(cfg); mut(c)
            self.assertTrue(sto.schema_problems(c), n); self.assertRaises(RuntimeError, sto.check_cfg, c); self.assertRaises(RuntimeError, sto.recipe_check, c)
        sm = json.loads((HERE / 'cfg_smoke.json').read_text()); self.assertEqual(sto.schema_problems(sm), [])
        self.assertIn('AR4-RF5-o1234', sm['arms']); self.assertEqual(sm['seeds'], [1, 2])
        sm2 = copy.deepcopy(sm); sm2.pop('smoke'); self.assertTrue(sto.schema_problems(sm2))   # without the smoke flag: production rules

    def test_s3_order_types(self):
        """24 orders = 3 types of 8 under translation x transpose; the approved arms are B and C."""
        from collections import Counter
        self.assertEqual(Counter(sto.order_type(o) for o in ORDERS), Counter(A=8, B=8, C=8))
        self.assertEqual([sto.order_type(o) for o in ((0, 1, 2, 3), (0, 1, 3, 2), (0, 3, 1, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 2, 1))], list('ABCABC'))

    def test_f_freeze_and_launcher(self):
        fl = sto.freeze_list(HERE / 'cfg.json')
        for x in ('studies/stage_order/sto.py', 'studies/stage_order/sto_score.py', 'studies/drive_structure/dstr.py', 'studies/factorial/fmodel.py',
                  'studies/drive_structure/OUT/LOCK.json', 'studies/drive_structure/OUT/truth/TRUTH_MANIFEST.json',
                  'studies/drive_structure/OUT/pred/models/AR4-RF5-retrain_s3/net.pt', 'studies/drive_structure/OUT/pred/models/AR1-RF5_s1/net.pt',
                  'studies/colour_resample/crs_post.py', 'studies/headtohead/h2hlib/kernels.py'):
            self.assertIn(x, fl)
        files = {f: dstr.lock.sha256(sto.P3 / f) for f in fl if (sto.P3 / f).is_file()}   # files not released are left out
        man = SCR / 'man.json'; man.write_text(json.dumps(dict(files=files)))
        self.assertEqual(sto.freeze_check(man, HERE / 'cfg.json'), len(files))
        self.assertRaises(RuntimeError, sto.freeze_check, man, HERE / 'cfg_smoke.json')
        m = json.loads(man.read_text()); m['files'].pop(next(iter(files))); man.write_text(json.dumps(m))
        self.assertWarnsRegex(UserWarning, 'does not list', sto.freeze_check, man, HERE / 'cfg.json')   # code pinning: warning only
        if not (HERE / 'FREEZE_MANIFEST.json').exists() and (HERE / 'run_sto.sh').exists():   # launch script not released
            r = subprocess.run(['bash', str(HERE / 'run_sto.sh'), '0'], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1); self.assertIn('FREEZE_MANIFEST.json missing', r.stdout)

    @unittest.skipUnless((HERE / 'run_sto.sh').exists(), 'cluster operations code not released')
    def test_launcher_refuses_excluded_cards(self):
        """Audit r1 M1: nodeA GPU 3 and nodeB GPU 5 are refused before anything else; other cards pass the argument
        checks (and then stop at the freeze manifest while none exists)."""
        run = lambda host, gpus: subprocess.run(['bash', str(HERE / 'run_sto.sh'), gpus], capture_output=True, text=True, env=dict(os.environ, STO_TEST_HOST=host, STO_SMOKE='1'))
        for host, gpus, msg in (('nodeA', '3', 'GPU 3 of nodeA is excluded'), ('nodeA', '0 3', 'GPU 3 of nodeA is excluded'), ('nodeB', '5', 'GPU 5 of nodeB is excluded'),
                                ('nodeD', '0', 'run on nodeA or nodeB'), ('nodeA', '8', 'bad GPU index')):
            r = run(host, gpus); self.assertEqual(r.returncode, 1, (host, gpus)); self.assertIn(msg, r.stdout)
        if not (HERE / 'FREEZE_MANIFEST.json').exists():
            for host, gpus in (('nodeA', '0 1 2 4 5 6 7'), ('nodeB', '3')):
                r = run(host, gpus); self.assertEqual(r.returncode, 1); self.assertIn('FREEZE_MANIFEST.json missing', r.stdout)
        # Audit r1 S5: without STO_SMOKE=1 the test host is ignored (same result as the real hostname)
        env = {k: v for k, v in os.environ.items() if k not in ('STO_SMOKE', 'STO_TEST_HOST')}
        for gpus in ('0', '3', '5'):
            real = subprocess.run(['bash', str(HERE / 'run_sto.sh'), gpus], capture_output=True, text=True, env=env)
            fake = subprocess.run(['bash', str(HERE / 'run_sto.sh'), gpus], capture_output=True, text=True, env=dict(env, STO_TEST_HOST='nodeD'))
            self.assertEqual((fake.returncode, fake.stdout), (real.returncode, real.stdout), gpus)

    def test_missing_gpu_index_is_an_error(self):
        """Audit r1 m8 (iii): a UUID-pinned GPU worker without STO_GPU_INDEX refuses instead of skipping the busy check."""
        env = {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'STO_GPU_INDEX')}; dev = sto.DEV
        try:
            sto.DEV = 'cuda'; os.environ['CUDA_VISIBLE_DEVICES'] = 'GPU-00000000-0000-0000-0000-000000000000'; os.environ.pop('STO_GPU_INDEX', None)
            self.assertRaisesRegex(RuntimeError, 'STO_GPU_INDEX', sto.foreign_gpu_procs)
            self.assertEqual(sto.card_uuid(), os.environ['CUDA_VISIBLE_DEVICES'])
        finally:
            sto.DEV = dev
            for k, v in env.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_driver_rechecks_freeze_before_lock(self):
        """Audit r1 m3: a production-cfg driver whose jobs are all done re-checks FREEZE_MANIFEST.json before locking; with
        no (or a stale) manifest it fails and never calls stage_lock."""
        if (HERE / 'FREEZE_MANIFEST.json').exists():
            self.skipTest('a freeze manifest exists')
        out = SCR / 'driver_m3'; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True); cfg = json.loads((HERE / 'cfg.json').read_text()); called = []
        saved = {n: getattr(dstr, n) for n in ('status', 'jobs', 'stage_lock')}; pj = sto.planned_jobs
        try:
            dstr.status = lambda *a, **k: {g: dict(done=0, total=0, failed=[]) for g in dstr.GROUPS}; dstr.jobs = lambda *a, **k: []
            dstr.stage_lock = lambda *a, **k: called.append(1); sto.planned_jobs = lambda c: []
            self.assertEqual(sto.driver(cfg, out, out / 'cfg_effective.json', str(HERE / 'cfg.json'), poll=0), 1)
        finally:
            sto.planned_jobs = pj
            for n, f in saved.items():
                setattr(dstr, n, f)
        self.assertEqual(called, []); self.assertIn('FREEZE_MANIFEST.json', (out / 'FAILED').read_text())

    def test_reference_score_required_and_lock_first(self):
        """Audit r1 m1: the reference's score.json is required (and locked / frozen); m2: nll and report verify this
        study's lock first."""
        cfg = json.loads((HERE / 'cfg.json').read_text()); self.assertIn(str(sto.ref_dir(cfg) / 'score.json'), sto.lock_code(cfg, HERE / 'cfg.json'))
        self.assertIn('studies/drive_structure/OUT/score.json', sto.freeze_list(HERE / 'cfg.json'))
        fake = SCR / 'ref_noscore'; (fake / 'truth').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sto.ref_dir(cfg) / 'cfg_effective.json', fake / 'cfg_effective.json'); shutil.copyfile(sto.ref_dir(cfg) / 'LOCK.json', fake / 'LOCK.json')
        (fake / 'truth' / 'TRUTH_MANIFEST.json').write_text(json.dumps(dict(lock_sha=dstr.lock.sha256(fake / 'LOCK.json'), files={})))
        c = copy.deepcopy(cfg); c['stage_order']['reference']['n13_out'] = str(fake)
        self.assertRaises(FileNotFoundError, sto_score.Reference, c)
        empty = SCR / 'nolock'; empty.mkdir(exist_ok=True)
        self.assertRaises(Exception, sto_score.stage_nll, cfg, empty); self.assertRaises(Exception, sto_score.stage_report, empty)

    def _spy(self):
        built = []

        def spy(fac, tr, va, lr, it, seed, *a, **k):
            torch.manual_seed(seed); built.append(fac()); raise _Stop
        return built, spy

    def test_f_train_and_ext_paths(self):
        """run_train and run_train_ext hand train_candidate a factory that builds the cfg order (spy replaces the frozen
        train_candidate inside the dstr module for this test only)."""
        cfg = smoke_cfg(SCR / 'unused'); out = SCR / 'patch_OUT'; (out / 'tmp').mkdir(parents=True, exist_ok=True)
        built, spy = self._spy(); orig_tc, orig_vm = dstr.train_candidate, dstr.verify_model
        try:
            dstr.train_candidate = spy
            for key, want in (('AR4-RF5-o1243', (0, 1, 3, 2)), ('AR4-RF5-o1423', (0, 3, 1, 2))):
                with self.assertRaises(_Stop):
                    dstr.run_train(cfg, out, dict(id=f'train_{key}_s1', role=f'{key}_s1'), print)
                self.assertIsInstance(built[-1], OrderedFieldEmu); self.assertEqual(built[-1].order, want)
            # extension arm: base selection record stand-in (the trigger is off in this study; the path still gets the order)
            C = dstr.contract_of(cfg); data = C.training_data(cfg['train']['train_sizes'], quench=True); sel = cfg['train']['selection']
            _, _, man = chain_split(data, sel['val_frac'], sel.get('split_seed', 20261020)); bd = out / 'pred' / 'models' / 'AR4-RF5-o1423_s1'; bd.mkdir(parents=True, exist_ok=True)
            (bd / 'selection.json').write_text(json.dumps(dict(chosen=dict(lr=0.002, iters=20), candidates=[dict(iters=20)], split=man, rollout_val={})))
            dstr.verify_model = lambda o, n: None
            with self.assertRaises(_Stop):
                dstr.run_train_ext(cfg, out, dict(id='train_AR4-RF5-o1423-ext_s1', role='AR4-RF5-o1423-ext_s1'), print)
            self.assertIsInstance(built[-1], OrderedFieldEmu); self.assertEqual(built[-1].order, (0, 3, 1, 2))
        finally:
            dstr.train_candidate, dstr.verify_model = orig_tc, orig_vm


# ------------------------------------------------------------------------------------------------ Audit r1 S1, S4-S8

class _Smi:
    """Stand-in for sto._smi: {first argument pattern: stdout or Exception}."""

    def __init__(s, uuid=None, apps=''):
        s.uuid, s.apps = uuid, apps

    def __call__(s, args):
        x = s.uuid if '--query-gpu=uuid' in args else s.apps
        if isinstance(x, Exception):
            raise x
        return x


def assignment_file(d, host='nodeA', idx='4', study='stage_order', uuid='GPU-aaaa'):
    p = Path(d) / 'cards.json'
    p.write_text(json.dumps({'_meta': {'uuid': {host: {idx: uuid}}}, host: {idx: study}})); return p


class AuditR1(unittest.TestCase):
    def test_s1_one_module_instance(self):
        """S1: install() is idempotent (originals captured once, on the dstr module); a second instance of sto.py refuses
        to install (no second OrderedFieldEmu class next to the patch); the script entry imports the module 'sto'."""
        before = dict(sto._orig); sto.install(); sto.install()
        self.assertEqual(sto._orig, before); self.assertIs(dstr._sto_owner, sto); self.assertEqual(sto._orig, dstr._sto_orig)
        for n, f in sto.PATCH.items():   # the originals are the frozen dstr functions, never a patch
            self.assertIs(getattr(dstr, n), f); self.assertEqual(sto._orig[n].__module__, 'sto_dstr', n)
        import importlib.util
        sp = importlib.util.spec_from_file_location('sto_second_instance', HERE / 'sto.py'); m = importlib.util.module_from_spec(sp)
        with self.assertRaisesRegex(RuntimeError, 'another instance'):
            sp.loader.exec_module(m)
        for n, f in sto.PATCH.items():
            self.assertIs(getattr(dstr, n), f, n)
        src = (HERE / 'sto.py').read_text(); self.assertLess(src.index("if __name__ == '__main__':"), src.index('class OrderedFEmu'))
        r = subprocess.run([sys.executable, '-B', str(HERE / 'sto.py'), 'cardcheck', '--host', 'nohost', '--gpu', '0'], capture_output=True, text=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu'))
        self.assertEqual(r.returncode, 1, r.stderr); self.assertIn('NOT usable', r.stdout)

    def test_s5_card_assignment(self):
        d = Path(tempfile.mkdtemp(dir=SCR)); p = assignment_file(d)
        self.assertIsNone(sto.card_assignment_problem('nodeA', 4, 'GPU-aaaa', p))
        self.assertIsNone(sto.card_assignment_problem('nodeA.cluster', '4', 'GPU-aaaa', p))
        for a in (('nodeA', 4, 'GPU-bbbb'), ('nodeA', 5, 'GPU-aaaa'), ('nodeB', 4, 'GPU-aaaa')):
            self.assertIsNotNone(sto.card_assignment_problem(*a, p), a)
        self.assertIn('potts', sto.card_assignment_problem('nodeA', 4, 'GPU-aaaa', assignment_file(d, study='potts_c12_ds1')))
        q = d / 'nouuid.json'; q.write_text(json.dumps({'_meta': {}, 'nodeA': {'4': 'stage_order'}})); self.assertIn('no _meta.uuid', sto.card_assignment_problem('nodeA', 4, 'GPU-aaaa', q))
        self.assertIn('unreadable', sto.card_assignment_problem('nodeA', 4, 'GPU-aaaa', d / 'missing.json'))
        # the real file (read only): no stage_order card yet -> every nodeA / nodeB card is refused
        if not sto.CARD_ASSIGNMENT.exists():
            self.skipTest('cluster operations code not released (card assignment file); the synthetic checks passed')
        real = json.loads(sto.CARD_ASSIGNMENT.read_text())
        for h in ('nodeA', 'nodeB'):
            for i in map(str, range(8)):
                u = real['_meta']['uuid'].get(h, {}).get(i, '')
                self.assertEqual(sto.card_assignment_problem(h, i, u) is None, real.get(h, {}).get(i) == 'stage_order' and bool(u))

    def test_s5_busy_check_never_idle_on_failure(self):
        """S5: in a (simulated) UUID-pinned GPU worker every undetermined state is busy: query failures, unparsable
        output, index / UUID mismatch, unassigned card, not UUID-pinned; only an assigned, verified, empty card is idle."""
        d = Path(tempfile.mkdtemp(dir=SCR)); env = {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'STO_GPU_INDEX')}
        saved = dict(DEV=sto.DEV, _smi=sto._smi, CA=sto.CARD_ASSIGNMENT, HOST=dstr.HOST)
        try:
            sto.DEV = 'cuda'; dstr.HOST = 'nodeA'; sto.CARD_ASSIGNMENT = assignment_file(d); os.environ.update(CUDA_VISIBLE_DEVICES='GPU-aaaa', STO_GPU_INDEX='4')
            cases = [(_Smi(RuntimeError('rc 9')), 'UUID query'), (_Smi('GPU-aaaa\n', RuntimeError('rc 9')), 'process query'), (_Smi('GPU-aaaa', '[Not Supported]'), 'unparsable'),
                     (_Smi('GPU-bbbb'), 'pinned to'), (_Smi('GPU-aaaa', '123\n'), None)]
            for smi, why in cases:
                sto._smi = smi; fp = sto.foreign_gpu_procs(); self.assertTrue(fp, why)
                if why:
                    self.assertIn(why, fp[0])
                else:
                    self.assertEqual(fp, [123])
            sto._smi = _Smi('GPU-aaaa', ''); self.assertEqual(sto.foreign_gpu_procs(), [])
            sto.CARD_ASSIGNMENT = assignment_file(d, study='potts_c12_ds1'); fp = sto.foreign_gpu_procs(); self.assertTrue(fp and 'potts_c12_ds1' in fp[0])
            sto.CARD_ASSIGNMENT = assignment_file(d); os.environ['CUDA_VISIBLE_DEVICES'] = '4'; fp = sto.foreign_gpu_procs(); self.assertTrue(fp and 'not pinned' in fp[0])
            # through the frozen dstr.worker: a failed query = card busy -> exit 3, nothing claimed
            os.environ['CUDA_VISIBLE_DEVICES'] = 'GPU-aaaa'; sto._smi = _Smi('GPU-aaaa', RuntimeError('nvidia-smi failed'))
            cfg = smoke_cfg(SCR / 'unused'); cfg['jobs']['exclusive_card'] = True; out = d / 'OUT'; out.mkdir()
            self.assertEqual(dstr.worker(cfg, out), 3); self.assertEqual(sorted(p.name for p in (out / 'jobs').iterdir()), [])
        finally:
            sto.DEV, sto._smi, sto.CARD_ASSIGNMENT, dstr.HOST = saved['DEV'], saved['_smi'], saved['CA'], saved['HOST']
            for k, v in env.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_s5_entry_points_check_freeze(self):
        """S5: worker / lock / driver CLI with the production cfg refuse without a valid FREEZE_MANIFEST.json; a smoke cfg
        refuses without STO_SMOKE=1."""
        if (HERE / 'FREEZE_MANIFEST.json').exists():
            self.skipTest('a freeze manifest exists')
        env = {k: v for k, v in os.environ.items() if k != 'STO_SMOKE'}; env.update(CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu')
        for st in ('worker', 'lock', 'driver'):
            out = Path(tempfile.mkdtemp(dir=SCR)) / 'OUT'
            r = subprocess.run([sys.executable, '-B', str(HERE / 'sto.py'), st, '--cfg', str(HERE / 'cfg.json'), '--out', str(out)], capture_output=True, text=True, env=env)
            self.assertNotEqual(r.returncode, 0, st); self.assertIn('FREEZE_MANIFEST.json', r.stderr + r.stdout, st); self.assertFalse((out / 'jobs').exists())
        sm = Path(tempfile.mkdtemp(dir=SCR)); cp = sm / 'cfg_smoke.json'; c = smoke_cfg(sto.ref_dir(json.loads((HERE / 'cfg.json').read_text()))); cp.write_text(json.dumps(c))
        r = subprocess.run([sys.executable, '-B', str(HERE / 'sto.py'), 'worker', '--cfg', str(cp), '--out', str(sm / 'OUT')], capture_output=True, text=True, env=env)
        self.assertNotEqual(r.returncode, 0); self.assertIn('STO_SMOKE=1', r.stderr + r.stdout)

    def test_s6_exhausted_job_stops_before_lock(self):
        """S6: a train job failed on 3 distinct cards. dstr.jobs(cfg, out) drops the whole arm (the audit's 3 + 9), but the
        driver compares with the ORIGINAL plan (6 + 18), records the exhausted job and its cards in INCOMPLETE_JOBS.json,
        exits 1 and never locks; the direct lock entry refuses the incomplete set too."""
        cfg = json.loads((HERE / 'cfg.json').read_text()); J = sto.planned_jobs(cfg)
        self.assertEqual(({j['stage'] for j in J}, sum(j['stage'] == 'train' for j in J), len(J)), ({'train', 'emu'}, 6, 24))
        out = Path(tempfile.mkdtemp(dir=SCR)) / 'OUT'; (out / 'fail').mkdir(parents=True); jid = 'train_AR4-RF5-o1243_s1'
        for i, card in enumerate(('nodeA:GPU-a', 'nodeA:GPU-b', 'nodeB:GPU-c')):
            (out / 'fail' / f'{jid}.t{i}.json').write_text(json.dumps(dict(card=card, tb='x')))
        self.assertEqual(len(dstr.jobs(cfg, out)), 12); self.assertIn('AR4-RF5-o1243', dstr.failed_keys(cfg, out))
        called = []; sl = dstr.stage_lock
        try:
            dstr.stage_lock = lambda *a, **k: called.append(1)
            self.assertEqual(sto.driver(cfg, out, out / 'cfg_effective.json', str(HERE / 'cfg.json'), poll=0), 1)
        finally:
            dstr.stage_lock = sl
        rec = json.loads((out / 'INCOMPLETE_JOBS.json').read_text())
        self.assertEqual(called, []); self.assertFalse((out / 'LOCK.json').exists()); self.assertEqual(rec['exhausted'], [jid])
        self.assertEqual(rec['not_done'][jid]['failed_on_cards'], ['nodeA:GPU-a', 'nodeA:GPU-b', 'nodeB:GPU-c']); self.assertEqual(rec['planned'], 24)
        self.assertIn('INCOMPLETE_JOBS', (out / 'FAILED').read_text())
        empty = Path(tempfile.mkdtemp(dir=SCR))
        with self.assertRaisesRegex(RuntimeError, 'not complete'):
            sto.refuse_incomplete(cfg, empty, J, 'lock')
        self.assertEqual(len(json.loads((empty / 'INCOMPLETE_JOBS.json').read_text())['not_done']), 24)
        sto.refuse_incomplete(cfg, empty, J, 'poll')   # nothing exhausted yet: polling continues

    def test_s4_unit_comparison(self):
        """S4: the rescored-unit comparison covers points, CI endpoints, stationarity, eligibility and failure reasons."""
        u = {sto_score.EM: dict(point=0.1, ci95=[0.05, 0.15]), 'stationarity': dict(passed=True, checks=dict(a=True), reason=None), 'eligible': True,
             'failed_sides': [], 'class': 'steady_state', 'noise_floor': dict(r=None, E=0.01)}
        self.assertEqual(sto_score._diff(sto_score._norm(u), copy.deepcopy(u)), [])
        for mut in (lambda m: m[sto_score.EM].update(point=0.1 + 1e-6), lambda m: m[sto_score.EM]['ci95'].__setitem__(1, 0.16), lambda m: m['stationarity'].update(passed=False),
                    lambda m: m['stationarity']['checks'].update(a=False), lambda m: m.update(eligible=False), lambda m: m.update(failed_sides=['model']),
                    lambda m: m.update({'class': 'finite_window'}), lambda m: m['noise_floor'].update(r=0.0), lambda m: m['stationarity'].update(reason='x')):
            m = copy.deepcopy(u); mut(m); self.assertTrue(sto_score._diff(sto_score._norm(u), m))
        m = copy.deepcopy(u); m[sto_score.EM]['point'] += 1e-14; self.assertEqual(sto_score._diff(u, m), [])

    def test_s4_reference_binding(self):
        """S4: the real N13 run (read only): score.json binding, LOCK cfg / code hashes and ledgers verify; a changed
        binding field or code hash is rejected; the A nets bind to the lock note digests."""
        cfg = json.loads((HERE / 'cfg.json').read_text())
        tm = sto.ref_dir(cfg) / 'truth' / 'TRUTH_MANIFEST.json'
        if not tm.exists() or not all((tm.parent.parent / f).exists() for f in json.loads(tm.read_text()).get('files', {})):
            self.skipTest('raw arrays not released (reference truth arrays of drive_structure/OUT)')
        ref = sto_score.Reference(cfg); b = ref.binding
        self.assertEqual((b['lock_sha256'], b['n_config'], b['ledgers']), (ref.lock_sha, 1, 2)); self.assertGreater(b['n_code'], 10)
        for k in ('lock_sha256', 'truth_manifest_sha256', 'scorer_sha256', 'plan_sha256'):
            r2 = copy.copy(ref); r2.score = copy.deepcopy(ref.score); r2.score['binding'][k] = '0' * 64
            if k in ('scorer_sha256', 'plan_sha256'):   # code pinning: warning only
                self.assertWarnsRegex(UserWarning, 'binding', r2.check_binding)
            else:
                self.assertRaisesRegex(RuntimeError, 'binding', r2.check_binding)
        r2 = copy.copy(ref); r2.Lk = copy.copy(ref.Lk); r2.Lk.rec = copy.deepcopy(ref.Lk.rec); p = next(iter(r2.Lk.rec['code'])); r2.Lk.rec['code'][p] = '0' * 64
        self.assertWarnsRegex(UserWarning, 'changed or missing', r2.check_binding)
        notes = json.loads(ref.Lk.rec['note'])['net_sha256']
        for s in (1, 2, 3):
            n = f'AR4-RF5-retrain_s{s}'; self.assertEqual(sto_score.bind_model(ref.Lk, ref.dir, n), notes[n])


# ------------------------------------------------------------------------------------------------ (g) smoke

def run_pipeline(cfg_path, out, drive, workers=8):
    """Driver in a thread, worker processes in this thread until nothing is left (as tests_dstr.TinyPipeline)."""
    cfg, ce = dstr.effective_cfg(cfg_path, out); sto.recipe_check(cfg); dstr._KERNELS.clear(); rc = {}
    th = threading.Thread(target=lambda: rc.update(driver=drive(cfg, out, ce, cfg_path, poll=1)), daemon=True); th.start(); n = 0
    while n < workers and th.is_alive():
        rc['worker'] = dstr.worker(cfg, out)
        if rc['worker'] == 0:
            break
        if rc['worker'] == dstr.IDLE:
            time.sleep(0.5); continue
        n += 1
    th.join(timeout=3600)
    return cfg, rc


@unittest.skipUnless(os.environ.get('STO_SMOKE') == '1', 'long end-to-end smoke run (several minutes on CPU); set STO_SMOKE=1 to run it')
class Smoke(unittest.TestCase):
    """(g) CPU end to end on a tiny synthetic contract. 1) A stand-in 'N13' run with the FROZEN dstr pipeline (AR1-RF5,
    AR4-RF5, AR4-RF5-retrain; train -> emu -> lock -> truth -> score) = the tiny reference with its own truth. 2) This
    study (cfg_smoke.json: o1243, o1423 and, smoke only, the identity order o1234): train -> emu -> lock (no truth) ->
    sto_score score / nll / report against the stand-in reference."""

    def test_g_pipeline(self):
        root = SCR / f'smoke_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
        n13 = root / 'N13_OUT'; out = root / 'OUT'
        nc = smoke_cfg(n13); base = json.loads((sto.NEXT / 'drive_structure' / 'cfg_smoke.json').read_text())
        ref = dict(base, name='stand-in N13 reference (stage_order smoke)', contract=nc['contract'], contract_id=nc['contract_id'], rng_root=nc['rng_root'], existing={},
                   structures={'AR1-RF5': dict(ar=1, rf=5, hist=1), 'AR4-RF5': dict(ar=4, rf=5, hist=1)}, arms={'AR4-RF5-retrain': dict(struct='AR4-RF5', note='retrain')},
                   seeds=[1, 2], seeds_by_key={}, contrasts=dict(metrics=['abs_r', 'E_m2_phase'], primary=dict(D_int=dict(terms={'AR4-RF5-retrain': 1, 'AR1-RF5': -1}, text='smoke'))))
        for k in ('small_sizes', 'baselines', 'criterion_ranking', 'selection_rule', 'confirmation', 'extension', 'hires', 'criterion_floor', 'primary_family'):
            ref.pop(k, None)
        ref['jobs'] = dict(nc['jobs']); rp = root / 'cfg_ref.json'; rp.write_text(json.dumps(ref, indent=1))
        _, rc = run_pipeline(rp, n13, dstr.driver)
        self.assertEqual(rc.get('driver'), 0, (n13 / 'FAILED').read_text() if (n13 / 'FAILED').exists() else rc); self.assertTrue((n13 / 'truth' / 'TRUTH_MANIFEST.json').exists())
        cp = root / 'cfg_sto.json'; cp.write_text(json.dumps(nc, indent=1))
        cfg, rc = run_pipeline(cp, out, sto.driver)
        self.assertEqual(rc.get('driver'), 0, (out / 'FAILED').read_text() if (out / 'FAILED').exists() else rc); self.assertEqual(rc.get('worker'), 0)
        self.assertTrue((out / 'DONE').exists()); self.assertFalse((out / 'truth').exists()); self.assertEqual(sorted((out / 'fail').glob('*.json')), [])
        v = dstr.lock.preflight(out / 'LOCK.json', out); self.assertEqual(v['truth_files'], 0)
        lk = json.loads((out / 'LOCK.json').read_text())
        self.assertIn(str((n13 / 'LOCK.json').resolve()), lk['code']); self.assertIn(str(HERE / 'sto.py'), lk['code'])
        self.assertEqual(sorted(p for p in lk['predictions'] if p.endswith('.npz')), sorted(f"pred/{a}_s{s}_P{r['P']}_L16.npz" for a in cfg['arms'] for s in (1, 2) for r in cfg['periods']))
        # every model: one verified bundle, manifest carries the order, model_kernel builds it with that order
        for a, ac in cfg['arms'].items():
            for s in (1, 2):
                n = f'{a}_s{s}'; man = json.loads((out / f'pred/models/{n}/net.manifest.json').read_text())
                self.assertEqual((man['order'], man['arch'], man['built_order'], man['type']), (ac['order'], {'order': ac['order']}, ac['order'], 'sto.OrderedFEmu+sto.OrderedFieldEmu'))
                dstr._KERNELS.clear(); k, _ = dstr.model_kernel(cfg, out, n); self.assertIsInstance(k, OrderedFieldEmu); self.assertEqual(list(k.order), ac['order'])
        # identity order through the patched path == the frozen pipeline's AR4-RF5-retrain (CPU: deterministic)
        for s in (1, 2):
            a = torch.load(out / f'pred/models/AR4-RF5-o1234_s{s}/net.pt'); b = torch.load(n13 / f'pred/models/AR4-RF5-retrain_s{s}/net.pt')
            self.assertTrue(set(a) == set(b) and all(torch.equal(a[x], b[x]) for x in a), s)
            sa, sb = (json.loads((d / 'selection.json').read_text()) for d in (out / f'pred/models/AR4-RF5-o1234_s{s}', n13 / f'pred/models/AR4-RF5-retrain_s{s}'))
            self.assertEqual((sa['chosen'], sa['rollout_val'], sa['expansion']), (sb['chosen'], sb['rollout_val'], sb['expansion']))
            c = torch.load(out / f'pred/models/AR4-RF5-o1423_s{s}/net.pt'); self.assertFalse(all(torch.equal(a[x], c[x]) for x in a))
        # scores
        res = json.loads((out / 'sto_score.json').read_text()); P = str(cfg['periods'][0]['P']); b = res['P'][P]
        self.assertTrue(all(b['units'][f'{k}_s{s}'].get('equals_n13_score') for k in ('AR4-RF5-retrain', 'AR1-RF5') for s in (1, 2)))
        self.assertEqual(set(b['contrasts']), {f'{a}_minus_A' for a in cfg['arms']}); self.assertEqual(set(b['gap_ratio']), set(cfg['arms']))
        c = b['contrasts']['AR4-RF5-o1423_minus_A']['E_m2_phase']; u = b['units']
        self.assertAlmostEqual(c['per_seed']['1']['point'], u['AR4-RF5-o1423_s1']['E_m2_phase']['point'] - u['AR4-RF5-retrain_s1']['E_m2_phase']['point'], places=12)
        g = b['gap_ratio']['AR4-RF5-o1423']['E_m2_phase']; num = np.mean([u[f'AR4-RF5-o1423_s{s}']['E_m2_phase']['point'] - u[f'AR4-RF5-retrain_s{s}']['E_m2_phase']['point'] for s in (1, 2)])
        den = np.mean([u[f'AR1-RF5_s{s}']['E_m2_phase']['point'] - u[f'AR4-RF5-retrain_s{s}']['E_m2_phase']['point'] for s in (1, 2)])
        self.assertAlmostEqual(g['point'], num / den, places=9)
        self.assertIn('k1_axis_log_ratio', b['aniso']['AR4-RF5-o1243']); self.assertIn('minus_A', b['aniso']['AR4-RF5-o1243']['k1_axis_log_ratio'])
        # rank NLL: ranks sum to the frozen validation_nll; A uses order 1234
        nl = json.loads((out / 'nll_rank.json').read_text()); M = nl['models']
        self.assertEqual(M['AR4-RF5-retrain_s1']['order_name'], '1234'); self.assertEqual(M['AR4-RF5-o1423_s2']['order_name'], '1423')
        for n, m in M.items():
            self.assertLess(abs(m['total_minus_selection_val_nll']), 1e-5, n)
        C = dstr.contract_of(cfg); sel = cfg['train']['selection']; _, va, _ = chain_split(C.training_data([16, 24], quench=True), sel['val_frac'], sel.get('split_seed', 20261020))
        dstr._KERNELS.clear(); k, _ = dstr.model_kernel(cfg, out, 'AR4-RF5-o1243_s1'); self.assertAlmostEqual(sum(sto_score.rank_nll(k, va)[0]), validation_nll(k, va)[0], places=5)
        self.assertEqual(M['AR4-RF5-o1234_s1']['rank'], M['AR4-RF5-retrain_s1']['rank'])
        md = (out / 'sto_score.md').read_text()
        self.assertEqual(set(res['selection']), {f'{k}_s{s}' for k in list(cfg['arms']) + ['AR4-RF5-retrain'] for s in (1, 2)})
        for x in ('Disclosure', 'gap ratio', 'Sk anisotropy', 'stage rank', '1423', 'steady-state', 'Selected checkpoints',
                  'steady state (both-sides eligible)', 'interval status', 'seeds num / den', 'all completed units', 'Binding: '):   # S7, S8
            self.assertIn(x, md)
        # S4: every common field of the rescored A / AR1 units equals the stand-in N13 score.json; binding recorded
        un = b['units']['AR1-RF5_s1']; self.assertTrue({'E_m2_phase', 'abs_r', 'r', 'm2_ratio', 'stationarity', 'eligible', 'failed_sides', 'class'} <= set(un['n13_compared']))
        self.assertEqual(res['reference']['binding']['lock_sha256'], dstr.lock.sha256(n13 / 'LOCK.json'))
        # S8: lock digest + stride in both files; outputs verify; a non-cfg stride never overwrites nll_rank.json
        lsha = dstr.lock.sha256(out / 'LOCK.json'); self.assertEqual((res['lock_sha256'], res['stride'], nl['lock_sha256'], nl['stride']), (lsha, 3, lsha, 3))
        self.assertEqual(sto_score.verify_outputs(cfg, out)['stride'], 3); h = dstr.lock.sha256(out / 'nll_rank.json')
        sto_score.stage_nll(cfg, out, 6); self.assertTrue((out / 'nll_rank_stride6.json').exists()); self.assertEqual(dstr.lock.sha256(out / 'nll_rank.json'), h)
        self.assertEqual([p.name for p in out.glob('.*.tmp.*')], [])
        # S4: the model directory files are bound to the lock (extra or changed file -> refused)
        cp2 = root / 'bindcopy'; shutil.copytree(n13 / 'pred' / 'models' / 'AR4-RF5-retrain_s1', cp2 / 'pred' / 'models' / 'AR4-RF5-retrain_s1'); Lk = dstr.lock.Locked(n13 / 'LOCK.json', n13)
        self.assertEqual(sto_score.bind_model(Lk, cp2, 'AR4-RF5-retrain_s1'), json.loads(Lk.rec['note'])['net_sha256']['AR4-RF5-retrain_s1'])
        (cp2 / 'pred/models/AR4-RF5-retrain_s1/extra.txt').write_text('x'); self.assertRaisesRegex(RuntimeError, 'differs from the locked', sto_score.bind_model, Lk, cp2, 'AR4-RF5-retrain_s1')
        (cp2 / 'pred/models/AR4-RF5-retrain_s1/extra.txt').unlink(); (cp2 / 'pred/models/AR4-RF5-retrain_s1/selection.json').write_text('{}')
        self.assertRaisesRegex(RuntimeError, 'changed after the lock', sto_score.bind_model, Lk, cp2, 'AR4-RF5-retrain_s1')
        shutil.copyfile(out / 'sto_score.md', SCR / 'smoke_sto_score.md'); print('\n  smoke report:', SCR / 'smoke_sto_score.md')
        Smoke.fixture = (root, cp, out)

    def test_h_launcher_cli(self):
        """Audit r1 S1 regression: the launcher's driver command line as a separate process (`python -B sto.py driver --cfg
        <smoke cfg> --out <new OUT>`) on the completed pred / done of the smoke run must go lock -> score -> nll -> report ->
        DONE. Then S8: a DONE re-entry verifies the outputs (rc 0), and fails (rc 1) once an output no longer matches."""
        fx = getattr(Smoke, 'fixture', None); self.assertIsNotNone(fx, 'test_g_pipeline did not complete')
        root, cp, src = fx; out = root / 'cli' / 'OUT'; out.mkdir(parents=True)
        shutil.copytree(src / 'pred', out / 'pred', ignore=shutil.ignore_patterns('FAILED_KEYS.json')); shutil.copytree(src / 'done', out / 'done')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu', STO_SMOKE='1')
        cmd = [sys.executable, '-B', 'sto.py', 'driver', '--cfg', str(cp), '--out', str(out)]
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, env=env); log = r.stdout + r.stderr
        (root / 'cli_driver.log').write_text(log); print('\n  launcher command:', ' '.join(cmd), '-> rc', r.returncode)
        self.assertEqual(r.returncode, 0, log[-3000:])
        for f in ('LOCK.json', 'sto_score.json', 'nll_rank.json', 'sto_score.md', 'DONE'):
            self.assertTrue((out / f).is_file(), f)
        self.assertFalse((out / 'FAILED').exists()); self.assertIn('LOCKED', log); self.assertIn('outputs verified', log)
        a, b = (json.loads((d / 'sto_score.json').read_text()) for d in (src, out))
        self.assertEqual(a['P'].keys(), b['P'].keys())
        for P in a['P']:
            for n, u in a['P'][P]['units'].items():
                self.assertEqual(sto_score._diff(sto_score._norm(u), b['P'][P]['units'][n]), [], n)
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, env=env); self.assertEqual(r.returncode, 0, r.stdout[-2000:]); self.assertIn('DONE already present; outputs verified', r.stdout)
        x = json.loads((out / 'nll_rank.json').read_text()); x['stride'] = 6; (out / 'nll_rank.json').write_text(json.dumps(x))
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, env=env); self.assertEqual(r.returncode, 1); self.assertIn('do not verify', r.stdout)
        self.assertRaisesRegex(RuntimeError, 'stride', sto_score.stage_report, out)
        (out / 'nll_rank.json').unlink(); self.assertRaisesRegex(RuntimeError, 'nll_rank.json missing', sto_score.stage_report, out)


if __name__ == '__main__':
    print('scratch', SCR, 'device', DEV, flush=True)
    unittest.main(verbosity=2)
