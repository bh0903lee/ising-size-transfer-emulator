"""Tests for E3 colour_resample. Frozen inputs (driven_xi, headtohead/MAIN_OUT, factorial, why_spatial) are only read.

  CPU:  CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu python -B tests_crs.py
  GPU:  CUDA_VISIBLE_DEVICES=<g> python -B tests_crs.py     (same tests on the card: the bitwise identities are then
                                                             checked on the run device as well)
Scratch output goes to $CRS_SCRATCH (default: a fresh temporary directory).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crs  # noqa: E402
import crs_dxi  # noqa: E402
import crs_post  # noqa: E402
import smoke_crs  # noqa: E402
from crs_dxi import dxi  # noqa: E402
from h2hlib.kernels import FieldEmu, ParamKernel  # noqa: E402
from h2hlib.rollout import kernel_init_eq  # noqa: E402
from h2hlib.sim import DEV, gen  # noqa: E402

CFG = json.loads((HERE / 'cfg.json').read_text())
SCR = Path(os.environ.get('CRS_SCRATCH') or tempfile.mkdtemp(prefix='crs_tests_'))
SCR.mkdir(parents=True, exist_ok=True)
_B = {}


def base(seed=1):
    """A trained AR4-RF5: the frozen I5 checkpoint (h2h.load_trained, provenance-verified). The production arms use
    N13's retrain nets of the same structure and recipe, which do not exist yet."""
    if seed not in _B:
        import h2h
        from h2hlib.contract import Contract
        C = Contract(crs_dxi.dxi.inh.resolve_from(crs_dxi.dxi.HERE, CFG['contract']), verify=False)
        _B[seed] = h2h.load_trained(dict(type='p2', variant='C4r5'), crs_dxi.NEXT / 'headtohead' / 'MAIN_OUT' / 's0' / 'pred' / f'net_emu_s{seed}.pt', C)[0]
    return _B[seed]


def roll(k, y, T, g, n):
    out = []
    for _ in range(n):
        y = k.step(y[:, None], T, g); out.append(y)
    return out


def fake_n13_records(root, c):
    """Stand-in N13 OUT records (cfg_effective, per fmodel kernel selection.json / bundle.json / train done record) so
    that a production-mode (standin false) cfg can be frozen in a test; N13 has published nothing yet."""
    out = Path(root) / 'N13_OUT'; (out / 'done').mkdir(parents=True, exist_ok=True); (out / 'cfg_effective.json').write_text('{}')
    for mc in c['kernels'].values():
        if mc['type'] == 'fmodel':
            n = f"{mc['key']}_s{mc['seed']}"; d = out / 'pred' / 'models' / n; d.mkdir(parents=True, exist_ok=True)
            (d / 'selection.json').write_text('{}'); (d / 'bundle.json').write_text('{}'); (out / 'done' / f'train_{n}.json').write_text('{}')
    return str(out)


class Scripted(crs.ColourCut):
    """ColourCut whose pass i draws by inverse CDF from prescribed uniforms U[i] (the generator is not used): the
    random input of every forward pass can be changed separately."""

    def start(s, U):
        s.U, s.i, s.vis = U, 0, []

    def _draw(s, lg, g):
        p = torch.softmax(lg, 1).permute(0, 2, 3, 1); c = (p.cumsum(-1) < s.U[s.i][..., None]).sum(-1).clamp(max=4); s.i += 1
        return (c.float() - 2) / 2


def colour(y, k):
    return y[:, k // 2::2, k % 2::2]


class Sampler(unittest.TestCase):
    def test_keep_is_intact_bitwise(self):
        """Dependence kept (mode 'keep', and mode 'rep' with one replica for all colours) = the frozen sampler, bit for
        bit, with the same generator consumption: trained AR4-RF5, per-chain T and a T field, two lattice sizes."""
        for seed, l, field in ((1, 8, False), (2, 12, False), (3, 8, True)):
            b = base(seed); B = 7
            for kw in (dict(mode='keep'), dict(mode='rep', assign=[0, 0, 0, 0])):
                g1, g2 = gen('crs_test', seed, l), gen('crs_test', seed, l); y1, y2 = kernel_init_eq(B, l, g1), kernel_init_eq(B, l, g2)
                T = torch.linspace(1.9, 2.7, B, device=DEV)
                if field:
                    T = T[:, None, None] + 0.1 * torch.rand(B, l, l, device=DEV, generator=gen('crs_T'))
                a = roll(b, y1, T, g1, 6); c = roll(crs.ColourCut(b, **kw), y2, T, g2, 6)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, c)), (seed, l, kw))
                self.assertTrue(torch.equal(torch.rand(5, device=DEV, generator=g1), torch.rand(5, device=DEV, generator=g2)))   # same generator state
        self.assertTrue(crs.selfcheck(base(1)))

    def test_keep_is_intact_other_staged_kernels(self):
        torch.manual_seed(5); pk = ParamKernel(4).to(DEV)
        with torch.no_grad():
            for p in pk.parameters():
                p.normal_(0, 0.5)
        fe = FieldEmu(crs_dxi.fmodel.FEmu(hist=1, rf=3, ar=2).to(DEV))
        for b in (pk, fe):
            g1, g2 = gen('crs_o', b.ar), gen('crs_o', b.ar); y1, y2 = kernel_init_eq(5, 8, g1), kernel_init_eq(5, 8, g2); T = torch.full((5,), 2.3, device=DEV)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(roll(b, y1, T, g1, 4), roll(crs.ColourCut(b, 'keep'), y2, T, g2, 4))))

    def test_spec(self):
        b = base(1)
        self.assertEqual([crs.ColourCut(b, 'keep').passes, crs.ColourCut(b, 'rep').passes, crs.ColourCut(b, 'prev').passes, crs.ColourCut(b, 'rep', [0, 0, 1, 1]).passes], [4, 10, 4, 6])
        self.assertEqual(crs.ColourCut(b, 'rep').assign, (0, 1, 2, 3))
        for bad in ([1, 0, 0, 0], [0, 2, 1, 3], [0, 1, 2]):
            self.assertRaises(ValueError, crs.ColourCut, b, 'rep', bad)
        self.assertRaises(ValueError, crs.ColourCut, b, 'keep', [0, 0, 0, 0]); self.assertRaises(ValueError, crs.ColourCut, b, 'zero')
        self.assertRaises(ValueError, crs.ColourCut, FieldEmu(crs_dxi.fmodel.FEmu(hist=1, rf=5, ar=1).to(DEV)), 'rep')   # nothing to cut in an AR1 model
        self.assertRaises(NotImplementedError, crs.ColourCut(b, 'rep').step, torch.zeros(1, 1, 8, 8, device=DEV), torch.ones(1, device=DEV), None, (None, 0.))
        st = b.stages(8)
        for k in range(4):   # colour(y, k) is the sublattice of stage k
            self.assertEqual(float(colour(st[k][0], k).min()), 1.); self.assertEqual(float(st[k][0].sum()), 16.)

    def test_cut_removes_dependence_exact(self):
        """Exact, by prescribing the uniforms of every forward pass (trained net, fixed past frame).
        rep:  the output colour k is a function of the uniforms of replica k's passes only - changing all other passes
              leaves it unchanged bit for bit, changing replica k's passes changes it and nothing else.
        prev: colour k depends on the uniforms of pass k only.
        keep: changing the stage-0 uniforms changes the later colours (the dependence that the cuts remove)."""
        b = base(1); B, l = 64, 8; g = gen('crs_dep'); y0 = kernel_init_eq(B, l, g); ys = roll(b, y0, torch.full((B,), 2.27, device=DEV), g, 20)[-1][:, None]
        T = torch.full((B,), 2.27, device=DEV); U = lambda tag, n: [torch.rand(B, l, l, device=DEV, generator=gen('crs_U', tag, i)) for i in range(n)]

        def run(k, Us):
            k.start(Us); return k.step(ys, T, None)
        k = Scripted(b, 'rep'); U0, U1 = U('a', 10), U('b', 10); ref = run(k, U0); self.assertEqual(k.i, 10)
        own = {0: [0], 1: [1, 2], 2: [3, 4, 5], 3: [6, 7, 8, 9]}            # passes of replica r (stages 0..r)
        for r in range(4):
            oth = run(k, [U0[i] if i in own[r] else U1[i] for i in range(10)])   # everything but replica r re-drawn
            self.assertTrue(torch.equal(colour(oth, r), colour(ref, r)), r)
            self.assertTrue(all(not torch.equal(colour(oth, q), colour(ref, q)) for q in range(4) if q != r))
            only = run(k, [U1[i] if i in own[r] else U0[i] for i in range(10)])  # only replica r re-drawn
            self.assertFalse(torch.equal(colour(only, r), colour(ref, r)))
            self.assertTrue(all(torch.equal(colour(only, q), colour(ref, q)) for q in range(4) if q != r))
        k = Scripted(b, 'prev'); V0, V1 = U('c', 4), U('d', 4); ref = run(k, V0)
        for r in range(4):
            only = run(k, [V1[i] if i == r else V0[i] for i in range(4)])
            self.assertFalse(torch.equal(colour(only, r), colour(ref, r)))
            self.assertTrue(all(torch.equal(colour(only, q), colour(ref, q)) for q in range(4) if q != r))
        k = Scripted(b, 'keep'); ref = run(k, V0); only = run(k, [V1[0]] + V0[1:])
        self.assertTrue(all(not torch.equal(colour(only, q), colour(ref, q)) for q in range(4)))   # stage 0 feeds every later colour
        # the partial cut (0, 0, 1, 1): colours 0, 1 from replica 0, colours 2, 3 from replica 1
        k = Scripted(b, 'rep', [0, 0, 1, 1]); W0, W1 = U('e', 6), U('f', 6); ref = run(k, W0); oth = run(k, W1[:2] + W0[2:])
        self.assertTrue(torch.equal(colour(oth, 2), colour(ref, 2)) and torch.equal(colour(oth, 3), colour(ref, 3)) and not torch.equal(colour(oth, 1), colour(ref, 1)))

    def test_partial_cuts_exact(self):
        """Every 'rep' arm of cfg.json (cut-rep and the partial cuts): colour k is a function of the uniforms of the
        passes of its own replica only (re-drawing every other pass leaves it unchanged bit for bit); re-drawing replica
        r's passes changes exactly the colours r supplies. Pass order: replica 0 stages 0..last_0, replica 1 ..."""
        b = base(2); B, l = 32, 8; g = gen('crs_dep2'); ys = roll(b, kernel_init_eq(B, l, g), torch.full((B,), 2.27, device=DEV), g, 10)[-1][:, None]
        T = torch.full((B,), 2.27, device=DEV); n_arms = 0
        for name, arm in CFG['arms'].items():
            if not arm.get('cut') or arm['cut']['mode'] != 'rep':
                continue
            n_arms += 1; k = Scripted(b, 'rep', arm['cut']['assign']); own, i = {}, 0
            for r, last in enumerate(k.last):
                own[r] = list(range(i, i + last + 1)); i += last + 1
            self.assertEqual(i, k.passes)
            U = lambda tag: [torch.rand(B, l, l, device=DEV, generator=gen('crs_U2', name, tag, j)) for j in range(k.passes)]
            U0, U1 = U('a'), U('b'); k.start(U0); ref = k.step(ys, T, None); self.assertEqual(k.i, k.passes)
            for r in own:
                mine = [c for c in range(4) if k.assign[c] == r]
                k.start([U0[j] if j in own[r] else U1[j] for j in range(k.passes)]); oth = k.step(ys, T, None)
                self.assertTrue(all(torch.equal(colour(oth, c), colour(ref, c)) for c in mine), (name, r))
                self.assertTrue(all(not torch.equal(colour(oth, c), colour(ref, c)) for c in range(4) if c not in mine), (name, r))
                k.start([U1[j] if j in own[r] else U0[j] for j in range(k.passes)]); only = k.step(ys, T, None)
                self.assertTrue(all(torch.equal(colour(only, c), colour(ref, c)) for c in range(4) if c not in mine), (name, r))
        self.assertEqual(n_arms, 5)

    def test_cut_statistics(self):
        """Monte Carlo, one step from ONE fixed past frame (trained net, T = 2.27, 8 x 8 coarse sites, B chains):
        covariance given the past between coarse nearest neighbours (different colours) is present in the intact
        sampler and absent after both cuts; same-colour covariance at coarse distance 2 survives 'rep' (equal to the
        intact value) and is absent after 'prev'; the per-site one-step mean and second moment are unchanged by 'rep'."""
        b = base(1); B, l = 6000, 8; g = gen('crs_stat'); y0 = kernel_init_eq(3, l, g)
        past = roll(b, y0, torch.full((3,), 2.27, device=DEV), g, 60)[-1][2:3]       # one configuration of the random-start chain
        ys = past.repeat(B, 1, 1)[:, None]; T = torch.full((B,), 2.27, device=DEV); Y = {}
        cuts = dict(intact=None, rep=dict(mode='rep'), prev=dict(mode='prev'), rows=dict(mode='rep', assign=[0, 0, 1, 1]), cols=dict(mode='rep', assign=[0, 1, 0, 1]),
                    nn=dict(mode='rep', assign=[0, 1, 1, 0]), last=dict(mode='rep', assign=[0, 0, 0, 1]))
        for name, c in cuts.items():
            k = b if c is None else crs.ColourCut(b, c['mode'], c.get('assign'))
            Y[name] = k.step(ys, T, gen('crs_stat', name)).double().cpu().numpy()

        def cov(y, dx, dy):
            d = y - y.mean(0); c = (d * np.roll(d, (-dx, -dy), (1, 2))).mean((1, 2)); return c.mean(), c.std(ddof=1) / np.sqrt(len(c))
        z = {n: {d: cov(Y[n], *d) for d in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0))} for n in Y}; rep = {}
        for d in ((0, 1), (1, 0), (1, 1)):   # cross-colour
            m, s = z['intact'][d]; self.assertGreater(m / s, 6, ('intact', d))
            for n in ('rep', 'prev'):
                self.assertLess(abs(z[n][d][0] / z[n][d][1]), 4, (n, d, z[n][d]))
        for d in ((0, 2), (2, 0)):           # same colour
            (mi, si), (mr, sr), (mp, sp) = z['intact'][d], z['rep'][d], z['prev'][d]
            self.assertGreater(mi / si, 6); self.assertGreater(mr / sr, 4); self.assertLess(abs(mi - mr) / np.hypot(si, sr), 4); self.assertLess(abs(mp / sp), 4)
        zz_ = lambda n, d: z[n][d][0] / z[n][d][1]
        for n, keep, cut in (('rows', [(0, 1)], [(1, 0), (1, 1)]), ('cols', [(1, 0)], [(0, 1), (1, 1)]), ('nn', [(1, 1)], [(0, 1), (1, 0)])):   # partial cuts
            for d in keep:
                self.assertGreater(zz_(n, d), 6, (n, d)); self.assertLess(abs(z[n][d][0] - z['intact'][d][0]) / np.hypot(z[n][d][1], z['intact'][d][1]), 4, (n, d))
            for d in cut:
                self.assertLess(abs(zz_(n, d)), 4, (n, d))
        for d in ((0, 1), (1, 0), (1, 1)):   # cut-last: colour 3's pairs cut, the rest kept -> strictly between 0 and intact
            self.assertGreater(zz_('last', d), 4, d); self.assertGreater((z['intact'][d][0] - z['last'][d][0]) / np.hypot(z['intact'][d][1], z['last'][d][1]), 4, d)
        for f in (lambda y: y, lambda y: y ** 2):   # per-site marginal moments, 64 sites
            a, c = f(Y['intact']), f(Y['rep']); zz = (a.mean(0) - c.mean(0)) / np.sqrt(a.var(0, ddof=1) / B + c.var(0, ddof=1) / B + 1e-30)
            self.assertLess(np.abs(zz).max(), 4.5); rep.setdefault('rep_marginal_max_z', []).append(float(np.abs(zz).max()))
        a, c = Y['intact'], Y['prev']; zz = (a.mean(0) - c.mean(0)) / np.sqrt(a.var(0, ddof=1) / B + c.var(0, ddof=1) / B + 1e-30)
        print('\n[cut statistics] cov/se given the past:', {n: {str(d): round(float(v[0] / v[1]), 1) for d, v in zz_.items()} for n, zz_ in z.items()},
              '\n  rep vs intact marginal max |z| (mean, second moment):', [round(x, 2) for x in rep['rep_marginal_max_z']],
              '; prev vs intact site-mean max |z|:', round(float(np.abs(zz).max()), 2), '(prev does not preserve the marginals; reported, not asserted)')


class Runner(unittest.TestCase):
    P = dict(name='P8', kind='periodic', T_mid=2.27, amp=0.25, period=8, n_periods=3, rec_every=1, burn=4, window_start=1)

    def run_(self, k, lab, **kw):
        return crs_dxi.sgr._orig['run_driven']('emu', k, 16, self.P, 6, 4, ('crs_test', lab, 'P8', 16), **kw)   # the frozen runner (dxi.run_driven may be patched)

    def same(self, a, b):
        return all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)

    def test_run_driven_keep_is_intact(self):
        b = base(2); a = self.run_(b, 'x'); c = self.run_(crs.ColourCut(b, 'keep'), 'x')
        self.assertTrue(self.same(a, c)); self.assertIn('Sk', a); self.assertEqual(a['Sk'].shape[1:], (8, 5))
        d = self.run_(crs.ColourCut(b, 'rep'), 'x'); self.assertFalse(np.array_equal(a['m'], d['m']))

    def test_group_runner_with_cut(self):
        """install(cfg) routes dxi.run_driven to the N14b group runner; with a cut kernel it returns the frozen runner's
        arrays bit for bit plus SkG (40-record protocol so that every phase bin is filled)."""
        p = dict(name='P40', kind='periodic', T_mid=2.27, amp=0.25, period=40, n_periods=3, rec_every=1, burn=4, window_start=1)
        k = crs.ColourCut(base(1), 'rep'); a = crs_dxi.sgr._orig['run_driven']('emu', k, 16, p, 24, 4, ('crs_test', 'g', 'P40', 16))
        d = crs_dxi.install(dict(CFG, groups=dict(G=8))); self.assertIs(d.run_driven, crs_dxi.sgr.run_driven_g); self.assertIs(d.run_job, crs_dxi.sgr.run_job_checked); self.assertIs(d._fail, crs_dxi.sgr.fail_record)   # GPU fault policy hooks
        b = d.run_driven('emu', k, 16, p, 24, 4, ('crs_test', 'g', 'P40', 16)); self.assertTrue(self.same(a, {q: b[q] for q in a}))
        self.assertEqual(b['SkG'].shape[:2], (23, 8))

    def test_cut_run_resumes_exactly(self):
        """The intervened kernels are stateless: an interrupted, resumed, segmented run equals the unsegmented run."""
        for mode in ('rep', 'prev'):
            k = crs.ColourCut(base(3), mode); full = self.run_(k, mode, segmented=False); ck = SCR / f'ck_{mode}.pt'
            self.assertRaises(dxi.Interrupted, self.run_, k, mode, ckpt=ck, seg_max=3, stop_after=2)
            self.assertTrue(self.same(full, self.run_(k, mode, ckpt=ck, seg_max=3)), mode)


class Adapter(unittest.TestCase):
    def test_cfg_design(self):
        cells = crs_dxi.check_cfg(CFG); A = CFG['arms']; M = CFG['models']
        self.assertEqual(len(cells), sum(len(M[a['model']]['seeds']) for a in A.values()))
        self.assertEqual(M['AR4-RF5-retrain']['seeds'], [1, 2, 3, 4, 5, 6]); self.assertEqual(M['AR4-RF5-retrain']['key'], 'AR4-RF5-retrain')
        self.assertTrue(all(m['seeds'] == [1, 2, 3, 4, 5, 6] for m in M.values())); self.assertEqual(CFG['contrasts']['primary']['sensitivity_seeds'], [1, 2, 3])
        self.assertEqual(CFG['groups']['G'], 40); self.assertEqual(CFG['chains'] % (3 * 40), 0)
        self.assertEqual(len(A), 9); self.assertEqual(CFG['contrasts']['primary']['metric'], 'E_m2_phase'); self.assertEqual(CFG['contrasts']['primary']['num'], ['cut-rep', 'intact'])
        self.assertEqual(json.loads(json.dumps(crs_dxi.build(json.loads(json.dumps(CFG))))), CFG)                # build is idempotent on the shipped cfg
        for r, mc in CFG['kernels'].items():
            e = CFG['role_map'][r]; self.assertEqual(r, f"emu_s{100 * A[e['arm']]['code'] + e['seed']}"); self.assertEqual(mc.get('cut'), A[e['arm']].get('cut') or None)
        cn = json.loads(json.dumps(CFG)); cn['kernels']['emu_s101']['sha256'] = None; crs_dxi._K.clear()   # audit 12-05: the production cfg is pinned now
        self.assertRaisesRegex(RuntimeError, 'null', crs_dxi.kernel_of, cn, 'emu_s101'); crs_dxi._K.clear()   # an unpinned net is refused
        # adding the final model from N13 = one models entry + its arms; existing roles are unchanged
        c = json.loads(json.dumps(CFG)); c['models']['final'] = dict(key='AR4-RF7', struct=dict(ar=4, rf=7, hist=1), seeds=[1, 2, 3, 4, 5, 6], net=M['AR1-RF5']['net'])
        c['arms']['final-intact'] = dict(code=10, view='finalintact', model='final', cut=None); c['arms']['final-cut-rep'] = dict(code=11, view='finalcutrep', model='final', cut=dict(mode='rep', assign=[0, 1, 2, 3]))
        crs_dxi.build(c); crs_dxi.check_cfg(c); self.assertTrue(all(c['kernels'][r] == CFG['kernels'][r] for r in CFG['kernels']))
        self.assertEqual(c['kernels']['emu_s1103']['net'], '../drive_structure/OUT/pred/models/AR4-RF7_s3/net.pt'); self.assertEqual(c['kernels']['emu_s1103']['struct']['rf'], 7)
        bad = lambda f: (lambda c: (f(c), c)[1])(json.loads(json.dumps(CFG)))
        for edit, msg in ((lambda c: c['kernels']['emu_s201'].update(net='x'), 'differ from what'), (lambda c: c['arms']['cut-nn'].update(code=2), 'codes not unique'),
                          (lambda c: c['arms']['cut-nn'].update(view='cut-nn'), 'letters only'), (lambda c: c['arms']['cut-nn'].update(model='AR1-RF5'), 'ar-1'),
                          (lambda c: c['arms']['cut-nn']['cut'].update(assign=[1, 0, 0, 1]), 'not canonical'), (lambda c: c['arms'].pop('intact'), 'no intact arm'),
                          (lambda c: c['contrasts']['primary'].update(den=['AR1-RF7', 'intact']), 'unknown arm')):
            c = bad(edit); crs_dxi.build(c) if msg != 'differ from what' else None
            self.assertRaisesRegex(RuntimeError, msg, crs_dxi.check_cfg, c)

    def test_kernels_from_standins(self):
        c = smoke_crs.tiny_cfg(SCR / 'kn'); crs_dxi.check_cfg(c); crs_dxi._K.clear(); cells = {(e['arm'], e['seed']): r for r, e in c['role_map'].items()}
        k, sha = crs_dxi.kernel_of(c, cells[('intact', 1)]); self.assertIsInstance(k, FieldEmu); self.assertEqual(sha, c['kernels'][cells[('intact', 1)]]['sha256'])
        for arm, a in c['arms'].items():
            if a['model'] != 'AR4-RF5-retrain' or not a.get('cut'):
                continue
            cut, s2 = crs_dxi.kernel_of(c, cells[(arm, 1)]); self.assertIsInstance(cut, crs.ColourCut); self.assertEqual((cut.mode, cut.hist, s2), (a['cut']['mode'], 1, sha))
            self.assertEqual(cut.assign, None if a['cut']['mode'] == 'prev' else tuple(a['cut']['assign']))
            self.assertTrue(all(torch.equal(p, q) for p, q in zip(cut.base.parameters(), k.parameters())))         # same weights as the intact arm
        self.assertEqual({crs_dxi.kernel_of(c, cells[(a, 1)])[0].passes for a in ('cut-rep', 'cut-prev', 'cut-rows', 'cut-cols', 'cut-nn', 'cut-last')}, {10, 4, 6, 7})
        k9 = crs_dxi.kernel_of(c, cells[('AR1-RF9', 1)])[0]; self.assertEqual((k9.ar, sum(p.numel() for p in k9.emu.parameters())), (1, 116485))   # N13 bench n_params
        crs_dxi._K.clear()

    def test_fmodel_loader(self):
        c = smoke_crs.tiny_cfg(SCR / 'fm'); r = next(r for r, e in c['role_map'].items() if e['arm'] == 'AR1-RF5'); mc = c['kernels'][r]
        crs_dxi._K.clear(); k, sha = crs_dxi.kernel_of(c, r); self.assertEqual((k.ar, k.hist, sha), (1, 1, mc['sha256']))
        self.assertEqual(sum(p.numel() for p in k.emu.parameters()), 42629)                              # AR1-RF5 (N13 bench n_params)
        for over, msg in ((dict(contract_id='0' * 64), 'contract id'), (dict(ar=4), 'structure'), (dict(train_sizes=[16]), 'full recipe'), (dict(train_on_quench=False), 'full recipe'),
                          (dict(seed=9), 'seed'), (dict(net_sha256='0' * 64), 'net hash')):
            smoke_crs.fake_n13_net(Path(mc['net']).parent, mc['key'], mc['seed'], mc['struct'], c, over); crs_dxi._K.clear()
            self.assertRaisesRegex(RuntimeError, msg, crs_dxi.kernel_of, c, r)
        crs_dxi._K.clear()

    def test_lock_and_freeze(self):
        d = crs_dxi.install(); code = d.lock_code(CFG, str(HERE / 'cfg.json'))
        for f in ('crs.py', 'crs_dxi.py', 'crs_post.py'):   # PLAN.md: not released
            self.assertIn(str(HERE / f), code)
        self.assertIn(str(crs_dxi.SGR_PY), code); self.assertIn(str(crs_dxi.FMODEL_PY), code); self.assertTrue(any(x.endswith('AR4-RF5-retrain_s6/net.manifest.json') for x in code))
        self.assertTrue(any(x.endswith('AR1-RF9_s3/net.pt') for x in code))
        fl = crs_dxi.freeze_list(HERE / 'cfg.json'); self.assertTrue(set(map(str, map(Path.resolve, map(Path, code)))) <= set(fl))
        for f in ('tests_crs.py', 'smoke_crs.py', 'run_crs.sh', 'cfg.json'):
            self.assertIn(str(HERE / f), fl)
        self.assertIn(str(HERE.parent / 'why_spatial' / 'wsp.py'), fl)
        cn = json.loads(json.dumps(CFG)); cn['net_sha256'].pop('AR4-RF5-retrain_s1'); crs_dxi.build(cn); (SCR / 'cfg_null.json').write_text(json.dumps(cn))   # audit 12-05: production cfg is pinned now
        self.assertRaisesRegex(RuntimeError, 'null net hashes', crs_dxi.freeze_check, SCR / 'none.json', SCR / 'cfg_null.json')
        # a pinned copy of the cfg (stand-in nets) with production sizes: freeze -> check passes; one changed file -> refused
        c = smoke_crs.tiny_cfg(SCR / 'fz'); c.update(chains=1320, nboot=400); c['emu'] = dict(c['emu'], L=128); cp = SCR / 'fz' / 'cfg_pinned.json'; cp.write_text(json.dumps(dict(c, n13=dict(c['n13'], standin=True))))
        _m = SCR / ('std_' + cp.parent.name + '.json'); _m.write_text(json.dumps(dict(files={})))
        self.assertRaisesRegex(RuntimeError, 'standin', crs_dxi.freeze_check, _m, cp)   # stand-in nets are refused by the freeze
        c['n13'] = dict(c['n13'], standin=False, out=fake_n13_records(SCR / 'fz', c)); cp.write_text(json.dumps(c))
        man = SCR / 'fz' / 'FREEZE_MANIFEST.json'; crs_dxi.freeze(cp, man); self.assertGreater(crs_dxi.freeze_check(man, cp), 40)
        self.assertRaisesRegex(RuntimeError, 'exists', crs_dxi.freeze, cp, man)
        m = json.loads(man.read_text()); k0 = next(k for k in m['files'] if k.endswith('crs.py')); m2 = json.loads(json.dumps(m)); m2['files'][k0] = '0' * 64
        (SCR / 'fz' / 'bad1.json').write_text(json.dumps(m2)); self.assertWarnsRegex(UserWarning, 'differ', crs_dxi.freeze_check, SCR / 'fz' / 'bad1.json', cp)   # code pinning: warning only
        del m['files'][next(k for k in m['files'] if k.endswith('dxi.py') and 'driven_xi' in k)]
        (SCR / 'fz' / 'bad2.json').write_text(json.dumps(m)); self.assertWarnsRegex(UserWarning, 'not in the manifest', crs_dxi.freeze_check, SCR / 'fz' / 'bad2.json', cp)
        c['chains'] = 120; c['groups'] = dict(G=8); cp.write_text(json.dumps(c)); self.assertRaisesRegex(RuntimeError, 'production', crs_dxi.freeze_check, man, cp)
        c['chains'] = 12; cp.write_text(json.dumps(c)); self.assertRaisesRegex(RuntimeError, 'multiple of 3', crs_dxi.freeze_check, man, cp)

    @unittest.skipUnless((HERE / 'run_crs.sh').exists(), 'launch script not released')
    def test_launcher_refuses_without_freeze(self):
        self.assertFalse((HERE / 'FREEZE_MANIFEST.json').exists(), 'the study is not frozen yet: this test expects no manifest')
        r = subprocess.run(['bash', str(HERE / 'run_crs.sh'), '0'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1); self.assertIn('FREEZE_MANIFEST.json missing', r.stdout)
        txt = (HERE / 'run_crs.sh').read_text(); self.assertNotIn('kill', txt.replace('killed', '')); self.assertIsNone(re.search(r'(?<!crs_)dxi\.py +(plan|worker|driver|small|emu|lock|truth|score)', txt))

    def test_rng_labels_unique(self):
        """rng_root and boot_label of this study occur in no cfg of any other folder of studies."""
        mine = {CFG['rng_root'], CFG['boot_label']}; hits = []
        for f in HERE.parent.glob('*/cfg*.json'):
            if f.parent == HERE:
                continue
            try:
                c = json.loads(f.read_text())
            except Exception:
                continue
            if isinstance(c, dict) and ({c.get('rng_root'), c.get('boot_label')} & mine):
                hits.append(str(f))
        self.assertEqual(hits, [])
        self.assertEqual(len({(e['arm'], e['seed']) for e in CFG['role_map'].values()}), len(CFG['role_map']))   # one RNG stream (role) per cell


class Post(unittest.TestCase):
    def test_contrast_and_gap(self):
        rs = np.random.RandomState(0); nb = 200; val = {'intact': 0.05, 'cut-rep': 0.25, 'AR1-RF5': 0.45}; rep = {}
        for a, v in val.items():
            for s in (1, 2, 3):
                rep[(a, s)] = {'E_m2_phase': (v + 0.01 * s, v + 0.01 * s + 0.005 * rs.randn(nb)), 'scored': not (a == 'cut-rep' and s == 3)}
        c = crs_post.contrast(rep, 'cut-rep', 'intact', [1, 2, 3], 'E_m2_phase', dxi.ci)
        self.assertAlmostEqual(c['mean']['boot']['point'], 0.2); self.assertTrue(c['mean']['sign_consistent']); self.assertEqual(c['mean']['seed_t']['df'], 2)
        self.assertEqual(c['sensitivity_scored_only']['n_seeds'], 2)
        F = crs_post.gap_fraction(rep, ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci)
        self.assertAlmostEqual(F['point'], 0.5); self.assertTrue(F['gap_resolved']); self.assertTrue(F['ci95'][0] < 0.5 < F['ci95'][1])
        # seeds 4-6 exist for the cut and intact arms only: the numerator uses all six, the denominator its three
        for a, v in (('intact', 0.05), ('cut-rep', 0.35)):
            for s in (4, 5, 6):
                rep[(a, s)] = {'E_m2_phase': (v, v + 0.005 * rs.randn(nb)), 'scored': True}
        F = crs_post.gap_fraction(rep, ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci)
        self.assertEqual((F['seeds_num'], F['seeds_den']), ([1, 2, 3, 4, 5, 6], [1, 2, 3])); self.assertAlmostEqual(F['point'], 0.25 / 0.4)
        Fs = crs_post.gap_fraction(rep, ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci, [1, 2]); self.assertEqual(Fs['common_seeds']['seeds_num'], [1, 2])
        self.assertEqual(Fs['steady_state']['seeds_num'], [1, 2, 4, 5, 6])          # cut-rep seed 3 not scored -> excluded from the eligible version
        self.assertAlmostEqual(F['common_seeds']['point'], 0.5); self.assertEqual(len(F['common_seeds']['per_seed']), 3)
        self.assertEqual(crs_post.seeds_with(rep, ['AR1-RF5', 'cut-rep']), [1, 2, 3])
        for s in (1, 2, 3):   # no AR1 - AR4 gap: F is flagged as not interpretable
            rep[('AR1-RF5', s)] = {'E_m2_phase': (0.05 + 0.01 * s, 0.05 + 0.01 * s + 0.005 * rs.randn(nb)), 'scored': True}
        self.assertFalse(crs_post.gap_fraction(rep, ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci)['gap_resolved'])
        # M4: a large training-seed spread widens the seed-level interval, not the conditional one
        rep2 = {}
        for (a_, s), v in rep.items():
            rep2[(a_, s)] = dict(v)
        for s, off in zip((1, 2, 3, 4, 5, 6), (-0.3, 0.3, -0.2, 0.2, -0.1, 0.1)):
            v = rep2[('cut-rep', s)]['E_m2_phase']; rep2[('cut-rep', s)]['E_m2_phase'] = (v[0] + off, v[1] + off)
        for s in (1, 2, 3, 4, 5, 6):   # matched seed set (the seed-level interval needs it)
            rep2[('AR1-RF5', s)] = {'E_m2_phase': (0.45, 0.45 + 0.005 * rs.randn(nb)), 'scored': True}
        F2 = crs_post.gap_fraction(rep2, ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci)
        wc = F2['ci95'][1] - F2['ci95'][0]; ws = F2['seed_level']['ci95'][1] - F2['seed_level']['ci95'][0]; self.assertGreater(ws, 3 * wc)
        self.assertEqual(F2['interval'], 'conditional on the trained nets (chain sampling only)'); self.assertTrue(F2['gap_resolved'])
        t = crs_post.t_interval([1., 2., 3.]); self.assertAlmostEqual(t['ci95'][1] - t['mean'], 4.302653 * (1 / np.sqrt(3)), 5)

    def test_seed_level_keeps_shared_reference(self):
        """Audit r2-B R2B-E3-B01 regressions (both fail on the r3 code): (1) identical numerator and denominator -> the
        seed-level ratio interval is exactly [1, 1] (old: [0.57, 1.81]); (2) no seed effect, every seed sharing the same
        reference noise (sd 0.19 per replicate column) -> the denominator interval does not shrink with the number of
        seeds (half-width >= 1.96 x 0.19; old: about 0.18); (3) unequal seed sets -> no seed-level interval."""
        rs = np.random.RandomState(1); nb = 400; shared = 0.19 * rs.randn(nb); rep = {}
        for s in range(1, 7):
            for a_, v in (('intact', 0.1), ('cut-rep', 1.1), ('AR1-RF5', 2.1)):
                rep[(a_, s)] = {'E_m2_phase': (v, v + shared + 1e-4 * rs.randn(nb)), 'scored': True}
        F = crs_post.gap_fraction(rep, ['cut-rep', 'intact'], ['cut-rep', 'intact'], 'E_m2_phase', dxi.ci)
        self.assertAlmostEqual(F['seed_level']['ci95'][0], 1.0, 6); self.assertAlmostEqual(F['seed_level']['ci95'][1], 1.0, 6)
        rep2 = {k: dict(v) for k, v in rep.items()}
        for s in range(1, 7):   # the shared noise sits in the AR1 arm only (the intact arm is common to both contrasts)
            rep2[('intact', s)] = {'E_m2_phase': (0.1, 0.1 + 1e-4 * rs.randn(nb)), 'scored': True}
            rep2[('AR1-RF5', s)] = {'E_m2_phase': (2.1, 2.1 + shared + 1e-4 * rs.randn(nb)), 'scored': True}
        F2 = crs_post.gap_fraction(rep2, ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci); d = F2['seed_level']['denominator_ci95']
        self.assertGreaterEqual((d[1] - d[0]) / 2, 1.96 * 0.19 * 0.98)
        del rep2[('AR1-RF5', 6)]
        self.assertIsNone(crs_post.gap_fraction(rep2, ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci)['seed_level'])
        # narrow re-audit D: this checks the stored Gaussian POSITIVE-CONTROL artifact only (not a universal pass condition):
        # it must have been produced by the current estimator and simulation code, and the stress rows must be recorded
        import crs_fcov
        if not (HERE / 'crs_fcov.json').exists():
            self.skipTest('validation output crs_fcov.json not released (python -B crs_fcov.py writes it); the checks above passed')
        cov = json.loads((HERE / 'crs_fcov.json').read_text())
        if cov['meta']['source_sha256'] != crs_fcov.sources():   # code pinning: warning only
            warnings.warn('crs_fcov.json was produced by different estimator / simulation code')
        pc = [v for v in cov['scenarios'].values() if v['positive_control']]; self.assertEqual(len(pc), 6)
        self.assertTrue(all(v['coverage_full_set'] >= 0.94 for v in pc)); self.assertTrue(all(v['estimand'] == crs_post.ESTIMAND_F for v in cov['scenarios'].values()))
        self.assertTrue({'rho09_rare_cut_mode_three', 'rho09_rare_cut_mode_six', 'rho09_near_zero_denominator_six'} <= set(cov['scenarios']))

    def test_reaudit_A_schema_and_status(self):
        """Narrow re-audit A and E (fail on the previous code): the seed-level result names its method as a nominal 95%
        approximation (no 'calibrated' / 'conservative'), carries estimand, interval_scope, selection_adjusted False, a
        reason when unbounded and the PSD-projection diagnostic; F carries seed_interval_status; the report note exists."""
        rs = np.random.RandomState(2); nb = 300; rep = {}
        for s in range(1, 7):
            for a_, v in (('intact', 0.1), ('cut-rep', 0.3 + 0.02 * rs.randn()), ('AR1-RF5', 0.6 + 0.02 * rs.randn())):
                rep[(a_, s)] = {'E_m2_phase': (v, v + 0.01 * rs.randn(nb)), 'scored': True}
        F = crs_post.gap_fraction(rep, ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci); sl = F['seed_level']
        self.assertEqual(sl['method'], 'paired moment covariance + bounded Fieller (nominal 95%, approximate)'); self.assertNotIn('conservative', sl['method'])
        self.assertEqual((sl['estimand'], sl['selection_adjusted'], sl['reason']), (crs_post.ESTIMAND_F, False, None))
        self.assertIn('training-seed population', sl['interval_scope']); self.assertIn('clipped', sl['psd_projection']); self.assertEqual(F['seed_interval_status'], 'evaluated')
        for s in range(1, 7):   # zero denominator -> unbounded with a reason
            rep[('AR1-RF5', s)] = {'E_m2_phase': (0.1 + 0.001 * rs.randn(), 0.1 + 0.01 * rs.randn(nb)), 'scored': True}
        sl = crs_post.gap_fraction(rep, ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci)['seed_level']; self.assertFalse(sl['bounded']); self.assertIsNotNone(sl['reason'])
        self.assertEqual([crs_post.seed_interval_status(a, b) for a, b in (([1, 2], [1, 3]), ([1], [1]), ([1, 2], [1, 2]))], ['unequal_seed_sets', 'insufficient_seeds', 'evaluated'])
        self.assertIn('not a guarantee of 95% coverage conditional on passing that gate', crs_post.REPORT_NOTE)

    def test_M07_report_undefined_ratio(self):
        """M07 (audit 2026-12-01): an exactly-0 denominator gives point None (undefined / unresolved, with its reason) and the
        JSON and Markdown report both complete; a tiny denominator, a sign-crossing (unbounded) Fieller set and a normal
        finite ratio also report. No 0 / epsilon substitution."""
        def rep_of(den_off, noise, seed):
            rs = np.random.RandomState(seed); nb = 200; rep = {}
            for s in range(1, 4):
                base = 0.1 + 0.01 * s; iv = 0.003 * rs.randn(nb)
                rep[('intact', s)] = {'E_m2_phase': (base, base + iv), 'scored': True}
                rep[('cut-rep', s)] = {'E_m2_phase': (base + 0.2, base + 0.2 + iv + 0.003 * rs.randn(nb)), 'scored': True}
                d = den_off[s - 1]
                rep[('AR1-RF5', s)] = {'E_m2_phase': (base + d, base + d + iv + noise * rs.randn(nb)), 'scored': True}
            return rep

        def res_of(F):
            pr = dict(name='F_cut', num=['cut-rep', 'intact'], den=['AR1-RF5', 'intact'], metric='E_m2_phase', text='t')
            blk = dict(truth_stationary=True, units={}, contrasts={}, primary=dict(name='F_cut', metric='E_m2_phase', **F),
                       gap_fraction={'F_cut': {'E_m2_phase': F}})
            return dict(metric_note='m', primary=pr, P={'200': blk})
        cases = dict(exact_zero=([0., 0., 0.], 0.003), tiny=([1e-12, 1e-12, 1e-12], 0.003),
                     sign_crossing=([0.03, -0.02, 0.0], 0.003), normal=([0.4, 0.4, 0.4], 0.003))
        out = {}
        for i, (k, (off, nz)) in enumerate(cases.items()):
            F = crs_post.gap_fraction(rep_of(off, nz, 10 + i), ['cut-rep', 'intact'], ['AR1-RF5', 'intact'], 'E_m2_phase', dxi.ci, [1, 2, 3])
            js = json.loads(json.dumps(res_of(F), default=crs_post._f)); md = crs_post.report(res_of(F))
            self.assertIn('PRIMARY F_cut', md); out[k] = (F, js, md)
        F, js, md = out['exact_zero']
        self.assertIsNone(F['point']); self.assertIsNone(js['P']['200']['primary']['point'])
        self.assertEqual(F['point_reason'], 'denominator seed-mean difference exactly 0')
        self.assertIn('PRIMARY F_cut (E_m2_phase): undefined / unresolved (denominator seed-mean difference exactly 0)', md)
        self.assertFalse(F['gap_resolved']); self.assertEqual(F['denominator']['point'], 0.0)
        F, js, md = out['tiny']
        self.assertIsNotNone(F['point']); self.assertGreater(abs(F['point']), 1e9); self.assertFalse(F['gap_resolved'])
        F, js, md = out['sign_crossing']
        self.assertFalse(F['seed_level']['bounded']); self.assertIsNone(F['seed_level']['ci95']); self.assertFalse(F['gap_resolved'])
        self.assertIn('seed-level interval: unresolved (evaluated, ', md)
        F, js, md = out['normal']
        self.assertAlmostEqual(F['point'], 0.5, 6); self.assertIsNone(F['point_reason']); self.assertTrue(F['seed_level']['bounded'])
        self.assertIn('PRIMARY F_cut (E_m2_phase): +0.50; seed-level nominal 95% [', md)

    def test_reaudit_B_gate_aggregation(self):
        """Narrow re-audit B (the previous crs_fcov dropped unbounded replicates and ignored the sign gate): full-set
        membership is evaluated for every replicate, the actual gate includes the seed-sign condition."""
        import crs_fcov
        rs = np.random.RandomState(5); n = 6; nb = 200
        mk = lambda v, sd: (v + sd * rs.randn(n), (v + sd * rs.randn(n))[None] + 0.01 * rs.randn(nb, n))
        pi, bi = mk(0.1, 0.0); pc, bc = mk(0.3, 0.02); pa, ba = mk(0.1, 0.05)      # denominator around 0 with mixed signs
        r = crs_fcov.evaluate_rep(dict(intact=pi, cut=pc, ar1=pa), dict(intact=bi, cut=bc, ar1=ba), 5.0)
        self.assertFalse(r['resolved']); self.assertIn('full_hit', r); self.assertFalse(r['resolved_hit'])
        pa2 = 0.6 + 0.0 * rs.randn(n); pa2[0] = 0.05                                   # bounded, but one seed's denominator < 0
        r2 = crs_fcov.evaluate_rep(dict(intact=pi, cut=pc, ar1=pa2), dict(intact=bi, cut=bc, ar1=pa2[None] + 0.01 * rs.randn(nb, n)), 0.4)
        self.assertFalse(r2['resolved'])

    def test_reaudit_C_D_targets_and_phase_noise(self):
        """Narrow re-audit C and D: two named targets (finite-budget = the estimand; latent differs when noise is present
        and coincides without it; analytic folded-normal values agree with Monte Carlo); phase_noise keeps the marginal
        variance and has the requested phase correlation."""
        import crs_fcov
        sc = crs_fcov.SCEN['large_truth_noise']; Ff, Fl = crs_fcov.true_F_finite_budget(sc), crs_fcov.true_F_latent(sc)
        self.assertGreater(abs(Ff - Fl), 0.03); z = dict(sc, s_chain=0., s_truth=0.); self.assertAlmostEqual(crs_fcov.true_F_finite_budget(z), crs_fcov.true_F_latent(z))
        rs = np.random.RandomState(0); m = 400000; mi, mc, ma = sc['mu']; nv = np.sqrt(sc['s_chain'] ** 2 + sc['s_truth'] ** 2)
        xi = np.abs(mi + np.sqrt(sc['s_net'] ** 2 + nv ** 2) * rs.randn(m)).mean(); xc = np.abs(mc + np.sqrt(sc['s_net'] ** 2 + sc['s_cut'] ** 2 + nv ** 2) * rs.randn(m)).mean()
        xa = np.abs(ma + np.sqrt(sc['s_net'] ** 2 + nv ** 2) * rs.randn(m)).mean(); self.assertAlmostEqual((xc - xi) / (xa - xi), Ff, 2)
        x = crs_fcov.phase_noise(np.random.RandomState(1), (20000,), 0.9); self.assertAlmostEqual(x.var(), 1.0, 1); self.assertAlmostEqual(np.corrcoef(x[:, 0], x[:, 1])[0, 1], 0.9, 1)
        self.assertEqual(crs_fcov.ESTIMAND, crs_post.ESTIMAND_F)

    def test_short_quants_exact(self):
        """g(d) from the recorded spectrum (dxi.SkMeter) equals the direct real-space estimate; image counts; parity."""
        l = 16; B = 30; g = gen('crs_sq'); y = roll(base(1), kernel_init_eq(B, l, g), torch.full((B,), 2.3, device=DEV), g, 5)[-1]
        _, sk, _ = dxi.SkMeter(2 * l, B)(y); disp = CFG['short_range']['displacements']
        q = crs_post.short_quants(sk.double().cpu().numpy()[None], l, disp); yn = y.double().cpu().numpy(); m2 = (yn.mean((1, 2)) ** 2).mean(); c0 = (yn ** 2).mean()
        for k, (a, b) in disp.items():
            sh = {(sx * u, sy * v) for u, v in ((a, b), (b, a)) for sx in (1, -1) for sy in (1, -1)}
            direct = np.mean([(yn * np.roll(yn, s, (1, 2))).mean() for s in sh])
            self.assertAlmostEqual(float(q[k][0]), (direct - m2) / (c0 - m2), 5, k)
            self.assertEqual(len(crs_post.images(a, b, l)), {(1, 0): 4, (1, 1): 4, (2, 0): 4, (2, 1): 8, (2, 2): 4}[(a, b)])
            lab = (torch.arange(l)[:, None] % 2) * 2 + torch.arange(l)[None] % 2     # colours: same colour iff both components even
            self.assertEqual(bool((lab == torch.roll(lab, (a, b), (0, 1))).all()), k in CFG['short_range']['same_colour'], k)
        self.assertEqual(sorted(CFG['short_range']['cross_colour'] + CFG['short_range']['same_colour']), sorted(disp))
        # group terms: mean_g A / mean_g B over 4 groups of the same chains = g(d) of the pooled spectrum
        G = 3; P = np.abs(np.fft.fft2(yn)) ** 2 / l ** 2; H = P[:, :, :l // 2 + 1]; gid = (np.arange(B) // 3) % G
        SkG = np.stack([H[gid == g_].mean(0) for g_ in range(G)])[None]; T = crs_post.group_terms(SkG, l, disp, ['window'], ['window'])['window']
        for k in disp:
            self.assertAlmostEqual(T[k].mean() / T['B'].mean(), float(crs_post.short_quants(SkG.mean(1), l, disp)[k][0]), 10)

    def test_group_estimator_importable(self):
        SP = crs_post._sgr_post(); self.assertTrue(callable(SP.welch_loglin) and callable(SP.analyse))

    def test_view_names_parse_in_wsp(self):
        wsp = crs_post._wsp()
        for a in CFG['arms'].values():
            nm = wsp.parse_name(f"{a['view']}_s2_P200_L128.npz"); self.assertEqual((nm['family'], nm['seed'], nm['P'], nm['L']), (a['view'], 2, 200, 128))
        self.assertIsNone(wsp.parse_name('AR1-RF5_s1_P200_L128.npz'))   # why the view is needed


# ------------------------------------------------------------------------------------------------ Audit final audit 12-05: card pinning
def _render_worker(launcher, root, busy_rc=0):
    """The worker.sh that LAUNCHER writes (its heredoc, expanded by bash with stand-in paths), plus a fake nvidia-smi
    and a fake python that log their calls. Fake nvidia-smi = nodeA with the dead GPU 3: `-i 3` and `-i <UUID>` fail
    with rc 255 (as on nodeA); `-i N --query-gpu=uuid` prints GPU-fake-N; no compute processes. busy_rc != 0 (Audit
    re-audit 12-05 R04): the busy query `--query-compute-apps` prints nothing and exits busy_rc (and writes OUT/STOP so the
    loop ends). The fake python also logs H2H_DEVICE; the returned env carries an inherited H2H_DEVICE=cpu (R02)."""
    root = Path(root); (root / 'bin').mkdir(parents=True, exist_ok=True); (root / 'OUT' / 'logs').mkdir(parents=True, exist_ok=True)
    txt = Path(launcher).read_text().splitlines(); a = next(i for i, l in enumerate(txt) if l.startswith('cat > "$OUT/logs/worker.sh" <<WRK'))
    b = next(i for i in range(a + 1, len(txt)) if txt[i] == 'WRK'); heredoc = '\n'.join(txt[a:b + 1])
    nv = root / 'bin' / 'nvidia-smi'
    nv.write_text(f"""#!/usr/bin/env bash
echo "$*" >> {root}/nvsmi.log
case " $* " in *" -i GPU-"*) echo "No devices were found" >&2; exit 255;; esac
case " $* " in *" -i 3 "*) echo "Unable to determine the device handle for GPU0000:1E:00.0: Unknown Error" >&2; touch {root}/OUT/STOP; exit 255;; esac
BUSY_RC={busy_rc}; case " $* " in *"--query-compute-apps"*) [ "$BUSY_RC" -ne 0 ] && {{ touch {root}/OUT/STOP; exit "$BUSY_RC"; }};; esac
case " $* " in *"--query-gpu=uuid"*) i=$(echo "$*" | sed -E 's/.*-i ([0-9]+).*/\\1/'); echo "GPU-fake-$i"; exit 0;; esac
exit 0
""")
    py = root / 'bin' / 'fakepy'; py.write_text(f'#!/usr/bin/env bash\necho "CVD=$CUDA_VISIBLE_DEVICES ARGS=$* DEV=${{H2H_DEVICE-unset}}" >> {root}/py.log\nexit 0\n')
    nv.chmod(0o755); py.chmod(0o755)
    head = f'set -e; HERE={root}; PY={py}; SGR={root}/sgr.py; CFG={root}/cfg.json; OUT={root}/OUT; WAIT_S=0\n'
    subprocess.run(['bash', '-c', head + heredoc], check=True)
    return root / 'OUT' / 'logs' / 'worker.sh', dict(os.environ, PATH=f"{root / 'bin'}:{os.environ['PATH']}", H2H_DEVICE='cpu')


def check_launcher_card_pinning(tc, launcher, worker_args, root):
    """Worker of nvidia-smi index 4 runs with CUDA_VISIBLE_DEVICES = that card's UUID (not an index, so the shifted CUDA
    enumeration on nodeA cannot move it to another card); the busy check queries nvidia-smi by INDEX; nvidia-smi is
    never called with -i <UUID>; the dead card (index 3, no UUID) never starts a worker."""
    w, env = _render_worker(launcher, Path(root) / 'g4'); subprocess.run(['bash', str(w), '4'], env=env, check=True, timeout=60)
    r = Path(root) / 'g4'; py = (r / 'py.log').read_text().splitlines(); nv = (r / 'nvsmi.log').read_text().splitlines()
    tc.assertIn(f'CVD=GPU-fake-4 ARGS=-B {worker_args}', [l.split(' --cfg')[0] for l in py])
    tc.assertTrue(any(l.startswith('-i 4 --query-compute-apps') for l in nv), nv); tc.assertFalse(any('-i GPU-' in l for l in nv), nv)
    tc.assertTrue(any('quarantine' in l and '--gpu 4 --uuid GPU-fake-4' in l for l in py), py)
    # R02 (Audit re-audit 12-05): the GPU worker gets H2H_DEVICE=cuda although the caller exported H2H_DEVICE=cpu;
    # the CPU-side quarantine check is not forced onto CUDA
    tc.assertTrue(all(l.endswith(' DEV=cuda') for l in py if f'ARGS=-B {worker_args}' in l) and any(f'ARGS=-B {worker_args}' in l for l in py), py)
    tc.assertTrue(all(l.endswith(' DEV=cpu') for l in py if 'quarantine' in l), py)
    w, env = _render_worker(launcher, Path(root) / 'g3'); subprocess.run(['bash', str(w), '3'], env=env, check=True, timeout=60)
    r = Path(root) / 'g3'; py = (r / 'py.log').read_text() if (r / 'py.log').exists() else ''
    tc.assertNotIn('worker', py); tc.assertIn('GPU 3: no UUID', (r / 'OUT' / 'logs' / 'worker_' f'{os.uname().nodename}_g3.log').read_text())


def check_launcher_busy_query_failure(tc, launcher, worker_args, root):
    """Audit re-audit 12-05 R04 counterexample: the busy query `nvidia-smi -i 4 --query-compute-apps` exits 255 with EMPTY
    stdout. Before the fix `if nvidia-smi ... | grep -q .` read that as an idle card and started the worker; now the
    failed query counts as busy: no worker starts, the log says so."""
    w, env = _render_worker(launcher, Path(root) / 'g4rc', busy_rc=255); subprocess.run(['bash', str(w), '4'], env=env, check=True, timeout=60)
    r = Path(root) / 'g4rc'; py = (r / 'py.log').read_text() if (r / 'py.log').exists() else ''
    tc.assertNotIn(worker_args, py)
    tc.assertTrue(any(l.startswith('-i 4 --query-compute-apps') for l in (r / 'nvsmi.log').read_text().splitlines()))
    tc.assertIn('GPU 4 busy query failed (rc 255)', (r / 'OUT' / 'logs' / f'worker_{os.uname().nodename}_g4.log').read_text())


FORCED_CUDA = r'''
import json, sys, tempfile
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
import crs_dxi as A
dxi = A.dxi
assert dxi.DEV == 'cuda', dxi.DEV
o = Path(tempfile.mkdtemp(dir=sys.argv[2])); claims = []
js = [dict(id='j1', stage='emu', blocks=1, chains=1, L=8, family='emu', file='pred/j1.npz')]
kw = dict(dropped=lambda *a: [], jobs=lambda *a: js, is_done=lambda o, j: False, exhausted=lambda *a: False, failed_cards=lambda *a: set(),
          fatal=lambda *a: False, claim=lambda *a: claims.append(a[1]['id']) or None)
with patch.multiple(dxi, **kw):
    rc = dxi.worker(dict(jobs=dict(stale_s=1, heartbeat_s=60, poll_s=0, min_free_gb=0)), o, ['emu'], wait=False)
print(json.dumps(dict(rc=rc, claims=claims)))
'''


def check_forced_cuda_without_card(tc, root):
    """Audit re-audit 12-05 R02: with H2H_DEVICE=cuda (as the launcher now sets it) and NO usable CUDA device the worker
    does not fall back to the CPU: the frozen dxi.gpu_preflight raises CardUnusable before any claim -> rc 3 (the
    launcher's 'card unusable: wait' path), no job claimed."""
    Path(root).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, '-B', '-c', FORCED_CUDA, str(HERE), str(root)], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cuda'), cwd=str(HERE))
    tc.assertEqual(r.returncode, 0, r.stderr[-2000:]); res = json.loads(r.stdout.strip().splitlines()[-1])
    tc.assertEqual(res, dict(rc=3, claims=[]), r.stdout + r.stderr[-500:]); tc.assertIn('CUDA preflight failed', r.stdout + r.stderr)


# ------------------------------------------------------------------------------------------------ nodeC production device (user decision 2026-12-05)
def check_launcher_host_guard(tc, launcher, root):
    """Host / card / mirror guard of the launcher (production device = nodeC GPUs 4-7, repository mirror /home/user/mirror).
    The launcher text is copied into a stand-in repository root/p3/studies/<study>/ with a fake python (the freeze check
    and plan answer 0), a dummy FREEZE_MANIFEST.json, and fake hostname / tmux first in PATH. Refused (exit 1, the reason in
    stdout): nodeA and nodeB; nodeC with a GPU outside 4-7 (3, 0); nodeC + GPUs 4-7 from a copy that is not
    /home/user/mirror (the repository root is derived from the script's own location; no NAS path in the launcher). The
    freeze check still runs first; nothing is started (no tmux call, no plan, no OUT)."""
    launcher = Path(launcher); root = Path(root)
    d = root / 'p3' / 'studies' / launcher.parent.name; d.mkdir(parents=True, exist_ok=True); b = root / 'bin'; b.mkdir(exist_ok=True)
    txt = launcher.read_text(); tc.assertNotIn('/nas', txt); tc.assertIn('SGR=$P3/studies/spatial_groups/sgr.py', txt)
    txt = re.sub(r'^PY=.*$', f'PY={b}/fakepy', txt, count=1, flags=re.M)
    (d / launcher.name).write_text(txt); (d / 'FREEZE_MANIFEST.json').write_text('{}')
    (b / 'fakepy').write_text(f'#!/usr/bin/env bash\necho "py $*" >> {root}/calls.log\nexit 0\n')
    (b / 'hostname').write_text('#!/usr/bin/env bash\necho "$FAKE_HOST"\n')
    (b / 'tmux').write_text(f'#!/usr/bin/env bash\necho "tmux $*" >> {root}/calls.log\nexit 1\n')
    for f in ('fakepy', 'hostname', 'tmux'):
        (b / f).chmod(0o755)
    cases = (('nodeA', '4 5 6 7', 'refusing: run on nodeC'), ('nodeB', '0 1', 'refusing: run on nodeC'),
             ('nodeC', '3 4', 'GPUs 4-7 only (got 3)'), ('nodeC', '4 0', 'GPUs 4-7 only (got 0)'),
             ('nodeC', '4 5 6 7', f'mirror /home/user/mirror (this copy: {(root / "p3").resolve()})'))
    for host, gpus, msg in cases:
        r = subprocess.run(['bash', str(d / launcher.name), gpus], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", FAKE_HOST=host))
        tc.assertEqual(r.returncode, 1, (host, gpus, r.stdout, r.stderr)); tc.assertIn(msg, r.stdout, (host, gpus, r.stdout))
    calls = (root / 'calls.log').read_text()
    tc.assertEqual(calls.count('freeze_check'), len(cases)); tc.assertNotIn('tmux', calls); tc.assertNotIn(' plan ', calls); tc.assertFalse((d / 'OUT').exists())


class CardPinning(unittest.TestCase):
    @unittest.skipUnless((HERE / 'run_crs.sh').exists(), 'cluster operations code not released')
    def test_launcher_pins_by_uuid(self):
        check_launcher_card_pinning(self, HERE / LAUNCHER, WORKER_ARGS, SCR / 'cardpin')

    @unittest.skipUnless((HERE / 'run_crs.sh').exists(), 'cluster operations code not released')
    def test_busy_query_failure_is_not_idle(self):   # Audit re-audit 12-05 R04
        check_launcher_busy_query_failure(self, HERE / LAUNCHER, WORKER_ARGS, SCR / 'cardpin_busyrc')

    def test_forced_cuda_without_card_is_card_unusable(self):   # Audit re-audit 12-05 R02
        check_forced_cuda_without_card(self, SCR / 'forced_cuda')

    @unittest.skipUnless((HERE / 'run_crs.sh').exists(), 'cluster operations code not released')
    def test_launcher_nodeC_guard(self):   # user decision 2026-12-05: production on nodeC GPUs 4-7, mirror /home/user/mirror
        check_launcher_host_guard(self, HERE / LAUNCHER, SCR / 'hostguard')


LAUNCHER, WORKER_ARGS = 'run_crs.sh', 'crs_dxi.py worker'

if __name__ == '__main__':
    print('device', DEV, 'scratch', SCR, flush=True)
    unittest.main(verbosity=2)
