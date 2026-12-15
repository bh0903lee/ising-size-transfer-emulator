"""Tests for N13 drive_structure (dstr.py). Frozen inputs (studies/headtohead/MAIN_OUT, driven_xi, factorial) are only read.

  CPU:   CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu python -B tests_dstr.py            (recipe, structures, init, runner, jobs, seeds,
                                                                                   extension trigger, selection scores, ranking,
                                                                                   internal rule, launcher / freeze list / card guard)
  GPU:   CUDA_VISIBLE_DEVICES=<g> python -B tests_dstr.py                        (needs the contract training arrays, not released:
                                                                                   + contract-data training trajectory identity,
                                                                                   chain split, cached selection, rollout-val score,
                                                                                   criterion floor, score helpers)
  LONG:  DSTR_LONG=1 (with DSTR_GPU=1)                                            (+ full retrain of the I5 candidate lr 2e-3 / 4000
                                                                                   iterations, model seed 1, against the I5 cache)
  TINY:  DSTR_TINY=1 (CPU is enough)                                               (+ end-to-end pipeline on tiny synthetic contracts,
                                                                                   incl. the confirmation stage)
Scratch output goes to $DSTR_SCRATCH (default /tmp/dstr_tests_<pid>).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # deterministic cuBLAS (test_short_training_trajectory_identical)
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dstr  # noqa: E402
import dxi  # noqa: E402
from h2hlib.kernels import FieldEmu, new_p2_emu, chain_split, train_kernel, select_and_train, rollout_val_score  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402
import h2h  # noqa: E402

CFG = json.loads((HERE / 'cfg.json').read_text())
I5 = HERE.parent / 'headtohead' / 'MAIN_OUT' / 's0'
GPU = os.environ.get('DSTR_GPU') == '1'
LONG = os.environ.get('DSTR_LONG') == '1'
SCR = Path(os.environ.get('DSTR_SCRATCH') or tempfile.mkdtemp(prefix='dstr_tests_'))
RAW = any(dstr.resolve(CFG['contract']).glob('*.pt'))   # contract training chains (raw arrays) present
RAW_WHY = 'raw arrays not released (contract training chains, I5 candidate caches)'
CUDA = torch.cuda.is_available() or GPU
P2MAP = {'F3': 'AR1-RF3', 'F5': 'AR1-RF5', 'C4': 'AR4-RF3', 'C4r5': 'AR4-RF5', 'C4r5h2': 'AR4-RF5-H2', 'F3h2': 'AR1-RF3-H2', 'C4h2': 'AR4-RF3-H2'}
_DATA = {}


def data():
    if 'd' not in _DATA:
        C = dstr.contract_of(CFG); t = CFG['train']; _DATA['d'] = C.training_data(t['train_sizes'], quench=t['train_on_quench'])
    return _DATA['d']


class Recipe(unittest.TestCase):
    def test_recipe_identical_to_i5(self):
        dstr.recipe_check(CFG)
        eff = json.loads((I5 / 'cfg_effective.json').read_text())['methods']
        for s in (1, 2, 3):
            m = eff[f'emu_s{s}']
            self.assertEqual((m['type'], m['variant'], m['seed']), ('p2', 'C4r5', s))
            for k in ('train_sizes', 'train_on_quench', 'quench_fraction', 'selection'):
                self.assertEqual(CFG['train'][k], m[k], k)

    def test_recipe_check_refuses_changes(self):
        bad = json.loads(json.dumps(CFG)); bad['train']['selection']['lr'] = [0.001]
        self.assertRaises(RuntimeError, dstr.recipe_check, bad)
        bad = json.loads(json.dumps(CFG)); bad['train']['quench_fraction'] = 0.5
        self.assertRaises(RuntimeError, dstr.recipe_check, bad)

    def test_existing_nets_are_the_i5_and_n8_nets(self):
        prot = json.loads((HERE.parent / 'protocol' / 'MAIN_OUT' / 'cfg_effective.json').read_text())
        n12 = json.loads((HERE.parent / 'driven_short_long' / 'cfg_c0.json').read_text())
        for s, nc in CFG['existing']['AR4-RF5']['nets'].items():
            p = dstr.resolve(nc['net']); man = json.loads(p.with_name(p.stem + '.manifest.json').read_text())
            self.assertEqual(dstr.lock.sha256(p), nc['sha256']); self.assertEqual(man['net_sha256'], nc['sha256'])
            self.assertEqual(n12['kernels'][f'emu_s{s}']['sha256'], nc['sha256'])
            self.assertIn(nc['sha256'], json.dumps(prot))
            self.assertEqual(man['contract_id'], CFG['contract_id'])

    def test_structures(self):
        self.assertEqual(len(CFG['structures']), 10)
        for n, s in CFG['structures'].items():
            self.assertEqual(dstr.struct_of(n), s); self.assertEqual(dstr.struct_name(**s), n)
        self.assertRaises(ValueError, dstr.struct_of, 'AR4-RF5-H1')
        new = [m for m in dstr.models(CFG) if not m[3]]
        self.assertEqual(len(new), 102); self.assertEqual(len(dstr.models(CFG)), 105)   # 54 structure models (6 seeds each, M1) + 3 E10 + 6 retrain + 3 E6 + 36 matched controls; + 3 reused
        self.assertEqual((dstr.train_sizes_of(CFG, 'AR4-RF5-retrain'), dstr.train_on_quench_of(CFG, 'AR4-RF5-retrain')), ([16, 24], True))
        self.assertEqual((dstr.train_sizes_of(CFG, 'AR4-RF5-noq'), dstr.train_on_quench_of(CFG, 'AR4-RF5-noq')), ([16, 24], False))
        # the retrain control has exactly the I5 recipe hash of AR4-RF5; the E6 / E10 arms differ
        self.assertEqual(dstr.recipe_sha(CFG, 'AR4-RF5-retrain'), dstr.recipe_sha(CFG, 'AR4-RF5'))
        self.assertNotEqual(dstr.recipe_sha(CFG, 'AR4-RF5-noq'), dstr.recipe_sha(CFG, 'AR4-RF5'))
        # every structure contrast uses the retrain control in the AR4-RF5 cell; the reused nets only in the *_reused family
        for fam in ('primary', 'secondary', 'e10', 'e6'):
            for n, c in CFG['contrasts'][fam].items():
                self.assertNotIn('AR4-RF5', c['terms'], n) if not n.endswith('_reused') else None
        self.assertIn('AR4-RF5-retrain', CFG['contrasts']['primary']['D_int']['terms'])
        self.assertIn('AR4-RF5', CFG['contrasts']['reused']['D_int_reused']['terms'])
        self.assertEqual(dstr.spec(CFG, 'AR4-RF5-Ltr16'), dict(ar=4, rf=5, hist=1)); self.assertEqual(dstr.train_sizes_of(CFG, 'AR4-RF5-Ltr16'), [16])
        self.assertEqual(dstr.train_sizes_of(CFG, 'AR4-RF9'), [16, 24])
        self.assertNotEqual(dstr.recipe_sha(CFG, 'AR4-RF5-Ltr16'), dstr.recipe_sha(CFG, 'AR4-RF5'))

    def test_arm_rules(self):
        for bad in (dict(struct='AR4-RF5', train_sizes=[8, 16]), dict(struct='AR4-RF5', train_sizes=[16, 32]), dict(struct='AR4-RF5', train_sizes=[]),
                    dict(struct='AR4-RF5', train_sizes=[16], quench_fraction=.5), dict(struct='AR9-RF5', train_sizes=[16]),
                    dict(struct='AR4-RF5', train_on_quench=True), dict(struct='AR4-RF5', selection={})):
            c = json.loads(json.dumps(CFG)); c['arms'] = {'AR4-RF5-Ltr16': bad}
            self.assertRaises(RuntimeError, dstr.recipe_check, c)
        for good in (dict(struct='AR4-RF5'), dict(struct='AR4-RF5', train_on_quench=False), dict(struct='AR1-RF9', train_sizes=[16, 24])):
            c = json.loads(json.dumps(CFG)); c['arms'] = {'X-arm': good}; c['seeds_by_key'] = {'X-arm': [1, 2, 3, 4]}; dstr.recipe_check(c)


class Init(unittest.TestCase):
    """FieldEmu(fmodel.FEmu) == FieldEmu(p2.Emu) for every p2 variant: same initial weights after the same seed, same
    logits, same samples. rf 7/9 extend the same layout by further 3x3 convs (receptive radius checked)."""

    def test_init_and_logits_identical(self):
        for v, st in P2MAP.items():
            for seed in (1, 2, 3):
                torch.manual_seed(seed); a = FieldEmu(new_p2_emu(v)); torch.manual_seed(seed); b = dstr.factory_of(dstr.struct_of(st))()
                sa, sb = a.emu.state_dict(), b.emu.state_dict()
                self.assertEqual(list(sa), list(sb), v)
                for k in sa:
                    self.assertTrue(torch.equal(sa[k], sb[k]), (v, k))
            g = torch.Generator(device=DEV); g.manual_seed(5); B, l = 6, 8
            ys = ((torch.randint(0, 5, (B, a.hist, l, l), generator=g, device=DEV).float() - 2) / 2); T = torch.full((B,), 2.3, device=DEV)
            ga, gb = torch.Generator(device=DEV), torch.Generator(device=DEV); ga.manual_seed(9); gb.manual_seed(9)
            self.assertTrue(torch.equal(a.step(ys, T, ga), b.step(ys, T, gb)), v)
            tgt = torch.randint(0, 5, (B, l, l), generator=g, device=DEV)
            na, nb = float(a.nll(ys, T, tgt)), float(b.nll(ys, T, tgt))
            if DEV == 'cuda':   # GPU kernels may round the two (equal) networks differently at float32 precision
                self.assertAlmostEqual(na, nb, delta=1e-6 * max(1., abs(na)), msg=v)
            else:
                self.assertEqual(na, nb, v)

    def test_rf_layout_and_radius(self):
        for rf in (3, 5, 7, 9):
            k = dstr.factory_of(dict(ar=1, rf=rf, hist=1))().double()
            n3 = sum(1 for m in k.emu.net if isinstance(m, torch.nn.Conv2d) and m.kernel_size == (3, 3)); self.assertEqual(n3, (rf - 1) // 2)
            l = 16; y = torch.zeros(1, 1, l, l, dtype=torch.float64, device=DEV); T = torch.full((1,), 2.3, dtype=torch.float64, device=DEV)
            y2 = y.clone(); y2[0, 0, 8, 8] = 1.
            d = (k(y2, T) - k(y, T)).abs().sum(1)[0]; r = (rf - 1) // 2
            d = d.cpu(); ii, jj = torch.meshgrid(torch.arange(l), torch.arange(l), indexing='ij'); inside = (ii - 8).abs().maximum((jj - 8).abs()) <= r
            self.assertEqual(float(d[~inside].max()), 0.0, rf)
        self.assertEqual(sum(p.numel() for p in dstr.factory_of(dict(ar=4, rf=5, hist=1))().emu.parameters()), 46085)   # manuscript

    def test_existing_checkpoint_loads_identically(self):
        p = dstr.resolve(CFG['existing']['AR4-RF5']['nets']['1']['net']); C = dstr.contract_of(CFG)
        a, prov = h2h.load_trained(dict(type='p2', variant='C4r5'), p, C); self.assertTrue(prov['headline'])
        b = dstr.factory_of(dict(ar=4, rf=5, hist=1))(); b.emu.load_state_dict(torch.load(p, map_location=DEV), strict=True)
        g = torch.Generator(device=DEV); g.manual_seed(3); ys = ((torch.randint(0, 5, (4, 1, 12, 12), generator=g, device=DEV).float() - 2) / 2)
        T = torch.full((4,), 2.27, device=DEV); tgt = torch.randint(0, 5, (4, 12, 12), generator=g, device=DEV)
        ga, gb = torch.Generator(device=DEV), torch.Generator(device=DEV); ga.manual_seed(9); gb.manual_seed(9)
        with torch.no_grad():
            self.assertEqual(float(a.nll(ys, T, tgt)), float(b.nll(ys, T, tgt)))
            self.assertTrue(torch.equal(a.step(ys, T, ga), b.step(ys, T, gb)))


PROTO = dict(name='t', kind='periodic', T_mid=2.27, amp=.25, period=16, n_periods=4, rec_every=2, burn=10, window_start=2)


class Runner(unittest.TestCase):
    """run_driven_h: hist 1 bitwise == dxi.run_driven (segmented, interrupted + resumed); hist 2 segmented with
    checkpoints and an interruption == dxi.run_driven(segmented=False)."""

    def _cmp(self, a, b):
        self.assertEqual(sorted(a), sorted(b))
        for k in a:
            self.assertTrue(np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=True), k)

    def _k(self, st, seed=4):
        torch.manual_seed(seed); k = dstr.factory_of(dstr.struct_of(st))(); k.eval(); return k

    def test_hist1_equals_dxi(self):
        k = self._k('AR4-RF5'); lab = ('t', 'emu', 'P16', 16)
        ref = dxi.run_driven('emu', k, 16, PROTO, 12, 10, lab, seg_max=7)
        ck = SCR / 'h1.pt'
        with self.assertRaises(dxi.Interrupted):
            dstr.run_driven_h('emu', k, 16, PROTO, 12, 10, lab, ckpt=ck, seg_max=7, stop_after=3)
        got = dstr.run_driven_h('emu', k, 16, PROTO, 12, 10, lab, ckpt=ck, seg_max=7)
        self._cmp(ref, got)
        self._cmp(ref, dstr.run_driven_h('emu', k, 16, PROTO, 12, 10, lab, segmented=False))

    def test_hist2_segmented_equals_unsegmented(self):
        for st in ('AR4-RF5-H2', 'AR4-RF9-H2'):
            k = self._k(st); lab = ('t', st, 'P16', 16)
            ref = dxi.run_driven('emu', k, 16, PROTO, 12, 10, lab, segmented=False)
            with self.assertRaises(RuntimeError):
                dxi.run_driven('emu', k, 16, PROTO, 12, 10, lab)          # frozen runner refuses segmented hist 2
            ck = SCR / f'h2_{st}.pt'
            for n in (1, 2):
                with self.assertRaises(dxi.Interrupted):
                    dstr.run_driven_h('emu', k, 16, PROTO, 12, 10, lab, ckpt=ck, seg_max=5, stop_after=n, resume=[ck])
            got = dstr.run_driven_h('emu', k, 16, PROTO, 12, 10, lab, ckpt=ck, seg_max=5, resume=[ck])
            self._cmp(ref, got)
            self.assertFalse(ck.exists())
            # the test is meaningful only if the second history frame matters: perturbing it changes the logits
            g = torch.Generator(device=DEV); g.manual_seed(1); ys = ((torch.randint(0, 5, (2, 2, 8, 8), generator=g, device=DEV).float() - 2) / 2)
            y2 = ys.clone(); y2[:, 1] = -y2[:, 1]; T = torch.full((2,), 2.3, device=DEV)
            tgt = torch.randint(0, 5, (2, 8, 8), generator=g, device=DEV)
            with torch.no_grad():
                self.assertGreater(abs(float(k.nll(ys, T, tgt)) - float(k.nll(y2, T, tgt))), 1e-5)


AR4X = ['AR4-RF5-retrain', 'AR4-RF7', 'AR4-RF9', 'AR4-RF5-H2', 'AR4-RF9-H2'] + [f'AR4-RF{rf}{suf}' for rf in (3, 5, 7) for suf in ('-D4', '-D4P')] \
    + ['AR1-RF3', 'AR1-RF5', 'AR1-RF7', 'AR1-RF9', 'AR4-RF3']   # M1 (r2c): every rule candidate has six seeds


class Jobs(unittest.TestCase):
    def test_jobs(self):
        J = dstr.jobs(CFG); by = {}
        for j in J:
            by.setdefault(j['stage'], []).append(j)
        self.assertEqual((len(by['train']), len(by['hires']), len(by['emu']), len(by['small']), len(by['truth'])), (102, 105, 315, 9, 3))
        self.assertEqual(sorted({j['L'] for j in by['small']}), [8, 16, 24])
        self.assertEqual(sorted(dstr.base_files(CFG)), sorted(f'pred/base_{b}_P{P}_L128.npz' for b in ('Lle16', 'Lle24') for P in (200, 400, 1600)))
        for j in by['emu'] + by['hires']:
            ex = dstr.split_model(j['role'])[0] in CFG['existing']; self.assertEqual(j['deps'], [] if ex else [f"train_{j['role']}"])
        blk = {j['P']: j['blocks'] for j in by['truth']}
        self.assertEqual(blk, {200: 6000 + 4800, 400: 6000 + 6400, 1600: 6000 + 16000})
        for P, (n, ws) in {200: (48, 24), 400: (32, 16), 1600: (20, 10)}.items():
            p = dxi.proto_of(CFG, P); self.assertEqual((p['n_periods'], p['window_start'], dxi.window(p)[0], dxi.window(p)[-1]), (n, ws, ws, n - 1))
            self.assertEqual(p['burn'], 6000)

    def test_seeds(self):
        """S6: six seeds for the AR4 structures with RF >= 5, three elsewhere; the reused nets have 1-3."""
        for k in dstr.keys(CFG):
            self.assertEqual(dstr.seeds_of(CFG, k), [1, 2, 3, 4, 5, 6] if k in AR4X else [1, 2, 3], k)
        ct = CFG['contrasts']; cs = lambda fam, n: dstr.common_seeds(CFG, list(ct[fam][n]['terms']))
        self.assertEqual(cs('primary', 'D_int'), [1, 2, 3, 4, 5, 6])             # Delta_int: six paired seeds (M1, r2c), df 5
        for n in ('AR4_RF7v5', 'AR4_RF9v5', 'H2_RF5', 'H2_RF9'):                 # contrasts among the AR4 RF >= 5 structures: six paired seeds
            self.assertEqual(cs('secondary', n), [1, 2, 3, 4, 5, 6], n)
        self.assertEqual(cs('secondary', 'AR4_RF5v3'), [1, 2, 3, 4, 5, 6]); self.assertEqual(cs('reused', 'D_int_reused'), [1, 2, 3])
        self.assertEqual(cs('e10', 'E10_Ltr16_minus_retrain'), [1, 2, 3]); self.assertEqual(cs('e6', 'E6_noq_minus_retrain'), [1, 2, 3])
        bad = json.loads(json.dumps(CFG)); bad['seeds_by_key']['AR4-RF5'] = [1, 2, 3, 4]
        self.assertRaises(RuntimeError, dstr.recipe_check, bad)

    def test_contrast_weights(self):
        c = CFG['contrasts']['primary']['D_int']['terms']
        self.assertAlmostEqual(sum(c.values()), 0.0)
        self.assertAlmostEqual(sum(v for k, v in c.items() if k.startswith('AR4')), 0.0)
        # D_int on a pure additive model (AR effect + RF effect, no interaction) is exactly 0
        rep = {f'{st}_s{s}': {'abs_r': (0.1 * (st.startswith('AR1')) + 0.01 * int(st.split('RF')[1][0]) + 0.001 * s, np.full(5, 0.)), 'scored': True, 'eligible': True}
               for st in dstr.keys(CFG) for s in dstr.seeds_of(CFG, st)}
        r = dstr.contrast(rep, c, [1, 2, 3], 'abs_r'); self.assertAlmostEqual(r['mean']['boot']['point'], 0.0)
        r2 = dstr.contrast(rep, CFG['contrasts']['reused']['D_int_reused']['terms'], [1, 2, 3], 'abs_r'); self.assertAlmostEqual(r2['mean']['boot']['point'], 0.0)
        rep['AR4-RF7_s1']['abs_r'] = (rep['AR4-RF7_s1']['abs_r'][0] - 0.3, rep['AR4-RF7_s1']['abs_r'][1])
        self.assertAlmostEqual(dstr.contrast(rep, c, [1, 2, 3], 'abs_r')['per_seed']['1']['point'], -0.1)
        t = CFG['contrasts']['secondary']['AR4_RF7v5']['terms']; r6 = dstr.contrast(rep, t, dstr.common_seeds(CFG, list(t), rep), 'abs_r')
        self.assertEqual((r6['mean']['n_seeds'], r6['mean']['seed_t']['df']), (6, 5))
        self.assertEqual(CFG['contrasts']['metrics'], ['abs_r', 'E_m2_phase'])


class Extension(unittest.TestCase):
    """S5: the trigger (selected checkpoint on iters_max in >= 2 seeds) is recorded once per key and queues '<key>-ext';
    the extension candidate is (selected lr, 2 x largest budget); rv_choice is the frozen rule; an extension that keeps
    the base checkpoint needs no rollouts."""

    def _out(self):
        out = SCR / f'ext_{os.getpid()}'; shutil.rmtree(out, ignore_errors=True)
        for d in ('done', 'pred/models', 'tmp'):
            (out / d).mkdir(parents=True)
        return out

    def _trained(self, out, key, flags):
        for s, fl in zip(dstr.seeds_of(CFG, key), flags):
            m = f'{key}_s{s}'; d = out / 'pred' / 'models' / m; d.mkdir(parents=True); (d / 'net.pt').write_text('x')
            (d / 'selection.json').write_text(json.dumps(dict(chosen=dict(name='c'), edge_flags_final=fl))); (out / 'done' / f'train_{m}.json').write_text(json.dumps(dict(sha256='x')))

    def test_trigger_and_jobs(self):
        out = self._out(); self._trained(out, 'AR1-RF3', [['iters_max'], [], ['iters_max'], [], [], []]); self._trained(out, 'AR1-RF5', [['iters_max'], [], ['lr_max'], [], [], []])
        self._trained(out, 'AR4-RF7', [['iters_max']] * 2 + [[]] * 4)
        self.assertFalse(dstr.decide_ext(CFG, out))                               # other keys are not trained yet
        d = {k: dstr.ext_decision(out, k) for k in ('AR1-RF3', 'AR1-RF5', 'AR4-RF7', 'AR1-RF7', 'AR4-RF5')}
        self.assertEqual((d['AR1-RF3']['triggered'], d['AR1-RF3']['n_flagged'], d['AR1-RF5']['triggered'], d['AR4-RF7']['triggered']), (True, 2, False, True))
        self.assertIsNone(d['AR1-RF7']); self.assertIsNone(d['AR4-RF5'])           # undecided; reused nets are never extended
        self.assertEqual([k for k in dstr.keys(CFG, out) if k.endswith('-ext')], ['AR1-RF3-ext', 'AR4-RF7-ext'])
        self.assertEqual(dstr.seeds_of(CFG, 'AR4-RF7-ext'), [1, 2, 3, 4, 5, 6]); self.assertEqual(dstr.spec(CFG, 'AR4-RF7-ext'), dict(ar=4, rf=7, hist=1))
        self.assertNotEqual(dstr.recipe_sha(CFG, 'AR4-RF7-ext'), dstr.recipe_sha(CFG, 'AR4-RF7'))
        J = {j['id']: j for j in dstr.jobs(CFG, out)}; self.assertEqual(len(J), len(dstr.jobs(CFG)) + 12 * (1 + 1 + 3))
        self.assertEqual(J['train_AR1-RF3-ext_s2']['deps'], ['train_AR1-RF3_s2']); self.assertEqual(J['AR1-RF3-ext_s2_P400_L128']['deps'], ['train_AR1-RF3-ext_s2'])
        (out / 'pred/models/AR1-RF3-ext_s2').mkdir(parents=True); (out / 'pred/models/AR1-RF3-ext_s2/net.manifest.json').write_text(json.dumps(dict(same_as_base=True)))
        J2 = {j['id'] for j in dstr.jobs(CFG, out)}
        self.assertEqual(set(J) - J2, {'hires_AR1-RF3-ext_s2'} | {f'AR1-RF3-ext_s2_P{P}_L128' for P in (200, 400, 1600)})
        (out / 'pred/ext/AR1-RF3.json').write_text('{"triggered": false}')        # a recorded decision is never rewritten
        dstr.decide_ext(CFG, out); self.assertEqual(json.loads((out / 'pred/ext/AR1-RF3.json').read_text()), dict(triggered=False))

    def test_rv_choice_is_the_frozen_rule(self):
        for f in sorted((I5 / 'pred').glob('*_selection.json')):
            sel = json.loads(f.read_text()); self.assertEqual(dstr.rv_choice(sel['candidates'], sel['rollout_val'])['name'], sel['chosen']['name'], f.name)
        s1 = json.loads((I5 / 'pred' / 'emu_s1_selection.json').read_text()); self.assertEqual(dstr.ext_candidate(s1), (0.002, 16000))
        s3 = json.loads((I5 / 'pred' / 'emu_s3_selection.json').read_text()); self.assertEqual(dstr.ext_candidate(s3), (0.005, 16000))
        c = [dict(name='a', iters=10, lr=.1), dict(name='b', iters=5, lr=.1)]; self.assertEqual(dstr.rv_choice(c, dict(a=dict(score=1.), b=dict(score=1.)))['name'], 'b')

    def test_check_finite(self):
        s1 = json.loads((I5 / 'pred' / 'emu_s1_selection.json').read_text()); self.assertEqual(dstr.check_finite(s1, 'x'), [])
        bad = json.loads(json.dumps(s1)); bad['rollout_val']['cand_lr0.001_it2000']['score'] = float('nan'); self.assertRaises(RuntimeError, dstr.check_finite, bad, 'x')
        bad = json.loads(json.dumps(s1)); bad['candidates'][0]['val_nll'] = float('inf'); self.assertRaises(RuntimeError, dstr.check_finite, bad, 'x')
        ok = json.loads(json.dumps(s1)); ok['rollout_val']['cand_lr0.001_it2000'] = dict(score=float('inf'), diverged=True, reason='x'); ok['candidates'][0]['val_nll'] = float('nan')
        self.assertEqual(dstr.check_finite(ok, 'x'), ['cand_lr0.001_it2000'])                          # M3 (r2c): a diverged NON-chosen candidate is excluded, not fatal


class Bundles(unittest.TestCase):
    """Audit F01: a model (net + selection record + manifest + candidate cache) and every cached candidate (weights + record
    + rollout score) are published as ONE atomic directory each, so files of different attempts can never be combined;
    an attempt that lost its claim publishes nothing; verify_model ties the weights to the selection record."""
    SELC = dict(rollout=dict(chains=4, burn=10, nrec=20))

    def _out(self, tag):
        out = SCR / f'bundle_{tag}_{os.getpid()}'; shutil.rmtree(out, ignore_errors=True); (out / 'tmp').mkdir(parents=True); return out

    def _attempt(self, out, who, val):
        """Private flat cache of one attempt: candidate c1 (weights = val) and c2; chosen = c1."""
        priv = out / 'tmp' / f'priv_{who}'; priv.mkdir()
        for c, x in (('cand_c1', val), ('cand_c2', val + 10)):
            torch.save({'emu.net.0.weight': torch.full((2, 2), float(x)), 'emu.net.0.bias': torch.zeros(2)}, priv / f'{c}.pt')
            (priv / f'{c}.json').write_text(json.dumps(dict(name=c, who=who))); (priv / dstr.roll_name(c, self.SELC)).write_text(json.dumps(dict(score=x, who=who)))
        rv = {c: json.loads((priv / dstr.roll_name(c, self.SELC)).read_text()) for c in ('cand_c1', 'cand_c2')}
        sel = dict(chosen=dict(name='cand_c1', lr=1, iters=1, val_nll=0.), who=who, edge_flags_final=[], split=[],
                   candidates=[dict(name='cand_c1', lr=1, iters=1, val_nll=0.), dict(name='cand_c2', lr=1, iters=2, val_nll=0.)], rollout_val=rv)
        return priv, sel, dict(who=who, selection_cfg=self.SELC), {'net.0.weight': torch.full((2, 2), float(val)), 'net.0.bias': torch.zeros(2)}

    def _state(self, out):
        d = out / 'pred/models/m'; return (json.loads((d / 'selection.json').read_text())['who'], json.loads((d / 'net.manifest.json').read_text())['who'],
                                           float(torch.load(d / 'net.pt')['net.0.weight'][0, 0]), json.loads((d / 'sel/cand_c1.json').read_text())['who'], json.loads((d / 'bundle.json').read_text())['token'])

    def test_r1_interleaving_is_impossible_now(self):
        """The Audit interleaving (B runs between two publication steps of A), at EVERY step A takes: before A's rename,
        and between each of A's file writes. The published directory is entirely A or entirely B, verify_model passes,
        and both attempts are told the same published hashes."""
        for hook_at in ('rename', 'write1', 'write2', 'write3'):
            out = self._out(hook_at); A = self._attempt(out, 'A', 1.); B = self._attempt(out, 'B', 2.); st = dict(n=0, B=None)
            orig_dir, orig_wr = dstr._publish_dir, dstr._write_json

            def run_B():
                dstr._publish_dir, dstr._write_json = orig_dir, orig_wr
                try:
                    st['B'] = dstr._publish_model(out, 'm', B[1], B[2], B[0], lambda: True, dict(token='B'), state=B[3])
                finally:
                    dstr._publish_dir, dstr._write_json = hd, hw

            def hd(src, dst):
                if hook_at == 'rename' and st['B'] is None:
                    run_B()
                return orig_dir(src, dst)

            def hw(path, obj):
                st['n'] += 1
                if hook_at == f"write{st['n']}" and st['B'] is None:
                    run_B()
                return orig_wr(path, obj)
            dstr._publish_dir, dstr._write_json = hd, hw
            try:
                vA, pubA = dstr._publish_model(out, 'm', A[1], A[2], A[0], lambda: True, dict(token='A'), state=A[3])
            finally:
                dstr._publish_dir, dstr._write_json = orig_dir, orig_wr
            vB, pubB = st['B']; s = self._state(out)
            self.assertEqual((pubA, pubB), (False, True), hook_at)                       # B ran inside A: B published first, A did not publish
            self.assertEqual(s, ('B', 'B', 2.0, 'B', 'B'), hook_at)                      # never net A with record B (the r1 outcome)
            self.assertEqual(vA, vB); self.assertEqual(vA, dstr.verify_model(out, 'm'))
            self.assertEqual(sorted(p.name for p in (out / 'pred/models/m').iterdir()), ['bundle.json', 'net.manifest.json', 'net.pt', 'sel', 'selection.json'])
            self.assertEqual([p.name for p in (out / 'tmp').iterdir() if p.name.startswith('bundle_')], [])     # the loser's private bundle is removed

    def test_lost_claim_publishes_nothing(self):
        out = self._out('lost'); A = self._attempt(out, 'A', 1.)
        self.assertEqual(dstr._publish_model(out, 'm', A[1], A[2], A[0], lambda: False, dict(token='A'), state=A[3]), (None, False))
        self.assertFalse((out / 'pred').exists())
        work = out / 'work/sel/m'; dstr._publish_cands(out, A[0], work, self.SELC, lambda: False, dict(token='A')); self.assertFalse(work.exists())

    def test_verify_model_detects_mixtures(self):
        """Every way the r1 mixed state could look is refused: other weights with a self-consistent manifest hash (exactly
        the Audit outcome: net A, selection B, manifest B carrying hash(A)), a swapped selection record, a swapped cache."""
        def fresh(tag):
            out = self._out(tag); A = self._attempt(out, 'A', 1.); dstr._publish_model(out, 'm', A[1], A[2], A[0], lambda: True, dict(token='A'), state=A[3]); return out, out / 'pred/models/m'
        out, d = fresh('ok'); v = dstr.verify_model(out, 'm'); self.assertEqual(v['net_sha256'], dstr.lock.sha256(d / 'net.pt'))
        out, d = fresh('net')                                    # foreign weights + manifest and bundle listing updated to their hash
        torch.save({'net.0.weight': torch.full((2, 2), 2.), 'net.0.bias': torch.zeros(2)}, d / 'net.pt'); h = dstr.lock.sha256(d / 'net.pt')
        m = json.loads((d / 'net.manifest.json').read_text()); m['net_sha256'] = h; (d / 'net.manifest.json').write_text(json.dumps(m))
        b = json.loads((d / 'bundle.json').read_text()); b['files']['net.pt'] = h; b['files']['net.manifest.json'] = dstr.lock.sha256(d / 'net.manifest.json'); (d / 'bundle.json').write_text(json.dumps(b))
        with self.assertRaisesRegex(RuntimeError, 'not the chosen candidate'):
            dstr.verify_model(out, 'm')
        out, d = fresh('sel'); s = json.loads((d / 'selection.json').read_text()); s['who'] = 'B'; (d / 'selection.json').write_text(json.dumps(s))
        self.assertRaises(RuntimeError, dstr.verify_model, out, 'm')
        out, d = fresh('cache'); (d / 'sel/cand_c2.json').write_text('{}'); self.assertRaises(RuntimeError, dstr.verify_model, out, 'm')
        out, d = fresh('extra'); (d / 'stray').write_text('x'); self.assertRaises(RuntimeError, dstr.verify_model, out, 'm')
        out, d = fresh('nob'); (d / 'bundle.json').unlink(); self.assertRaises(RuntimeError, dstr.verify_model, out, 'm')

    def test_verify_model_internal_audit_probes(self):
        """The internal audit's probes (r2c): (ii) extra subdirectories, (iii) a consistently relabelled choice that is not
        the frozen rule's choice of the recorded scores, (iv) a selection record whose rollout_val differs from the cached roll
        files: all refused now (and adopt_model turns them into FATAL conflicts)."""
        out = self._out('p2'); A = self._attempt(out, 'A', 1.); dstr._publish_model(out, 'm', A[1], A[2], A[0], lambda: True, dict(token='A'), state=A[3]); d = out / 'pred/models/m'
        (d / 'sel' / 'sub').mkdir(); self.assertRaisesRegex(RuntimeError, 'subdirectories', dstr.verify_model, out, 'm')
        out = self._out('p3'); A = self._attempt(out, 'A', 1.); sel = dict(A[1], chosen=dict(name='cand_c2', lr=1, iters=2, val_nll=0.))
        self.assertRaisesRegex(RuntimeError, "frozen rule's choice", dstr._publish_model, out, 'm', sel, A[2], A[0], lambda: True, dict(token='A'),
                               state={'net.0.weight': torch.full((2, 2), 11.), 'net.0.bias': torch.zeros(2)})          # the publisher verifies what it published
        self.assertRaisesRegex(RuntimeError, "frozen rule's choice", dstr.verify_model, out, 'm')
        (out / 'done').mkdir(); j = dict(id='train_m', role='m', file='pred/models/m/net.pt'); self.assertFalse(dstr.adopt_model(out, j, 't', 'c', lambda s: None)); self.assertTrue(dstr.fatal(out, j))
        out = self._out('p4'); A = self._attempt(out, 'A', 1.); sel = dict(A[1], rollout_val={'cand_c1': dict(score=0.5, who='A'), 'cand_c2': dict(score=11., who='A')})
        self.assertRaisesRegex(RuntimeError, 'roll file', dstr._publish_model, out, 'm', sel, A[2], A[0], lambda: True, dict(token='A'), state=A[3])
        self.assertRaisesRegex(RuntimeError, 'roll file', dstr.verify_model, out, 'm')

    def test_candidate_bundles(self):
        out = self._out('cand'); work = out / 'work/sel/m'; A = self._attempt(out, 'A', 1.); B = self._attempt(out, 'B', 2.)
        (A[0] / dstr.roll_name('cand_c2', self.SELC)).unlink()                                   # A's c2 has no rollout score yet: incomplete, not published
        dstr._publish_cands(out, A[0], work, self.SELC, lambda: True, dict(token='A')); self.assertEqual(sorted(p.name for p in work.iterdir()), ['cand_c1'])
        dstr._publish_cands(out, B[0], work, self.SELC, lambda: True, dict(token='B'))           # B: c1 exists (A's stays whole), c2 is B's
        who = lambda c: {json.loads((work / c / f).read_text())['who'] for f in (c + '.json', dstr.roll_name(c, self.SELC))} | {json.loads((work / c / 'bundle.json').read_text())['token']}
        self.assertEqual((who('cand_c1'), who('cand_c2')), ({'A'}, {'B'})); self.assertEqual(float(torch.load(work / 'cand_c1/cand_c1.pt')['emu.net.0.weight'][0, 0]), 1.0)
        self.assertTrue(dstr.cand_bundle_ok(work / 'cand_c1', 'cand_c1', self.SELC))
        priv = dstr._private_cache(out, 'm', work, self.SELC); self.assertEqual(len(list(priv.iterdir())), 6)
        (work / 'cand_c2/cand_c2.json').write_text('tampered'); self.assertFalse(dstr.cand_bundle_ok(work / 'cand_c2', 'cand_c2', self.SELC))
        priv = dstr._private_cache(out, 'm', work, self.SELC); self.assertEqual(sorted(p.name for p in priv.iterdir()), sorted(['cand_c1.pt', 'cand_c1.json', dstr.roll_name('cand_c1', self.SELC)]))

    def test_done_record_binding_and_adopt(self):
        """adopt_model derives the done marker from the published bundle; model_kernel-style check: a done marker whose
        selection hash differs is refused (train_done_rec binds net, selection, manifest and bundle hashes)."""
        out = self._out('adopt'); (out / 'done').mkdir(); A = self._attempt(out, 'A', 1.); v, _ = dstr._publish_model(out, 'm', A[1], A[2], A[0], lambda: True, dict(token='A', host='h', card='c'), state=A[3])
        j = dict(id='train_m', role='m', file='pred/models/m/net.pt'); self.assertTrue(dstr.adopt_model(out, j, 'tokX', 'cardX', lambda s: None))
        dr = dstr.done_rec(out, j); self.assertEqual({k: dr[k] for k in ('sha256', 'selection_sha256', 'manifest_sha256', 'bundle_sha256')},
                                                     dict(sha256=v['net_sha256'], selection_sha256=v['selection_sha256'], manifest_sha256=v['manifest_sha256'], bundle_sha256=v['bundle_sha256']))
        self.assertEqual((dr['token'], dr['adopted'], dr['published_by']['token']), ('A', True, 'A'))
        out2 = self._out('adopt_bad'); (out2 / 'done').mkdir(); A = self._attempt(out2, 'A', 1.); dstr._publish_model(out2, 'm', A[1], A[2], A[0], lambda: True, dict(token='A'), state=A[3])
        (out2 / 'pred/models/m/selection.json').write_text('{}'); self.assertFalse(dstr.adopt_model(out2, j, 't', 'c', lambda s: None))
        self.assertTrue(dstr.fatal(out2, j)); self.assertIsNone(dstr.done_rec(out2, j))


class R2Design(unittest.TestCase):
    """r2 additions: matched depth / parameter controls (arch arms), the primary family with Holm, the confirmation stage."""

    def test_matched_controls(self):
        mc = CFG['matched_control']; T = mc['target_params']; self.assertEqual(T, sum(p.numel() for p in dstr.factory_of(dict(ar=4, rf=9, hist=1))().emu.parameters()))
        for rf in (3, 5, 7):
            for suf in ('-D4', '-D4P'):
                k = f'AR4-RF{rf}{suf}'; a = dstr.arch_of(CFG, k); net = dstr.factory_of(dstr.spec(CFG, k), a)().emu
                convs = [m for m in net.net if isinstance(m, torch.nn.Conv2d)]; n = sum(p.numel() for p in net.parameters())
                self.assertEqual(len(convs), 6); self.assertEqual(sum(c.kernel_size == (3, 3) for c in convs), (rf - 1) // 2)        # same depth as AR4-RF9; RF set by the number of 3x3 layers
                self.assertEqual(dstr.seeds_of(CFG, k), [1, 2, 3, 4, 5, 6]); self.assertNotEqual(dstr.recipe_sha(CFG, k), dstr.recipe_sha(CFG, f'AR4-RF{rf}'))
                if suf == '-D4P':
                    self.assertTrue(T <= n <= 1.02 * T, (k, n))                                                                      # parameter count matched within 2%
                    self.assertLess(sum(p.numel() for p in dstr.factory_of(dstr.spec(CFG, k), dict(a, hidden=a['hidden'] - 1))().emu.parameters()), T)
                else:
                    self.assertEqual(a['hidden'], 64)
                kd = dstr.factory_of(dstr.spec(CFG, k), a)().double(); l = 16; y = torch.zeros(1, 1, l, l, dtype=torch.float64, device=DEV); T_ = torch.full((1,), 2.3, dtype=torch.float64, device=DEV)
                y2 = y.clone(); y2[0, 0, 8, 8] = 1.; tg = torch.zeros(1, l, l, dtype=torch.long, device=DEV)
                st = kd.stages(l)[0]; d = (kd(y2, T_, torch.zeros(1, l, l, dtype=torch.float64, device=DEV), st[1].double(), st[2].double()) - kd(y, T_, torch.zeros(1, l, l, dtype=torch.float64, device=DEV), st[1].double(), st[2].double())).abs().sum(1)[0].cpu()
                ii, jj = torch.meshgrid(torch.arange(l), torch.arange(l), indexing='ij'); inside = (ii - 8).abs().maximum((jj - 8).abs()) <= (rf - 1) // 2
                self.assertEqual(float(d[~inside].max()), 0.0, k); self.assertGreater(float(d[inside].min()), 0.0, k)                # receptive radius exactly (RF-1)/2
        a9 = dstr.factory_of(dict(ar=4, rf=9, hist=1), dict(rf_mode='fixeddepth', depth=4, hidden=64))().emu; b9 = dstr.factory_of(dict(ar=4, rf=9, hist=1))().emu
        self.assertEqual([tuple(v.shape) for v in a9.state_dict().values()], [tuple(v.shape) for v in b9.state_dict().values()])     # the RF9 member IS AR4-RF9
        for bad in (dict(rf_mode='kernel', depth=4, hidden=64), dict(rf_mode='fixeddepth', depth=3, hidden=64), dict(rf_mode='fixeddepth', depth=4, hidden=100)):
            c = json.loads(json.dumps(CFG)); c['arms']['AR4-RF5-D4']['arch'] = bad; self.assertRaises(RuntimeError, dstr.recipe_check, c)
        c = json.loads(json.dumps(CFG)); c['arms']['AR4-RF5-D4']['train_sizes'] = [16]; self.assertRaises(RuntimeError, dstr.recipe_check, c)
        m = CFG['contrasts']['matched']; self.assertEqual(m['M-D4P_RF9v7']['terms'], {'AR4-RF9': 1, 'AR4-RF7-D4P': -1}); self.assertEqual(dstr.common_seeds(CFG, list(m['M-D4P_RF5v3']['terms'])), [1, 2, 3, 4, 5, 6])
        self.assertEqual(dstr.common_seeds(CFG, list(m['X-D4_RF3']['terms'])), [1, 2, 3, 4, 5, 6])
        self.assertTrue(all(not k.endswith(('-D4', '-D4P')) for k in CFG['selection_rule']['structures']))                             # controls are not candidates of the rule

    def test_holm_and_pooled_t(self):
        h = dstr.holm(dict(a=0.01, b=0.04, c=0.03, d=None))                                             # MINOR 7: the missing test counts (m = 4), as p = 1
        self.assertEqual((h['family_size'], h['missing']), (4, ['d'])); self.assertEqual(h['p_holm'], dict(a=0.04, c=0.09, b=0.09, d=1.0))
        self.assertEqual(dstr.holm(dict(a=0.5, b=0.9))['p_holm'], dict(a=1.0, b=1.0))
        t2 = dstr.pooled_t([np.array([1., 2., 3., 4.])], [0.25]); t1 = dstr.pooled_t([np.array([1., 2., 3., 4.])])   # MINOR 6: reference variance enlarges the SE
        self.assertAlmostEqual(t2['se'] ** 2, t1['se'] ** 2 + 0.25); self.assertEqual(t2['extra_var'], [0.25])
        from scipy import stats
        g1, g2 = np.array([1., 2., 3., 4.]), np.array([2., 2.5, 4.5]); t = dstr.pooled_t([g1, g2]); df = 5; sp2 = (3 * g1.var(ddof=1) + 2 * g2.var(ddof=1)) / df
        se = np.sqrt(sp2 * (1 / 4 + 1 / 3)) / 2; m = (g1.mean() + g2.mean()) / 2
        self.assertEqual(t['df'], df); self.assertAlmostEqual(t['mean'], m); self.assertAlmostEqual(t['se'], se); self.assertAlmostEqual(t['p'], 2 * stats.t.sf(m / se, df))
        one = dstr.pooled_t([g1]); ti = dstr.t_interval(g1); self.assertAlmostEqual(one['se'], ti['se']); self.assertAlmostEqual(one['p'], ti['p']); self.assertAlmostEqual(ti['p'], stats.ttest_1samp(g1, 0).pvalue)
        st = lambda p: dict(seed_t=dict(point=-1., ci95=[-2, 0], df=5, p=p), n_seeds=6)
        res = dict(P={Ps: dict(contrasts=dict(D_int={X: dict(steady_state=None if p is None else st(p), all_units=dict(st(0.9), **{'class': 'includes_finite_window'})) for X, p in (('abs_r', pa), ('E_m2_phase', pe))}))
                      for Ps, pa, pe in (('200', 0.001, 0.5), ('400', 0.02, 0.5), ('1600', None, 0.5))})
        pf = dstr.primary_family(CFG, res); self.assertEqual((pf['family_size'], pf['missing']), (6, ['D_int|P1600|abs_r']))
        self.assertAlmostEqual(pf['tests']['D_int|P200|abs_r']['p_holm'], 0.006); self.assertAlmostEqual(pf['tests']['D_int|P400|abs_r']['p_holm'], 0.1)
        self.assertTrue(pf['tests']['D_int|P200|abs_r']['rejected']); self.assertFalse(pf['tests']['D_int|P1600|abs_r']['rejected']); self.assertTrue(pf['tests']['D_int|P1600|abs_r']['missing'])

    def test_confirmation_cfg(self):
        rule = lambda tied, repl, F0, branch='accept': dict(selection_rule=dict(by=dict(selection=dict(tied_set=tied, replacement_candidates=repl, decision=dict(F0=F0, branch=branch, replacement_candidates=repl),
                                                                                       structures={s: dict(mean=i) for i, s in enumerate(CFG['structures'])}))), binding=dict(lock_sha256='L'))
        self.assertEqual(dstr.confirm_candidates(CFG, rule(['AR4-RF7', 'AR4-RF5-H2'], ['AR4-RF9'], 'AR4-RF9', 'replace')), (['AR4-RF5', 'AR4-RF7', 'AR4-RF9', 'AR4-RF5-H2'], 'AR4-RF9'))
        self.assertEqual(dstr.confirm_candidates(CFG, rule(['AR4-RF5'], [], 'AR4-RF5')), (['AR1-RF3', 'AR4-RF5'], 'AR4-RF5'))   # fewer than two: the next-lowest criterion mean is added
        c = dstr.confirm_cfg(CFG, rule(['AR4-RF7', 'AR1-RF5'], [], 'AR1-RF5'), 2, 'S'); dstr.recipe_check(c)
        self.assertEqual(list(c['structures']), ['AR1-RF5', 'AR4-RF5', 'AR4-RF7']); self.assertEqual((c['existing'], c['arms'], c['seeds'], c['seeds_by_key']), ({}, {}, [1, 2, 3, 4, 5, 6], {}))
        self.assertEqual(c['contract_id'], CFG['confirmation']['contracts']['2']['contract_id'])
        if (dstr.resolve(c['contract']) / 'contract.json').exists():   # the confirmation contracts' manifests are not released
            self.assertEqual(dstr.contract_id(dstr.resolve(c['contract'])), c['contract_id'])
        self.assertNotEqual(c['contract_id'], CFG['contract_id']); self.assertEqual(c['rng_root'], CFG['rng_root'] + '_c2'); self.assertEqual(c['train'], CFG['train'])
        self.assertEqual(c['stage']['F0'], 'AR1-RF5')                                                    # M2 (r2c): the reference model is the rule's choice F0
        self.assertEqual(sorted(c['contrasts']['confirm']), ['AR4-RF5_minus_AR1-RF5', 'AR4-RF7_minus_AR1-RF5']); self.assertEqual(list(c['contrasts']['pairs']), ['AR4-RF5_minus_AR4-RF7'])
        self.assertEqual([len(dstr.seeds_of(c, k)) for k in dstr.keys(c)], [6, 6, 6]); J = dstr.jobs(c); self.assertEqual(sum(j['stage'] == 'train' for j in J), 18)
        self.assertEqual(c['stage']['from_score_sha256'], 'S'); self.assertEqual((c['periods'], c['extension'], c['hires']), (CFG['periods'], CFG['extension'], CFG['hires']))
        fl = dstr.freeze_list(HERE / 'cfg.json')
        for k in (1, 2):
            self.assertIn(f'studies/headtohead/MAIN_OUT/s{k}/contract/contract.json', fl)
        self.assertIn('studies/drive_structure/tests_twohost.py', fl); self.assertIn('studies/driven_addons/eligibility.py', fl)


class R2cRobustness(unittest.TestCase):
    """Internal audit r2c: M3 (divergence inside a job; failed keys), M4 (no CUDA context without a ready job), MINOR 2-4."""

    def _tiny_data(self, B=12, l=4, nf=12):
        g = torch.Generator().manual_seed(3); T = torch.tensor([2.0] * (B // 2) + [2.6] * (B // 2))
        return [(torch.randint(0, 5, (nf, B, l, l), dtype=torch.int8, generator=g), T, 'eq')]

    def test_diverged_candidate_is_excluded_by_the_frozen_rule(self):
        """A candidate whose weights are non-finite gets score +inf / diverged; check_finite accepts the record; the FROZEN
        select_and_train over the cache never chooses it; the expansion candidates expansion_of names are exactly the ones
        the frozen call adds; all candidates diverged -> the job fails."""
        sel = dict(lr=[0.002, 0.005], iters=[2, 4], eval_every=2, val_frac=0.25, expand_on_edge=True, criterion='rollout_val', rollout=dict(chains=2, burn=2, nrec=4))
        data = self._tiny_data(); tr, va, _ = chain_split(data, .25, 20261020); fac = dstr.factory_of(dict(ar=1, rf=3, hist=1)); cache = SCR / f'div_{os.getpid()}'; shutil.rmtree(cache, ignore_errors=True); cache.mkdir(parents=True)
        cands, roll = [], {}
        from h2hlib.kernels import train_candidate as tc
        for lr in sel['lr']:
            for it in sel['iters']:
                m, rec = tc(fac, tr, va, lr, it, 1, .25, 2, cache)
                if (lr, it) == (0.005, 4):   # make the would-be winner diverge: NaN weights in its cached file
                    for p in m.parameters():
                        p.data.fill_(float('nan'))
                    torch.save(m.state_dict(), cache / f"{rec['name']}.pt")
                roll[rec['name']] = dstr.score_candidate(m, rec, va, sel, 1, cache); cands.append(rec)
        self.assertEqual((roll['cand_lr0.005_it4']['score'], roll['cand_lr0.005_it4']['diverged']), (float('inf'), True))
        for lr, it in dstr.expansion_of(sel, cands, roll):
            m, rec = tc(fac, tr, va, lr, it, 1, .25, 2, cache); roll[rec['name']] = dstr.score_candidate(m, rec, va, sel, 1, cache); cands.append(rec)
        k, s = select_and_train(fac, data, sel, 1, quench_fraction=.25, cache=cache)
        self.assertEqual(sorted(c['name'] for c in s['candidates']), sorted(roll))                          # nothing trained by the frozen call: expansion_of == frozen expansion
        self.assertNotEqual(s['chosen']['name'], 'cand_lr0.005_it4'); self.assertEqual(s['chosen']['name'], dstr.rv_choice(s['candidates'], s['rollout_val'])['name'])
        self.assertEqual(dstr.check_finite(s, 'm'), ['cand_lr0.005_it4']); self.assertTrue(dstr.finite_state(k))
        allbad = json.loads(json.dumps(s, default=float)); [v.update(score=float('inf'), diverged=True) for v in allbad['rollout_val'].values()]
        self.assertRaisesRegex(RuntimeError, 'every candidate diverged', dstr.check_finite, allbad, 'm')
        nan = json.loads(json.dumps(s, default=float)); nan['rollout_val'][s['chosen']['name']]['score'] = float('nan'); self.assertRaises(RuntimeError, dstr.check_finite, nan, 'm')   # NaN without the diverged flag: error

    def _out(self, tag):
        out = SCR / f'r2c_{tag}_{os.getpid()}'; shutil.rmtree(out, ignore_errors=True)
        for d in ('done', 'fail', 'jobs', 'pred/models', 'tmp'):
            (out / d).mkdir(parents=True)
        return out

    def test_failed_key_is_dropped_and_the_rest_continues(self):
        out = self._out('fk'); r = CFG['jobs']['retries']
        for c in range(r + 1):   # train_AR1-RF7_s2 failed on retries + 1 distinct cards
            (out / 'fail' / f'train_AR1-RF7_s2.{c:08x}.json').write_text(json.dumps(dict(card=f'node{c % 2 + 1}:{c}', error='x')))
        (out / 'fail' / 'train_AR1-RF5_s1.00000001.json').write_text(json.dumps(dict(card='nodeA:0', error='x')))   # one card only: not exhausted
        self.assertEqual(dstr.failed_keys(CFG, out), {'AR1-RF7': ['train_AR1-RF7_s2']})
        K = dstr.keys(CFG, out); self.assertNotIn('AR1-RF7', K); self.assertIn('AR1-RF5', K)
        J = dstr.jobs(CFG, out); self.assertFalse([j for j in J if j['role'].startswith('AR1-RF7_')]); self.assertEqual(len(J), len(dstr.jobs(CFG)) - 6 * (1 + 1 + 3))
        (out / 'pred' / 'FAILED_KEYS.json').write_text(json.dumps(dict(keys={})))   # fixed at the lock: the recorded file is the answer afterwards
        self.assertEqual(dstr.failed_keys(CFG, out), {}); self.assertIn('AR1-RF7', dstr.keys(CFG, out))
        sts = dstr.available(dict(P={'200': dict(units={'AR1-RF5_s1': dict(key='AR1-RF5')})}), ['AR1-RF5', 'AR1-RF7'], lambda s: s); self.assertEqual(sts, ['AR1-RF5'])

    def test_idle_worker_exits_without_cuda(self):
        """M4: with no ready job (every emu job waits for its training; no training is claimable because all are claimed
        and heart-beating) the worker returns IDLE before gpu_preflight or any claim."""
        out = self._out('idle'); called = []; old = dstr.gpu_preflight
        cfg = json.loads(json.dumps(CFG)); cfg['structures'] = {'AR1-RF3': CFG['structures']['AR1-RF3']}; cfg['arms'] = {}; cfg['existing'] = {}; cfg['seeds_by_key'] = {}; cfg['small_sizes'] = []
        cfg['extension'] = None; cfg['hires'] = None; cfg['jobs']['exclusive_card'] = False
        for j in dstr.jobs(cfg, out):
            if j['stage'] in ('train', 'truth'):
                pass
        try:
            dstr.gpu_preflight = lambda c: called.append(1)
            for j in dstr.jobs(cfg, out):   # everything train is done -> emu ready? no: mark trains as not done but claimed by a live owner
                if j['stage'] == 'train':
                    d = out / 'jobs' / j['id']; d.mkdir(); (d / 'owner.json').write_text(json.dumps(dict(host='elsewhere', pid=1, token='T'))); (d / 'hb.T').write_text('x')
            # trains are claimable in principle, but claimed by a live owner elsewhere; emu/truth are not ready
            self.assertEqual(dstr.worker(cfg, out), dstr.IDLE); self.assertEqual(called, [1])          # train jobs were ready, so it looked at the card ...
            cfg2 = json.loads(json.dumps(cfg))
            for j in dstr.jobs(cfg2, out):
                if j['stage'] == 'train':
                    (out / 'done' / f"{j['id']}.json").write_text('{}')
            called.clear()
            for p in ('done',):
                pass
            # now: trains have (unparsable) done markers but no nets -> not done; to get "nothing ready", hide train jobs: use a cfg whose only jobs are truth (lock missing)
            cfg3 = json.loads(json.dumps(cfg)); cfg3['structures'] = {}; cfg3['selection_rule']['structures'] = []
            self.assertEqual([j['stage'] for j in dstr.jobs(cfg3, out)], ['truth'] * 3)
            self.assertEqual(dstr.worker(cfg3, out), dstr.IDLE); self.assertEqual(called, [])             # ... but with nothing ready it never does
        finally:
            dstr.gpu_preflight = old

    def test_owner_token_and_publish_dir_retry(self):
        out = self._out('own'); d = out / 'jobs' / 'x'; d.mkdir(); (d / 'owner.json').write_text(json.dumps(dict(token='T')))
        self.assertEqual(dstr.owner_token(d), 'T'); (d / 'owner.json').unlink(); t0 = time.time(); self.assertIsNone(dstr.owner_token(d, tries=2, wait=0.1)); self.assertLess(time.time() - t0, 1)
        src = out / 'tmp' / 'b'; src.mkdir(); (src / 'f').write_text('1'); dst = out / 'pred' / 'models' / 'm'; calls = dict(n=0); real = os.rename

        def flaky(a, b):   # first rename fails although the destination does not exist yet (e.g. NFS); the retry succeeds
            calls['n'] += 1
            if calls['n'] == 1:
                raise OSError('transient')
            return real(a, b)
        dstr.os.rename = flaky
        try:
            self.assertTrue(dstr._publish_dir(src, dst)); self.assertEqual((dst / 'f').read_text(), '1')
            src2 = out / 'tmp' / 'c'; src2.mkdir()

            def appears(a, b):   # another host's directory becomes visible only after the first failure
                calls['n'] += 1
                raise OSError('exists')
            dstr.os.rename = appears; self.assertFalse(dstr._publish_dir(src2, dst)); self.assertFalse(src2.exists())
        finally:
            dstr.os.rename = real


class GpuFaultPolicy(unittest.TestCase):
    """docs/GPU_FAULT_POLICY.md: fail records carry the card UUID and a kind; a card with failures of 2 distinct jobs
    is quarantined (worker exit QUARANTINED before any CUDA call or claim; OUT/QUARANTINE_<host>_<uuid>); release by renaming
    the file; non-finite results are failures."""

    def setUp(self):
        self.env = os.environ.get('CUDA_VISIBLE_DEVICES'); os.environ['CUDA_VISIBLE_DEVICES'] = '3'; dstr._UUID['3'] = 'GPU-aaaa'
        self.out = SCR / f'quar_{os.getpid()}_{time.time_ns()}'; (self.out / 'fail').mkdir(parents=True)

    def tearDown(self):
        dstr._UUID.pop('3', None)
        if self.env is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = self.env

    def test_records_and_quarantine(self):
        out = self.out; cfg = CFG; jb = lambda i: dict(id=i)
        dstr._fail(out, jb('train_A_s1'), 'Traceback ... RuntimeError: CUDA error: an illegal memory access was encountered')
        r = [json.loads(f.read_text()) for f in (out / 'fail').glob('*.json')][0]
        self.assertEqual((r['card_uuid'], r['kind'], r['card'], r['gpu']), ('GPU-aaaa', 'cuda_error', f'{dstr.HOST}:3', '3'))
        self.assertIsNone(dstr.quarantine_check(out, cfg))                                            # one job: not yet
        (out / 'fail' / 'train_B_s1.0000000a.json').write_text(json.dumps(dict(card='nodeD:7', card_uuid='GPU-bbbb', kind='error')))   # another card
        self.assertIsNone(dstr.quarantine_check(out, cfg))
        dstr._fail(out, jb('train_A_s1'), 'x')                                                         # the same job again does not count twice
        self.assertIsNone(dstr.quarantine_check(out, cfg))
        dstr._fail(out, jb('AR1-RF3_s2_P200_L128'), 'RuntimeError: AR1-RF3_s2_P200_L128: non-finite output in [\'m\']')
        q = dstr.quarantine_check(out, cfg); qf = out / f'QUARANTINE_{dstr.HOST}_GPU-aaaa'
        self.assertTrue(qf.exists()); self.assertEqual(sorted(q['jobs']), ['AR1-RF3_s2_P200_L128', 'train_A_s1']); self.assertEqual(q['card_uuid'], 'GPU-aaaa')
        self.assertEqual(sorted(x['kind'] for v in q['jobs'].values() for x in v), ['cuda_error', 'error', 'non_finite'])
        os.environ['CUDA_VISIBLE_DEVICES'] = '4'; dstr._UUID['4'] = 'GPU-bbbb'; self.assertIsNone(dstr.quarantine_check(out, cfg))   # another card is not affected
        os.environ['CUDA_VISIBLE_DEVICES'] = '3'
        # the worker stops BEFORE any CUDA call or claim, with a ready job present
        called = []; old = dstr.gpu_preflight; dstr.gpu_preflight = lambda c: called.append(1)
        cfg1 = json.loads(json.dumps(CFG)); cfg1['structures'] = {'AR1-RF3': CFG['structures']['AR1-RF3']}; cfg1['arms'] = {}; cfg1['existing'] = {}; cfg1['seeds_by_key'] = {}
        cfg1['small_sizes'] = []; cfg1['extension'] = None; cfg1['hires'] = None; cfg1['jobs']['exclusive_card'] = False; cfg1['selection_rule']['structures'] = ['AR1-RF3']
        try:
            self.assertEqual(dstr.worker(cfg1, out), dstr.QUARANTINED); self.assertEqual(called, []); self.assertFalse(any((out / 'jobs').iterdir()))
        finally:
            dstr.gpu_preflight = old
        # release by renaming: the acknowledged jobs no longer count; two NEW distinct jobs quarantine again
        qf.rename(out / f'QUARANTINE_{dstr.HOST}_GPU-aaaa.released.1'); self.assertIsNone(dstr.quarantine_check(out, cfg))
        dstr._fail(out, jb('hires_X_s1'), 'e'); self.assertIsNone(dstr.quarantine_check(out, cfg))
        dstr._fail(out, jb('truth_P200_L128'), 'e'); self.assertEqual(sorted(dstr.quarantine_check(out, cfg)['jobs']), ['hires_X_s1', 'truth_P200_L128'])
        if (HERE / 'run_dstr.sh').exists():   # launch script not released
            sh = (HERE / 'run_dstr.sh').read_text(); self.assertIn('-eq 5 ]; then echo', sh); self.assertIn('QUARANTINED', sh)

    def test_non_finite_output_is_a_failure(self):
        ok = dict(m=np.zeros((3, 4), np.float32), ec=np.zeros((3, 4), np.float32), S30=np.full((3, 4), np.nan, np.float32), Sk=np.zeros((3, 2, 2), np.float32))
        dstr.check_finite_output(ok, 'j')                                                              # S30 / S40 are NaN by design on tiny lattices
        bad = dict(ok, ec=np.array([[0., np.inf]], np.float32)); self.assertRaisesRegex(RuntimeError, 'non-finite output', dstr.check_finite_output, bad, 'j')
        self.assertRaises(RuntimeError, dstr.check_finite_output, dict(m2_L16=np.array([np.nan])), 'hires_j')
        self.assertIsNone(dstr.card_uuid() if os.environ.get('CUDA_VISIBLE_DEVICES') == '' else None)


@unittest.skipUnless(os.environ.get('DSTR_STAB') == '1', 'GPU-sized test; runs on CUDA with DSTR_STAB=1')
@unittest.skipUnless(CUDA, 'needs a CUDA GPU')
@unittest.skipUnless(RAW, RAW_WHY)
class Stability(unittest.TestCase):
    """M3 (r2c): short training of the widest and deepest nets on the contract train chains at the largest grid lr (5e-3)
    and its x4 edge expansion (2e-2): reports whether every loss stays finite (a diverging candidate would now only be
    excluded, but a whole key diverging would drop it)."""

    def test_short_training(self):
        tr, _, _ = chain_split(data(), .25, 20261020); rows = []
        for k in ('AR4-RF3-D4P', 'AR4-RF5-D4P', 'AR4-RF7-D4P', 'AR4-RF9', 'AR4-RF9-H2', 'AR1-RF9'):
            for lr in (0.005, 0.02):
                torch.manual_seed(1); m = dstr.factory_of(dstr.spec(CFG, k), dstr.arch_of(CFG, k))(); t0 = time.time()
                h = np.array(train_kernel(m, tr, 400, 1, lr=lr, quench_fraction=.25)); fin = bool(np.isfinite(h).all() and dstr.finite_state(m))
                rows.append((k, lr, fin, float(h[:50].mean()), float(h[-50:].mean()), (time.time() - t0) / 400))
                print(f'\n  {k} lr {lr:g}: finite {fin}, loss first50 {h[:50].mean():.4f} last50 {h[-50:].mean():.4f}, {(time.time() - t0) / 400:.3f} s/it', flush=True)
        self.assertTrue(all(r[2] for r in rows), [r for r in rows if not r[2]])


class SelectionScores(unittest.TestCase):
    """Constructed inputs: selection_table (all 54 models; reused nets = the I5 records; edge flags, last NLL decrement,
    hires), selection_summary (seed SD, floor, at_floor, iters_max counts), criterion_ranking (rho = +1 / -1, argmins, the
    AR4 subset), and the numeric internal rule (tied set, simplest structure, step 1, step 2)."""
    FAC = {'AR1-RF3': 9., 'AR1-RF5': 8., 'AR1-RF7': 7., 'AR1-RF9': 6., 'AR4-RF3': 5., 'AR4-RF5': 1.0, 'AR4-RF5-retrain': 0.99, 'AR4-RF7': 0.98, 'AR4-RF9': 4.,
           'AR4-RF5-H2': 0.985, 'AR4-RF9-H2': 3., 'AR4-RF5-Ltr16': 2., 'AR4-RF5-noq': 2.5}
    FLOOR = dict(sets={'16_24': dict(sizes=[16, 24], mean=0.014, sd=0.002), '16': dict(sizes=[16], mean=0.012, sd=0.003)})

    def _S(self):
        fac = self.FAC; hs = CFG['hires']['sizes']

        class Lk:
            rec = dict(predictions={f'pred/hires_{n}.npz': 'x' for n, _, _, _ in dstr.models(CFG)})

            def json(_, rel):
                name = rel.split('/')[2]; key, seed = dstr.split_model(name)
                d = json.loads((I5 / 'pred' / f'emu_s{(seed - 1) % 3 + 1}_selection.json').read_text())
                for v in d['rollout_val'].values():
                    v['score'] *= fac.get(key, 5.)
                return d

            def npz(_, rel):
                key, seed = dstr.split_model(rel[len('pred/hires_'):-4]); e = 0.01 * fac.get(key, 5.) * (1 + 0.01 * seed); nT = 4; d = {}
                for L in hs:
                    d[f'ref_m2_L{L}'] = np.full((nT, 128), .5); d[f'ref_m4_L{L}'] = np.full((nT, 128), .3)
                    d[f'm2_L{L}'] = np.full((nT, 480), .5 * (1 + e)); d[f'm4_L{L}'] = np.full((nT, 480), .3 * (1 + e) ** 2)
                return d
        return dstr.selection_table(CFG, Lk(), None)

    def _res(self, S, unit):
        units = lambda: {n: dict(unit(k, s), key=k, seed=s, stationarity=dict(passed=True), eligible=True) for n, k, s, _ in dstr.models(CFG)}   # one dict per period
        res = dict(selection=S, criterion_floor=self.FLOOR, extension={}, P={str(P): dict(units=units(), truth=dict(stationarity=dict(passed=True))) for P in (200, 400, 1600)})
        res['selection_summary'] = dstr.selection_summary(CFG, res); res['stationarity_summary'] = dstr.stationarity_summary(CFG, res, None); return res

    def test_table_and_summary(self):
        S = self._S(); self.assertEqual(len(S), 105)
        for s in (1, 2, 3):
            r = S[f'AR4-RF5_s{s}']; ref = json.loads((I5 / 'pred' / f'emu_s{s}_selection.json').read_text()); cc = [c for c in ref['candidates'] if c['name'] == ref['chosen']['name']][0]
            self.assertTrue(r['reused']); self.assertEqual(r['chosen'], ref['chosen']['name']); self.assertTrue(r['chosen_is_min'])
            self.assertEqual(r['chosen_score'], ref['rollout_val'][ref['chosen']['name']]['score'])
            self.assertEqual(len(r['candidates']), len(ref['candidates'])); self.assertTrue(all(c['score'] is not None for c in r['candidates']))
            self.assertEqual(r['edge_flags_final'], ref['edge_flags_final'])
            self.assertAlmostEqual(r['last_val_nll_decrement'], cc['val_curve'][-2][1] - cc['val_curve'][-1][1])
        self.assertEqual(S['AR4-RF5-Ltr16_s1']['criterion_sizes'], [16]); self.assertFalse(S['AR4-RF5-noq_s1']['train_on_quench'])
        e = 0.01 * 0.98 * 1.01; self.assertAlmostEqual(S['AR4-RF7_s1']['hires']['detail']['L16']['E_m2'], e); self.assertAlmostEqual(S['AR4-RF7_s1']['hires']['detail']['L16']['E_U4'], 0.)
        self.assertAlmostEqual(S['AR4-RF5-Ltr16_s1']['hires']['score_own_sizes'], S['AR4-RF5-Ltr16_s1']['hires']['detail']['L16']['score'])
        res = self._res(S, lambda k, s: {'abs_r': dict(point=.1), 'E_m2_phase': dict(point=.1)}); SS = res['selection_summary']; i5 = [S[f'AR4-RF5_s{s}']['chosen_score'] for s in (1, 2, 3)]
        self.assertAlmostEqual(SS['AR4-RF5']['score_mean'], np.mean(i5)); self.assertAlmostEqual(SS['AR4-RF5']['score_sd'], np.std(i5, ddof=1)); self.assertEqual(SS['AR4-RF7']['n_seeds'], 6)
        self.assertEqual((SS['AR4-RF7']['floor_sd'], SS['AR4-RF5-Ltr16']['floor_sd']), (0.002, 0.003))
        self.assertTrue(SS['AR4-RF7']['at_floor']); self.assertFalse(SS['AR1-RF3']['at_floor'])
        n_im = sum('iters_max' in (json.loads((I5 / 'pred' / f'emu_s{s}_selection.json').read_text())['edge_flags_final']) for s in (1, 2, 3))
        self.assertEqual((SS['AR4-RF5']['n_iters_max'], SS['AR4-RF7']['n_iters_max']), (n_im, 2 * n_im))
        self.assertEqual(res['stationarity_summary']['200']['keys']['AR4-RF7'], [6, 6])

    def test_ranking(self):
        S = self._S(); crit = {k: np.mean([S[f'{k}_s{s}']['chosen_score'] for s in dstr.seeds_of(CFG, k)]) for k in dstr.keys(CFG)}
        res = self._res(S, lambda k, s: {'abs_r': dict(point=crit[k] * (1 + .001 * s)), 'E_m2_phase': dict(point=-crit[k])}); cr = dstr.criterion_ranking(CFG, res)
        for var, cell in (('retrain', 'AR4-RF5-retrain'), ('reused', 'AR4-RF5')):
            for crit_name in ('selection', 'hires'):
                for sn, n in (('all', 10), ('AR4', 6)):
                    q = cr[var]['by'][crit_name][sn]; self.assertEqual(q['criterion_argmin'], 'AR4-RF7'); self.assertEqual(q['per_seed_seeds'], [1, 2, 3] if var == 'reused' else [1, 2, 3, 4, 5, 6])
                    for Ps in ('200', '400', '1600'):
                        a, e = q['P'][Ps]['abs_r'], q['P'][Ps]['E_m2_phase']
                        self.assertAlmostEqual(a['spearman']['rho'], 1.0); self.assertEqual(a['spearman']['n'], n); self.assertTrue(a['argmin_coincides'])
                        self.assertAlmostEqual(e['spearman']['rho'], -1.0); self.assertFalse(e['argmin_coincides']); self.assertEqual(e['driven_argmin'], 'AR1-RF3' if sn == 'all' else 'AR4-RF3')
            self.assertAlmostEqual(cr[var]['by']['selection']['all']['criterion_seed_mean']['AR4-RF5'], crit[cell])

    def test_selection_rule(self):
        """M2 (r2c): the closed decision function on constructed driven errors (criterion: AR4-RF7 best; tied set
        {AR4-RF5, AR4-RF5-H2, AR4-RF7}; simplest AR4-RF5), steady-state evidence only."""
        S = self._S(); tied3 = ('AR4-RF5-retrain', 'AR4-RF7', 'AR4-RF5-H2'); perm = lambda k, s: .01 * ((s + len(k)) % 6)   # over six seeds a permutation: equal means
        rule = lambda f: dstr.selection_rule(CFG, self._res(S, lambda k, s: {'abs_r': dict(point=f(k, s, 'abs_r')), 'E_m2_phase': dict(point=f(k, s, 'E'))}))['by']['selection']
        # (a) the tied structures have the same driven errors: S = AR4-RF5 accepted
        o = rule(lambda k, s, X: (.1 if k in tied3 else .6) + perm(k, s))
        self.assertEqual(o['best'], 'AR4-RF7'); self.assertEqual(o['tied_set'], ['AR4-RF5', 'AR4-RF5-H2', 'AR4-RF7']); self.assertEqual(o['simplest_tied'], 'AR4-RF5')
        self.assertEqual(o['decision'], dict(F0='AR4-RF5', branch='accept', S='AR4-RF5')); self.assertEqual(o['step1']['others']['AR4-RF7']['P200|abs_r']['df'], 5)
        self.assertEqual(o['step2']['AR4-RF9']['diffs']['P200|abs_r']['df'], 5); self.assertEqual(o['step2']['AR1-RF7']['diffs']['P200|abs_r']['df'], 5)   # every candidate six seeds (M1)
        self.assertFalse(o['structures']['AR4-RF9']['tied']); self.assertFalse(o['structures']['AR1-RF3']['tied'])
        # (b) AR4-RF7 (tied) clearly better on both metrics everywhere: replaced by AR4-RF7
        bet = lambda good: (lambda k, s, X: (.05 if k in good else .1) + .001 * s + (.0001 * (s % 2) * len(k) if X == 'E' else 0))
        o = rule(bet({'AR4-RF7'})); self.assertEqual(o['decision']['F0'], 'AR4-RF7'); self.assertEqual(o['decision']['branch'], 'replace'); self.assertFalse(o['decision']['replacement_outside_tied_set'])
        self.assertEqual(o['step2']['AR4-RF7']['n_P_interval_excludes_0'], 3)
        # (c) two replacement candidates, one outside the tied set (AR4-RF9) with the smaller composite E: F0 = AR4-RF9, flagged
        o = rule(lambda k, s, X: (.03 if k == 'AR4-RF9' else .05 if k == 'AR4-RF7' else .1) + .001 * s + (.0001 * (s % 2) * len(k) if X == 'E' else 0))
        self.assertEqual(sorted(o['decision']['replacement_candidates']), ['AR4-RF7', 'AR4-RF9']); self.assertEqual(o['decision']['F0'], 'AR4-RF9'); self.assertTrue(o['decision']['replacement_outside_tied_set'])
        # (d) step 1 fails without a replacement candidate: AR4-RF5-H2 better than AR4-RF5 at P200 only -> AR4-RF5 dropped; AR4-RF5-H2 then accepted
        res = self._res(S, lambda k, s: {'abs_r': dict(point=.1 + .001 * s), 'E_m2_phase': dict(point=.1 + .001 * s + .0001 * (s % 2) * len(k))})
        for n, u in res['P']['200']['units'].items():
            if u['key'] == 'AR4-RF5-H2':
                u['E_m2_phase'] = dict(point=u['E_m2_phase']['point'] - .05)
        o = dstr.selection_rule(CFG, res)['by']['selection']
        self.assertEqual(o['dropped'], ['AR4-RF5']); self.assertEqual(o['decision'], dict(F0='AR4-RF5-H2', branch='accept_after_drop', S='AR4-RF5-H2'))
        self.assertEqual(o['path'][0]['step1']['significantly_worse_than'], ['AR4-RF5-H2|P200|E_m2_phase']); self.assertEqual(o['path'][0]['replacement_candidates'], [])
        # (e) eligibility: a non-stationary reference removes that period from the evidence; no stationary period -> no_steady_state_evidence
        mk = lambda f: self._res(S, lambda k, s: {'abs_r': dict(point=f(k, s, 'abs_r')), 'E_m2_phase': dict(point=f(k, s, 'E'))})
        res = mk(bet({'AR4-RF7'})); res['P']['1600']['truth']['stationarity'] = dict(passed=False)
        R = dstr.selection_rule(CFG, res); self.assertEqual(R['eligible_periods'], ['200', '400']); self.assertEqual(R['by']['selection']['decision']['F0'], 'AR4-RF7')
        self.assertNotIn('P1600|abs_r', R['by']['selection']['step2']['AR4-RF7']['diffs'])
        for P in ('200', '400'):
            res['P'][P]['truth']['stationarity'] = dict(passed=False)
        o = dstr.selection_rule(CFG, res)['by']['selection']; self.assertEqual(o['decision'], dict(F0='AR4-RF5', branch='no_steady_state_evidence', S='AR4-RF5'))
        self.assertEqual(dstr.selection_rule(CFG, res, eligible_only=False)['by']['selection']['decision']['F0'], 'AR4-RF7')     # the finite-window reading, information only
        # (f) a non-eligible unit is not evidence: AR4-RF7 better only through units that are not stationary -> no replacement
        res = mk(bet({'AR4-RF7'}))
        for P in res['P']:
            for n, u in res['P'][P]['units'].items():
                if u['key'] == 'AR4-RF7':
                    u['eligible'] = False
        o = dstr.selection_rule(CFG, res)['by']['selection']; self.assertEqual(o['decision']['F0'], 'AR4-RF5'); self.assertEqual(len(o['path'][0]['step1']['undefined']), 6)
        self.assertEqual(dstr.complexity(CFG, 'AR1-RF5') < dstr.complexity(CFG, 'AR4-RF5') < dstr.complexity(CFG, 'AR4-RF5-H2') < dstr.complexity(CFG, 'AR1-RF7'), True)

    def test_contrast_steady_state_split(self):
        rep = {f'{k}_s{s}': {'abs_r': (0.1 * s if k == 'A' else 0., np.full(4, 0.1 * s if k == 'A' else 0.)), 'eligible': not (k == 'A' and s == 3)} for k in ('A', 'B') for s in (1, 2, 3)}
        c = dstr.contrast(rep, {'A': 1, 'B': -1}, [1, 2, 3], 'abs_r')
        self.assertEqual((c['n_eligible_seeds'], c['steady_state']['seeds'], c['all_units']['class'], c['steady_state']['class']), (2, [1, 2], 'includes_finite_window', 'steady_state'))
        self.assertAlmostEqual(c['steady_state']['seed_t']['point'], 0.15); self.assertAlmostEqual(c['all_units']['seed_t']['point'], 0.2)
        e = dstr.unit_eligibility(dict(passed=False, checks=dict(a=False)), dict(passed=True)); self.assertEqual((e['eligible'], e['failed_sides'], e['class']), (False, ['reference'], 'finite_window'))

    def test_hires_score_and_entry_score(self):
        rs = np.random.RandomState(0); m2r, m2v = rs.rand(5) + .2, rs.rand(5) + .2; m4r, m4v = m2r ** 2 * 1.5, m2v ** 2 * 1.4
        sc, eu, em = dstr.rv_entry_score(m2r, m4r, m2v, m4v)
        self.assertAlmostEqual(eu, float(np.sqrt(np.mean(((1 - m4r / (3 * m2r ** 2)) - (1 - m4v / (3 * m2v ** 2))) ** 2)))); self.assertAlmostEqual(em, float(np.mean(np.abs(m2r / m2v - 1))))
        fr = torch.randint(0, 5, (7, 3, 4, 4), dtype=torch.int8, generator=torch.Generator().manual_seed(1)); a2, a4 = dstr.chain_moments(fr, chunk=3)
        m = ((fr.float() - 2) / 2).mean((2, 3)).double().numpy(); self.assertTrue(np.allclose(a2, (m ** 2).mean(0))); self.assertTrue(np.allclose(a4, (m ** 4).mean(0)))


class Launcher(unittest.TestCase):
    @unittest.skipUnless((HERE / 'run_dstr.sh').exists(), 'launch script not released')
    def test_refuses_without_freeze_manifest(self):
        if (HERE / 'FREEZE_MANIFEST.json').exists():
            self.skipTest('FREEZE_MANIFEST.json present')
        r = subprocess.run(['bash', str(HERE / 'run_dstr.sh')], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0); self.assertIn('refusing', r.stdout + r.stderr)

    def test_freeze_list_and_check(self):
        """S1: the freeze list holds the study files and everything lock_code locks; freeze_check refuses a manifest that
        omits one of them, a changed file, and a cfg without the busy-card guard."""
        fl = dstr.freeze_list(HERE / 'cfg.json'); cfg_src = HERE / 'cfg.json'
        self.assertEqual(set(fl), {os.path.relpath(p, dstr.P3) for p in dstr.lock_code(CFG, cfg_src)} | {f'studies/drive_structure/{f}' for f in ('PLAN.md', 'cfg.json', 'run_dstr.sh', 'dstr.py', 'tests_dstr.py', 'tests_twohost.py')}
                         | {f'studies/headtohead/MAIN_OUT/s{k}/contract/contract.json' for k in (1, 2)})
        for f in ('studies/protocol/proto.py', 'studies/pilot2/p2.py', 'studies/factorial/fmodel.py', 'studies/driven_xi/dxi.py', 'studies/inhomog/inh.py',
                  'studies/headtohead/h2h.py', 'studies/headtohead/h2hlib/kernels.py', 'studies/headtohead/h2hlib/rollout.py', 'studies/headtohead/h2hlib/lock.py',
                  'studies/headtohead/h2hlib/sim.py', 'studies/headtohead/h2hlib/contract.py', 'shared/scale/src/b1/quench.py',
                  'studies/headtohead/MAIN_OUT/s0/contract/contract.json', 'studies/headtohead/MAIN_OUT/s0/pred/net_emu_s1.pt', 'studies/headtohead/MAIN_OUT/s0/pred/emu_s3_selection.json'):
            self.assertIn(f, fl)
        files = {f: dstr.lock.sha256(dstr.P3 / f) for f in fl if (dstr.P3 / f).is_file()}; man = SCR / f'freeze_{os.getpid()}.json'   # files not released are left out
        man.write_text(json.dumps(dict(files=files))); self.assertEqual(dstr.freeze_check(man, HERE / 'cfg.json'), len(files))
        # code / config pinning is advisory in the released code: an omitted or changed file gives a warning
        man.write_text(json.dumps(dict(files={f: h for f, h in files.items() if not f.endswith('proto.py')}))); self.assertWarnsRegex(UserWarning, 'does not list', dstr.freeze_check, man, HERE / 'cfg.json')
        man.write_text(json.dumps(dict(files=dict(files, **{'studies/pilot2/p2.py': '0' * 64})))); self.assertWarnsRegex(UserWarning, 'differ', dstr.freeze_check, man, HERE / 'cfg.json')
        man.write_text(json.dumps(dict(files=files))); self.assertRaises(RuntimeError, dstr.freeze_check, man, HERE / 'cfg_smoke.json')
        self.assertTrue(CFG['jobs']['exclusive_card'])
        if (HERE / 'run_dstr.sh').exists():   # launch script not released
            sh = (HERE / 'run_dstr.sh').read_text()
            self.assertIn('--query-compute-apps=pid', sh); self.assertIn('freeze_check', sh); self.assertNotIn('pkill', sh); self.assertNotIn('kill ', sh)

    @unittest.skipUnless((HERE / 'run_dstr.sh').exists(), 'cluster operations code not released')
    def test_launcher_guard_loop(self):
        """S1, functional: the launcher (a copy with HERE / PY redirected to a sandbox; tmux, nvidia-smi, hostname and the
        python interpreter replaced by stubs on PATH) starts the driver and one worker window per GPU; a window whose card
        shows a compute process waits and re-checks instead of starting a worker; a worker exit code 3 (card taken) leads
        to another wait, 75 to a restart, 0 ends the window; GPU 5 is refused; nothing is killed."""
        sb = SCR / f'launch_{os.getpid()}'; shutil.rmtree(sb, ignore_errors=True); (sb / 'bin').mkdir(parents=True); (sb / 'study').mkdir()
        sh = (HERE / 'run_dstr.sh').read_text().replace(f'HERE={HERE}', f"HERE={sb / 'study'}").replace('PY=python', f"PY={sb / 'bin' / 'python'}")
        self.assertIn(str(sb / 'study'), sh); (sb / 'run.sh').write_text(sh); (sb / 'study' / 'FREEZE_MANIFEST.json').write_text('{}')
        stub = lambda n, body: ((sb / 'bin' / n).write_text('#!/usr/bin/env bash\n' + body), os.chmod(sb / 'bin' / n, 0o755))
        stub('hostname', 'echo nodeB\n')
        # card 0: busy for the first two checks; card 1: always free
        stub('nvidia-smi', f'g="${{@: -1}}"; n=$(cat {sb}/smi_$g 2>/dev/null || echo 0); echo $((n+1)) > {sb}/smi_$g; echo "smi $g $n" >> {sb}/calls; if [ "$g" = 0 ] && [ "$n" -lt 2 ]; then echo " 4242"; fi\n')
        # python stub: freeze check / plan / driver succeed; worker on card 0 returns 0; on card 1 returns 3, then 75, then 0
        stub('python', f'echo "py gpu=${{CUDA_VISIBLE_DEVICES-unset}} $*" >> {sb}/calls; case "$*" in *worker*) g=$CUDA_VISIBLE_DEVICES; n=$(cat {sb}/w_$g 2>/dev/null || echo 0); echo $((n+1)) > {sb}/w_$g; '
                       'if [ "$g" = 1 ] && [ "$n" = 0 ]; then exit 3; fi; if [ "$g" = 1 ] && [ "$n" = 1 ]; then exit 75; fi; exit 0;; esac; exit 0\n')
        stub('tmux', f'case "$1" in has-session) [ -e {sb}/session ];; list-windows) cat {sb}/windows 2>/dev/null;; new-session) touch {sb}/session; echo "$6" >> {sb}/windows; bash -c "$7" & ;; '
                     f'new-window) echo "$6" >> {sb}/windows; bash -c "$7" & ;; esac\n')
        stub('sleep', f'echo "sleep $1" >> {sb}/calls; exec /bin/sleep 0.2\n')
        env = dict(os.environ, PATH=f"{sb / 'bin'}:{os.environ['PATH']}", DSTR_BUSY_WAIT_S='7')
        r = subprocess.run(['bash', str(sb / 'run.sh'), '0 5'], capture_output=True, text=True, env=env); self.assertNotEqual(r.returncode, 0); self.assertIn('GPU 5', r.stdout)
        r = subprocess.run(['bash', str(sb / 'run.sh'), '0 1', 'c1'], capture_output=True, text=True, env=env); self.assertNotEqual(r.returncode, 0); self.assertIn('OUT/DONE', r.stdout)   # r2: no confirmation before the contract-0 run
        r = subprocess.run(['bash', str(sb / 'run.sh'), '0 1', 'zz'], capture_output=True, text=True, env=env); self.assertNotEqual(r.returncode, 0)
        r = subprocess.run(['bash', str(sb / 'run.sh'), '0 1'], capture_output=True, text=True, env=env); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        import time as _t
        for _ in range(100):
            c = (sb / 'calls').read_text() if (sb / 'calls').exists() else ''
            if c.count('dstr.py worker') >= 4:
                break
            _t.sleep(0.2)
        _t.sleep(0.5); c = (sb / 'calls').read_text(); L = c.splitlines(); logs = {g: (sb / 'study' / 'OUT' / 'logs' / f'worker_nodeB_g{g}.log') for g in (0, 1)}
        self.assertEqual((sb / 'windows').read_text().split(), ['driver', 'g0', 'g1'])
        w0 = [x for x in L if x.startswith('py gpu=0') and 'worker' in x]; w1 = [x for x in L if x.startswith('py gpu=1') and 'worker' in x]
        self.assertEqual((len(w0), len(w1)), (1, 3))                                   # card 0: one worker after the wait; card 1: rc 3 -> 75 -> 0
        i_w0 = L.index(w0[0]); self.assertEqual([x for x in L[:i_w0] if x.startswith('smi 0')], ['smi 0 0', 'smi 0 1', 'smi 0 2'])   # two busy checks, then free
        self.assertEqual(logs[0].read_text().count('card 0 busy (1 compute processes): waiting 7 s'), 2)
        self.assertGreaterEqual(c.count('sleep 7'), 3)                                 # two busy waits (card 0) + one after rc 3 (card 1)
        self.assertIn('sleep 20', c)                                                    # restart delay after the failed job (rc 75)
        self.assertTrue(any('driver' in x and 'gpu= ' in x for x in L))                # the driver runs without a GPU
        self.assertNotIn('kill', sh.replace('never killed', '').replace('Nothing is ever killed', ''))

    def test_foreign_gpu_procs(self):
        """S1: the worker's guard lists other programs' compute PIDs on its card and never its own."""
        calls = []

        class R:
            returncode = 0; stdout = f'123\n {os.getpid()}\n456\n'

        def fake(cmd, **kw):
            calls.append(cmd); return R()
        old = (dstr.DEV, dstr.subprocess.run, os.environ.get('CUDA_VISIBLE_DEVICES'))
        try:
            dstr.DEV = 'cuda'; dstr.subprocess.run = fake; os.environ['CUDA_VISIBLE_DEVICES'] = '3'
            self.assertEqual(dstr.foreign_gpu_procs(), [123, 456]); self.assertEqual(calls[0][-2:], ['-i', '3'])
            R.stdout = f'{os.getpid()}\n'; self.assertEqual(dstr.foreign_gpu_procs(), [])
            os.environ['CUDA_VISIBLE_DEVICES'] = ''; self.assertIsNone(dstr.foreign_gpu_procs())
        finally:
            dstr.DEV, dstr.subprocess.run = old[0], old[1]
            if old[2] is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = old[2]


@unittest.skipUnless(CUDA, 'needs a CUDA GPU')
@unittest.skipUnless(RAW, RAW_WHY)
class TrainGPU(unittest.TestCase):
    def test_split_identical_to_i5(self):
        t = CFG['train']['selection']; _, _, man = chain_split(data(), t['val_frac'], t.get('split_seed', 20261020))
        for s in (1, 2, 3):
            ref = json.loads((I5 / 'pred' / f'emu_s{s}_selection.json').read_text())['split']
            self.assertEqual([m['val_idx_sha256'] for m in man], [m['val_idx_sha256'] for m in ref])

    def test_e10_arm_data_and_split(self):
        """E10: the L <= 16 arm sees only L = 16 entries (eq + quench), so rollout validation scores L = 16 only; its eq-16
        validation chains are exactly the recipe's (entry index 0); the quench-16 entry moves from index 2 to 1, so its
        (equally stratified) held-out chains differ - reported, the one unavoidable split difference."""
        C = dstr.contract_of(CFG); d16 = C.training_data(dstr.train_sizes_of(CFG, 'AR4-RF5-Ltr16'), quench=True)
        self.assertEqual([(e[0].shape[-1], e[2]) for e in d16], [(8, 'eq'), (8, 'quench')])
        _, va, m16 = chain_split(d16, .25, 20261020); _, _, mfull = chain_split(data(), .25, 20261020)
        self.assertEqual(m16[0]['val_idx_sha256'], mfull[0]['val_idx_sha256'])
        print('\n  quench-16 split identical to the recipe:', m16[1]['val_idx_sha256'] == mfull[2]['val_idx_sha256'],
              '; n_val', m16[1]['n_val'], mfull[2]['n_val'])
        self.assertEqual(m16[1]['n_val'], mfull[2]['n_val'])
        self.assertEqual(sum(1 for e in va if e[2] == 'eq'), 1)

    def test_e6_noquench_data_split_and_selection(self):
        """E6: without quench frames the data are the two equilibrium entries (L = 16, 24) at the recipe's entry indices
        0 and 1, so their validation chains are exactly the recipe's; train_kernel then runs equilibrium iterations only
        (the quench schedule is never drawn), and rollout_val_score has the same two entries as with quench."""
        C = dstr.contract_of(CFG); dq = C.training_data([16, 24], quench=False)
        self.assertEqual([(e[0].shape[-1], e[2]) for e in dq], [(8, 'eq'), (12, 'eq')])
        tr, va, m = chain_split(dq, .25, 20261020); _, vfull, mfull = chain_split(data(), .25, 20261020)
        self.assertEqual([x['val_idx_sha256'] for x in m], [x['val_idx_sha256'] for x in mfull[:2]])
        self.assertEqual([e[2] for e in va if e[2] == 'eq'], [e[2] for e in vfull if e[2] == 'eq'])
        torch.manual_seed(1); k = dstr.factory_of(dstr.struct_of('AR4-RF5'))(); h = train_kernel(k, tr, 5, 1, lr=2e-3, quench_fraction=.25)
        self.assertTrue(np.all(np.isfinite(h)))

    def test_short_training_trajectory_identical(self):
        """30 iterations of the I5 path (FieldEmu(new_p2_emu('C4r5'))) and of dstr's factory on the contract train chains.
        (a) torch deterministic algorithms: identical loss trajectories and final weights, and the I5 path is run-to-run
        identical. (b) default mode (as the I5 production training ran): GPU kernels are not run-to-run deterministic,
        so dstr vs I5 is compared with the I5 path's own run-to-run difference as the yardstick."""
        tr, _, _ = chain_split(data(), .25, 20261020)
        facs = (lambda: FieldEmu(new_p2_emu('C4r5')), dstr.factory_of(dstr.struct_of('AR4-RF5')), lambda: FieldEmu(new_p2_emu('C4r5')))

        def run(det):
            torch.use_deterministic_algorithms(det); torch.backends.cudnn.benchmark = False; o = []
            try:
                for fac in facs:
                    torch.manual_seed(1); k = fac(); h = train_kernel(k, tr, 30, 1, lr=2e-3, quench_fraction=.25); o.append((np.array(h), k.emu.state_dict()))
            finally:
                torch.use_deterministic_algorithms(False)
            return o
        a = run(True)
        print('\n  deterministic: loss[0, 9, 29] I5', [round(float(a[0][0][i]), 6) for i in (0, 9, 29)], 'dstr', [round(float(a[1][0][i]), 6) for i in (0, 9, 29)])
        self.assertTrue(np.array_equal(a[0][0], a[2][0]), 'I5 path not run-to-run identical under deterministic algorithms')
        self.assertTrue(np.array_equal(a[0][0], a[1][0]))
        for k in a[0][1]:
            self.assertTrue(torch.equal(a[0][1][k], a[1][1][k]), k)
        b = run(False); rr = float(np.abs(b[0][0] - b[2][0]).max()); x = float(np.abs(b[0][0] - b[1][0]).max())
        print(f'  default mode: max |loss diff| I5 vs I5 {rr:.3g}, I5 vs dstr {x:.3g}')
        self.assertLess(x, max(100 * rr, 1e-5))
        for st in ('AR1-RF9', 'AR4-RF9-H2'):   # new structures train through the same loop
            torch.manual_seed(1); k = dstr.factory_of(dstr.struct_of(st))(); h = train_kernel(k, tr, 5, 1, lr=2e-3, quench_fraction=.25)
            self.assertTrue(np.all(np.isfinite(h)))

    def test_cached_selection_reproduces_i5_choice(self):
        """select_and_train with dstr's factory over a COPY of the I5 candidate cache of each seed: same chosen
        candidate, and the returned net is bitwise the I5 net_emu_s<seed>.pt."""
        for s in (1, 2, 3):
            cache = SCR / f'sel_emu_s{s}'; shutil.rmtree(cache, ignore_errors=True); shutil.copytree(I5 / 'pred' / f'sel_emu_s{s}', cache)
            k, sel = select_and_train(dstr.factory_of(dstr.struct_of('AR4-RF5')), data(), CFG['train']['selection'], s, quench_fraction=.25, cache=cache)
            ref = json.loads((I5 / 'pred' / f'emu_s{s}_selection.json').read_text())
            self.assertEqual(sel['chosen'], ref['chosen']); self.assertEqual(sel['expansion'], ref['expansion'])
            net = torch.load(I5 / 'pred' / f'net_emu_s{s}.pt', map_location=DEV)
            for kk, v in k.emu.state_dict().items():
                self.assertTrue(torch.equal(v, net[kk]), (s, kk))

    def test_rollout_val_score_recomputed(self):
        """The rollout-validation score of the I5 chosen candidate (seed 1), recomputed through dstr's factory, equals
        the cached I5 score."""
        tr, va, _ = chain_split(data(), .25, 20261020); c = I5 / 'pred' / 'sel_emu_s1'
        k = dstr.factory_of(dstr.struct_of('AR4-RF5'))(); k.load_state_dict(torch.load(c / 'cand_lr0.002_it4000.pt', map_location=DEV)); k.eval()   # candidate caches hold the FieldEmu state
        r = rollout_val_score(k, va, CFG['train']['selection']['rollout'], 1)
        ref = json.loads((c / 'cand_lr0.002_it4000.roll_48_2000_4000.json').read_text())
        print('\n  rollout score', r['score'], 'I5', ref['score'])
        self.assertAlmostEqual(r['score'], ref['score'], delta=1e-6 + 1e-4 * abs(ref['score']))


    def test_criterion_floor(self):
        """S3: the contract-only noise floor of the selection criterion (stage_floor) for the L <= 24 and the L = 16 sets:
        finite, positive SD, the recipe's validation split, a fixed RNG (two runs agree)."""
        outs = []
        for i in (0, 1):
            out = SCR / f'floor_{os.getpid()}_{i}'; shutil.rmtree(out, ignore_errors=True); outs.append(dstr.stage_floor(CFG, out)['sets'])
        self.assertEqual(outs[0], outs[1]); f = outs[0]; self.assertEqual(sorted(f), ['16', '16_24'])
        ref = [m['val_idx_sha256'] for m in json.loads((I5 / 'pred' / 'emu_s1_selection.json').read_text())['split']]
        self.assertEqual(f['16_24']['split'], ref[:2]); self.assertEqual(f['16']['split'], ref[:1]); self.assertEqual(f['16_24']['n_train_per_T'], 96)
        print('\n  criterion floor', {k: (round(v['mean'], 5), round(v['sd'], 5), round(v['min'], 5), round(v['max'], 5)) for k, v in f.items()})
        for v in f.values():
            self.assertTrue(0.002 < v['mean'] < 0.1 and 0 < v['sd'] < v['mean'])

    def test_entry_score_helpers_equal_frozen_score(self):
        """chain_moments + rv_entry_score (used by the floor and the high-resolution criterion) reproduce the frozen
        rollout_val_score of the I5 chosen candidate (seed 1) when fed the same rollouts and validation chains."""
        from h2hlib.rollout import eq_curve
        tr, va, _ = chain_split(data(), .25, 20261020); c = I5 / 'pred' / 'sel_emu_s1'; rc = CFG['train']['selection']['rollout']; sc = []
        k = dstr.factory_of(dstr.struct_of('AR4-RF5'))(); k.load_state_dict(torch.load(c / 'cand_lr0.002_it4000.pt', map_location=DEV)); k.eval()
        for e, (fr, T, kind) in enumerate(va):
            if kind != 'eq':
                continue
            Tn = np.asarray(T, float); grid = np.unique(np.round(Tn, 7)); v2, v4 = dstr.chain_moments(fr)
            r = eq_curve('emu', k, 2 * fr.shape[-1], grid, rc['chains'], rc['burn'], rc['nrec'], f'selroll|1|{e}', label='selroll')
            sc.append(dstr.rv_entry_score(r['m2'].mean(1), r['m4'].mean(1), np.array([v2[np.isclose(Tn, t)].mean() for t in grid]), np.array([v4[np.isclose(Tn, t)].mean() for t in grid]))[0])
        ref = json.loads((c / 'cand_lr0.002_it4000.roll_48_2000_4000.json').read_text())['score']
        print('\n  helper score', float(np.mean(sc)), 'I5', ref); self.assertAlmostEqual(float(np.mean(sc)), ref, delta=1e-6 + 1e-4 * abs(ref))


@unittest.skipUnless(LONG, 'GPU-sized test; runs on CUDA with DSTR_LONG=1 (full 4000-iteration retrain)')
@unittest.skipUnless(CUDA, 'needs a CUDA GPU')
@unittest.skipUnless(RAW, RAW_WHY)
class RetrainLong(unittest.TestCase):
    def test_retrain_candidate(self):
        """Full retrain of the I5 candidate (lr 2e-3, 4000 iterations, seed 1) through dstr's factory into an empty cache:
        val NLL and training loss against the I5 record; weights compared bitwise (reported; GPU training need not be
        bitwise reproducible across processes/cards)."""
        from h2hlib.kernels import train_candidate
        tr, va, _ = chain_split(data(), .25, 20261020); cache = SCR / 'retrain'
        if os.environ.get('DSTR_REUSE_RETRAIN') != '1':
            shutil.rmtree(cache, ignore_errors=True)
        m, rec = train_candidate(dstr.factory_of(dstr.struct_of('AR4-RF5')), tr, va, 0.002, 4000, 1, .25, 1000, cache)
        ref = json.loads((I5 / 'pred' / 'sel_emu_s1' / 'cand_lr0.002_it4000.json').read_text())
        net = torch.load(I5 / 'pred' / 'sel_emu_s1' / 'cand_lr0.002_it4000.pt', map_location=DEV)
        same = all(torch.equal(v, net[k]) for k, v in m.state_dict().items())   # candidate caches hold the FieldEmu state
        mx = max(float((v - net[k]).abs().max()) for k, v in m.state_dict().items())
        print(f"\n  retrain: val_nll {rec['val_nll']:.10f} (I5 {ref['val_nll']:.10f}), train_loss_last100 {rec['train_loss_last100']:.10f} "
              f"(I5 {ref['train_loss_last100']:.10f}), weights bitwise {same}, max |dw| {mx:.3g}, curve {rec['val_curve']} I5 {ref['val_curve']}, train_s {rec['train_s']:.0f}")
        json.dump(dict(val_nll=rec['val_nll'], ref_val_nll=ref['val_nll'], tl=rec['train_loss_last100'], ref_tl=ref['train_loss_last100'], bitwise=same, max_dw=mx,
                       curve=rec['val_curve'], ref_curve=ref['val_curve'], train_s=rec['train_s']), open(SCR / 'retrain_result.json', 'w'), indent=1)
        self.assertAlmostEqual(rec['val_nll'], ref['val_nll'], delta=2e-4)


@unittest.skipUnless(os.environ.get('DSTR_TINY') == '1', 'long end-to-end pipeline run (several minutes on CPU); set DSTR_TINY=1 to run it')
class TinyPipeline(unittest.TestCase):
    """End-to-end run of the FINAL code on tiny synthetic contracts (generated here by the frozen h2hlib.contract.generate;
    CPU, several minutes). Stage 1 (contract A): train (candidate bundles, atomic model bundle) -> extension decisions ->
    extension training -> hires / emu / small -> criterion floor -> baselines -> lock -> truth -> score. Then the r2
    confirmation stage: confirmcfg from the stage-1 score, the same pipeline on contract B, and the cross-contract summary.
    No reused nets (their provenance binds them to NN contract 0): AR4-RF5 is trained like every other structure.
    The real-contract smoke (cfg_smoke.json) needs a GPU."""

    def _run(self, cp, out):
        import threading
        cfg, ce = dstr.effective_cfg(cp, out); dstr.recipe_check(cfg); rc = {}; dstr._KERNELS.clear()
        th = threading.Thread(target=lambda: rc.update(driver=dstr.driver(cfg, out, ce, cp, poll=1)), daemon=True); th.start()
        n = 0
        while n < 6 and th.is_alive():                       # restarted after a failed job (none should fail here); IDLE (no ready job) is retried
            rc['worker'] = dstr.worker(cfg, out)
            if rc['worker'] == 0:
                break
            if rc['worker'] == dstr.IDLE:
                time.sleep(0.5); continue
            n += 1
        th.join(timeout=1800)
        self.assertEqual(rc.get('worker'), 0); self.assertEqual(rc.get('driver'), 0, (out / 'FAILED').read_text() if (out / 'FAILED').exists() else '')
        self.assertTrue((out / 'DONE').exists()); self.assertEqual(sorted((out / 'fail').glob('*.json')), []); self.assertFalse((out / 'conflict').exists())
        self.assertFalse([p for p in (out / 'pred').rglob('*') if p.name.startswith('.') or p.name.endswith('.tmp')])
        v = dstr.lock.verify(out / 'LOCK.json', out); self.assertTrue(v['ok'], v)
        for n, _, _, ex in dstr.models(cfg, out):            # every trained model is one verified bundle bound to its done marker
            vm = dstr.verify_model(out, n); dr = dstr.done_rec(out, dict(id=f'train_{n}'))
            self.assertEqual((dr['sha256'], dr['selection_sha256'], dr['bundle_sha256']), (vm['net_sha256'], vm['selection_sha256'], vm['bundle_sha256']), n)
            self.assertEqual(sorted(p.name for p in (out / f'pred/models/{n}').iterdir()), ['bundle.json', 'net.manifest.json', 'net.pt', 'sel', 'selection.json'])
        return cfg, json.loads((out / 'score.json').read_text())

    def test_pipeline(self):
        from h2hlib.contract import generate, contract_id
        root = SCR / f'tiny_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); out = root / 'OUT'
        cc = dict(J2=0.0, sizes=[8, 16, 24], T_wide=[1.8, 2.1, 2.3, 2.6, 3.0, 3.4], fine_rel=[-0.02, 0.0, 0.02], pilot_L=16, pilot_U=0.61, chains=12,
                  burn_sweeps={'8': 200, '16': 200, '24': 300}, nframes={'8': 40, '16': 40, '24': 40}, quench=dict(Tq=2.2691853, chains=16, t_max=80))
        generate(cc, root / 'contract'); generate(dict(cc, seed=1), root / 'contract_B')
        cfg = json.loads((HERE / 'cfg_smoke.json').read_text()); cfg.update(contract=str(root / 'contract'), contract_id=contract_id(root / 'contract'), existing={},
                                                                         rng_root='drive_structure_n13_tiny', name='N13 TINY (tests only)')
        cfg['confirmation']['contracts'] = {'1': dict(dir=str(root / 'contract_B'), contract_id=contract_id(root / 'contract_B'))}
        cfg['jobs'].update(poll_s=1, heartbeat_s=2); cfg['hires'].update(chains=6); cp = root / 'cfg_tiny.json'; cp.write_text(json.dumps(cfg, indent=1))
        cfg, res = self._run(cp, out); S = res['selection']; ext = res['extension']
        self.assertEqual(set(ext), set(dstr.keys(cfg))); trig = [k for k, v in ext.items() if v['triggered']]
        print('\n  tiny: extension triggered for', trig, '; floor', {k: round(v['mean'], 4) for k, v in res['criterion_floor']['sets'].items()})
        self.assertEqual({r['key'] for r in S.values()}, set(dstr.keys(cfg)) | {k + '-ext' for k in trig})
        for n, r in S.items():
            self.assertTrue(np.isfinite(r['chosen_score'])); self.assertIsNotNone(r['hires']); self.assertTrue(r['chosen_is_min'])
            if r['key'].endswith('-ext'):
                b = S[f"{dstr.base_key(r['key'])}_s{r['seed']}"]; self.assertEqual(len(r['candidates']), len(b['candidates']) + 1); self.assertTrue(r['candidates'][-1]['extension'])
                self.assertEqual(r['same_as_base'], r['chosen'] == b['chosen']); self.assertLessEqual(r['chosen_score'], b['chosen_score'])
                self.assertEqual((out / f'pred/{n}_P16_L16.npz').exists(), not r['same_as_base'])
                if r['same_as_base']:
                    self.assertEqual(dstr.lock.sha256(out / f'pred/models/{n}/net.pt'), dstr.lock.sha256(out / f"pred/models/{b['key']}_s{b['seed']}/net.pt"))
        self.assertTrue(trig, 'the smoke trigger (min_seeds 1) should fire for at least one key in this tiny run')
        self.assertEqual(res['seeds']['AR4-RF5-retrain'], [1, 2, 3]); self.assertEqual(res['P']['16']['contrasts']['E10_Ltr16_minus_retrain']['seeds'], [1, 2])
        for k in ('selection_summary', 'criterion_ranking', 'selection_rule', 'stationarity_summary', 'primary_family', 'confirmation_candidates'):
            self.assertTrue(res[k], k)
        self.assertIn('simplest_tied', res['selection_rule']['by']['selection']); self.assertIn('hires', res['criterion_ranking']['retrain']['by'])
        u = res['P']['16']['units']['AR1-RF3_s1']; self.assertIn('E_m2_phase', u); self.assertNotIn('E_m2', u)
        self.assertEqual(res['P']['16']['contrasts']['DP_RF5']['seeds'], [1, 2, 3]); self.assertEqual(json.loads((out / 'pred/models/AR4-RF5-D4P_s1/net.manifest.json').read_text())['hidden'], 97)
        md = (out / 'score.md').read_text()
        for x in ('signed loop-area error r', 'Internal structure rule', 'DECISION: F0 =', 'criterion noise floor', 'E_m2_phase', 'subset', 'Primary family', 'confirmation stage candidates', 'STEADY STATE'):
            self.assertIn(x, md)
        shutil.copyfile(out / 'score.md', SCR / 'tiny_score.md')
        # the restructured training path leaves the frozen recipe unchanged: the plain frozen select_and_train call on the same
        # data gives the same candidates, rollout scores, choice and weights (CPU is deterministic)
        from h2hlib.kernels import select_and_train as sat
        for key, seed in (('AR1-RF3', 1), ('AR4-RF5-noq', 2), ('AR4-RF5-D4P', 1)):
            C = dstr.contract_of(cfg); data_ = C.training_data(dstr.train_sizes_of(cfg, key), quench=dstr.train_on_quench_of(cfg, key)); cache = root / f'plain_{key}_{seed}'
            k, sel = sat(dstr.factory_of(dstr.spec(cfg, key), dstr.arch_of(cfg, key)), data_, cfg['train']['selection'], seed, quench_fraction=cfg['train']['quench_fraction'], cache=cache)
            pub = json.loads((out / f'pred/models/{key}_s{seed}/selection.json').read_text()); net = torch.load(out / f'pred/models/{key}_s{seed}/net.pt', map_location=DEV)
            self.assertEqual(pub['chosen'], sel['chosen'], key); self.assertEqual(pub['rollout_val'], sel['rollout_val'], key); self.assertEqual(pub['expansion'], sel['expansion'])
            self.assertEqual([(c['name'], c['val_nll']) for c in pub['candidates']], [(c['name'], c['val_nll']) for c in sel['candidates']])
            self.assertTrue(all(torch.equal(v, net[n]) for n, v in k.emu.state_dict().items()), key)
        # r2 confirmation stage on contract B
        cand = res['confirmation_candidates']; F0 = res['selection_rule']['by']['selection']['decision']['F0']; self.assertIn('AR4-RF5', cand); self.assertIn(F0, cand); self.assertGreaterEqual(len(cand), 2)
        print('  tiny: rule decision', res['selection_rule']['by']['selection']['decision'], '; eligible periods', res['selection_rule']['eligible_periods']); cp1 = root / 'cfg_confirm_c1.json'
        c1 = dstr.stage_confirmcfg(json.loads(cp.read_text()), out, 1, cp1); txt = cp1.read_text(); dstr.stage_confirmcfg(json.loads(cp.read_text()), out, 1, cp1); self.assertEqual(cp1.read_text(), txt)
        cp1.write_text(txt + ' '); self.assertRaises(RuntimeError, dstr.stage_confirmcfg, json.loads(cp.read_text()), out, 1, cp1); cp1.write_text(txt)
        self.assertEqual(list(c1['structures']), cand); self.assertEqual(c1['stage']['F0'], F0); out1 = root / 'OUT_c1'; cfg1, res1 = self._run(cp1, out1)
        self.assertEqual(res1['stage']['candidates'], cand); self.assertEqual(set(res1['seeds']), set(dstr.keys(cfg1, out1)))
        self.assertNotEqual(res1['binding']['lock_sha256'], res['binding']['lock_sha256'])
        self.assertRaisesRegex(RuntimeError, 'needs the confirmation runs', dstr.stage_confirm_summary, json.loads(cp.read_text()), out, {})   # MINOR 5: every configured contract
        cs = dstr.stage_confirm_summary(json.loads(cp.read_text()), out, {1: out1}); C0 = [s for s in cand if s != F0][0]
        self.assertEqual(cs['F0'], F0); self.assertEqual(cs['primary']['family_size'], len(cand) - 1); t = cs['tests'][C0]['E_m2_phase']
        self.assertEqual(set(t['per_contract']), {'0', '1'}); self.assertIn(cs['decision']['branch'], ('F0_confirmed', 'confirmation_replaces'))
        d1 = np.mean([np.array([res1['P'][P]['units'][f'{C0}_s{s}']['E_m2_phase']['point'] - res1['P'][P]['units'][f'{F0}_s{s}']['E_m2_phase']['point'] for s in (1, 2)]) for P in res1['P']], 0)
        self.assertAlmostEqual(t['per_contract']['1']['composite_all_units']['mean'], float(d1.mean()))
        el = dstr.eligible_periods(res1)
        if el:   # steady-state evidence exists in this toy run: the confirmatory composite uses only the eligible periods and units
            self.assertEqual(t['per_contract']['1']['eligible_periods'], el); self.assertEqual(t['confirmatory']['n_groups'], 1 if t['confirmatory']['mean'] is not None else 0)
        else:    # no stationary reference (the usual case at these toy sizes): no steady-state group, the primary test is missing, F0 stands
            self.assertEqual(t['confirmatory']['n_groups'], 0); self.assertIn(C0, cs['primary']['missing']); self.assertEqual(cs['decision']['final'], F0)
        self.assertRaises(RuntimeError, dstr.stage_confirm_summary, json.loads(cp.read_text()), out, {1: out})        # a directory that is not a confirmation run of this result
        shutil.copyfile(out / 'confirm_summary.md', SCR / 'tiny_confirm_summary.md')


if __name__ == '__main__':
    SCR.mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=2)
