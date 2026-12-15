"""Tests for E4 tau_rf (taurf.py). Frozen inputs (headtohead, driven_xi, drive_structure, factorial) are only read.

  CPU:   CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu python -B tests_taurf.py          (time-unit context, conversions, jobs, data
                                                                                  generation on a tiny contract, estimators,
                                                                                  N13 import checks, launcher / freeze list)
  TINY:  TAURF_TINY=1 (CPU is enough, a few minutes)                             (+ end-to-end pipeline on a tiny synthetic
                                                                                  contract with a fabricated N13 output)
Scratch output goes to $TAURF_SCRATCH (default: a fresh temporary directory).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import taurf  # noqa: E402
import dstr  # noqa: E402
import time  # noqa: E402
from h2hlib.kernels import chain_split  # noqa: E402
import dxi  # noqa: E402
import proto  # noqa: E402
from h2hlib import contract as h2c, rollout as h2r, sim as h2s, lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402

CFG = json.loads((HERE / 'cfg.json').read_text())
N13 = json.loads((HERE.parent / 'drive_structure' / 'cfg.json').read_text())
SCR = Path(os.environ.get('TAURF_SCRATCH') or tempfile.mkdtemp(prefix='taurf_tests_'))
taurf.frt.LOCAL_ROOT = Path(tempfile.mkdtemp(prefix='taurf_locks_'))   # host-local lock root of the tests (never the production one)
CC = dict(J2=0.0, sizes=[8, 16, 24], T_wide=[1.8, 2.1, 2.3, 2.6, 3.0, 3.4], fine_rel=[-0.02, 0.0, 0.02], pilot_L=16, pilot_U=0.61, chains=12,
          burn_sweeps={'8': 200, '16': 200, '24': 300}, nframes={'8': 40, '16': 40, '24': 40}, quench=dict(Tq=2.2691853, chains=16, t_max=80))
_C0 = {}


def tiny_contract0():
    """A tiny 'contract 0' made by the frozen generator at the reference time unit (once per test process)."""
    if 'd' not in _C0:
        d = SCR / f'c0_{os.getpid()}'; shutil.rmtree(d, ignore_errors=True); h2c.generate(CC, d); _C0['d'] = d
    return _C0['d']


def tiny_cfg(root, **kw):
    c0 = tiny_contract0(); cfg = json.loads(json.dumps(CFG))
    cfg.update(smoke=True, name='E4 TINY (tests only)', rng_root='tau_rf_e4_tiny', contract0=str(c0), contract0_id=contract_id(c0), seeds=[1, 2], L=16, chains=24, burn=20,
               nboot=20, n_halfsplit=10, periods=[dict(P=16, n=8, window_start=4, rec_every=2), dict(P=32, n=6, window_start=3, rec_every=4)],
               taus={'1': dict(mode='train', structures=['AR4-RF3', 'AR4-RF5-H2']), '2': dict(mode='n13', structures=['AR4-RF3', 'AR4-RF5']),
                     '4': dict(mode='train', structures=['AR4-RF3', 'AR4-RF5'], arms={'AR4-RF5-D4P': CFG['taus']['4']['arms']['AR4-RF5-D4P']})})
    # N13 has AR4-RF3 seed 1 only and AR4-RF5-retrain seeds 1-2: tau = 2 AR4-RF3 seed 2 is trained here (the r1 path)
    cfg['n13'] = dict(out=str(Path(root) / 'N13_OUT'), cfg='unused', keys={'AR4-RF3': 'AR4-RF3', 'AR4-RF5': 'AR4-RF5-retrain'}, seeds={'AR4-RF3': [1], 'AR4-RF5-retrain': [1, 2]})
    cfg['train']['selection'].update(lr=[0.002], iters=[10, 20], eval_every=20, rollout=dict(chains=4, burn=10, nrec=20))
    cfg['dyn'].update(T_lo=2.0, T_hi=2.7, chains=6, burn=10, quench_chains=12, quench_times=[4, 8, 16, 32], tau_min_sweeps=0)
    cfg['contrasts']['cross'] = {'LC1': dict(terms=[[1, 'AR4-RF3', 1], [2, 'AR4-RF3', -1]], text='tau 1 - tau 2 at RF3', prediction='test'),
                                 'INT': dict(terms=[[4, 'AR4-RF5', 1], [4, 'AR4-RF3', -1], [2, 'AR4-RF5', -1], [2, 'AR4-RF3', 1]], text='interaction', prediction='test')}
    cfg['jobs'].update(poll_s=1, heartbeat_s=2, exclusive_card=False, min_free_gb=0)
    cfg['jobs']['ram'] = dict(CFG['jobs']['ram'], reserve_gb=0, plan_gb=dict(gen=0.01, train=0.01, dyn=0.01, emu=0.01, truth=0.01)); cfg.update(kw)
    return cfg


class TimeUnit(unittest.TestCase):
    def test_holders_are_the_audited_list(self):
        self.assertEqual(sorted(set(taurf.tau_holders()) - set(taurf.TAU_ALLOWED_EXTRA)), sorted(taurf.TAU_MODULES))
        for n in taurf.TAU_MODULES:
            self.assertEqual(sys.modules[n].TAU, 2)

    def test_no_default_argument_or_derived_constant_uses_tau(self):
        """Every use of TAU in the reused code is a call-time global lookup (ast): TAU appears in no default argument, no
        decorator and no module- or class-level statement other than its definition `TAU = 2` and its imports."""
        import ast
        uses = lambda node: any(isinstance(x, ast.Name) and x.id == 'TAU' for x in ast.walk(node))
        n_use = 0
        for f in (h2s.__file__, h2c.__file__, h2r.__file__, proto.__file__, dxi.__file__, dstr.__file__):
            tree = ast.parse(Path(f).read_text())
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    a = node.args
                    for d in list(a.defaults) + [x for x in a.kw_defaults if x is not None] + list(getattr(node, 'decorator_list', [])):
                        self.assertFalse(uses(d), (f, node.lineno))
                    n_use += sum(uses(x) for x in (node.body if isinstance(node.body, list) else [node.body]))
                if isinstance(node, (ast.Module, ast.ClassDef)):
                    for st in node.body:
                        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                            continue
                        if uses(st):
                            self.assertEqual(ast.unparse(st), 'TAU = 2', (f, st.lineno))
        self.assertGreater(n_use, 8)                    # the uses exist and are all inside function bodies

    def test_context_sets_and_restores(self):
        with taurf.tau_ctx(4):
            self.assertTrue(all(sys.modules[n].TAU == 4 for n in taurf.TAU_MODULES))
            with self.assertRaises(RuntimeError):
                with taurf.tau_ctx(1):
                    pass
        self.assertTrue(all(sys.modules[n].TAU == 2 for n in taurf.TAU_MODULES))
        with self.assertRaises(ZeroDivisionError):
            with taurf.tau_ctx(1):
                1 / 0
        self.assertTrue(all(sys.modules[n].TAU == 2 for n in taurf.TAU_MODULES))
        h2s.TAU = 3                                    # a leaked value is refused on entry
        try:
            with self.assertRaises(RuntimeError):
                with taurf.tau_ctx(1):
                    pass
        finally:
            h2s.TAU = 2

    def test_micro_run_and_schedule_follow_tau(self):
        class SM:
            n = 0

            def step(s, x):
                s.n += 1; return x
        for tau in (1, 2, 4):
            sm = SM()
            with taurf.tau_ctx(tau):
                h2r.micro_run(sm, 0, 5, None, lambda k, x: None)
                p = dict(kind='periodic', T_mid=2.27, amp=.25, period=16, n_periods=2, rec_every=1)
                Tk, rec, ts = proto.schedule(p)
            self.assertEqual(sm.n, 5 * tau); self.assertEqual(len(Tk), 32 // tau); self.assertEqual(ts[0], tau)
            np.testing.assert_allclose(Tk, 2.27 + .25 * np.sin(2 * np.pi * (tau * np.arange(32 // tau) + tau / 2) / 16))

    def test_truth_is_the_same_microscopic_run_at_every_tau(self):
        """A constant-temperature 'drive' (amp 0): the microscopic run recorded every 4 sweeps is bitwise the same at
        tau = 1 (rec_every 4), 2 (rec_every 2) and 4 (rec_every 1): same RNG stream, same sweeps, only the block length."""
        out = {}
        for tau, re_ in ((1, 4), (2, 2), (4, 1)):
            p = dict(name='c', kind='periodic', T_mid=2.3, amp=0., period=16, n_periods=3, rec_every=re_, burn=8 // tau, window_start=1)
            with taurf.tau_ctx(tau):
                out[tau] = dxi.run_driven('truth', None, 16, p, 6, 8 // tau, ('t', 'truth', 16), segmented=False)
        for tau in (1, 4):
            self.assertTrue(np.array_equal(out[tau]['t'], out[2]['t'])); self.assertTrue(np.array_equal(out[tau]['m'], out[2]['m']))
            self.assertTrue(np.array_equal(out[tau]['S10'], out[2]['S10'], equal_nan=True))


class Design(unittest.TestCase):
    def test_recipe_and_n13_equalities(self):
        taurf.recipe_check(CFG)
        for k in ('train_sizes', 'train_on_quench', 'quench_fraction', 'selection', 'recipe_ref'):
            self.assertEqual(CFG['train'][k], N13['train'][k], k)
        for k in ('drive', 'periods', 'burn', 'chains', 'L', 'periodic', 'thresholds', 'nboot', 'n_halfsplit', 'fft_chunk'):
            self.assertEqual(CFG[k], N13[k], k)
        v = taurf.view(CFG, '/nonexistent', 2)       # the reference tau view is the N13 design
        self.assertEqual(v['train']['selection'], N13['train']['selection']); self.assertEqual(v['periods'], N13['periods']); self.assertEqual(v['burn'], N13['burn'])

    def test_recipe_check_refuses(self):
        for f in (lambda c: c['train']['selection'].update(lr=[0.001]), lambda c: c.update(burn=6001), lambda c: c['periods'][0].update(n=10),
                  lambda c: c['taus']['1']['structures'].append('AR4-RF5-H1'), lambda c: c['taus']['2'].update(mode='train'),
                  lambda c: c['taus'].update({'3': dict(mode='train', structures=['AR4-RF3'])}), lambda c: c['dyn'].update(quench_times=[2, 4]),
                  lambda c: c['n13']['keys'].update({'AR4-RF3': 'nope'}), lambda c: c['n13']['keys'].update({'AR4-RF5': 'AR4-RF5-noq'}),
                  lambda c: c['n13']['keys'].update({'AR4-RF5': 'AR4-RF5-D4'}), lambda c: c['n13']['keys'].update({'AR4-RF7': 'AR4-RF9'}),
                  lambda c: c['n13']['seeds'].update({'AR4-RF3': [1, 2, 3]}), lambda c: c['taus']['4']['structures'].append('AR4-RF3'),
                  lambda c: c['taus']['4']['arms']['AR4-RF5-D4P']['arch'].update(hidden=96), lambda c: c['taus']['4']['arms']['AR4-RF5-D4P'].update(struct='AR4-RF7'),
                  lambda c: c['jobs'].pop('ram'), lambda c: c['matched_control'].update(target_params=100000)):
            bad = json.loads(json.dumps(CFG)); f(bad)
            self.assertRaises(RuntimeError, taurf.recipe_check, bad)

    def test_same_physical_lengths_for_every_tau(self):
        ref = {}
        for tau in (1, 2, 4):
            v = taurf.view(CFG, '/nonexistent', tau)
            self.assertEqual(v['burn'] * tau, 12000); self.assertEqual(v['train']['selection']['rollout']['burn'] * tau, 4000); self.assertEqual(v['train']['selection']['rollout']['nrec'] * tau, 8000)
            self.assertEqual(v['rng_root'], f'tau_rf_e4|tau{tau}'); self.assertEqual(v['boot_label'], f'tau_rf_boot|tau{tau}')
            for r in v['periods']:
                with taurf.tau_ctx(tau):
                    p = dxi.proto_of(v, r['P']); Tk, rec, ts = proto.schedule(p)
                self.assertEqual(taurf.n_blocks(v, r, tau), (v['burn'] + len(Tk), len(rec)))
                if tau == 2:
                    ref[r['P']] = ts
                self.assertEqual(dxi.window(p), list(range(r['window_start'], r['n'])))
            if tau != 2:
                for r in v['periods']:
                    with taurf.tau_ctx(tau):
                        ts = proto.schedule(dxi.proto_of(v, r['P']))[2]
                    self.assertTrue(np.array_equal(ts, ref.get(r['P'], ts)))
        for tau in (1, 4):                              # record times equal the reference tau's (ref filled at tau 2)
            v = taurf.view(CFG, '/nonexistent', tau)
            for r in v['periods']:
                with taurf.tau_ctx(tau):
                    self.assertTrue(np.array_equal(proto.schedule(dxi.proto_of(v, r['P']))[2], ref[r['P']]))
        self.assertRaises(ValueError, taurf.scale, 3, 4)

    def test_jobs_and_seeds(self):
        J = taurf.jobs(CFG, '/nonexistent'); n = lambda s, t=None: sum(j['stage'] == s and (t is None or j['tau'] == t) for j in J)
        # 6 structures per tau x 6 seeds = 36 models per tau; tau 2: every cell is an N13 checkpoint (frozen N13 r2c: seeds 1-6 for every key)
        self.assertEqual((n('gen'), n('train'), n('dyn'), n('emu'), n('truth')), (2, 84, 120, 360, 9))   # tau 4: 6 structures + 2 capacity-matched arms
        self.assertEqual((n('train', 2), n('emu', 2), n('truth', 2), n('dyn', 2)), (0, 108, 3, 36))
        self.assertEqual(sum(bool(j.get('n13')) for j in J if j['stage'] == 'emu'), 36 * 3)
        self.assertEqual(len({j['uid'] for j in J}), len(J))
        for j in J:
            if j['stage'] == 'train':
                self.assertEqual(j['deps'], ['gen'] if j['tau'] != 2 else [])
            if j['stage'] in ('emu', 'dyn'):
                self.assertEqual(j['deps'], [] if j.get('n13') else [f"train_{j['role']}"]); self.assertEqual(bool(j.get('n13')), j['tau'] == 2)
        # seeds 1-6 everywhere; the N13 seed map is N13's; every RNG stream label differs from N13's
        self.assertEqual(CFG['seeds'], [1, 2, 3, 4, 5, 6]); self.assertEqual([len(taurf.models(CFG, t)) for t in (1, 2, 4)], [36, 36, 48])
        for k, v in CFG['n13']['seeds'].items():
            self.assertEqual(v, dstr.seeds_of(N13, k))
        self.assertNotEqual(CFG['rng_root'], N13['rng_root']); self.assertNotEqual(CFG['boot_label'], N13['boot_label'])
        self.assertFalse(any(k.endswith('-ext') for k in CFG['n13']['keys'].values()))

    def test_final_model_expansion(self):
        self.assertIs(taurf.expand(CFG), CFG)                                 # empty list: unchanged
        c = json.loads(json.dumps(CFG)); c['final_model'].update(structures=['AR1-RF5', 'AR4-RF7'])
        e = taurf.expand(c); taurf.recipe_check(e); self.assertEqual(e['n13']['seeds']['AR1-RF5'], dstr.seeds_of(N13, 'AR1-RF5'))
        self.assertEqual([j for j in taurf.jobs(e, '/nonexistent') if j['stage'] == 'train' and j['tau'] == 2], [])     # frozen N13 has all six seeds
        c['final_model'].update(n13_seeds={'AR1-RF5': [1, 2, 3]}); self.assertRaises(RuntimeError, taurf.recipe_check, taurf.expand(c))   # not N13's seed table
        c = dict(c, smoke=True)                                                                                  # (smoke: the path of a key N13 has fewer seeds for)
        e = taurf.expand(c); taurf.recipe_check(e); self.assertEqual(e['final_model_applied'], ['AR1-RF5', 'AR4-RF7'])
        for t in ('1', '2', '4'):
            self.assertEqual(e['taus'][t]['structures'].count('AR1-RF5'), 1); self.assertEqual(e['taus'][t]['structures'].count('AR4-RF7'), 1)
        self.assertEqual(e['n13']['keys']['AR1-RF5'], 'AR1-RF5'); self.assertEqual(e['n13']['seeds']['AR1-RF5'], [1, 2, 3])
        J = taurf.jobs(e, '/nonexistent'); tr = sorted(j['role'] for j in J if j['stage'] == 'train' and j['tau'] == 2)
        self.assertEqual(tr, ['AR1-RF5_s4', 'AR1-RF5_s5', 'AR1-RF5_s6'])
        c['final_model'].update(structures=['AR1-RF7'], n13_seeds={}); self.assertEqual(taurf.expand(c)['n13']['seeds']['AR1-RF7'], dstr.seeds_of(N13, 'AR1-RF7'))   # from N13's cfg

    def test_contrasts_refer_to_existing_cells(self):
        for tau in (1, 2, 4):
            for c in taurf.within_contrasts(CFG, tau).values():
                self.assertAlmostEqual(sum(c['terms'].values()), 0)
        self.assertEqual(sorted(taurf.within_contrasts(CFG, 4)), ['H2_RF5', 'H2_RF9', 'RF5D4PvRF5', 'RF5v3', 'RF7D4PvRF7', 'RF7v5', 'RF9v3', 'RF9v5', 'RF9v7', 'RF9vRF5D4P', 'RF9vRF7D4P'])
        self.assertNotIn('RF9vRF5D4P', taurf.within_contrasts(CFG, 2))
        for c in CFG['contrasts']['cross'].values():
            self.assertAlmostEqual(sum(t[2] for t in c['terms']), 0)
            for tau, st, _ in c['terms']:
                self.assertIn(st, taurf.keys_of(CFG, tau))

    def test_cost_estimate(self):
        b = json.loads((HERE.parent / 'drive_structure' / 'OUT_bench' / 'bench.json').read_text()); e = taurf.estimate(CFG, b)
        print('\n  estimate GPU-h', round(e['total'], 1), {k: round(v, 1) for k, v in e['by_stage'].items()}, 'longest', e['longest'])
        self.assertTrue(1100 < e['total'] < 1350); self.assertAlmostEqual(e['by_cell']['tau4 AR4-RF5-D4P'], 53.9, delta=1.)
        j2 = dict(tau=2, stage='emu', role='AR4-RF5_s1', blocks=10800, nrec=2400)      # at tau 2 the conversion is N13's own estimate
        self.assertAlmostEqual(taurf.estimate_job(CFG, j2, b), b['jobs']['AR4-RF5-retrain_s1_P200_L128']['hours'], places=6)
        j2 = dict(tau=2, stage='train', role='AR4-RF9_s1'); self.assertAlmostEqual(taurf.estimate_job(CFG, j2, b), b['jobs']['train_AR4-RF9_s1']['hours'], places=6)


class Data(unittest.TestCase):
    def test_generator_equals_frozen_at_reference_tau_and_same_chains_at_other_taus(self):
        root = SCR / f'gen_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); c0 = tiny_contract0(); cfg = tiny_cfg(root)
        cfg['taus']['2']['mode'] = 'train'                                   # only to let generate() write a tau = 2 copy
        m0 = json.loads((c0 / 'contract.json').read_text())
        for tau in (1, 2, 4):
            taurf.generate(cfg, root, tau, say=lambda s: None); d = root / 'contracts' / f'tau{tau}'; m = json.loads((d / 'contract.json').read_text())
            self.assertEqual(sorted(m['files']), sorted(m0['files'])); self.assertEqual(m['T_fine'], m0['T_fine']); self.assertEqual(m['tau'], tau)
            self.assertEqual(set(m['same_trajectory_as_contract0'].values()), {1.0}, m['same_trajectory_as_contract0'])
            C = Contract(d, verify=True); self.assertEqual(C.sizes, [8, 16, 24])
            for n in m0['files']:
                a, b = torch.load(d / n), torch.load(c0 / n)
                self.assertTrue(torch.equal(a['T'], b['T'])); self.assertEqual(a['frame_sweeps'], tau)
                if n.startswith('eq'):
                    self.assertEqual(a['frames'].shape[0] * tau, b['frames'].shape[0] * 2)          # same microscopic span
                else:
                    self.assertEqual(a['frames'].shape[0], 80 // tau + 1); self.assertEqual(a['t_sweeps'][-1], 80)
                if tau == 2:
                    self.assertTrue(torch.equal(a['frames'], b['frames']))                          # bitwise the frozen generator's output
            self.assertEqual(len(C.training_data([16, 24], quench=True)), 4)
        self.assertTrue(all(sys.modules[n].TAU == 2 for n in taurf.TAU_MODULES))
        cc, tf, _ = taurf.contract_cfg(CFG, 1); c0r = json.loads((taurf.resolve(CFG['contract0']) / 'contract.json').read_text())
        self.assertEqual(cc['nframes'], {'8': 4000, '16': 4000, '24': 4000}); self.assertEqual(tf, c0r['T_fine']); self.assertEqual(cc['seed'], 0)
        self.assertEqual({k: v for k, v in cc.items() if k != 'nframes'}, {k: v for k, v in c0r['cfg'].items() if k != 'nframes'})
        self.assertEqual(taurf.contract_cfg(CFG, 4)[0]['nframes'], {'8': 1000, '16': 1000, '24': 1000})

    def test_same_trajectory_detects_a_difference(self):
        c0 = tiny_contract0(); a = torch.load(c0 / 'eq_wide_L16.pt'); b = dict(a, frames=a['frames'].clone()); b['frames'][3, 0, 0, 0] += 1
        self.assertEqual(taurf.same_trajectory(a, a, 2), 1.0); self.assertLess(taurf.same_trajectory(b, a, 2), 1.0)
        self.assertIsNone(taurf.same_trajectory(a, a, 3))


class Estimators(unittest.TestCase):
    def test_tau_int_in_sweeps_does_not_depend_on_the_record_interval(self):
        rs = np.random.RandomState(0); n, B, phi = 40000, 64, 0.98; x = np.zeros((n, B)); e = rs.randn(n, B)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        m = np.sqrt(np.abs(x) + 1.)                                      # tau_m2 analyses m^2 = |x| + 1
        t1, c1 = taurf.tau_m2(m, 1); t2, c2 = taurf.tau_m2(m[::2], 2); t4, c4 = taurf.tau_m2(m[::4], 4)
        print('\n  tau_int(m^2) in sweeps at record interval 1, 2, 4:', round(t1, 2), round(t2, 2), round(t4, 2))
        self.assertTrue(c1 and c2 and c4); self.assertLess(abs(np.log(t2 / t1)), .08); self.assertLess(abs(np.log(t4 / t1)), .08)

    def test_dyn_scores(self):
        d = dict(T_L16=np.array([2.1, 2.3]), tau_emu_L16=np.array([20., 40.]), tau_val_L16=np.array([10., 40.]), tau_trn_L16=np.array([10., 44.]), closed_L16=np.array([True, True]),
                 T_L24=np.array([2.3]), tau_emu_L24=np.array([999.]), tau_val_L24=np.array([1.]), tau_trn_L24=np.array([1.]), closed_L24=np.array([False]),
                 q_t_L16=np.array([4, 8]), q_m2_emu_L16=np.array([.1, .2]) * np.e, q_m2_val_L16=np.array([.1, .2]), q_m2_trn_L16=np.array([.1, .2]))
        s = taurf.dyn_scores(d)
        self.assertEqual(s['n_cells'], 2); self.assertAlmostEqual(s['D_tau'], np.log(2) / 2); self.assertAlmostEqual(s['B_tau'], np.log(2) / 2)
        self.assertAlmostEqual(s['D_tau_floor'], np.log(1.1) / 2); self.assertAlmostEqual(s['Q'], 1.0); self.assertAlmostEqual(s['Q_floor'], 0.0)

    def _U(self, f):
        U = {}
        for tau in (1, 2, 4):
            U[tau] = {str(r['P']): {f'{st}_s{k}': dict(abs_r=dict(point=f(tau, dstr.struct_of(st)['rf'], k)), E_m2_phase=dict(point=f(tau, dstr.struct_of(st)['rf'], k)), scored=True, eligible=True)
                                    for st in CFG['taus'][str(tau)]['structures'] for k in CFG['seeds']} for r in CFG['periods']}
        return U

    def test_rf_min_and_cross_contrasts(self):
        # light-cone-shaped errors: X is large while RF < 2 tau + 1 and flat (small seed jitter) once RF >= 2 tau + 1
        # (a seed effect shared by all structures; three seeds cannot carry a noise test of the 2-SE rule)
        U = self._U(lambda tau, rf, k: (1.0 if rf < 2 * tau + 1 else 0.1) + 0.01 * k)
        for tau, want in ((1, 3), (2, 5), (4, 9)):
            r = taurf.rf_min(CFG, U, tau, 200, 'abs_r'); self.assertEqual(r['rf_min'], want, r); self.assertEqual(r['seeds'], [1, 2, 3, 4, 5, 6])
        c = CFG['contrasts']['cross']; X = lambda n: taurf.cross_contrast(CFG, U, c[n]['terms'], 200, 'abs_r')
        self.assertLess(abs(X('LC1_tau1_RF5v3')['mean']), .01); self.assertAlmostEqual(X('LC2_tau4_RF9v5')['mean'], -0.9, places=1)
        r = taurf.rf_min(CFG, U, 4, 200, 'abs_r'); self.assertEqual([r['diffs'][s]['tied'] for s in r['structures']], [False, False, False, True]); self.assertEqual(r['best_rf'], 9)
        self.assertGreater(X('INT_5v3_tau1_vs_2')['mean'], .8); self.assertLess(X('INT_9v5_tau4_vs_2')['mean'], -.8)
        self.assertEqual(X('INT_9v5_tau4_vs_2')['df'], 5); self.assertEqual(len(X('MATCH_tau4')['per_seed']), 6); self.assertEqual(X('MEM_tau4_RF9')['df'], 5)
        # both-sides eligibility: a unit that is not eligible drops its seed from the steady-state reading only
        U[4]['200']['AR4-RF9_s2']['eligible'] = False; U[4]['200']['AR4-RF5_s5']['eligible'] = False
        a, st_ = (taurf.cross_contrast(CFG, U, c['LC2_tau4_RF9v5']['terms'], 200, 'abs_r', e) for e in (False, True))
        self.assertEqual(a['seeds'], [1, 2, 3, 4, 5, 6]); self.assertEqual(st_['seeds'], [1, 3, 4, 6]); self.assertEqual(st_['class'], 'steady_state'); self.assertEqual(a['class'], 'includes_finite_window')
        self.assertEqual(taurf.rf_min(CFG, U, 4, 200, 'abs_r', eligible_only=True)['rf_min'], 9)
        # no RF dependence at all: RF* = 3 everywhere
        U = self._U(lambda tau, rf, k: 0.2 + 1e-3 * k)   # identical differences of exactly 0: tied
        self.assertEqual([taurf.rf_min(CFG, U, t, 400, 'E_m2_phase')['rf_min'] for t in (1, 2, 4)], [3, 3, 3])


class N13Import(unittest.TestCase):
    def test_kernel_checks(self):
        root = SCR / f'imp_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); cfg = tiny_cfg(root); fake_n13_nets(cfg)
        k, sha = taurf.n13_kernel(cfg, 'AR4-RF5_s1'); self.assertEqual((k.hist, k.ar), (1, 4)); self.assertTrue(taurf.n13_lock_trusted(cfg))
        self.assertFalse(taurf.n13_ready(cfg, root / 'OUT'))
        out = Path(cfg['n13']['out']); mp = out / 'pred/models/AR4-RF5-retrain_s1/net.manifest.json'; man = json.loads(mp.read_text())
        for ch in (dict(contract_id='x'), dict(seed=2), dict(rf=3), dict(train_on_quench=False), dict(same_as_base=True), dict(arch=dict(rf_mode='fixeddepth', depth=4, hidden=64))):
            mp.write_text(json.dumps(dict(man, **ch))); self.assertRaises(RuntimeError, taurf.n13_kernel, cfg, 'AR4-RF5_s1')
        mp.write_text(json.dumps(man)); taurf.n13_kernel(cfg, 'AR4-RF5_s1')
        L = json.loads((out / 'LOCK.json').read_text()); L['predictions']['pred/models/AR4-RF5-retrain_s1/net.pt'] = '0' * 64; (out / 'LOCK.json').write_text(json.dumps(L))
        self.assertRaises(RuntimeError, taurf.n13_kernel, cfg, 'AR4-RF5_s1')
        self.assertFalse(taurf.from_n13(cfg, 2, 'AR4-RF3', 2)); self.assertTrue(taurf.from_n13(cfg, 2, 'AR4-RF5', 2)); self.assertFalse(taurf.from_n13(cfg, 4, 'AR4-RF5', 1))


def fake_n13_nets(cfg):
    """A fabricated N13 output directory: randomly initialised nets with dstr-style manifests and a LOCK.json listing them."""
    out = Path(cfg['n13']['out']); pred = {}
    for name, st, seed in [m for m in taurf.models(cfg, 2) if taurf.from_n13(cfg, 2, m[1], m[2])]:
        key = cfg['n13']['keys'][st]; d = out / 'pred' / 'models' / f'{key}_s{seed}'; d.mkdir(parents=True, exist_ok=True); s = dstr.struct_of(st)
        torch.manual_seed(100 + seed); k = dstr.factory_of(s)(); torch.save(k.emu.state_dict(), d / 'net.pt'); sha = lock.sha256(d / 'net.pt')
        (d / 'net.manifest.json').write_text(json.dumps(dict(net_sha256=sha, contract_id=cfg['contract0_id'], key=key, struct=st, seed=seed, train_sizes=cfg['train']['train_sizes'],
                                                             train_on_quench=True, **s)))
        (d / 'selection.json').write_text(json.dumps(dict(chosen=dict(name='cand_lr0.002_it20', lr=.002, iters=20, val_nll=1.2), rollout_val={'cand_lr0.002_it20': dict(score=.5)}, edge_flags_final=[])))
        pred[f'pred/models/{key}_s{seed}/net.pt'] = sha; pred[f'pred/models/{key}_s{seed}/selection.json'] = lock.sha256(d / 'selection.json')
        pred[f'pred/models/{key}_s{seed}/net.manifest.json'] = lock.sha256(d / 'net.manifest.json')
    write_n13_lock(out, pred)


def write_n13_lock(out, pred):
    """A fabricated N13 LOCK.json and its ledger entry (h2hlib.lock's format; the entry marks the lock complete)."""
    (out / 'LOCK.json').write_text(json.dumps(dict(predictions=pred)))
    with open(out / 'LOCK_LEDGER.txt', 'a') as f:
        f.write(f"2026-11-27 12:00:00 UTC {lock.sha256(out / 'LOCK.json')} {(out / 'LOCK.json').resolve()}\n")


needs_launcher = unittest.skipUnless((HERE / 'run_taurf.sh').is_file(), 'launch script not released')


class Launcher(unittest.TestCase):
    @needs_launcher
    def test_refuses_without_freeze_manifest(self):
        # Semantics: the LAUNCHER must refuse to start when its directory holds no FREEZE_MANIFEST.json. This is a property of
        # run_taurf.sh, not of the study's current state: once the study is frozen the real manifest exists (and must not be
        # moved), so the launcher is run as a copy whose HERE points to an empty scratch directory (no manifest -> exit 1 before
        # any freeze check, plan or tmux call). The real launcher's gate is checked statically.
        d = SCR / f'launcher_{os.getpid()}'; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        src = (HERE / 'run_taurf.sh').read_text(); self.assertEqual(src.count(f'HERE={HERE}\n'), 1)
        (d / 'run_taurf.sh').write_text(src.replace(f'HERE={HERE}\n', f'HERE={d}\n'))
        r = subprocess.run(['bash', str(d / 'run_taurf.sh')], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1); self.assertIn('FREEZE_MANIFEST.json missing', r.stdout); self.assertFalse((d / 'OUT').exists())
        self.assertIn('[ -f "$HERE/FREEZE_MANIFEST.json" ] || { echo "refusing: FREEZE_MANIFEST.json missing"; exit 1; }', src)

    def test_freeze_list_and_check(self):
        fl = taurf.freeze_list(HERE / 'cfg.json')
        self.assertFalse([f for f in fl if 'drive_structure/OUT/' in f])          # N13 outputs are verified at run time, not frozen
        for f in ('studies/drive_structure/cfg.json', 'studies/tau_rf/taurf.py', 'studies/tau_rf/PLAN.md', 'studies/tau_rf/cfg.json', 'studies/tau_rf/run_taurf.sh', 'studies/tau_rf/tests_taurf.py',
                  'studies/drive_structure/dstr.py', 'studies/driven_xi/dxi.py', 'studies/protocol/proto.py', 'studies/factorial/fmodel.py',
                  'studies/headtohead/h2hlib/contract.py', 'studies/headtohead/h2hlib/rollout.py', 'studies/headtohead/h2hlib/sim.py', 'studies/headtohead/h2hlib/kernels.py',
                  'studies/headtohead/MAIN_OUT/s0/contract/contract.json', 'studies/headtohead/MAIN_OUT/s0/cfg_effective.json'):
            self.assertIn(f, fl)
        # code / config hashes are not pinned in the released code: an incomplete or mismatching manifest gives a warning, not a refusal
        man = SCR / f'freeze_{os.getpid()}.json'; files = {f: lock.sha256(taurf.P3 / f) for f in fl if (taurf.P3 / f).is_file()}   # some listed files are not released
        man.write_text(json.dumps(dict(files=files))); self.assertEqual(taurf.freeze_check(man, HERE / 'cfg.json'), len(files))
        man.write_text(json.dumps(dict(files={k: v for k, v in files.items() if not k.endswith('dstr.py')})))
        self.assertWarnsRegex(UserWarning, 'does not list', taurf.freeze_check, man, HERE / 'cfg.json')
        man.write_text(json.dumps(dict(files=dict(files, **{'studies/tau_rf/taurf.py': '0' * 64}))))
        self.assertWarnsRegex(UserWarning, 'differ from the freeze manifest', taurf.freeze_check, man, HERE / 'cfg.json')

    @needs_launcher
    def test_launcher_never_kills_and_keeps_gpu5_out(self):
        s = (HERE / 'run_taurf.sh').read_text(); code = '\n'.join(ln for ln in s.splitlines() if not ln.lstrip().startswith('#'))
        for w in ('kill', 'pkill', 'killall'):
            self.assertNotIn(w, code)
        self.assertIn('GPU 5 is excluded', s); self.assertIn('freeze_check', s); self.assertIn('--query-compute-apps', s)
        self.assertIn('ssh "$NODE2"', s); self.assertIn('NODE2=user@198.51.100.2', s); self.assertIn('rc -eq 5', s); self.assertIn('rc -eq 4', s)
        self.assertIn('TAURF_NO_DRIVER=${TAURF_NO_DRIVER:-1} bash', s); self.assertIn('OUT/DRIVER_HOST', s)
        self.assertNotIn('ssh nodeB', code)


class AuditFixes(unittest.TestCase):
    """Internal audit (r3): host memory gate (B1), memory-light dyn loader, capacity-matched arms (M1), same-chain gate (M2),
    N13 input validation (M3), resolvable-cell rule (m1), RF* seed set (m2), single driver (m4), cleanup (m10), slow cards (m13)."""

    def test_ram_gate(self):
        root = SCR / f'ram_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); cfg = json.loads(json.dumps(CFG)); j = dict(stage='train', tau=1, uid='tau1/train_x')
        self.assertEqual(taurf.ram_plan(cfg, j), 30.); self.assertEqual(taurf.ram_plan(cfg, dict(stage='emu', tau=4, uid='x')), 4.)   # tau 1 train: 30 GB (raised from 26 by measurement)
        p, d = taurf.ram_reserve(cfg, root, j, 't1', avail=lambda: 59.); self.assertIsNone(p); self.assertFalse(d['granted'])          # 59 - 30 < 30
        p1, d = taurf.ram_reserve(cfg, root, j, 't2', avail=lambda: 60.); self.assertIsNotNone(p1)                                     # 60 - 30 >= 30
        p2, d = taurf.ram_reserve(cfg, root, j, 't3', avail=lambda: 60.); self.assertIsNone(p2); self.assertEqual(d['pending_gb'], 30.)  # the first one still allocating
        old = json.loads(p1.read_text()); p1.write_text(json.dumps(dict(old, mono=old['mono'] - 2 * cfg['jobs']['ram']['warm_s'])))     # warmed up: inside MemAvailable now
        p3, _ = taurf.ram_reserve(cfg, root, j, 't4', avail=lambda: 60.); self.assertIsNotNone(p3)
        dead = root / 'ram' / dxi.HOST / '999999.dead.json'; dead.write_text(json.dumps(dict(pid=999999, gb=100., boot_id=taurf.frt.boot_id(), mono=time.monotonic())))
        p4, d = taurf.ram_reserve(cfg, root, dict(stage='dyn', tau=4, uid='y'), 't5', avail=lambda: 60.); self.assertFalse(dead.exists())   # a dead process's reservation is void
        for p_ in (p1, p3, p4):
            taurf.ram_release(p_)
        self.assertEqual(list((root / 'ram' / dxi.HOST).glob('*.json')), [])

    def test_split_m_equals_the_recipe_split(self):
        c0 = tiny_contract0(); C = Contract(c0, verify=False)
        ents, man = taurf.split_m(C, [16, 24], .25, 20261020); self.assertEqual(C._cache, {})          # nothing kept in memory
        data = C.training_data([16, 24], quench=True); tr, va, man0 = chain_split(data, .25, 20261020)
        self.assertEqual([m['val_idx_sha256'] for m in man], [m['val_idx_sha256'] for m in man0]); self.assertEqual([m['entry'] for m in man], [0, 1, 2, 3])
        for (kind, L, nf, mt, Tt, mv, Tv), (ft, Tt0, _), (fv, Tv0, k0) in zip(ents, tr, va):
            self.assertEqual(kind, k0); self.assertEqual(nf, fv.shape[0]); self.assertEqual(L, 2 * fv.shape[-1])
            np.testing.assert_array_equal(mv, taurf.frames_m(fv)); np.testing.assert_array_equal(mt, taurf.frames_m(ft))
            np.testing.assert_array_equal(Tv, np.asarray(Tv0, float)); np.testing.assert_array_equal(Tt, np.asarray(Tt0, float))

    def test_capacity_matched_arms(self):
        v = taurf.view(CFG, '/nonexistent', 4); n13 = N13['arms']
        for a in ('AR4-RF5-D4P', 'AR4-RF7-D4P'):
            self.assertEqual(v['arms'][a]['arch'], n13[a]['arch']); self.assertEqual(dstr.spec(v, a), dstr.struct_of(n13[a]['struct']))
            k = dstr.factory_of(dstr.spec(v, a), dstr.arch_of(v, a))(); n = sum(p.numel() for p in k.emu.parameters())
            self.assertGreaterEqual(n, CFG['matched_control']['target_params']); self.assertLess(n, 1.05 * CFG['matched_control']['target_params'])
        n9 = sum(p.numel() for p in dstr.factory_of(dstr.struct_of('AR4-RF9'))().emu.parameters()); self.assertEqual(n9, CFG['matched_control']['target_params'])
        self.assertEqual(taurf.view(CFG, '/nonexistent', 1)['arms'], {})

    def test_same_chain_gate(self):
        root = SCR / f'sc_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True)
        for t, v in ((1, 1.0), (4, 1.0)):
            d = root / 'contracts' / f'tau{t}'; d.mkdir(parents=True); (d / 'contract.json').write_text(json.dumps(dict(same_trajectory_as_contract0={'eq_wide_L8': v, 'quench_L8': 1.0})))
        self.assertEqual(taurf.same_chain_gate(CFG, root), {})
        (root / 'contracts/tau4/contract.json').write_text(json.dumps(dict(same_trajectory_as_contract0={'eq_wide_L8': 0.9})))
        self.assertRaisesRegex(RuntimeError, 'not the same microscopic chains', taurf.same_chain_gate, CFG, root)
        self.assertEqual(taurf.same_chain_gate(dict(CFG, same_chains_required=False), root), {4: {'eq_wide_L8': 0.9}})   # an explicit decision

    def test_n13_validation(self):
        root = SCR / f'v13_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); cfg = tiny_cfg(root); out = root / 'OUT'
        self.assertIsNone(taurf.validate_n13(cfg, out))                                                         # no N13 lock
        fake_n13_nets(cfg); n13 = Path(cfg['n13']['out'])
        lines = (n13 / 'LOCK_LEDGER.txt').read_text(); (n13 / 'LOCK_LEDGER.txt').write_text('')
        self.assertIsNone(taurf.validate_n13(cfg, out)); self.assertFalse(taurf.n13_lock_trusted(cfg))          # LOCK.json present, no ledger entry: not trusted yet
        (n13 / 'LOCK_LEDGER.txt').write_text(lines)
        mp = n13 / 'pred/models/AR4-RF5-retrain_s2/net.manifest.json'; man = json.loads(mp.read_text()); mp.write_text(json.dumps(dict(man, seed=9)))
        self.assertRaises(RuntimeError, taurf.validate_n13, cfg, out); self.assertFalse(taurf.n13_ready(cfg, out))   # an input error: a study stop, no marker
        mp.write_text(json.dumps(man)); r = taurf.validate_n13(cfg, out); self.assertTrue(taurf.n13_ready(cfg, out))
        self.assertEqual(len(r['files']), 3 * 3);   # net, manifest, selection of each N13 checkpoint (R2B-C-M03)
        self.assertEqual(r['n13_lock_sha256'], lock.sha256(n13 / 'LOCK.json'))
        (out / taurf.N13_MARKER).unlink(); L = json.loads((n13 / 'LOCK.json').read_text())
        (n13 / 'pred').mkdir(exist_ok=True); (n13 / 'pred/FAILED_KEYS.json').write_text(json.dumps(dict(keys={'AR4-RF3': ['x']})))
        L['predictions']['pred/FAILED_KEYS.json'] = lock.sha256(n13 / 'pred/FAILED_KEYS.json'); (n13 / 'LOCK_LEDGER.txt').write_text(''); write_n13_lock(n13, L['predictions'])
        self.assertRaisesRegex(RuntimeError, 'FAILED_KEYS', taurf.validate_n13, cfg, out)

    def test_cell_rule_and_dyn_scores(self):
        d = dict(T_L16=np.array([2.1, 2.3]), tau_emu_L16=np.array([20., 40.]), tau_val_L16=np.array([4., 40.]), tau_trn_L16=np.array([4., 44.]), closed_L16=np.array([True, True]),
                 closed_val_L16=np.array([True, True]))
        self.assertEqual(taurf.cell_set(d, 10), {(16, 2.3)}); self.assertEqual(taurf.cell_set(d, 0), {(16, 2.1), (16, 2.3)})
        s = taurf.dyn_scores(d, taurf.cell_set(d, 10)); self.assertEqual(s['n_cells'], 1); self.assertAlmostEqual(s['D_tau'], 0.)
        self.assertEqual(taurf.dyn_scores(d)['n_cells'], 2)

    def test_rf_min_seed_set(self):
        U = {4: {'200': {f'{st}_s{k}': dict(abs_r=dict(point=(1. if dstr.struct_of(st)['rf'] < 9 else .1) + .01 * k), eligible=True) for st in CFG['taus']['4']['structures'] for k in CFG['seeds']}}}
        U[4]['200']['AR4-RF3_s1']['abs_r']['point'] = None
        r = taurf.rf_min(CFG, U, 4, 200, 'abs_r'); self.assertEqual(r['seeds'], [2, 3, 4, 5, 6]); self.assertEqual(r['seeds_dropped'], [1]); self.assertEqual(r['rf_min'], 9)
        for k in (2, 3, 4, 5):
            U[4]['200'][f'AR4-RF9_s{k}']['eligible'] = False
        r = taurf.rf_min(CFG, U, 4, 200, 'abs_r', eligible_only=True); self.assertIsNone(r['rf_min']); self.assertIn('fewer than 2 seeds', r['reason'])

    def test_single_driver_and_cleanup_and_slow_cards(self):
        root = SCR / f'drv_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
        final = root / 'contracts' / 'tau1'; final.parent.mkdir(parents=True)
        dead = final.parent / f'.tau1.{dxi.HOST}.999999.abc'; live = final.parent / f'.tau1.{dxi.HOST}.{os.getpid()}.abc'; far = final.parent / '.tau1.otherhost.12.abc'
        for d in (dead, live, far):
            d.mkdir()
        os.utime(far, (time.time() - 2 * 86400, time.time() - 2 * 86400))
        self.assertEqual(sorted(taurf.clean_private_dirs(final, CFG)), sorted([dead.name, far.name])); self.assertTrue(live.exists())
        cfg = tiny_cfg(root); sub = root / 'tau1'; (sub / 'done').mkdir(parents=True)
        J = [j for j in taurf.jobs(cfg, root) if j['stage'] == 'emu' and j['tau'] == 1 and j['P'] == 16][:1]
        J = [dict(J[0], id=f"{J[0]['id']}_{i}", uid=f"tau1/{J[0]['id']}_{i}") for i in range(4)]
        for i, j in enumerate(J):
            dxi._link_json(dxi.done_path(sub, j), dict(sha256='x', seconds_this_attempt=100 if i < 3 else 400, card_uuid=f'GPU-{i}'))
        w = taurf.slow_cards(cfg, root, J); self.assertEqual([x['card'] for x in w], ['GPU-3'])


class DoneFailedM05(unittest.TestCase):
    """M05 (Audit full-follow-ups audit): CUDA failure -> own checkpoint quarantined to ckpt/suspect/ -> another attempt
    succeeds -> score -> DONE. Cleanup removes only regular checkpoint files of the study's jobs, keeps ckpt/suspect/, never
    writes FAILED after DONE; driver re-entry and statuscheck share terminal_state."""

    def _setup(self, tag):
        root = SCR / f'm05_{tag}_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); cfg = tiny_cfg(root)
        j = [x for x in taurf.jobs(cfg, root) if x['tau'] == 1 and x['stage'] == 'emu'][0]; sub = taurf.sub_of(root, 1); ck = sub / 'ckpt'; ck.mkdir(parents=True)
        a = ck / f"{j['id']}.tokA.pt"; a.write_bytes(b'failed attempt')
        tb = 'Traceback (most recent call last):\nRuntimeError: CUDA error: an illegal memory access was encountered'
        self.assertEqual(taurf.frt.isolate_failed(sub, j, 'tokA', tb, log=lambda *_: None), 'cuda_error')   # the real quarantine
        self.assertTrue((ck / 'suspect' / a.name).is_file()); self.assertFalse(a.exists())
        b = ck / f"{j['id']}.tokB.pt"; b.write_bytes(b'retry, succeeded'); tmp = ck / f"{j['id']}.tokB.pt.{dxi.HOST}.123.tmp"; tmp.write_bytes(b'tmp')
        other = ck / 'notes.txt'; other.write_text('not a checkpoint')
        return root, cfg, j, ck

    def _drive(self, cfg, root):
        orig = taurf.advance
        def adv(cfg_, root_, cp_):     # every job and the score are complete (stage_score's output faked): the real success tail
            (Path(root_) / 'score.json').write_text('{}'); return taurf.finish_done(cfg_, Path(root_))
        taurf.advance = adv
        try:
            return taurf.driver(cfg, root, 'unused', poll=0)
        finally:
            taurf.advance = orig

    def test_fail_quarantine_retry_success_score_done(self):
        root, cfg, j, ck = self._setup('ok')
        self.assertEqual(self._drive(cfg, root), 0)
        self.assertTrue((root / 'DONE').exists()); self.assertFalse((root / 'FAILED').exists())
        self.assertEqual(taurf.terminal_state(root), 'done'); self.assertEqual(taurf.statuscheck(cfg, root), 0)
        self.assertEqual(sorted(p.name for p in ck.iterdir()), ['notes.txt', 'suspect'])                    # retry checkpoint + its temporary removed
        self.assertEqual((ck / 'suspect' / f"{j['id']}.tokA.pt").read_bytes(), b'failed attempt')           # quarantined evidence intact
        rep = json.loads((root / 'CLEANUP.json').read_text()); self.assertEqual(rep['errors'], []); self.assertEqual(len(rep['removed']), 2)
        self.assertIn('tau1/ckpt/suspect', rep['kept']); self.assertEqual(json.loads((root / 'STATUS.json').read_text())['stage'], 'done')
        self.assertEqual(self._drive(cfg, root), 0)                                                          # re-entry: DONE, nothing redone

    def test_cleanup_error_does_not_fail_the_study(self):
        root, cfg, j, ck = self._setup('err'); orig = Path.unlink
        def bad(self_, *a, **k):
            if self_.name.endswith('tokB.pt'):
                raise PermissionError('injected')
            return orig(self_, *a, **k)
        Path.unlink = bad
        try:
            rc = self._drive(cfg, root)
        finally:
            Path.unlink = orig
        self.assertEqual(rc, 0); self.assertTrue((root / 'DONE').exists()); self.assertFalse((root / 'FAILED').exists())
        self.assertEqual(taurf.statuscheck(cfg, root), 0); self.assertTrue((ck / f"{j['id']}.tokB.pt").exists())
        rep = json.loads((root / 'CLEANUP.json').read_text()); self.assertEqual(len(rep['errors']), 1); self.assertIn('injected', rep['errors'][0]['error'])
        self.assertEqual(json.loads((root / 'STATUS.json').read_text())['cleanup_errors'], 1)

    def test_done_and_failed_conflict_is_never_success(self):
        root, cfg, j, ck = self._setup('conf'); (root / 'DONE').write_text('x'); (root / 'FAILED').write_text('tb')
        self.assertEqual(taurf.terminal_state(root), 'conflict'); self.assertEqual(taurf.statuscheck(cfg, root), 2)
        self.assertEqual(taurf.driver(cfg, root, 'unused', poll=0), 2)
        self.assertTrue((root / 'DONE').exists() and (root / 'FAILED').exists()); self.assertEqual(list(root.glob('FAILED.prev.*')), [])   # nothing moved or deleted
        self.assertTrue((ck / f"{j['id']}.tokB.pt").exists())

    def test_only_failed_and_symlink_and_dir_named_like_ckpt(self):
        root, cfg, j, ck = self._setup('odd'); (root / 'FAILED').write_text('tb')
        self.assertEqual(taurf.terminal_state(root), 'failed'); self.assertEqual(taurf.statuscheck(cfg, root), 2)
        (root / 'FAILED').unlink(); d = ck / f"{j['id']}.tokC.pt"; d.mkdir(); (d / 'x').write_text('keep')
        ln = ck / f"{j['id']}.tokD.pt"; ln.symlink_to(ck / 'suspect' / f"{j['id']}.tokA.pt")
        rep = taurf.cleanup_ckpts(cfg, root)
        self.assertTrue((d / 'x').exists() and ln.is_symlink() and (ck / 'suspect' / f"{j['id']}.tokA.pt").exists())
        self.assertEqual(sorted(rep['removed']), sorted(f"tau1/ckpt/{n}" for n in (f"{j['id']}.tokB.pt", f"{j['id']}.tokB.pt.{dxi.HOST}.123.tmp")))


HOLD = """import sys, time; sys.dont_write_bytecode = True; sys.path.insert(0, %r)
import importlib.util as u; s = u.spec_from_file_location('frt_t', %r); frt = u.module_from_spec(s); s.loader.exec_module(frt); frt.LOCAL_ROOT = __import__('pathlib').Path(%r)
try:
    with frt.unique_driver(%r):
        print('GOT', flush=True); time.sleep(%f)
except BlockingIOError:
    print('REFUSED', flush=True)
"""


class AuditR2B(unittest.TestCase):
    """Audit r2-B regressions (audit/followups_r2b_20261127): each test fails on the code before the fix."""

    def _proc(self, out, hold):
        return subprocess.Popen([sys.executable, '-B', '-c', HOLD % (str(HERE), str(taurf.FRT_PY), str(taurf.frt.LOCAL_ROOT), str(out), hold)], stdout=subprocess.PIPE, text=True)

    def test_B01_one_driver_per_out(self):
        root = SCR / f'b01_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); cfg = tiny_cfg(root)
        a, b = self._proc(root / 'OUT', 3.0), self._proc(root / 'OUT', 3.0)                                       # two real processes race
        ra, rb = a.communicate(timeout=60)[0].strip(), b.communicate(timeout=60)[0].strip(); self.assertEqual(sorted([ra, rb]), ['GOT', 'REFUSED'])
        c = self._proc(root / 'OUT', 0.0); self.assertEqual(c.communicate(timeout=60)[0].strip(), 'GOT')            # re-entry after the owner ended
        with taurf.frt.unique_driver(root / 'OUT'):                                                                # this process holds the driver lock:
            self.assertEqual(taurf.driver(cfg, root / 'OUT', root / 'cfg.json', poll=0), 1)                       # the study's own driver() refuses (old claim_driver: same pid -> allowed)
        self.assertFalse((root / 'OUT' / 'FAILED').exists())
        k = self._proc(root / 'OUT', 30.0); time.sleep(2); k.kill(); k.wait()                                      # owner dies (its own child, killed by PID)
        self.assertEqual(self._proc(root / 'OUT', 0.0).communicate(timeout=60)[0].strip(), 'GOT')                 # the OS released the lock
        (root / 'OUT' / 'DRIVER_HOST').write_text('otherhost\n')
        self.assertRaisesRegex(RuntimeError, 'otherhost', lambda: taurf.frt.unique_driver(root / 'OUT').__enter__())   # foreign host refused

    def test_B02_failed_or_nonfinite_checkpoints_are_not_resumed(self):
        sub = SCR / f'b02_{os.getpid()}'; shutil.rmtree(sub, ignore_errors=True); (sub / 'ckpt').mkdir(parents=True)
        p = dict(name='c', kind='periodic', T_mid=2.3, amp=0.2, period=16, n_periods=4, rec_every=2, burn=8, window_start=1); j = dict(id='truth_P16_L16', L=16)
        lab = ('t', 'truth', 16); ref = dxi.run_driven('truth', None, 16, p, 6, 8, lab, segmented=False)
        good = sub / 'ckpt' / f"{j['id']}.tokA.pt"
        with self.assertRaises(dxi.Interrupted):
            dxi.run_driven('truth', None, 16, p, 6, 8, lab, ckpt=good, seg_max=4, stop_after=4, remove_ckpt=False)
        ck = torch.load(good, weights_only=False); bad = dict(ck, k=ck['k'] + 4); bad['R'] = {q: v.clone() for q, v in ck['R'].items()}; bad['R']['m'][0, 0] = float('nan')
        torch.save(bad, sub / 'ckpt' / f"{j['id']}.tokB.pt")                                                        # non-finite, furthest: the frozen runner would pick it
        torch.save(dict(ck, k=ck['k'] + 2), sub / 'ckpt' / f"{j['id']}.tokC.pt"); taurf.frt.isolate_failed(sub, j, 'tokC', 'RuntimeError: boom')   # finite, but a failed attempt
        self.assertEqual(len(dxi.ckpts_of(sub, j)), 3)                                                             # the old candidate list
        with taurf.frt.ckpt_guard(dstr):
            c = dstr.ckpts_of(sub, j)
        self.assertEqual([x.name for x in c], [good.name]); self.assertIs(dstr.ckpts_of, dxi.ckpts_of)
        got = dxi.run_driven('truth', None, 16, p, 6, 8, lab, ckpt=sub / 'ckpt' / 'new.pt', resume=c, seg_max=4)
        for k in ('m', 'ec', 'S10'):
            self.assertTrue(np.isfinite(got[k]).all()); self.assertTrue(np.array_equal(got[k], ref[k]))             # resumed from the clean checkpoint: bitwise the fresh run
        own = sub / 'ckpt' / f"{j['id']}.tokD.pt"; torch.save(ck, own)
        self.assertEqual(taurf.frt.isolate_failed(sub, j, 'tokD', 'RuntimeError: CUDA error: an illegal memory access'), 'cuda_error')
        self.assertFalse(own.exists()); self.assertTrue((sub / 'ckpt' / 'suspect' / own.name).exists()); self.assertTrue(good.exists())   # only the attempt's OWN file moved

    def test_M03_manifest_and_marker_against_the_source_lock(self):
        root = SCR / f'm03_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); cfg = tiny_cfg(root); fake_n13_nets(cfg); out = root / 'OUT'; n13 = Path(cfg['n13']['out'])
        mp = n13 / 'pred/models/AR4-RF5-retrain_s1/net.manifest.json'; man = json.loads(mp.read_text())
        mp.write_text(json.dumps(dict(man, recipe_sha256='0' * 64)))                                               # a field n13_check does not compare
        self.assertRaisesRegex(RuntimeError, 'upstream lock mismatch', taurf.n13_check, cfg, 'AR4-RF5_s1'); mp.write_text(json.dumps(man))
        sp = n13 / 'pred/models/AR4-RF3/selection.json'
        sp = n13 / 'pred/models/AR4-RF3_s1/selection.json'; sel = sp.read_text(); sp.write_text(sel.replace('0.5', '0.4'))
        self.assertRaises(RuntimeError, taurf.validate_n13, cfg, out); self.assertRaises(RuntimeError, taurf.n13_locked, cfg, 'pred/models/AR4-RF3_s1/selection.json'); sp.write_text(sel)
        self.assertEqual(taurf.n13_locked(cfg, 'pred/models/AR4-RF3_s1/selection.json'), sp)               # (used by the scoring path)
        r = taurf.validate_n13(cfg, out); self.assertTrue(taurf.n13_ready(cfg, out)); self.assertIn('pred/models/AR4-RF5-retrain_s1/net.manifest.json', r['files'])
        c2 = json.loads(json.dumps(cfg)); c2['n13']['seeds']['AR4-RF5-retrain'] = [1]
        self.assertFalse(taurf.n13_ready(c2, out)); self.assertRaisesRegex(RuntimeError, 'stale', taurf.validate_n13, c2, out)   # marker of another configuration
        m = json.loads((out / taurf.N13_MARKER).read_text()); (out / taurf.N13_MARKER).write_text(json.dumps(dict(m, files={k: v for k, v in list(m['files'].items())[1:]})))
        self.assertFalse(taurf.n13_ready(cfg, out)); (out / taurf.N13_MARKER).write_text(json.dumps(m)); self.assertTrue(taurf.n13_ready(cfg, out))   # a file missing from the marker
        L = json.loads((n13 / 'LOCK.json').read_text()); (n13 / 'LOCK_LEDGER.txt').write_text(''); write_n13_lock(n13, dict(L['predictions'], extra='0' * 64))
        self.assertFalse(taurf.n13_ready(cfg, out)); self.assertRaisesRegex(RuntimeError, 'stale', taurf.validate_n13, cfg, out)   # N13 lock replaced

    def test_E4M01_ram_gate_is_one_host_local_critical_section(self):
        import threading
        root = SCR / f'ram2_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); cfg = json.loads(json.dumps(CFG)); j = dict(stage='emu', tau=4, uid='x')
        old_lock = root / 'ram' / dxi.HOST / '.lock'; old_lock.mkdir(parents=True); os.utime(old_lock, (time.time() - 9 * 3600, time.time() - 9 * 3600))   # a NAS-mtime 'stale' lock: irrelevant now
        got = {}
        with taurf.frt.local_mutex(root, 'ram'):                                                                   # another worker of this host is deciding
            t = threading.Thread(target=lambda: got.update(r=taurf.ram_reserve(cfg, root, j, 'tok', avail=lambda: 100.))); t.start(); t.join(1.5)
            self.assertTrue(t.is_alive()); self.assertNotIn('r', got)                                              # waits (old code: removed the 'stale' lock and granted at once)
        t.join(10); self.assertIsNotNone(got['r'][0]); self.assertTrue(old_lock.exists())
        r = json.loads(got['r'][0].read_text()); self.assertEqual(r['boot_id'], taurf.frt.boot_id()); self.assertIn('mono', r); taurf.ram_release(got['r'][0])


class FaultPolicy(unittest.TestCase):
    """GPU fault policy (docs/GPU_FAULT_POLICY.md) over the tau directories, and the NAS heartbeat."""

    def test_quarantine_across_tau_directories(self):
        root = SCR / f'q_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); me = dstr.card_tag()
        for t in (1, 2, 4):
            (root / f'tau{t}' / 'fail').mkdir(parents=True)
        dxi._put_json(root / 'tau1/fail/train_AR4-RF3_s1.aaaa0001.json', dict(me, kind='error', error='x'))
        dxi._put_json(root / 'tau1/fail/train_AR4-RF3_s1.aaaa0002.json', dict(me, kind='error', error='x'))
        self.assertIsNone(taurf.quarantine_check(CFG, root))                                             # one job twice
        dxi._put_json(root / 'tau4/fail/train_AR4-RF3_s1.aaaa0003.json', dict(me, kind='cuda_error', error='x'))   # same id, other tau: a distinct job
        q = taurf.quarantine_check(CFG, root); self.assertEqual(sorted(q['jobs']), ['tau1/train_AR4-RF3_s1', 'tau4/train_AR4-RF3_s1'])
        qf = list(root.glob('QUARANTINE_*')); self.assertEqual(len(qf), 1); qf[0].rename(qf[0].with_name(qf[0].name + '.released.1'))
        self.assertIsNone(taurf.quarantine_check(CFG, root))
        dxi._put_json(root / 'tau2/fail/AR4-RF5_s1_P200_L128.aaaa0004.json', dict(me, card='other:3', card_uuid='GPU-x', kind='error', error='x'))
        self.assertIsNone(taurf.quarantine_check(CFG, root))                                             # another card

    def test_non_finite_outputs_fail(self):
        a = dict(m2_emu_L16=np.array([.1, .2]), m2_val_L16=np.array([.1, .2]), q_m2_emu_L16=np.array([.1]), tau_emu_L16=np.array([np.nan, 3.]))
        taurf.check_dyn_finite(a, 'x')
        with self.assertRaisesRegex(RuntimeError, 'non-finite output'):
            taurf.check_dyn_finite(dict(a, q_m2_emu_L16=np.array([np.nan])), 'x')

    def test_nas_heartbeat_mtime_advances(self):
        import time as _t
        d = HERE / f'.hbtest_{os.getpid()}'; d.mkdir()
        try:
            dxi.beat(d, 'tok', dict(block=0, N=1)); st0 = (d / 'hb.tok').stat(); _t.sleep(1.5); dxi.beat(d, 'tok', dict(block=1, N=1)); st = (d / 'hb.tok').stat()
            self.assertGreater(st.st_mtime, st0.st_mtime); self.assertNotEqual(st.st_ino, st0.st_ino)
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(os.environ.get('TAURF_TINY') == '1', 'opt-in end-to-end pipeline (set TAURF_TINY=1)')
class TinyPipeline(unittest.TestCase):
    """End-to-end run of the final code in one process on a tiny synthetic contract (CPU): gen (tau 1, 4) -> train (tau 1,
    4 and the tau = 2 cell N13 lacks) -> dyn / emu -> worker leaves the card while only N13-dependent work is left ->
    (fabricated N13 lock: random nets in N13's layout) -> tau = 2 dyn / emu of the N13 nets -> ALL three locks -> truth ->
    score."""

    def test_pipeline(self):
        root = SCR / f'tiny_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); out = root / 'OUT'; cfg = tiny_cfg(root)
        cp = root / 'cfg_tiny.json'; cp.write_text(json.dumps(cfg, indent=1)); cfg, _ = dstr.effective_cfg(cp, out); cfg = taurf.expand(cfg); taurf.recipe_check(cfg)
        for _ in range(6):
            rc = taurf.worker(cfg, out, wait=False)
            if rc != 75:
                break
        self.assertEqual(rc, 4)                                           # everything not needing N13 is done; the rest waits for the N13 lock
        self.assertTrue(dxi.is_done(out / 'tau2', dict(id='train_AR4-RF3_s2', file='pred/models/AR4-RF3_s2/net.pt')))
        self.assertEqual(taurf.advance(cfg, out, cp), 'wait_n13'); self.assertFalse((out / 'tau1' / 'LOCK.json').exists())
        fake_n13_nets(cfg); self.assertEqual(taurf.worker(cfg, out, wait=False), taurf.IDLE)            # N13 locked, inputs not yet validated: still idle
        self.assertEqual(taurf.advance(cfg, out, cp), 'jobs'); self.assertTrue((out / taurf.N13_MARKER).exists())   # the driver validates N13 once (CPU)
        for _ in range(6):
            rc = taurf.worker(cfg, out, wait=False)
            if rc != 75:
                break
        self.assertEqual(rc, taurf.IDLE)                                  # truth jobs are open but their gates are closed: idle, no CUDA call
        self.assertEqual(taurf.advance(cfg, out, cp), 'truth'); t_lock = max((out / f'tau{t}' / 'LOCK.json').stat().st_mtime for t in (1, 2, 4))
        self.assertEqual(taurf.worker(cfg, out, wait=False), 0); self.assertEqual(taurf.advance(cfg, out, cp), 'done'); self.assertTrue((out / 'DONE').exists())
        n13 = Path(cfg['n13']['out'])
        for t in (1, 2, 4):
            sub = out / f'tau{t}'; self.assertEqual(sorted(sub.glob('fail/*.json')), []); self.assertFalse((sub / 'conflict').exists())
            for f in (sub / 'truth').glob('*.npz'):
                self.assertGreater(f.stat().st_mtime, t_lock)             # every reference is younger than EVERY lock
            self.assertEqual(len(list((sub / 'truth').glob('*.npz'))), 2)
            v = lock.verify(sub / 'LOCK.json', sub); self.assertTrue(v['ok'], v)
            self.assertFalse([p for p in (sub / 'pred').rglob('*') if p.name.startswith('.') or p.name.endswith('.tmp')])
        for t in (1, 4):
            sub = out / f'tau{t}'; man = json.loads((sub / 'pred/models/AR4-RF3_s1/net.manifest.json').read_text()); self.assertEqual(man['contract_id'], contract_id(out / 'contracts' / f'tau{t}'))
            self.assertEqual(man['selection_cfg']['rollout'], dict(chains=4, burn=20 // t, nrec=40 // t)); self.assertEqual(dxi.done_rec(sub, dict(id='train_AR4-RF3_s1'))['tau'], t)
            self.assertTrue((sub / 'pred/models/AR4-RF3_s1/bundle.json').exists())
        self.assertEqual(dstr.recipe_check.__module__, 'dstr')
        # tau = 2: N13 nets where N13 has them (no copy in pred/), the missing cell trained here on contract 0 with N13's recipe
        L2 = json.loads((out / 'tau2/LOCK.json').read_text()); note = json.loads(L2['note'])
        self.assertEqual(note['net_source'], {'AR4-RF3_s1': 'N13', 'AR4-RF3_s2': 'E4', 'AR4-RF5_s1': 'N13', 'AR4-RF5_s2': 'N13'})
        m4 = json.loads((out / 'tau4/pred/models/AR4-RF5-D4P_s1/net.manifest.json').read_text()); self.assertEqual(m4['arch'], CFG['taus']['4']['arms']['AR4-RF5-D4P']['arch'])
        self.assertIn('RF5D4PvRF5', res_contrasts := json.loads((out / 'score.json').read_text())['tau']['4']['P']['16']['contrasts']); self.assertIn('dyn_cells', json.loads((out / 'score.json').read_text()))
        self.assertEqual(sorted(p.name for p in (out / 'ram' / dxi.HOST).glob('*.json')), [])                  # every RAM reservation released
        self.assertEqual(note['net_sha256']['AR4-RF5_s2'], lock.sha256(n13 / 'pred/models/AR4-RF5-retrain_s2/net.pt'))
        self.assertTrue(any(p.endswith('N13_OUT/LOCK.json') for p in L2['code'])); self.assertTrue(any(p.endswith('AR4-RF5-retrain_s1/net.pt') for p in L2['code']))
        self.assertFalse((out / 'tau2/pred/models/AR4-RF5_s1').exists())
        m2 = json.loads((out / 'tau2/pred/models/AR4-RF3_s2/net.manifest.json').read_text()); self.assertEqual(m2['contract_id'], cfg['contract0_id'])
        self.assertEqual(m2['selection_cfg'], dict(cfg['train']['selection']))
        e2 = np.load(out / 'tau2/pred/AR4-RF5_s1_P16_L16.npz'); self.assertEqual(json.loads(str(e2['meta']))['net_sha256'], note['net_sha256']['AR4-RF5_s1'])
        self.assertIn('tau_rf_e4_tiny|tau2', json.loads(str(e2['meta']))['rng_label'])
        a, b, c = (np.load(out / f'tau{t}/truth/truth_P16_L16.npz') for t in (1, 2, 4))
        self.assertTrue(np.array_equal(a['t'], b['t']) and np.array_equal(b['t'], c['t'])); self.assertEqual(len({str(x['lock_sha']) for x in (a, b, c)}), 3)
        e1, e4 = np.load(out / 'tau1/pred/AR4-RF3_s1_P16_L16.npz'), np.load(out / 'tau4/pred/AR4-RF3_s1_P16_L16.npz'); self.assertTrue(np.array_equal(e1['t'], e4['t']))
        self.assertEqual(json.loads(str(e1['meta']))['burn'], 40); self.assertEqual(json.loads(str(e2['meta']))['burn'], 20); self.assertEqual(json.loads(str(e4['meta']))['burn'], 10)
        res = json.loads((out / 'score.json').read_text()); self.assertEqual(sorted(res['tau']), ['1', '2', '4'])
        for t in ('1', '4'):
            self.assertEqual(set(res['tau'][t]['same_trajectory_as_contract0'].values()), {1.0})
        for t in ('1', '2', '4'):
            u = res['tau'][t]['P']['16']['units']['AR4-RF3_s1']; self.assertIn('E_m2_phase', u); self.assertIn('stationarity', u)
            for st, c_ in res['cells'][t].items():
                self.assertEqual(c_['seeds'], [1, 2]); self.assertIsNotNone(c_['Q']['mean']); self.assertIsNotNone(c_['selection_score']['mean'])
            self.assertIn(res['rf_min']['all_units'][t]['16']['abs_r']['rf_min'], (3, 5)); self.assertIn('steady_state', res['rf_min'])
            for u in res['tau'][t]['P']['16']['units'].values():
                self.assertIn(u['class'], ('steady_state', 'finite_window')); self.assertEqual(u['eligible'], u['class'] == 'steady_state')
        self.assertEqual(res['tau']['2']['selection']['AR4-RF3_s2']['source'], 'E4'); self.assertEqual(res['tau']['2']['selection']['AR4-RF5_s1']['source'], 'N13')
        self.assertIn('RF5v3', res['tau']['2']['P']['16']['contrasts']); self.assertEqual(res['binding']['2']['n13_lock_sha256'], lock.sha256(n13 / 'LOCK.json'))
        for n_, c_ in res['cross'].items():
            for P in ('16', '32'):
                self.assertEqual(c_['P'][P]['all_units']['abs_r']['seeds'], [1, 2]); self.assertIsNotNone(c_['P'][P]['all_units']['E_m2_phase']['mean'])
                self.assertLessEqual(len(c_['P'][P]['steady_state']['abs_r']['seeds']), 2)
        d = np.load(out / 'tau1/pred/dyn_AR4-RF5-H2_s1.npz'); self.assertTrue(np.array_equal(d['q_t_L16'], [4, 8, 16, 32])); self.assertTrue(np.all(d['q_m2_emu_L16'] > 0))
        md = (out / 'score.md').read_text()
        for t_, id_ in (('1', 'gen'), ('1', 'train_AR4-RF3_s1'), ('1', 'dyn_AR4-RF3_s1'), ('2', 'AR4-RF5_s1_P16_L16'), ('4', 'truth_P16_L16')):
            self.assertIn('card_uuid', dxi.done_rec(out / f'tau{t_}', dict(id=id_)))
        for x in ('The three references', 'D_tau cells', 'STEADY STATE', 'smallest sufficient RF (AR4 H1, steady_state)', 'Cross-tau contrasts', 'Small-system held-out dynamic scores', 'Within-tau contrasts, tau = 2', 'Within-tau contrasts, tau = 4', 'E_m2_phase'):
            self.assertIn(x, md)
        self.assertTrue(all(sys.modules[n].TAU == 2 for n in taurf.TAU_MODULES)); self.assertEqual(taurf.statuscheck(cfg, out), 0)
        shutil.copyfile(out / 'score.md', HERE / 'tiny_score_example.md')


if __name__ == '__main__':
    SCR.mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=2)
