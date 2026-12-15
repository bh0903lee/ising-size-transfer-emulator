"""Tests for E5 clock_rescale (clk.py). Frozen inputs (headtohead, driven_xi, drive_structure, factorial) are only read.

  CPU:   CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu python -B tests_clk.py           (cfg, jobs, clocked schedule, clocked runner
                                                                                 against the frozen runners, clock estimator,
                                                                                 N13 import checks, reading, launcher / freeze)
  TINY:  CLK_TINY=1 (CPU is enough, about a minute)                              (+ end-to-end pipeline on a tiny synthetic
                                                                                 contract with a fabricated N13 output)
Scratch output goes to $CLK_SCRATCH (default: a fresh temporary directory).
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
import clk  # noqa: E402
import dstr  # noqa: E402
import dxi  # noqa: E402
import proto  # noqa: E402
from h2hlib import contract as h2c, lock  # noqa: E402
from h2hlib.contract import contract_id  # noqa: E402
from h2hlib.sim import DEV, TAU  # noqa: E402

CFG = json.loads((HERE / 'cfg.json').read_text())
N13 = json.loads((HERE.parent / 'drive_structure' / 'cfg.json').read_text())
SCR = Path(os.environ.get('CLK_SCRATCH') or tempfile.mkdtemp(prefix='clk_tests_'))
clk.frt.LOCAL_ROOT = Path(tempfile.mkdtemp(prefix='clk_locks_'))   # host-local lock root of the tests (never the production one)
PROTO = dict(name='P16', kind='periodic', T_mid=2.27, amp=.25, period=16, n_periods=6, rec_every=2, burn=10, window_start=3)
CC = dict(J2=0.0, sizes=[8, 16, 24], T_wide=[1.8, 2.1, 2.3, 2.6, 3.0, 3.4], fine_rel=[-0.02, 0.0, 0.02], pilot_L=16, pilot_U=0.61, chains=12,
          burn_sweeps={'8': 200, '16': 200, '24': 300}, nframes={'8': 40, '16': 40, '24': 40}, quench=dict(Tq=2.2691853, chains=16, t_max=80))


def cmp(tc, a, b, keys=None):
    for k in keys or sorted(a):
        tc.assertTrue(np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=True), k)


def kern(st, seed=4):
    torch.manual_seed(seed); k = dstr.factory_of(dstr.struct_of(st))(); k.eval(); return k


class Stub:
    """A 'kernel' whose new state is the temperature it is driven at (so the recorded m is the applied temperature)."""
    hist = 1

    def __init__(s):
        s.T = []

    def step(s, ys, T, g):
        s.T.append(float(T[0])); return T[:, None, None].expand(-1, ys.shape[-2], ys.shape[-1]).clone()


class Design(unittest.TestCase):
    def test_cfg(self):
        self.assertEqual(sorted(CFG['structures']), ['AR4-RF5', 'AR4-RF5-H2', 'AR4-RF9', 'AR4-RF9-H2']); self.assertEqual(sorted(CFG['decomposition']), ['RF5', 'RF9'])
        for c in (CFG,):
            clk.cfg_check(c); self.assertIs(clk.expand(c), c)
            for k in ('drive', 'periods', 'burn', 'chains', 'L', 'periodic', 'thresholds', 'nboot', 'n_halfsplit', 'fft_chunk', 'contract', 'contract_id'):
                self.assertEqual(c[k], N13[k], k)
            self.assertEqual(c['seeds'], [1, 2, 3, 4, 5, 6])
            for st, key in c['n13']['keys'].items():
                self.assertEqual(dstr.seeds_of(N13, key), c['seeds']); self.assertEqual(dstr.spec(N13, key), c['structures'][st]); self.assertEqual(c['n13']['seeds'][key], dstr.seeds_of(N13, key))
            self.assertNotEqual(c['rng_root'], N13['rng_root']); self.assertNotEqual(c['boot_label'], N13['boot_label'])
            for fam in ('primary', 'secondary'):
                for cn, x in c['contrasts'][fam].items():
                    self.assertAlmostEqual(sum(x['terms'].values()), 0); self.assertTrue(set(x['terms']) <= set(dstr.keys(c)), cn)
            for d in c['decomposition'].values():
                self.assertEqual(sorted(d), ['clocked', 'h1_clock', 'h2_clock', 'interaction', 'raw'])
                self.assertTrue(all(v in c['contrasts']['primary'] or v in c['contrasts']['secondary'] for v in d.values()))
        self.assertEqual(CFG['clock']['T_lo'], round(CFG['drive']['T_mid'] - CFG['drive']['amp'], 6)); self.assertEqual(CFG['clock']['T_hi'], round(CFG['drive']['T_mid'] + CFG['drive']['amp'], 6))
        self.assertEqual(CFG['clock']['burn'], N13['train']['selection']['rollout']['burn']); self.assertEqual(CFG['clock']['sizes'], N13['train']['train_sizes'])

    def test_cfg_check_refuses(self):
        for f in (lambda c: c.update(burn=6001), lambda c: c['arms'].pop('AR4-RF5-clk'), lambda c: c['n13']['keys'].update({'AR4-RF5': 'AR4-RF7'}), lambda c: c.update(seeds=[1, 7]),
                  lambda c: c.update(rng_root=N13['rng_root']), lambda c: c['clock'].update(bounds=[1.1, 2]), lambda c: c['clock'].update(bounds=[0.5, 2.5]), lambda c: c.update(seeds_by_key={'AR4-RF5': [1]}),
                  lambda c: c['n13']['keys'].update({'AR4-RF5': 'AR4-RF5-noq'}), lambda c: c['n13']['keys'].update({'AR4-RF5': 'AR4-RF5-D4'}),
                  lambda c: c['structures'].update({'AR4-RF5': dict(ar=4, rf=5, hist=2)}), lambda c: c['n13']['seeds'].update({'AR4-RF9': [1, 2, 3]})):
            bad = json.loads(json.dumps(CFG)); f(bad)
            self.assertRaises(RuntimeError, clk.cfg_check, bad)

    def test_jobs(self):
        J = clk.jobs(CFG); n = lambda s: sum(j['stage'] == s for j in J)
        self.assertEqual((n('clock'), n('import'), n('emu'), n('truth')), (24, 72, 72, 3))
        for j in J:
            if j['stage'] == 'emu':
                self.assertTrue(j['role'].split('_s')[0].endswith('-clk')); self.assertEqual(j['deps'], ['clock_' + j['role'].replace('-clk', '')])
            if j['stage'] == 'import':
                self.assertIn(j['role'].split('_s')[0], CFG['structures'])
        self.assertEqual(clk.src_model(CFG, 'AR4-RF5-H2-clk_s3'), 'AR4-RF5-H2_s3'); self.assertEqual(clk.src_model(CFG, 'AR4-RF5_s2'), 'AR4-RF5_s2')

    def test_final_model_expansion(self):
        c = json.loads(json.dumps(CFG)); c['final_model'].update(structures=['AR4-RF5', 'AR4-RF3', 'AR4-RF7'])
        e = clk.expand(c); clk.cfg_check(e); self.assertEqual(e['n13']['seeds']['AR4-RF3'], dstr.seeds_of(N13, 'AR4-RF3')); self.assertNotIn('seeds_by_key', e)   # frozen N13: 6 seeds
        c['final_model'].update(n13_seeds={'AR4-RF3': [1, 2, 3]}); self.assertRaises(RuntimeError, clk.cfg_check, clk.expand(c))   # a seed table that is not N13's is refused
        c = dict(c, smoke=True)                                                                                   # (smoke: the reduced-seed path of a key N13 has fewer seeds for)
        e = clk.expand(c); clk.cfg_check(e); self.assertEqual(e['final_model_applied'], ['AR4-RF3', 'AR4-RF7'])   # AR4-RF5 is already a structure: nothing added
        self.assertEqual(dstr.seeds_of(e, 'AR4-RF3'), [1, 2, 3]); self.assertEqual(dstr.seeds_of(e, 'AR4-RF3-clk'), [1, 2, 3]); self.assertEqual(dstr.seeds_of(e, 'AR4-RF7-clk'), [1, 2, 3, 4, 5, 6])
        self.assertEqual(e['n13']['seeds']['AR4-RF7'], dstr.seeds_of(N13, 'AR4-RF7'))                           # from N13's cfg
        J = clk.jobs(e); self.assertEqual(sum(j['stage'] == 'clock' for j in J), 24 + 3 + 6); self.assertIn('FINAL_AR4-RF3_clk_minus_raw', e['contrasts']['secondary'])
        self.assertEqual(sorted(e['decomposition']), ['RF5', 'RF9'])                                             # no H2 partner of RF3 / RF7: no new decomposition
        c['final_model'].update(structures=['AR4-RF7', 'AR4-RF7-H2'], n13_seeds={'AR4-RF7-H2': [1, 2, 3, 4, 5, 6]}); c = {k: v for k, v in c.items() if k != 'smoke'}; e = clk.expand(c)
        self.assertRaises(RuntimeError, clk.cfg_check, e)                                                        # AR4-RF7-H2 is not an N13 key: refused
        e = clk.expand(dict(c, smoke=True)); clk.cfg_check(e)                                                    # (smoke: the H1 / H2 decomposition path itself)
        self.assertEqual(sorted(e['decomposition']), ['FINAL_AR4-RF7', 'RF5', 'RF9']); self.assertIn(['AR4-RF7', 'AR4-RF7-H2'], e['clock']['pairs'])
        self.assertEqual(e['contrasts']['secondary']['FINAL_AR4-RF7_interaction']['terms'], {'AR4-RF7-H2-clk': 1, 'AR4-RF7-clk': -1, 'AR4-RF7-H2': -1, 'AR4-RF7': 1})
        bad = json.loads(json.dumps(e)); bad['final_model_applied'] = []; bad['seeds_by_key'] = {'AR4-RF5': [1]}; self.assertRaises(RuntimeError, clk.cfg_check, bad)

    def test_cost_estimate(self):
        b = json.loads((HERE.parent / 'drive_structure' / 'OUT_bench' / 'bench.json').read_text()); e = clk.estimate(CFG, b)
        print('\n  estimate GPU-h', round(e['total'], 1), {k: round(v, 1) for k, v in e['by_stage'].items()})
        self.assertTrue(190 < e['total'] < 260)
        e1 = clk.estimate(CFG, b, {1: 1.0, 2: 1.0})        # at c = 1 a clocked rollout costs what N13's rollout costs
        self.assertAlmostEqual(e1['by_key']['AR4-RF5-clk'], 6 * sum(b['jobs'][f'AR4-RF5-retrain_s1_P{P}_L128']['hours'] for P in (200, 400, 1600)), places=6)


class Schedule(unittest.TestCase):
    def test_identity_at_c1(self):
        for r in CFG['periods']:
            p = dxi.proto_of(CFG, r['P']); a = proto.schedule(p); b = clk.clock_arrays(p, 1.0); q = clk.clock_proto(p, 1.0)
            for x, y in zip(a, b):
                self.assertTrue(np.array_equal(x, y))
            self.assertEqual(q['period'] * q['n_periods'], p['period'] * p['n_periods'])
            for x, y in zip(a, clk.clock_schedule(q)):
                self.assertTrue(np.array_equal(x, y))
            for x, y in zip(a, clk.clock_schedule(p)):
                self.assertTrue(np.array_equal(x, y))

    def test_clocked_schedule(self):
        for c in (0.5, 0.83, 0.9137, 1.0, 1.21, 1.9):
            for r in CFG['periods']:
                p = dxi.proto_of(CFG, r['P']); Tk, k, ts = clk.clock_arrays(p, c); ts0 = proto.schedule(p)[2]; K = len(Tk)
                self.assertTrue(np.array_equal(ts, ts0)); self.assertEqual(K, k[-1] + 1); self.assertTrue(np.all(np.diff(k) > 0)); self.assertGreaterEqual(k[0], 0)
                te = c * TAU * (k + 1.); self.assertLessEqual(np.abs(te - ts).max(), c * TAU / 2 + 1e-9)          # nearest step
                self.assertLess(abs(np.mean(te - ts)), 0.35 * c * TAU)                                           # no systematic offset
                np.testing.assert_allclose(Tk, p['T_mid'] + p['amp'] * np.sin(2 * np.pi * c * TAU * (np.arange(K) + .5) / p['period']))
                self.assertLess(abs(K * c * TAU - p['period'] * p['n_periods']), c * TAU)                        # same physical length
                q = clk.clock_proto(p, c); self.assertEqual((q['period'], q['n_periods'], q['clock']), (K * TAU, 1, c))
                # the runner's segment cuts (dstr.run_driven_h) with this protocol end exactly at the last step
                burn = int(round(CFG['burn'] / c)); N = burn + K; cyc = q['period'] // TAU
                cuts = sorted(set(range(1000, N, 1000)) | {burn + j * cyc for j in range(q['n_periods'] + 1)} - {0}); self.assertEqual(cuts[-1], N)
        p = dxi.proto_of(CFG, 200); self.assertRaises(ValueError, clk.clock_arrays, p, 2.5)                      # c >= rec_every: records not distinct
        self.assertRaises(ValueError, clk.clock_arrays, dict(p, rec_every=1), 1.6)

    def test_context(self):
        self.assertIs(dstr.schedule, proto.schedule)
        with clk.clock_ctx():
            self.assertIs(dstr.schedule, clk.clock_schedule)
            with self.assertRaises(RuntimeError):
                with clk.clock_ctx():
                    pass
        self.assertIs(dstr.schedule, proto.schedule)
        with self.assertRaises(ZeroDivisionError):
            with clk.clock_ctx():
                1 / 0
        self.assertIs(dstr.schedule, proto.schedule)


class Runner(unittest.TestCase):
    def test_c1_is_the_frozen_runner(self):
        """c = 1: bitwise dxi.run_driven for hist 1 (segmented), and bitwise dxi.run_driven(segmented=False) for hist 2."""
        keys = ['t', 'T', 'm', 'ec', 'S10', 'S11', 'S20', 's0', 's1', 'Sk', 'SkA']
        k = kern('AR4-RF5'); lab = ('t', 'emu', 'P16', 16); ref = dxi.run_driven('emu', k, 16, PROTO, 12, 10, lab, seg_max=7)
        got, q, nb = clk.run_clocked(k, 16, PROTO, 1.0, 12, 10, lab, seg_max=7); cmp(self, ref, got, keys); self.assertEqual(nb, 10)
        self.assertTrue(np.array_equal(got['T_applied'], ref['T'])); self.assertTrue(np.array_equal(got['t_emu'], ref['t']))
        k2 = kern('AR4-RF5-H2'); lab = ('t', 'h2', 'P16', 16); ref = dxi.run_driven('emu', k2, 16, PROTO, 12, 10, lab, segmented=False)
        got, _, _ = clk.run_clocked(k2, 16, PROTO, 1.0, 12, 10, lab, seg_max=5); cmp(self, ref, got, keys)
        self.assertIs(dstr.schedule, proto.schedule)

    def test_clocked_run_applies_the_rescaled_drive(self):
        for c in (0.8, 1.25):
            s = Stub(); r, q, nb = clk.run_clocked(s, 16, PROTO, c, 6, 10, ('t', 'stub', c), seg_max=7); Tk, k, ts = clk.clock_arrays(PROTO, c)
            self.assertEqual(nb, int(round(10 / c))); self.assertEqual(len(s.T), nb + len(Tk))                    # burn / c steps, then K steps
            np.testing.assert_allclose(s.T[:nb], Tk[0], rtol=1e-6); np.testing.assert_allclose(s.T[nb:], Tk, rtol=1e-6)
            np.testing.assert_allclose(r['m'][:, 0], Tk[k], rtol=1e-6)                                            # recorded state = temperature of the recorded step
            np.testing.assert_allclose(r['T_applied'], Tk[k]); self.assertTrue(np.array_equal(r['t'], proto.schedule(PROTO)[2]))
            self.assertTrue(np.array_equal(r['T'], proto.schedule(PROTO)[0][proto.schedule(PROTO)[1]]))           # nominal T grid for the estimators
            np.testing.assert_allclose(r['t_emu'], c * TAU * (k + 1.)); self.assertLessEqual(np.abs(r['t_emu'] - r['t']).max(), c * TAU / 2 + 1e-9)
            # a clocked run of period P is the unclocked run of period P / c in emulator time: same T_k when P / c is whole
        s = Stub(); clk.run_clocked(s, 16, dict(PROTO, period=20), 1.25, 6, 0, ('t', 'stub2')); ref = proto.schedule(dict(PROTO, period=16, n_periods=6))[0]
        np.testing.assert_allclose(s.T[:len(ref)], ref[:len(s.T)][:len(ref)], rtol=1e-6)

    def test_interrupted_clocked_run_resumes_bitwise(self):
        for st in ('AR4-RF5', 'AR4-RF5-H2'):
            k = kern(st); lab = ('t', st, 'c'); ref, _, _ = clk.run_clocked(k, 16, PROTO, 0.87, 12, 10, lab, segmented=False); ck = SCR / f'ck_{st}_{os.getpid()}.pt'
            for n in (1, 3):
                with self.assertRaises(dxi.Interrupted):
                    clk.run_clocked(k, 16, PROTO, 0.87, 12, 10, lab, ckpt=ck, seg_max=5, stop_after=n, resume=[ck])
            got, _, _ = clk.run_clocked(k, 16, PROTO, 0.87, 12, 10, lab, ckpt=ck, seg_max=5, resume=[ck]); cmp(self, ref, got); self.assertFalse(ck.exists())
            self.assertGreater(len(clk.clock_arrays(PROTO, 0.87)[0]), len(proto.schedule(PROTO)[0]))              # a slow emulator takes more steps
            self.assertIs(dstr.schedule, proto.schedule)


class ClockFit(unittest.TestCase):
    def _ar(self, n=60000, B=64, phi=0.97, seed=0):
        rs = np.random.RandomState(seed); x = np.zeros((n, B)); e = rs.randn(n, B)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        return np.sqrt(np.abs(x) + 1.)                 # tau_cell analyses m^2 = |x| + 1

    def test_factor_recovers_a_known_time_dilation(self):
        m = self._ar(); n = m.shape[0] // 2
        # reference = every 2nd record of the 'emulator' series: the emulator needs 2 steps per reference record -> c = 1/2
        (te, ce), (tr, cr) = clk.tau_cell(m[:n]), clk.tau_cell(m[::2]); c, el, lr = clk.clock_factor([te], [tr], [ce and cr], 5)
        print('\n  subsampled reference: c =', round(c, 4), '(expected 0.5); tau_emu', round(te, 2), 'tau_ref', round(tr, 2)); self.assertLess(abs(np.log(c / 0.5)), .06)
        # a lazy chain (holds its state with probability q) is the same dynamics slowed by 1 / (1 - q): c = 1 - q
        rs = np.random.RandomState(1); q = 0.2; idx = np.cumsum(rs.rand(n, m.shape[1]) > q, 0); lazy = np.take_along_axis(m, idx, 0)
        (te, ce), (tr, cr) = clk.tau_cell(lazy), clk.tau_cell(m[:n]); c2, _, _ = clk.clock_factor([te], [tr], [ce and cr], 5)
        print('  lazy chain q = 0.2: c =', round(c2, 4), '(expected 0.8)'); self.assertLess(abs(np.log(c2 / 0.8)), .06)
        c3, _, _ = clk.clock_factor([te, 1.0], [te, 1.0], [True, True], 5); self.assertEqual(c3, 1.0)

    def test_eligibility(self):
        c, el, lr = clk.clock_factor([10., 20., 3., 50., np.nan], [9., 22., 2., 60., 40.], [True, True, True, False, True], 5)
        self.assertEqual(el.tolist(), [True, True, False, False, False]); self.assertAlmostEqual(c, float(np.exp((np.log(.9) + np.log(1.1)) / 2)))
        self.assertRaises(RuntimeError, clk.clock_factor, [10.], [3.], [True], 5)

    def test_summary_and_quench_rescale(self):
        ts = np.arange(2, 4001, 2).astype(float); f = lambda t: 0.02 * t ** 0.4 / (1 + (t / 800.) ** 0.4); c0 = 0.9
        d = dict(c=np.float64(c0), c_boot=np.array([.88, .9, .92, .91]), cell_L=np.array([16, 16, 24]), cell_T=np.array([2.2, 2.3, 2.3]), tau_emu=np.array([10., 20., 40.]),
                 tau_ref=np.array([9., 18., 36.]), closed=np.array([True] * 3), eligible=np.array([True] * 3), log_ratio=np.log(np.array([.8, .9, 1.1])), cell_fine=np.array([False, True, True]),
                 q_t_L16=ts, q_m2_emu_L16=f(c0 * ts), q_m2_ref_L16=f(ts),       # after step s / TAU the emulator is where the reference is at time c0 s
                 cell_m2_emu=np.array([.2, .3, .4]) * np.exp(np.log(np.array([.8, .9, 1.1]))), cell_m2_ref=np.array([.2, .3, .4]))
        s = clk.clock_summary(d, CFG['clock'])
        self.assertEqual((s['n_cells'], s['n_cells_total']), (3, 3)); self.assertAlmostEqual(s['c_by_L']['16'], np.sqrt(.8 * .9)); self.assertAlmostEqual(s['c_by_L']['24'], 1.1)
        self.assertAlmostEqual(s['sensitivity']['critical_only'], np.sqrt(.9 * 1.1)); self.assertAlmostEqual(s['sensitivity']['L24_only'], 1.1)
        self.assertLess(abs(np.log(s['sensitivity']['quench_collapse'] / c0)), 0.004)                          # the collapse recovers c0 within the grid step
        self.assertEqual(s['c'], c0)                                                                            # the applied c is the stored one, not a sensitivity
        self.assertAlmostEqual(s['static']['corr_log_tau_ratio_vs_log_m2_ratio'], 1.0)                          # m5: here the time ratio tracks the static ratio exactly
        self.assertEqual(s['tau_ref_range'], [18., 72.]); self.assertLess(s['quench']['16']['rms_log_c'], 2e-3); self.assertGreater(s['quench']['16']['rms_log_c1'], 10 * s['quench']['16']['rms_log_c'])
        self.assertEqual(s['ci95'][0] < .9 < s['ci95'][1], True)
        r, n = clk.quench_rescaled(ts, f(c0 * ts), f(ts), c0, .5, 2.); self.assertLess(r, 2e-3); self.assertEqual(n, 999)   # times 4 .. 2000
        self.assertEqual(clk.quench_rescaled(ts, f(c0 * ts), f(ts), 1.0, .5, 2.)[1], n)                                    # the same times for every c


REAL = {1: HERE.parent / 'pilot2' / 'net_C4r5_s1.pt', 2: HERE.parent / 'pilot2' / 'net_C4r5h2_s1.pt'}   # trained pilot-2 nets (hist 1, 2), read only
needs_pilot = unittest.skipUnless(all(p.is_file() for p in REAL.values()), 'pilot checkpoint not released')
needs_launcher = unittest.skipUnless((HERE / 'run_clk.sh').is_file(), 'launch script not released')


def fake_n13(cfg, with_rollouts=True):
    """A fabricated N13 output: nets with dstr-style manifests, their unsegmented driven rollouts under N13's file names,
    and a LOCK.json listing all of them. Seed 1 of each structure is a TRAINED pilot-2 net of that structure (so the clock
    fit sees real dynamics); the other seeds are that net with a small seeded perturbation of its weights."""
    out = Path(cfg['n13']['out']); pred = {}
    for st, key in cfg['n13']['keys'].items():
        s = cfg['structures'][st]
        for seed in cfg['seeds']:
            d = out / 'pred' / 'models' / f'{key}_s{seed}'; d.mkdir(parents=True, exist_ok=True); k = dstr.factory_of(s)()
            k.emu.load_state_dict(torch.load(REAL[s['hist']], map_location=DEV), strict=True); g = torch.Generator(); g.manual_seed(seed)
            if seed > 1:
                with torch.no_grad():
                    for prm in k.emu.parameters():
                        prm.add_(0.01 * prm.abs().mean() * torch.randn(prm.shape, generator=g).to(prm.device))
            k.eval(); torch.save(k.emu.state_dict(), d / 'net.pt'); sha = lock.sha256(d / 'net.pt'); pred[f'pred/models/{key}_s{seed}/net.pt'] = sha
            (d / 'net.manifest.json').write_text(json.dumps(dict(net_sha256=sha, contract_id=cfg['contract_id'], key=key, struct=st, seed=seed, train_sizes=[16, 24], train_on_quench=True, arch={}, **s)))
            pred[f'pred/models/{key}_s{seed}/net.manifest.json'] = lock.sha256(d / 'net.manifest.json')
            for r in (cfg['periods'] if with_rollouts else []):
                p = dxi.proto_of(cfg, r['P']); rel = f"pred/{key}_s{seed}_P{r['P']}_L{cfg['L']}.npz"
                a = dxi.run_driven('emu', k, cfg['L'], p, cfg['chains'], cfg['burn'], ('fake_n13', f'{key}_s{seed}', r['P']), segmented=False)
                dxi.savez_det(out / rel, meta=json.dumps(dict(job=rel)), **a); pred[rel] = lock.sha256(out / rel)
    write_n13_lock(out, pred)


def write_n13_lock(out, pred):
    """A fabricated N13 LOCK.json and its ledger entry (h2hlib.lock's format; the entry marks the lock complete)."""
    (out / 'LOCK.json').write_text(json.dumps(dict(predictions=pred)))
    with open(out / 'LOCK_LEDGER.txt', 'a') as f:
        f.write(f"2026-11-27 12:00:00 UTC {lock.sha256(out / 'LOCK.json')} {(out / 'LOCK.json').resolve()}\n")


def tiny_cfg(root):
    c0 = Path(root) / 'contract0'
    if not (c0 / 'contract.json').exists():   # 300 frames per chain, so that integrated times of a few records have closed windows
        h2c.generate(dict(CC, nframes={'8': 40, '16': 300, '24': 300}, T_wide=[2.1, 2.3, 2.4, 2.6, 3.0, 3.4]), c0)
    cfg = json.loads(json.dumps(CFG))   # RF5 part only (the trained pilot-2 nets are RF5)
    cfg['structures'] = {k: v for k, v in cfg['structures'].items() if 'RF9' not in k}; cfg['arms'] = {k: v for k, v in cfg['arms'].items() if 'RF9' not in k}
    cfg['contrasts']['secondary'] = {k: v for k, v in cfg['contrasts']['secondary'].items() if 'RF9' not in k}; cfg['decomposition'] = {'RF5': cfg['decomposition']['RF5']}
    cfg['clock']['pairs'] = [p for p in cfg['clock']['pairs'] if 'RF9' not in p[0]]
    cfg.update(smoke=True, name='E5 TINY (tests only)', rng_root='clock_rescale_e5_tiny', contract=str(c0), contract_id=contract_id(c0), seeds=[1, 2], L=16, chains=24, burn=20, nboot=20,
               n_halfsplit=10, periods=[dict(P=16, n=8, window_start=4, rec_every=2), dict(P=32, n=6, window_start=3, rec_every=4)])
    cfg['n13'] = dict(out=str(Path(root) / 'N13_OUT'), cfg='unused', keys={k: v for k, v in CFG['n13']['keys'].items() if 'RF9' not in k}, seeds={'AR4-RF5-retrain': [1, 2], 'AR4-RF5-H2': [1, 2]})
    cfg['clock'].update(T_lo=2.3, T_hi=3.5, chains=12, burn=50, tau_min_frames=1, nboot=5, bounds=[0.25, 2.0], quench_chains=16, quench_t_max=40)
    cfg['jobs'].update(poll_s=1, heartbeat_s=2, exclusive_card=False, min_free_gb=0)
    return cfg


class N13Import(unittest.TestCase):
    @needs_pilot
    def test_kernel_and_rollout_import(self):
        root = SCR / f'imp_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); cfg = tiny_cfg(root); out = root / 'OUT'
        self.assertFalse(clk.n13_lock_trusted(cfg)); fake_n13(cfg); self.assertTrue(clk.n13_lock_trusted(cfg)); self.assertFalse(clk.n13_ready(cfg, out))
        r = clk.validate_n13(cfg, out); self.assertTrue(clk.n13_ready(cfg, out)); self.assertEqual(len(r['files']), 4 + 4 + 8)   # 4 nets + 4 manifests (R2B-C-M03) + 8 rollouts
        k, sha = clk.n13_kernel(cfg, 'AR4-RF5-H2_s1'); self.assertEqual((k.hist, k.ar), (2, 4)); self.assertEqual(clk.n13_kernel(cfg, 'AR4-RF5_s2')[0].hist, 1)
        self.assertTrue(clk.import_n13(cfg, out, say=lambda s: None)); n13 = Path(cfg['n13']['out'])
        for j in [j for j in clk.jobs(cfg) if j['stage'] == 'import']:
            st, seed = dstr.split_model(j['role']); src = n13 / f"pred/{cfg['n13']['keys'][st]}_s{seed}_P{j['P']}_L16.npz"
            self.assertEqual(lock.sha256(out / j['file']), lock.sha256(src)); self.assertTrue(dxi.is_done(out, j)); self.assertEqual(dxi.done_rec(out, j)['sha256'], lock.sha256(src))
        self.assertEqual(sorted(p.name for p in (out / 'pred').glob('AR4-RF5_s1_*')), ['AR4-RF5_s1_P16_L16.npz', 'AR4-RF5_s1_P32_L16.npz'])   # N13's retrain cell under the structure's name
        mp = n13 / 'pred/models/AR4-RF5-retrain_s1/net.manifest.json'; man = json.loads(mp.read_text())
        for ch in (dict(contract_id='x'), dict(seed=2), dict(hist=2), dict(train_on_quench=False), dict(same_as_base=True), dict(train_sizes=[16]), dict(arch=dict(rf_mode='fixeddepth', depth=4, hidden=64))):
            mp.write_text(json.dumps(dict(man, **ch))); self.assertRaises(RuntimeError, clk.n13_kernel, cfg, 'AR4-RF5_s1')
        mp.write_text(json.dumps(man)); clk.n13_kernel(cfg, 'AR4-RF5_s1')
        with open(n13 / 'pred/AR4-RF5-H2_s1_P16_L16.npz', 'ab') as f:
            f.write(b'x')                                                    # a file changed after the N13 lock is refused
        self.assertRaises(RuntimeError, clk.n13_locked, cfg, 'pred/AR4-RF5-H2_s1_P16_L16.npz')
        (n13 / 'pred/models/AR4-RF5-H2_s1/extra.json').write_text('{}')
        self.assertRaises(RuntimeError, clk.n13_locked, cfg, 'pred/models/AR4-RF5-H2_s1/extra.json')   # not in the lock
        out2 = root / 'OUT2'; self.assertRaises(RuntimeError, clk.validate_n13, cfg, out2); self.assertFalse(clk.n13_ready(cfg, out2))   # an input error: a study stop, no marker
        n13l = n13 / 'LOCK_LEDGER.txt'; n13l.write_text(''); self.assertFalse(clk.n13_lock_trusted(cfg)); self.assertIsNone(clk.validate_n13(cfg, out2))   # incomplete lock


class Reading(unittest.TestCase):
    def test_positions_and_share(self):
        def con(v):
            t = dstr.t_interval(v); a = dict(seed_t=dict(point=t['mean'], se=t['se'], df=t['df'], ci95=t['ci95']), boot=dict(ci95=[0, 0]), sign_consistent=True, n_seeds=len(v))
            return dict(mean=a, all_units=a, steady_state=a)
        mk = lambda raw, clk_: {'RF5_H2_minus_H1': {X: con(raw) for X in CFG['contrasts']['metrics']}, 'RF5_H2c_minus_H1c': {X: con(clk_) for X in CFG['contrasts']['metrics']},
                                'RF5_H1c_minus_H1': {X: con(raw) for X in CFG['contrasts']['metrics']}, 'RF5_H2c_minus_H2': {X: con(clk_) for X in CFG['contrasts']['metrics']},
                                'RF5_interaction': {X: con([a - b for a, b in zip(clk_, raw)]) for X in CFG['contrasts']['metrics']}}
        raw = [-.10, -.11, -.09, -.10, -.12, -.08]
        r = clk.reading(dict(CFG, decomposition={'RF5': CFG['decomposition']['RF5']}), dict(P={'200': dict(contrasts=mk(raw, [-.01, .01, 0., .02, -.02, 0.]))}))['steady_state']['RF5']['P200|abs_r']
        self.assertEqual((r['raw']['position'], r['clocked']['position'], r['interaction']['position'], r['raw']['df']), ('below 0', 'includes 0', 'above 0', 5)); self.assertAlmostEqual(r['share_removed'], 1.0)
        r = clk.reading(dict(CFG, decomposition={'RF5': CFG['decomposition']['RF5']}), dict(P={'200': dict(contrasts=mk(raw, [x / 2 for x in raw]))}))['steady_state']['RF5']['P200|E_m2_phase']
        self.assertEqual(r['clocked']['position'], 'below 0'); self.assertAlmostEqual(r['share_removed'], 0.5)
        r = clk.reading(dict(CFG, decomposition={'RF5': CFG['decomposition']['RF5']}), dict(P={'200': dict(contrasts=mk([-.01, .01, 0., .02, -.02, 0.], raw))}))['steady_state']['RF5']['P200|abs_r']
        self.assertEqual(r['raw']['position'], 'includes 0'); self.assertIsNone(r['share_removed'])           # no raw difference to apportion
        # no both-sides-eligible seed: the steady-state reading is empty, the all-units reading is still there
        mk0 = mk(raw, raw)
        for c_ in mk0.values():
            for X in c_:
                c_[X] = dict(c_[X], steady_state=None)
        r = clk.reading(dict(CFG, decomposition={'RF5': CFG['decomposition']['RF5']}), dict(P={'200': dict(contrasts=mk0)}))
        self.assertIsNone(r['steady_state']['RF5']['P200|abs_r']['raw']['mean']); self.assertEqual(r['steady_state']['RF5']['P200|abs_r']['raw']['n_seeds'], 0)
        self.assertEqual(r['all_units']['RF5']['P200|abs_r']['raw']['position'], 'below 0')


class AuditR2B(unittest.TestCase):
    """Audit r2-B regressions (audit/followups_r2b_20261127): each test fails on the code before the fix."""

    def test_B01_driver_refused_while_another_holds_the_out(self):
        root = SCR / f'b01_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); out = root / 'OUT'
        with clk.frt.unique_driver(out):                                                                           # another driver of this OUT (old claim_driver: same pid -> allowed)
            self.assertEqual(clk.driver(CFG, out, root / 'cfg.json', root / 'cfg.json', poll=0), 1)
        self.assertFalse((out / 'FAILED').exists()); (out / 'DRIVER_HOST').write_text('otherhost\n')
        self.assertEqual(clk.driver(CFG, out, root / 'cfg.json', root / 'cfg.json', poll=0), 1)                     # foreign host

    def test_B02_clocked_resume_skips_bad_checkpoints(self):
        out = SCR / f'b02_{os.getpid()}'; shutil.rmtree(out, ignore_errors=True); (out / 'ckpt').mkdir(parents=True); k = kern('AR4-RF5-H2'); lab = ('t', 'h2c'); j = dict(id='AR4-RF5-H2-clk_s1_P16_L16', L=16)
        ref, _, _ = clk.run_clocked(k, 16, PROTO, 0.87, 12, 10, lab, segmented=False); good = out / 'ckpt' / f"{j['id']}.tokA.pt"
        with self.assertRaises(dxi.Interrupted):
            clk.run_clocked(k, 16, PROTO, 0.87, 12, 10, lab, ckpt=good, seg_max=5, stop_after=4, resume=[good])
        ck = torch.load(good, weights_only=False); self.assertGreater(ck['nr'], 0); bad = dict(ck, k=ck['k'] + 5); bad['R'] = {q: v.clone() for q, v in ck['R'].items()}; bad['R']['m'][0, 0] = float('nan')
        torch.save(bad, out / 'ckpt' / f"{j['id']}.tokB.pt")
        c = clk.frt.safe_ckpts(dxi.ckpts_of, out, j); self.assertEqual([x.name for x in c], [good.name]); self.assertEqual(len(dxi.ckpts_of(out, j)), 2)
        got, _, _ = clk.run_clocked(k, 16, PROTO, 0.87, 12, 10, lab, ckpt=out / 'ckpt' / 'new.pt', seg_max=5, resume=c)
        cmp(self, ref, got)                                                                                        # bitwise the fresh run (old resume: the NaN prefix)
        import inspect
        self.assertIn('frt.safe_ckpts(ckpts_of', inspect.getsource(clk.run_emu)); self.assertIn('frt.ckpt_guard(dstr', inspect.getsource(clk.worker)); self.assertIn('frt.isolate_failed', inspect.getsource(clk.worker))

    @needs_pilot
    def test_M03_manifest_must_be_the_locked_bytes(self):
        root = SCR / f'm03_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); cfg = tiny_cfg(root); fake_n13(cfg, with_rollouts=False); n13 = Path(cfg['n13']['out'])
        mp = n13 / 'pred/models/AR4-RF5-retrain_s1/net.manifest.json'; man = json.loads(mp.read_text()); mp.write_text(json.dumps(dict(man, recipe_sha256='0' * 64)))
        self.assertRaisesRegex(RuntimeError, 'not in the N13 lock|upstream lock mismatch', clk.n13_check, cfg, 'AR4-RF5_s1')   # old: unchecked field -> accepted

    def test_m01_clock_bootstrap_uses_a_fixed_cell_set(self):
        BE = np.full((3, 4), 10.); BR = np.full((3, 4), 9.); el = np.array([True, True, False])
        cb, info = clk.clock_boot(BE, BR, el); np.testing.assert_allclose(cb, 0.9); self.assertEqual(info['coverage'], 1.)
        BE[1, 2] = np.nan                                                                                          # one selected cell missing in one replicate
        cb, info = clk.clock_boot(BE, BR, el); self.assertEqual(len(cb), 0); self.assertEqual(info['coverage'], .75); self.assertEqual(list(info['valid_cells_per_boot']), [2, 2, 1, 2])
        BE[2, 0] = np.nan; self.assertEqual(clk.clock_boot(BE, BR, el)[1]['coverage'], .75)                         # an unselected cell does not matter
        d = dict(c=np.float64(.9), c_boot=np.array([], float), boot_coverage=np.float64(.75), cell_L=np.array([16]), cell_T=np.array([2.3]), tau_emu=np.array([10.]), tau_ref=np.array([9.]),
                 closed=np.array([True]), eligible=np.array([True]), log_ratio=np.log(np.array([.9])))
        s = clk.clock_summary(d, CFG['clock']); self.assertIsNone(s['ci95']); self.assertEqual(s['boot_coverage'], .75)


class FaultPolicy(unittest.TestCase):
    """GPU fault policy (docs/GPU_FAULT_POLICY.md) and the NAS heartbeat, on the frozen N13 helpers."""

    def test_quarantine_and_release(self):
        root = SCR / f'q_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); out = root / 'OUT'; (out / 'fail').mkdir(parents=True)
        me = dstr.card_tag(); cfg = dict(CFG)
        dxi._put_json(out / 'fail' / 'clock_AR4-RF5_s1.aaaa0001.json', dict(me, kind='cuda_error', error='x'))
        self.assertIsNone(dstr.quarantine_check(out, cfg))                                               # one job: not yet
        dxi._put_json(out / 'fail' / 'clock_AR4-RF5_s1.aaaa0002.json', dict(me, kind='error', error='x'))
        self.assertIsNone(dstr.quarantine_check(out, cfg))                                               # the same job twice: still one job
        dxi._put_json(out / 'fail' / 'AR4-RF9-clk_s2_P200_L128.aaaa0003.json', dict(me, kind='non_finite', error='x'))
        q = dstr.quarantine_check(out, cfg); self.assertIsNotNone(q); self.assertEqual(sorted(q['jobs']), ['AR4-RF9-clk_s2_P200_L128', 'clock_AR4-RF5_s1'])
        qf = list(out.glob('QUARANTINE_*')); self.assertEqual(len(qf), 1)
        qf[0].rename(qf[0].with_name(qf[0].name + '.released.1')); self.assertIsNone(dstr.quarantine_check(out, cfg))   # released by a person
        other = dict(me, card='otherhost:7', card_uuid='GPU-other'); dxi._put_json(out / 'fail' / 'emu_x.aaaa0004.json', dict(other, kind='error', error='x'))
        self.assertIsNone(dstr.quarantine_check(out, cfg))                                               # another card's failure does not count here

    def test_non_finite_outputs_fail(self):
        a = dict(c=np.float64(0.9), eligible=np.array([True, False]), tau_emu=np.array([3., np.nan]), tau_ref=np.array([3., 1.]), log_ratio=np.array([0., np.nan]),
                 c_boot=np.array([np.nan, .9]), q_m2_emu_L16=np.array([.1, .2]))
        clk.check_clock_finite(a, 'x')                                                                    # NaN only where allowed
        for k, v in (('c', np.float64(np.nan)), ('q_m2_emu_L16', np.array([.1, np.inf])), ('tau_emu', np.array([np.nan, 1.]))):
            with self.assertRaisesRegex(RuntimeError, 'non-finite output'):
                clk.check_clock_finite(dict(a, **{k: v}), 'x')
        with self.assertRaisesRegex(RuntimeError, 'non-finite output'):
            dstr.check_finite_output(dict(m=np.array([[1., np.nan]], np.float32)), 'x')

    def test_clock_out_of_bounds_is_a_study_stop_not_a_card_fault(self):
        root = SCR / f'oob_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); out = root / 'OUT'
        cfg = dict(CFG, n13=dict(CFG['n13'], out=str(root / 'N13')), jobs=dict(CFG['jobs']))
        (root / 'N13').mkdir(); (root / 'N13' / 'LOCK.json').write_text('{}')
        J = {j['id']: j for j in clk.jobs(cfg)}; (out / 'done').mkdir(parents=True); self.assertFalse(clk.ready(cfg, out, J['clock_AR4-RF5_s1']))
        (out / clk.N13_MARKER).write_text('{}'); mo = clk.marker_ok; clk.marker_ok = lambda c_, m_: True; self.addCleanup(setattr, clk, 'marker_ok', mo)   # (validated N13 inputs, as the driver would)
        self.assertTrue(clk.ready(cfg, out, J['clock_AR4-RF5_s1']))
        dxi._link_json(clk.oob_file(out, 'AR4-RF5_s1'), dict(model='AR4-RF5_s1', c=2.7))
        self.assertFalse(clk.ready(cfg, out, J['clock_AR4-RF5_s1'])); self.assertFalse(clk.ready(cfg, out, J['AR4-RF5-clk_s1_P200_L128']))
        self.assertTrue(clk.ready(cfg, out, J['clock_AR4-RF5_s2']))
        with self.assertRaisesRegex(RuntimeError, 'out of bounds'):
            clk.advance(cfg, out, root / 'x', root / 'y')
        self.assertFalse((out / 'fail').exists() and list((out / 'fail').iterdir()))                       # nothing counted against a card

    def test_single_driver_and_slow_cards(self):
        root = SCR / f'drv_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
        out = root / 'OUT'; (out / 'done').mkdir(parents=True); j0 = [j for j in clk.jobs(CFG) if j['stage'] == 'emu'][0]
        J = [dict(j0, id=f"{j0['id']}_{i}") for i in range(4)]
        for i, j in enumerate(J):
            dxi._link_json(dxi.done_path(out, j), dict(sha256='x', seconds_this_attempt=50 if i else 500, card_uuid=f'GPU-{i}'))
        self.assertEqual([w['card'] for w in clk.slow_cards(CFG, out, J)], ['GPU-0'])

    def test_quench_gain_uses_the_structures_own_seeds(self):
        import inspect
        self.assertIn("res['clock'][f'{st}_s{sd[0]}']", inspect.getsource(clk.stage_score)); self.assertNotIn('cfg["seeds"][0]', inspect.getsource(clk.stage_score))

    def test_nas_heartbeat_mtime_advances(self):
        """dxi.beat (used by the workers) writes hb.<token> by tmp + rename, so the file's mtime advances on the NAS at every
        beat (the claim staleness test reads it)."""
        import time as _t
        d = HERE / f'.hbtest_{os.getpid()}'; d.mkdir()
        try:
            dxi.beat(d, 'tok', dict(block=0, N=1)); m0 = (d / 'hb.tok').stat().st_mtime; i0 = (d / 'hb.tok').stat().st_ino
            _t.sleep(1.5); dxi.beat(d, 'tok', dict(block=1, N=1)); st = (d / 'hb.tok').stat()
            self.assertGreater(st.st_mtime, m0); self.assertNotEqual(st.st_ino, i0)                       # a new file (rename), newer mtime
        finally:
            shutil.rmtree(d, ignore_errors=True)


class Launcher(unittest.TestCase):
    @needs_launcher
    def test_refuses_without_freeze_manifest(self):
        self.assertFalse((HERE / 'FREEZE_MANIFEST.json').exists(), 'the study is not frozen yet')
        r = subprocess.run(['bash', str(HERE / 'run_clk.sh')], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1); self.assertIn('FREEZE_MANIFEST.json missing', r.stdout)

    def test_freeze_list_and_check(self):
        fl = clk.freeze_list(HERE / 'cfg.json')
        for f in ('studies/clock_rescale/clk.py', 'studies/clock_rescale/PLAN.md', 'studies/clock_rescale/cfg.json', 'studies/clock_rescale/run_clk.sh',
                  'studies/clock_rescale/tests_clk.py', 'studies/drive_structure/dstr.py', 'studies/drive_structure/cfg.json', 'studies/driven_xi/dxi.py',
                  'studies/protocol/proto.py', 'studies/factorial/fmodel.py', 'studies/headtohead/h2hlib/stats.py', 'studies/headtohead/h2hlib/rollout.py',
                  'studies/headtohead/MAIN_OUT/s0/contract/contract.json'):
            self.assertIn(f, fl)
        self.assertFalse([f for f in fl if 'drive_structure/OUT/' in f])          # N13 outputs are verified at run time, not frozen
        # code / config hashes are not pinned in the released code: an incomplete or mismatching manifest gives a warning, not a refusal
        man = SCR / f'freeze_{os.getpid()}.json'; files = {f: lock.sha256(clk.P3 / f) for f in fl if (clk.P3 / f).is_file()}   # some listed files are not released
        man.write_text(json.dumps(dict(files=files))); self.assertEqual(clk.freeze_check(man, HERE / 'cfg.json'), len(files))
        man.write_text(json.dumps(dict(files={k: v for k, v in files.items() if not k.endswith('dstr.py')})))
        self.assertWarnsRegex(UserWarning, 'does not list', clk.freeze_check, man, HERE / 'cfg.json')
        man.write_text(json.dumps(dict(files=dict(files, **{'studies/clock_rescale/clk.py': '0' * 64}))))
        self.assertWarnsRegex(UserWarning, 'differ from the freeze manifest', clk.freeze_check, man, HERE / 'cfg.json')

    @needs_launcher
    def test_launcher_never_kills_and_keeps_gpu5_out(self):
        s = (HERE / 'run_clk.sh').read_text(); code = '\n'.join(ln for ln in s.splitlines() if not ln.lstrip().startswith('#'))
        for w in ('kill', 'pkill', 'killall'):
            self.assertNotIn(w, code)
        self.assertIn('GPU 5 is excluded', s); self.assertIn('freeze_check', s); self.assertIn('--query-compute-apps', s)
        self.assertIn('ssh "$NODE2"', s); self.assertIn('NODE2=user@198.51.100.2', s); self.assertIn('rc -eq 5', s); self.assertIn('rc -eq 4', s)
        self.assertIn('CLK_NO_DRIVER=${CLK_NO_DRIVER:-1} bash', s); self.assertIn('OUT/DRIVER_HOST', s)
        self.assertNotIn('ssh nodeB', code); self.assertNotIn('@nodeB:', code)


@unittest.skipUnless(os.environ.get('CLK_TINY') == '1', 'opt-in end-to-end pipeline (set CLK_TINY=1)')
@needs_pilot
class TinyPipeline(unittest.TestCase):
    """End-to-end run of the final code in one process (CPU): tiny synthetic contract by the frozen generator, fabricated
    N13 output (random nets, their rollouts, a LOCK.json) -> clock fits -> clocked rollouts -> import -> lock -> truth ->
    score."""

    def test_pipeline(self):
        root = SCR / f'tiny_{os.getpid()}'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True); out = root / 'OUT'; cfg = tiny_cfg(root)
        cp = root / 'cfg_tiny.json'; cp.write_text(json.dumps(cfg, indent=1)); cfg, ce = dstr.effective_cfg(cp, out); clk.cfg_check(cfg)
        self.assertEqual(clk.advance(cfg, out, ce, cp), 'wait_n13'); self.assertEqual(clk.worker(cfg, out, wait=False), 4)      # nothing runs before the N13 lock
        fake_n13(cfg); self.assertEqual(clk.worker(cfg, out, wait=False), 4)                              # N13 locked but not yet validated
        self.assertEqual(clk.advance(cfg, out, ce, cp), 'jobs'); self.assertTrue((out / clk.N13_MARKER).exists())  # the driver validates N13 once (CPU)
        for _ in range(6):
            rc = clk.worker(cfg, out, wait=False)
            if rc != 75:
                break
        self.assertEqual(rc, clk.IDLE)                                    # truth jobs are open but the gate is closed: idle, no CUDA call
        self.assertIn('imported_from', dxi.done_rec(out, dict(id='AR4-RF5_s1_P16_L16')))  # unclocked rollouts are imported by the driver (after validation), not by a worker
        self.assertEqual(clk.advance(cfg, out, ce, cp), 'truth'); t_lock = (out / 'LOCK.json').stat().st_mtime
        self.assertEqual(clk.worker(cfg, out, wait=False), 0); self.assertEqual(clk.advance(cfg, out, ce, cp), 'done'); self.assertTrue((out / 'DONE').exists())
        self.assertEqual(sorted(out.glob('fail/*.json')), []); self.assertFalse((out / 'conflict').exists())
        for f in (out / 'truth').glob('*.npz'):
            self.assertGreater(f.stat().st_mtime, t_lock)
        v = lock.verify(out / 'LOCK.json', out); self.assertTrue(v['ok'], v); L = json.loads((out / 'LOCK.json').read_text())
        self.assertEqual(len(L['predictions']), 4 + 2 * 2 * 2 + 2 * 2 * 2)   # 4 clock files, 8 clocked rollouts, 8 imported rollouts
        self.assertTrue(any(p.endswith('N13_OUT/LOCK.json') for p in L['code'])); self.assertTrue(any(p.endswith('AR4-RF5-retrain_s1/net.pt') for p in L['code']))
        res = json.loads((out / 'score.json').read_text())
        for n, c in res['clock'].items():
            self.assertTrue(0.25 <= c['c'] <= 2.0); self.assertGreater(c['n_cells'], 0); self.assertIn('16', c['quench']); self.assertEqual(sorted(c['sensitivity']), sorted(clk.SENS))
            self.assertIsNotNone(c['sensitivity']['quench_collapse'])
        print('\n  tiny clock factors', {n: round(c['c'], 3) for n, c in res['clock'].items()})
        e = np.load(out / 'pred/AR4-RF5-clk_s1_P16_L16.npz'); m = json.loads(str(e['meta'])); c = res['clock']['AR4-RF5_s1']['c']
        self.assertEqual(m['clock'], c); self.assertEqual(m['burn'], int(round(20 / c))); self.assertEqual(m['source_model'], 'AR4-RF5_s1'); self.assertIn('clock_rescale_e5_tiny', m['rng_label'])
        t = np.load(out / 'truth/truth_P16_L16.npz'); self.assertTrue(np.array_equal(e['t'], t['t'])); self.assertTrue(np.array_equal(e['T'], t['T']))
        self.assertLessEqual(np.abs(e['t_emu'] - e['t']).max(), c * TAU / 2 + 1e-9)
        for Ps in ('16', '32'):
            o = res['P'][Ps]; self.assertEqual(len(o['units']), 8)
            for cn in ('RF5_H2c_minus_H1c', 'RF5_H2_minus_H1', 'RF5_H1c_minus_H1', 'RF5_H2c_minus_H2', 'RF5_interaction', 'RF5_H1c_minus_H2'):
                self.assertEqual(o['contrasts'][cn]['seeds'], [1, 2]); self.assertIsNotNone(o['contrasts'][cn]['abs_r']['mean'])
            self.assertIn('E_m2_phase', o['units']['AR4-RF5-H2-clk_s2'])
        q = res['reading']['all_units']['RF5']['P16|abs_r']; self.assertIn('steady_state', res['reading'])
        for u in res['P']['16']['units'].values():
            self.assertIn(u['class'], ('steady_state', 'finite_window')); self.assertEqual(u['eligible'], u['class'] == 'steady_state')
        for n_ in ('clock_AR4-RF5_s1', 'AR4-RF5-clk_s1_P16_L16', 'truth_P16_L16'):
            self.assertIn('card_uuid', dxi.done_rec(out, dict(id=n_)))
        self.assertAlmostEqual(q['interaction']['mean'], q['clocked']['mean'] - q['raw']['mean'], places=10)
        md = (out / 'score.md').read_text()
        for x in ('Clock factors', 'Decomposition RF5, STEADY STATE', 'Decomposition RF5, all units', 'share removed', 'E_m2_phase', 'paired difference', 'recorded: critical only', 'class (both sides)'):
            self.assertIn(x, md)
        self.assertIs(dstr.schedule, proto.schedule); self.assertEqual(clk.statuscheck(cfg, out), 0)
        shutil.copyfile(out / 'score.md', HERE / 'tiny_score_example.md')


if __name__ == '__main__':
    SCR.mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=2)
