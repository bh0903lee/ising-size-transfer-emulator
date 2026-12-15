"""Tests for N14b spatial_groups. Frozen inputs (driven_xi, headtohead/MAIN_OUT, factorial, why_spatial) are only read.

  CPU:  CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu python -B tests_sgr.py
  GPU:  CUDA_VISIBLE_DEVICES=<g> python -B tests_sgr.py     (runner identities on the card)
Scratch output goes to $SGR_SCRATCH (default: a fresh temporary directory).
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sgr  # noqa: E402
import sgr_post  # noqa: E402
import smoke_sgr  # noqa: E402
from sgr import dxi, wsp  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402

CFG = json.loads((HERE / 'cfg.json').read_text())
SCR = Path(os.environ.get('SGR_SCRATCH') or tempfile.mkdtemp(prefix='sgr_tests_')); SCR.mkdir(parents=True, exist_ok=True)
P8 = dict(name='P40', kind='periodic', T_mid=2.27, amp=0.25, period=40, n_periods=3, rec_every=1, burn=4, window_start=1)   # 20 records per cycle: every phase bin filled
_K = []


def emu():
    if not _K:
        import h2h
        from h2hlib.contract import Contract
        C = Contract(dxi.inh.resolve_from(dxi.HERE, CFG['contract']), verify=False)
        _K.append(h2h.load_trained(dict(type='p2', variant='C4r5'), sgr.NEXT / 'headtohead/MAIN_OUT/s0/pred/net_emu_s1.pt', C)[0])
    return _K[0]


def same(a, b, keys):
    return all(np.array_equal(a[k], b[k], equal_nan=True) for k in keys)


def fake_n13_records(root, c):
    """Stand-in N13 OUT records (cfg_effective, per fmodel kernel selection.json / bundle.json / train done record) so
    that a production-mode (standin false) cfg can be frozen in a test; N13 has published nothing yet."""
    out = Path(root) / 'N13_OUT'; (out / 'done').mkdir(parents=True, exist_ok=True); (out / 'cfg_effective.json').write_text('{}')
    for mc in c['kernels'].values():
        if mc['type'] == 'fmodel':
            n = f"{mc['key']}_s{mc['seed']}"; d = out / 'pred' / 'models' / n; d.mkdir(parents=True, exist_ok=True)
            (d / 'selection.json').write_text('{}'); (d / 'bundle.json').write_text('{}'); (out / 'done' / f'train_{n}.json').write_text('{}')
    return str(out)


class Runner(unittest.TestCase):
    def test_bitwise_equal_to_dxi(self):
        """run_driven_g returns dxi.run_driven's arrays bit for bit (model and microscopic truth) plus the group record."""
        for kind, k in (('emu', emu()), ('truth', None)):
            a = sgr._orig['run_driven'](kind, k, 16, P8, 24, 4, ('sgr_test', kind, 'P8', 16))   # the frozen runner (dxi.run_driven may be patched by install)
            b = sgr.run_driven_g(kind, k, 16, P8, 24, 4, ('sgr_test', kind, 'P8', 16), groups=8)
            self.assertTrue(same(a, b, a.keys()), kind); self.assertEqual(b['SkG'].shape, (len(wsp.AGGS), 8, 8, 5)); self.assertEqual(list(b['SkG_nper']), [3] * 8)
            self.assertEqual(list(b['SkG_aggs']), list(wsp.AGGS))

    def test_group_record_consistent(self):
        """mean over groups of SkG[a] = the aggregate of dxi's chain-mean Sk with wsp's weights (equal group sizes)."""
        b = sgr.run_driven_g('emu', emu(), 16, P8, 24, 4, ('sgr_test', 'c', 'P8', 16), groups=4)
        M = sgr.agg_matrix(b['t'], P8); ref = np.einsum('ar,rij->aij', M, b['Sk'].astype(np.float64))
        self.assertTrue(np.allclose(b['SkG'].mean(1), ref, rtol=2e-6, atol=1e-9)); self.assertTrue(np.all(b['SkG'] >= 0))
        self.assertEqual(M.shape, (len(wsp.AGGS), len(b['t']))); self.assertTrue(np.allclose(M.sum(1), 1))
        pw = dict(P=40, n=3, window_start=1, rec_every=1); Mw, idx, _, _ = wsp.agg_weights(b['t'], pw); self.assertTrue(np.array_equal(M[:, idx], Mw))

    def test_groups_rule(self):
        g = sgr.group_of(1320, 40); self.assertEqual(np.bincount(g).tolist(), [33] * 40)
        for k in range(40):
            self.assertEqual(np.bincount(np.arange(1320)[g == k] % 3).tolist(), [11, 11, 11])          # +1 / -1 / random starts
        self.assertRaises(ValueError, sgr.group_of, 1320, 7)

    def test_resume_exact(self):
        k = emu(); full = sgr.run_driven_g('emu', k, 16, P8, 24, 4, ('sgr_test', 'r', 'P8', 16), segmented=False, groups=8); ck = SCR / 'ck.pt'
        self.assertRaises(dxi.Interrupted, sgr.run_driven_g, 'emu', k, 16, P8, 24, 4, ('sgr_test', 'r', 'P8', 16), ckpt=ck, seg_max=3, stop_after=2, groups=8)
        self.assertEqual(torch.load(ck, weights_only=False)['SkG'].shape[1], 8)
        b = sgr.run_driven_g('emu', k, 16, P8, 24, 4, ('sgr_test', 'r', 'P8', 16), ckpt=ck, seg_max=3, groups=8)
        self.assertTrue(same(full, b, [q for q in full if not q.startswith('SkG_')]))
        dck = SCR / 'dxi_ck.pt'   # a dxi checkpoint (other signature) is ignored, not mixed in
        self.assertRaises(dxi.Interrupted, sgr._orig['run_driven'], 'emu', k, 16, P8, 24, 4, ('sgr_test', 'r', 'P8', 16), ckpt=dck, seg_max=3, stop_after=2)
        b2 = sgr.run_driven_g('emu', k, 16, P8, 24, 4, ('sgr_test', 'r', 'P8', 16), ckpt=dck, seg_max=3, groups=8); self.assertTrue(same(full, b2, ['SkG', 'm', 'Sk']))

    def test_dxi_pipeline_uses_group_runner(self):
        d = sgr.install(dict(groups=dict(G=8))); self.assertIs(d.run_driven, sgr.run_driven_g); self.assertEqual(sgr.GROUPS[0], 8)


def fields(rs, n, l, xi=2.0):
    """n Gaussian random fields on an l x l torus with spectrum 1 / (1 + xi^2 |k|^2) (k = 0 included)."""
    f = np.fft.fftfreq(l) * 2 * np.pi; kx, ky = np.meshgrid(f, f, indexing='ij'); Pt = 1 / (1 + xi ** 2 * (kx ** 2 + ky ** 2))
    z = rs.randn(n, l, l) + 1j * rs.randn(n, l, l)
    return np.fft.ifft2(np.sqrt(Pt) * z).real * l / math.sqrt(2) / 4


def group_spectra(y, G):
    """y [G * m, l, l] -> [G, l, l//2+1] mean coarse power per group (the record's definition)."""
    l = y.shape[-1]; P = np.abs(np.fft.fft2(y)) ** 2 / l ** 2; H = P[:, :, :l // 2 + 1]
    return H.reshape(G, -1, l, l // 2 + 1).mean(1)


class Estimator(unittest.TestCase):
    def test_linear_identity_and_shells(self):
        rs = np.random.RandomState(1); l = 16; S = group_spectra(fields(rs, 40 * 3, l), 40); g = wsp.Geo(2 * l)
        q, _ = wsp.spec_quants(S, g); qm, _ = wsp.spec_quants(S.mean(0, keepdims=True), g)
        for k in sgr_post.LIN_POS + sgr_post.LIN_SIGNED:
            self.assertAlmostEqual(q[k].mean(), qm[k][0], delta=1e-10 * abs(qm['I_all'][0]))
        sk = sgr_post.sk_shells(np.ones((2, l, l // 2 + 1)), g); self.assertTrue(np.allclose(sk, 1)); self.assertEqual(sk.shape, (2, l // 2))
        Sx = np.zeros((1, l, l // 2 + 1)); Sx[0, 1, 0] = 4.; self.assertAlmostEqual(sgr_post.sk_shells(Sx, g)[0, 0], 4 / 8)
        n = np.rint(g.kmag * g.L / (2 * math.pi)); self.assertEqual(float((g.w * (n == 1)).sum()), 8.)   # shell j = 1: |n| in [0.5, 1.5): (+-1, 0), (0, +-1), (+-1, +-1)

    def coverage(self, reps, G, m_mod, m_ref, xi=2.0, seed=0):
        """Null: model and reference share the field law; model groups average m_mod fields, reference groups m_ref
        (unequal variances). Returns coverage of the 95% intervals of log I(R) ratios and of the fractions."""
        rs = np.random.RandomState(seed); l = 16; g = wsp.Geo(2 * l); hit = {}; n = 0
        for _ in range(reps):
            Sm = group_spectra(fields(rs, G * m_mod, l, xi), G); Sr = group_spectra(fields(rs, G * m_ref, l, xi), G)
            qm, _ = wsp.spec_quants(Sm, g); qr, _ = wsp.spec_quants(Sr, g); n += 1
            for k in ('I_R4', 'I_R8', 'I_R16', 'I_all'):
                e = sgr_post.welch_lr(qm[k], qr[k]); hit[k] = hit.get(k, 0) + (e['lo'] <= 0 <= e['hi'])
            for k in ('I_R8', 'Ic_R8'):
                e = sgr_post.welch_frac(qm[k], qr[k], qr['I_all']); hit['frac_' + k] = hit.get('frac_' + k, 0) + (e['lo'] <= 0 <= e['hi'])
            e = sgr_post.welch_lr(sgr_post.sk_shells(Sm, g)[:, 1], sgr_post.sk_shells(Sr, g)[:, 1]); hit['S_k2'] = hit.get('S_k2', 0) + (e['lo'] <= 0 <= e['hi'])
            e = sgr_post.welch_loglin([(1, qm['I_R8']), (-1, qm['I_R4'])], [(1, qr['I_R8']), (-1, qr['I_R4'])]); hit['loglin_R8_R4'] = hit.get('loglin_R8_R4', 0) + (e['lo'] <= 0 <= e['hi'])
        return {k: v / n for k, v in hit.items()}

    def test_coverage_unequal_variance(self):
        """Simulated null with variance ratio 4 (and 1): every 95% interval covers 0 in 0.93-0.97 of 800 replicates
        (MC se 0.008). Printed for the log."""
        for G, mm, mr in ((40, 1, 4), (40, 2, 2), (16, 1, 4)):
            c = self.coverage(800, G, mm, mr, seed=G + mm)
            print(f'\n[coverage] G {G}, chains per group model {mm} / reference {mr}:', {k: round(v, 3) for k, v in c.items()})
            for k, v in c.items():
                self.assertTrue(0.925 <= v <= 0.975, (G, mm, mr, k, v))

    def test_halfsplit_t1_would_be_wider(self):
        """The reason for N14b: with one half-split (1 df) the conservative interval multiplier is t1 = 12.71; with G = 40
        groups the Welch multiplier is about 2.0."""
        rs = np.random.RandomState(3); l = 16; g = wsp.Geo(2 * l); Sm = group_spectra(fields(rs, 40, l), 40); Sr = group_spectra(fields(rs, 40, l), 40)
        x = rs.rand(40) + 1; e1 = sgr_post.welch_lr(x, x[::-1]); e2 = sgr_post.welch_loglin([(1, x)], [(1, x[::-1])])     # welch_loglin with one term = welch_lr
        self.assertAlmostEqual(e1['se'], e2['se']); self.assertAlmostEqual(e1['df'], e2['df'])
        e = sgr_post.welch_lr(wsp.spec_quants(Sm, g)[0]['I_R8'], wsp.spec_quants(Sr, g)[0]['I_R8']); self.assertLess(e['half_width'] / e['se'], 2.1); self.assertGreater(e['df'], 30)
        self.assertAlmostEqual(wsp.T_CONS, 12.706205, 5)

    def test_bins_familywise(self):
        """20 correlated phase bins under the null (common field + bin-specific field, correlation ~0.7): the
        simultaneous band from the joint group bootstrap (wsp.sim_band) flags at least one bin in 0.01-0.10 of 300
        replicates; pointwise Welch flags occur at 0.03-0.07 per bin. 3 chains per group (production: 33)."""
        rs = np.random.RandomState(7); l = 8; g = wsp.Geo(2 * l); G = 40; m = 3; any_flag = 0; pw = 0; nb = 0; reps = 300
        for r in range(reps):
            def run():
                c = fields(rs, G * m, l); return np.stack([wsp.spec_quants(group_spectra(np.sqrt(0.7) * c + np.sqrt(0.3) * fields(rs, G * m, l), G), g)[0]['I_R8'] for _ in range(20)])
            xm, xr = run(), run(); lp, lb = sgr_post.boot_lr_bins(xm, xr, 400, rs); band = wsp.sim_band(lp, lb); any_flag += bool(band['any_flagged'])
            for i in range(20):
                e = sgr_post.welch_lr(xm[i], xr[i]); pw += e['label'] in ('deficit', 'excess') if e['label'] else 0; nb += 1
        print(f'\n[bins] family-wise flag rate {any_flag / reps:.3f}; pointwise Welch flag rate {pw / nb:.3f}')
        self.assertTrue(0.01 <= any_flag / reps <= 0.10, any_flag / reps); self.assertTrue(0.03 <= pw / nb <= 0.07, pw / nb)

    def test_power_detects_a_real_difference(self):
        """Model correlation length 1.0 vs reference 2.0 with the same k = 0 power (same I_L by construction): G = 40
        groups of 33 chains resolve the short-distance difference of I(R = 4) (more short-wavelength power in the
        short-length model: an excess; about +0.57 in log with half-width 0.02), and I_L is not flagged (fixed seed)."""
        rs = np.random.RandomState(11); l = 16; g = wsp.Geo(2 * l)
        Sm = group_spectra(fields(rs, 40 * 33, l, xi=1.0), 40); Sr = group_spectra(fields(rs, 40 * 33, l, xi=2.0), 40)
        qm, qr = wsp.spec_quants(Sm, g)[0], wsp.spec_quants(Sr, g)[0]
        self.assertEqual(sgr_post.welch_lr(qm['I_R4'], qr['I_R4'])['label'], 'excess')
        self.assertNotIn(sgr_post.welch_lr(qm['I_all'], qr['I_all'])['label'], ('deficit', 'excess'))

    def test_pool(self):
        cs = [dict(G_ref=40, x=dict(log_ratio=v, se_ref=0.01)) for v in (0.1, 0.2, 0.3)]
        p = sgr_post.pool(cs, lambda c: c['x']); r = wsp.pooled_iv(np.array([0.1, 0.2, 0.3]), 0.01, 39)
        self.assertAlmostEqual(p['mean'], 0.2); self.assertEqual((p['lo'], p['hi'], p['df']), (r['lo'], r['hi'], 2))


class FaultPolicy(unittest.TestCase):
    """docs/GPU_FAULT_POLICY.md: card quarantine, non-finite outputs as failures, card UUID in the records."""

    CUDA = 'Traceback ...\nRuntimeError: CUDA error: an illegal memory access was encountered'

    def fail(self, out, job, card, cu=None, err=None):
        (out / 'fail').mkdir(parents=True, exist_ok=True)
        (out / 'fail' / f'{job}.{os.urandom(4).hex()}.json').write_text(json.dumps(dict(host=card.split(':')[0], gpu=card.split(':')[1], card=card, card_uuid=cu,
                                                                                          error=err or self.CUDA)))

    def test_fault_classes(self):
        """Only CUDA / driver faults and card-specific non-finite results count against a card; deterministic job failures
        (other exceptions, a non-finite result on two or more cards, out of memory) do not."""
        self.assertEqual([sgr.fault_class(e) for e in (self.CUDA, 'torch.cuda.OutOfMemoryError: CUDA out of memory', 'ValueError: bad shape',
                                                      'FloatingPointError: non-finite outputs: m (3 non-finite)', 'CUBLAS_STATUS_EXECUTION_FAILED', 'NVML: Unknown Error', None)],
                         ['cuda', 'job', 'job', 'nonfinite', 'cuda', 'cuda', 'job'])
        out = SCR / 'q3'; NF = 'FloatingPointError: non-finite outputs: Sk (1 non-finite)'
        self.fail(out, 'emu_s101_P200_L128', 'h:1', err='ValueError: x'); self.fail(out, 'emu_s102_P200_L128', 'h:1', err='CUDA out of memory')
        self.assertEqual(sgr.card_quarantine(out, 'h', '1'), (False, []))                                     # job failures only
        self.fail(out, 'emu_s103_P200_L128', 'h:1', err=NF); self.fail(out, 'emu_s103_P200_L128', 'h:2', err=NF)   # deterministic non-finite (2 cards)
        self.assertEqual(sgr.card_quarantine(out, 'h', '1'), (False, []))
        self.fail(out, 'emu_s104_P200_L128', 'h:1', err=NF)                                                     # card-specific non-finite
        self.assertEqual(sgr.card_quarantine(out, 'h', '1'), (False, ['emu_s104_P200_L128']))
        self.fail(out, 'truth_P200_L128', 'h:1')                                                                  # + a CUDA fault -> 2 distinct jobs
        self.assertEqual(sgr.card_quarantine(out, 'h', '1'), (True, ['emu_s104_P200_L128', 'truth_P200_L128']))
        self.assertFalse(sgr.card_quarantine(out, 'h', '2')[0])

    def test_card_quarantine(self):
        out = SCR / 'q1'
        self.fail(out, 'emu_s101_P200_L128', 'nodeX:3'); self.fail(out, 'emu_s101_P200_L128', 'nodeX:3')       # same job twice: 1 distinct job
        self.fail(out, 'emu_s102_P200_L128', 'nodeX:4'); (out / 'fail' / 'junk.json').write_text('{not json')
        self.assertEqual(sgr.card_quarantine(out, 'nodeX', '3'), (False, ['emu_s101_P200_L128'])); self.assertFalse((out / 'QUARANTINE_nodeX_3').exists())
        self.fail(out, 'truth_P400_L128', 'nodeX:3')                                                           # second distinct job -> quarantined
        q, jobs = sgr.card_quarantine(out, 'nodeX', '3'); self.assertTrue(q); self.assertEqual(len(jobs), 2)
        self.assertEqual(json.loads((out / 'QUARANTINE_nodeX_3').read_text())['failed_jobs'], jobs)
        self.assertFalse(sgr.card_quarantine(out, 'nodeX', '4')[0])                                            # other card: one job
        self.fail(out, 'small_P200_L8', 'nodeY:0', cu='GPU-abc'); self.fail(out, 'small_P400_L8', 'nodeY:1', cu='GPU-abc')
        self.assertTrue(sgr.card_quarantine(out, 'nodeY', '1', uuid='GPU-abc')[0])                             # same card UUID under two indices
        # the launcher's command line: exit 4 when quarantined, 0 otherwise
        cmd = lambda g: subprocess.run([sys.executable, '-B', str(HERE / 'sgr.py'), 'quarantine', '--out', str(out), '--gpu', g, '--host', 'nodeX', '--uuid', ''],
                                       capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES='')).returncode
        self.assertEqual((cmd('3'), cmd('4')), (4, 0))
        for f in (HERE / 'run_sgr.sh', HERE.parent / 'colour_resample' / 'run_crs.sh', HERE.parent / 'failed_spatial' / 'run_fsp.sh'):
            if not f.exists():
                self.skipTest('launch scripts not released (the quarantine command itself passed)')
            t = f.read_text(); self.assertIn('$SGR quarantine --out $OUT --gpu', t, f); self.assertIn('[ "\\$q" -eq 4 ]', t, f)
            self.assertLess(t.index('quarantine --out'), t.index(' worker --cfg'), f)                         # checked before every (re)start
            self.assertEqual(subprocess.run(['bash', '-n', str(f)]).returncode, 0)

    def test_nonfinite_outputs_fail(self):
        a = dict(m=np.zeros((3, 6)), Sk=np.ones((3, 4, 3)), S30=np.full((3, 6), np.nan), S40=np.full((3, 6), np.nan), t=np.arange(3))
        sgr.check_finite(a, 8)                                                                     # l = 4: S30 / S40 NaN by design
        self.assertRaisesRegex(FloatingPointError, 'S30', sgr.check_finite, a, 16)
        b = dict(a, Sk=np.ones((3, 4, 3))); b['Sk'][1, 0, 0] = np.inf; self.assertRaisesRegex(FloatingPointError, 'Sk', sgr.check_finite, b, 8)
        orig = sgr._orig['run_job']
        try:
            sgr._orig['run_job'] = lambda *x: (dict(m=np.array([np.nan]), meta='{}'), {})
            self.assertRaises(FloatingPointError, sgr.run_job_checked, {}, SCR, dict(id='job_t', L=16), 't')
            sgr._orig['run_job'] = lambda *x: (dict(m=np.array([1.0]), meta='{}'), {})
            self.assertIn('card_uuid', sgr.run_job_checked(dict(kernels={}), SCR, dict(id='job_t', L=16, role='r', stage='emu', chains=1, blocks=1), 't')[1])
        finally:
            sgr._orig['run_job'] = orig
        d = sgr.install_runner(8); self.assertIs(d.run_job, sgr.run_job_checked); self.assertIs(d._fail, sgr.fail_record)
        (SCR / 'q2' / 'fail').mkdir(parents=True, exist_ok=True); sgr.fail_record(SCR / 'q2', dict(id='emu_s101_P200_L128'), 'tb'); r = json.loads(next((SCR / 'q2' / 'fail').glob('*.json')).read_text())
        self.assertEqual(set(r), {'host', 'gpu', 'card', 'card_uuid', 'fault', 'error'}); self.assertEqual(r['card'], dxi.card_id())


def released_selection_cfg(cfg_path):
    """cfg_path itself, or (a cfg that names N16's selection) a scratch copy carrying the sha256 of the released
    local_kernel/OUT/SELECTION.json: the released file has its net paths made relative, so its sha256 differs from the
    selection_sha256 pinned at run time."""
    c = json.loads(Path(cfg_path).read_text())
    if not c.get('selection_sha256'):
        return cfg_path
    lk = HERE.parent / 'local_kernel'; sha = sgr.lock.sha256(lk / 'OUT' / 'SELECTION.json')
    if sha == c['selection_sha256']:
        return cfg_path
    d = SCR / f'released_{Path(cfg_path).parent.name}'; d.mkdir(parents=True, exist_ok=True)
    n = json.loads((lk / 'cfg_dxi.json').read_text()); n['selection_sha256'] = sha; (d / 'cfg_dxi.json').write_text(json.dumps(n))
    c['selection_sha256'] = sha; c['n16'] = dict(c['n16'], cfg_dxi=str(d / 'cfg_dxi.json')); (d / 'cfg.json').write_text(json.dumps(c))
    return d / 'cfg.json'


class Audit(unittest.TestCase):
    """Internal audit (2026-11-27) regressions: M1 corrupted checkpoints, M2 quarantine release, M3 I_conn labels,
    MINOR 1 cross-card CUDA faults, MINOR 3 skewed per-chain m^2."""
    P = dict(name='P40', kind='periodic', T_mid=2.27, amp=0.25, period=40, n_periods=3, rec_every=1, burn=4, window_start=1)

    def test_m1_corrupted_checkpoint_not_resumed(self):
        """The auditor's nan_probe: an interrupted run whose checkpoint is then given NaN records (as a faulty card
        leaves it) is NOT resumed; the result equals the run without any checkpoint. And run_job_checked moves its own
        checkpoint to ckpt/suspect/ on a non-finite failure."""
        k = emu(); lab = ('sgr_test', 'm1', 'P40', 16); ck = SCR / 'm1.pt'
        full = sgr.run_driven_g('emu', k, 16, self.P, 24, 4, lab, groups=8, segmented=False)
        self.assertRaises(dxi.Interrupted, sgr.run_driven_g, 'emu', k, 16, self.P, 24, 4, lab, ckpt=ck, seg_max=7, stop_after=3, groups=8)
        d = torch.load(ck, weights_only=False); self.assertGreater(d['nr'], 0); d['R']['m'][:] = float('nan'); torch.save(d, ck)
        self.assertFalse(sgr.ckpt_finite(d, 16))
        r = sgr.run_driven_g('emu', k, 16, self.P, 24, 4, lab, resume=[ck], seg_max=7, groups=8)
        self.assertTrue(all(np.array_equal(full[q], r[q]) for q in ('m', 'Sk', 'SkG'))); sgr.check_finite({q: v for q, v in r.items() if q not in ('SkG_aggs', 'SkG_rule')}, 16)
        d2 = torch.load(ck, weights_only=False); d2['SkG'][0, 0, 0, 0] = float('inf'); self.assertFalse(sgr.ckpt_finite(d2, 16))
        out = SCR / 'm1out'; (out / 'ckpt').mkdir(parents=True, exist_ok=True); own = out / 'ckpt' / 'job_x.tok.pt'; own.write_bytes(b'x'); other = out / 'ckpt' / 'job_x.other.pt'; other.write_bytes(b'y')
        orig = sgr._orig['run_job']
        try:
            sgr._orig['run_job'] = lambda *a: (dict(m=np.array([np.nan])), {})
            self.assertRaises(FloatingPointError, sgr.run_job_checked, {}, out, dict(id='job_x', L=16), 'tok')
            self.assertTrue((out / 'ckpt' / 'suspect' / 'job_x.tok.pt').exists() and not own.exists() and other.exists())   # only its own file
            own.write_bytes(b'x')
            def boom(*a):
                raise ValueError('a deterministic bug')
            sgr._orig['run_job'] = boom; self.assertRaises(ValueError, sgr.run_job_checked, {}, out, dict(id='job_x', L=16), 'tok'); self.assertTrue(own.exists())   # job fault: kept
        finally:
            sgr._orig['run_job'] = orig

    def fail(self, out, job, card, err, cu=None):
        (out / 'fail').mkdir(parents=True, exist_ok=True)
        (out / 'fail' / f'{job}.{os.urandom(4).hex()}.json').write_text(json.dumps(dict(host=card.split(':')[0], gpu=card.split(':')[1], card=card, card_uuid=cu, error=err)))

    def test_m2_release_and_minor1(self):
        CU = 'RuntimeError: CUDA error: an illegal memory access was encountered'; out = SCR / 'm2'; H = sgr.HOST   # release runs on the card's own host
        self.fail(out, 'a_P200_L128', f'{H}:3', CU, 'GPU-u'); self.fail(out, 'b_P200_L128', f'{H}:3', CU, 'GPU-u')
        q, jobs = sgr.card_quarantine(out, H, '3', 'GPU-u'); self.assertTrue(q and (out / f'QUARANTINE_{H}_GPU-u').exists())     # named by the card UUID
        (out / f'QUARANTINE_{H}_GPU-u').unlink(); self.assertTrue(sgr.card_quarantine(out, H, '3', 'GPU-u')[0])                  # deleting the file does not release
        rel = sgr.card_release(out, H, '3', 'GPU-u', 'tester'); self.assertEqual(len(rel), 2); self.assertFalse((out / f'QUARANTINE_{H}_GPU-u').exists())
        self.assertEqual(sgr.card_quarantine(out, H, '3', 'GPU-u'), (False, [])); self.assertFalse((out / f'QUARANTINE_{H}_GPU-u').exists())   # released
        self.fail(out, 'c_P200_L128', f'{H}:3', CU, 'GPU-u'); self.assertEqual(sgr.card_quarantine(out, H, '3', 'GPU-u'), (False, ['c_P200_L128']))
        self.fail(out, 'd_P200_L128', f'{H}:3', CU, 'GPU-u'); self.assertTrue(sgr.card_quarantine(out, H, '3', 'GPU-u')[0])      # new faults after the release count again
        r = subprocess.run([sys.executable, '-B', str(HERE / 'sgr.py'), 'release', '--out', str(out), '--gpu', '3', '--host', H, '--uuid', 'GPU-u'], capture_output=True, text=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES='')); self.assertEqual(r.returncode, 0); self.assertFalse(sgr.card_quarantine(out, H, '3', 'GPU-u')[0])
        # MINOR 1: the same CUDA fault on two cards is a job fault
        o2 = SCR / 'm2b'; DA = 'RuntimeError: CUDA error: device-side assert triggered'
        for job in ('x_P200_L128', 'y_P200_L128'):
            self.fail(o2, job, 'h:1', DA); self.fail(o2, job, 'h:2', DA)
        self.assertEqual(sgr.card_quarantine(o2, 'h', '1'), (False, [])); self.assertEqual(sgr.card_quarantine(o2, 'h', '2'), (False, []))

    def test_audit_c_m01_latch(self):
        """Audit r2-B R2B-C-M01 (fails on the r3 code): a quarantine is a latch. After the same jobs also fail on another
        card (so they are reclassified as job faults) the first card STAYS quarantined until card_release; write=False
        also reports it; release is refused on another host."""
        H = sgr.HOST; out = SCR / 'cm01'; CU = 'RuntimeError: CUDA error: an illegal memory access was encountered'
        for j in ('j1_P200_L128', 'j2_P200_L128'):
            self.fail(out, j, f'{H}:0', CU, 'GPU-A')
        self.assertTrue(sgr.card_quarantine(out, H, '0', 'GPU-A')[0])
        for j in ('j1_P200_L128', 'j2_P200_L128'):
            self.fail(out, j, f'{H}:1', CU, 'GPU-B')
        q, jobs = sgr.card_quarantine(out, H, '0', 'GPU-A'); self.assertTrue(q); self.assertEqual(jobs, []); self.assertTrue((out / 'QUARANTINE_' f'{H}_GPU-A').exists())
        self.assertTrue(sgr.card_quarantine(out, H, '0', 'GPU-A', write=False)[0])
        self.assertRaisesRegex(RuntimeError, 'own host', sgr.card_release, out, 'some-other-host', '0', 'GPU-A')
        sgr.card_release(out, H, '0', 'GPU-A', 'tester'); self.assertFalse(sgr.card_quarantine(out, H, '0', 'GPU-A')[0])

    def test_audit_c_b01_unique_driver(self):
        """Audit r2-B R2B-C-B01: two real processes start a driver on the same OUT at the same moment -> exactly one is
        admitted; after it exits a new driver is admitted; a foreign DRIVER_HOST is refused. (On the r3 code nothing
        guarded the driver: both would be admitted.)"""
        out = SCR / 'cb01' / 'OUT'; out.mkdir(parents=True, exist_ok=True); go = SCR / 'cb01' / 'go'
        code = (f"import sys, time, os; sys.path.insert(0, {str(HERE)!r}); import sgr_runtime as r; from pathlib import Path\n"
                f"while not Path({str(go)!r}).exists(): time.sleep(0.01)\n"
                f"rc = r.run_driver(['driver', '--out', {str(out)!r}], lambda: (time.sleep(3), 0)[1]); print('RC', rc)")
        ps = [subprocess.Popen([sys.executable, '-B', '-c', code], stdout=subprocess.PIPE, text=True) for _ in range(2)]
        import time as _t; _t.sleep(1.0); go.write_text('1'); rcs = sorted(int(p.communicate(timeout=60)[0].split('RC')[-1]) for p in ps)
        self.assertEqual(rcs, [0, 1])
        r = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, timeout=60); self.assertIn('RC 0', r.stdout)   # handover after exit
        (out / 'DRIVER_HOST').write_text('another-host\n')
        r = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, timeout=60); self.assertIn('RC 1', r.stdout); self.assertIn('another host', r.stdout)
        for f in (HERE / 'sgr.py', HERE.parent / 'colour_resample' / 'crs_dxi.py', HERE.parent / 'failed_spatial' / 'fsp_dxi.py'):
            self.assertIn("argv[0] == 'driver'", f.read_text()); self.assertIn('run_driver(argv', f.read_text())

    def test_audit_c_m02_closure(self):
        """Audit r2-B R2B-C-m02 (fails on the r3 code): eligibility.py, the runtime helper and N13's whole dstr.LIBS are in
        all three freeze lists."""
        import importlib.util
        need = set(sgr.n13_code_closure()); self.assertTrue({str(sgr.ELIG_PY.resolve()), str(sgr.RUNTIME_PY.resolve()), str(sgr.DSTR_PY.resolve())} <= need)
        self.assertTrue(need <= set(sgr.freeze_list(HERE / 'cfg.json')))
        for mod, path in (('crs_dxi', HERE.parent / 'colour_resample' / 'crs_dxi.py'), ('fsp_dxi', HERE.parent / 'failed_spatial' / 'fsp_dxi.py')):
            cp = released_selection_cfg(path.parent / 'cfg.json')
            r = subprocess.run([sys.executable, '-B', '-c', f"import sys, json; sys.path.insert(0, {str(path.parent)!r}); import {mod} as m; print(json.dumps(m.freeze_list({str(cp)!r})))"],
                               capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu'), timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            fl = set(json.loads(r.stdout.strip().splitlines()[-1])); self.assertTrue(need <= fl, (mod, sorted(need - fl)))

    def test_audit_n14b_m01_identity_gate(self):
        """Audit r2-B R2B-N14b-M01 (fails on the r3 code): an identity failure (or NaN) stops `sgr_post run` with a
        nonzero exit, writes identity_failure.json and no normal sgr.json; plot then refuses; check_identity rejects NaN."""
        dest = SCR / 'idg'; dest.mkdir(exist_ok=True); (dest / 'sgr.json').write_text('{"identity_ok": true, "identity_maxrel": 0.0}')
        orig = sgr_post.analyse
        try:
            for bad in (dict(identity_ok=False, identity_maxrel=0.1, P={}), dict(identity_ok=True, identity_maxrel=float('nan'), P={})):
                sgr_post.analyse = lambda out, nboot, b=bad: b
                self.assertEqual(sgr_post.main(['run', '--out', str(SCR), '--dest', str(dest)]), 2)
                self.assertTrue((dest / 'identity_failure.json').exists()); self.assertFalse((dest / 'sgr.json').exists())
                self.assertEqual(sgr_post.main(['plot', '--dest', str(dest)]), 2)
        finally:
            sgr_post.analyse = orig
        self.assertRaises(sgr_post.IdentityFailure, sgr_post.check_identity, float('nan'), 'x'); self.assertRaises(sgr_post.IdentityFailure, sgr_post.check_identity, 2e-5, 'x')
        self.assertEqual(sgr_post.check_identity(1e-8, 'x'), 1e-8)

    def test_m3_iconn_labels(self):
        """I_conn(R): a difference whose interval is small against I_L but NOT against |I_conn,ref(R)| is not 'consistent';
        a reference not distinguished from 0 gives 'inconclusive'; delta_frac / increments never say 'consistent'."""
        rs = np.random.RandomState(5); G = 40; IL = 100 + rs.randn(G)
        qr = 1.0 + 0.5 * rs.randn(G); qm = 1.0 + 0.5 * rs.randn(G)                 # |I_conn,ref| ~ 1 << I_L ~ 100
        e = sgr_post.welch_frac(qm, qr, IL, conn=True); self.assertLess(e['half_width'], 0.1)   # old rule (half-width <= 0.1 of I_L) would say 'consistent'
        self.assertEqual(e['label'], 'inconclusive')
        e = sgr_post.welch_frac(qm, 0.3 * rs.randn(G), IL, conn=True); self.assertTrue(e['ref_near_zero']); self.assertIn(e['label'], ('inconclusive', 'excess', 'deficit'))
        qr2 = 50 + 0.5 * rs.randn(G); qm2 = 50 + 0.5 * rs.randn(G); self.assertEqual(sgr_post.welch_frac(qm2, qr2, IL, conn=True)['label'], 'consistent')
        self.assertEqual(sgr_post.welch_frac(qm, qr, IL)['label'], 'unresolved')
        self.assertEqual(sgr_post.label_resolved(0.1, 0.2), 'excess'); self.assertEqual(sgr_post.label_resolved(-0.2, -0.1), 'deficit')

    def test_minor3_skewed_m2_coverage(self):
        """A bimodal per-chain magnetisation (each chain's field gets a random +-a offset: <m^2> is a two-point mixture)
        with 8 chains per group: the I_L and I(R) intervals still cover 0 in 0.92-0.98 of 600 null replicates."""
        rs = np.random.RandomState(9); l = 16; g = wsp.Geo(2 * l); G = 40; m = 8; hit = dict(I_all=0, I_R8=0); n = 600
        def run():
            y = fields(rs, G * m, l) + 0.6 * np.sign(rs.randn(G * m))[:, None, None] * (rs.rand(G * m) < 0.5)[:, None, None]
            return wsp.spec_quants(group_spectra(y, G), g)[0]
        for _ in range(n):
            a, b = run(), run()
            for k in hit:
                e = sgr_post.welch_lr(a[k], b[k]); hit[k] += e['lo'] <= 0 <= e['hi']
        print('\n[skewed m2 coverage]', {k: v / n for k, v in hit.items()})
        for k, v in hit.items():
            self.assertTrue(0.92 <= v / n <= 0.98, (k, v / n))

    def test_minor3_reference_null(self):
        """reference_null on a synthetic reference run (no true difference between halves) gives rates near nominal."""
        rs = np.random.RandomState(4); l = 16; g = wsp.Geo(2 * l); G = 40; ia = {a: i for i, a in enumerate(wsp.AGGS)}
        Q = {q: np.zeros((len(wsp.AGGS), G)) for q in sgr_post.LIN_POS}
        c = fields(rs, G * 3, l)
        for a in wsp.AGGS:
            qq = wsp.spec_quants(group_spectra(np.sqrt(0.7) * c + np.sqrt(0.3) * fields(rs, G * 3, l), G), g)[0]
            for q in Q:
                Q[q][ia[a]] = qq[q]
        r = sgr_post.reference_null(dict(G=G, Q=Q), 200, ('t',), nsplit=60)
        print('\n[reference_null synthetic]', r); self.assertLessEqual(max(r['I_R_false_positive_rate'].values()), 0.2); self.assertLessEqual(r['band_familywise_rate'], 0.2)


class Frozen(unittest.TestCase):
    """Interfaces of the frozen N13 / N14 r2b / dxi code this study relies on."""

    def test_n13_loader_route(self):
        """Production cfg (n13.standin false): the net is loaded by N13's own dstr.model_kernel(N13 cfg, N13 OUT,
        '<key>_s<seed>'); the pinned hash, the path inside N13 OUT and the returned structure are checked."""
        self.assertTrue(callable(sgr.dstr().model_kernel) and callable(sgr.dstr().verify_model))
        root = SCR / 'n13route'; out = root / 'OUT'; c = smoke_sgr.tiny_cfg(root)
        (out / 'pred' / 'models').mkdir(parents=True, exist_ok=True); (out / 'cfg_effective.json').write_text(json.dumps(dict(contract_id=c['contract_id'], J2=0.0)))
        src = Path(c['kernels']['emu_s101']['net']).parent; dst = out / 'pred' / 'models' / 'AR4-RF5-retrain_s1'
        if not dst.exists():
            import shutil; shutil.copytree(src, dst)
        c['n13'] = dict(out=str(out), standin=False); c['kernels']['emu_s101']['net'] = str(dst / 'net.pt')
        calls = []; real = sgr._DSTR[:]
        class Stub:
            def model_kernel(self_, ncfg, o, name, k=None):
                calls.append((ncfg['contract_id'], str(o), name)); return sgr.load_fmodel(dict(c, n13=dict(standin=True)), 'emu_s101')
        try:
            sgr._DSTR[:] = [Stub()]; k, sha = sgr.load_fmodel(c, 'emu_s101')
            self.assertEqual(calls, [(c['contract_id'], str(out.resolve()), 'AR4-RF5-retrain_s1')]); self.assertEqual(sha, c['kernels']['emu_s101']['sha256'])
            bad = json.loads(json.dumps(c)); bad['kernels']['emu_s101']['sha256'] = '0' * 64; self.assertRaisesRegex(RuntimeError, 'pinned', sgr.load_fmodel, bad, 'emu_s101')
            bad = json.loads(json.dumps(c)); bad['kernels']['emu_s101']['net'] = str(src / 'net.pt'); self.assertRaisesRegex(RuntimeError, 'not N13 OUT', sgr.load_fmodel, bad, 'emu_s101')
            bad = json.loads(json.dumps(c)); bad['kernels']['emu_s101']['struct']['rf'] = 7; self.assertRaisesRegex(RuntimeError, 'another net', sgr.load_fmodel, bad, 'emu_s101')
        finally:
            sgr._DSTR[:] = real

    def test_wsp_r2b_interfaces(self):
        """wsp r2b: T_BOUND, var_ratio (critical value per aggregate), bin_flags / conn_entry with crit; the half-split width
        used for comparison is the one N14 itself uses (crit from var_ratio)."""
        self.assertAlmostEqual(wsp.T_BOUND, 5.42222, 4); self.assertTrue(callable(wsp.var_ratio))
        import inspect
        self.assertIn('crit', inspect.signature(wsp.bin_flags).parameters); self.assertIn('crit', inspect.signature(wsp.conn_entry).parameters)
        self.assertIn('wsp.var_ratio', (HERE / 'sgr_post.py').read_text())

    def test_nas_mtime(self):
        """The frozen dxi claim clock: heartbeats are tmp + rename (fresh mtime) and _nas_now rewrites a one-byte file;
        both advance the NAS mtime on this file system (checked in a scratch folder inside this study directory)."""
        d = HERE / '.nas_mtime_test'; d.mkdir(exist_ok=True)
        try:
            (d / 'jobs').mkdir(exist_ok=True); a = dxi._nas_now(d, 'probe'); dxi.beat(d, 'tok', dict(block=0)); h1 = (d / 'hb.tok').stat().st_mtime
            import time as _t; _t.sleep(2.2)
            b = dxi._nas_now(d, 'probe'); dxi.beat(d, 'tok', dict(block=1)); h2 = (d / 'hb.tok').stat().st_mtime
            self.assertGreater(b, a); self.assertGreater(h2, h1)
        finally:
            import shutil; shutil.rmtree(d, ignore_errors=True)


class Adapter(unittest.TestCase):
    def test_cfg(self):
        sgr.check_cfg(CFG); self.assertEqual(CFG['models']['AR4-RF5-retrain']['seeds'], [1, 2, 3, 4, 5, 6]); self.assertEqual(CFG['groups']['G'], 40)
        self.assertEqual(sorted(CFG['kernels']), sorted([f'emu_s{100 + s}' for s in range(1, 7)] + [f'emu_s{200 + s}' for s in (1, 2, 3)]))
        i5 = json.loads((sgr.NEXT / 'protocol' / 'MAIN_OUT' / 'cfg_effective.json').read_text())['kernel_source']['net_sha256']
        for s_ in (1, 2, 3):   # I5 nets: hashes = the ones frozen for I9 / N8 / N14
            self.assertEqual(CFG['kernels'][f'emu_s20{s_}']['sha256'], i5[f'emu_s{s_}']); self.assertEqual(CFG['kernels'][f'emu_s20{s_}']['type'], 'p2')
        sgr._K.clear(); k, sha = sgr.kernel_of(CFG, 'emu_s202'); self.assertEqual((k.ar, k.hist, sha), (4, 1, i5['emu_s2'])); sgr._K.clear()
        self.assertEqual(json.loads(json.dumps(sgr.build(json.loads(json.dumps(CFG))))), CFG)
        n13 = json.loads((sgr.NEXT / 'drive_structure' / 'cfg.json').read_text()); self.assertEqual(CFG['periods'], n13['periods'])
        c = json.loads(json.dumps(CFG)); c['models']['final'] = dict(code=3, view='final', key='AR4-RF7', struct=dict(ar=4, rf=7, hist=1), seeds=[1, 2, 3, 4, 5, 6], net=CFG['models']['AR4-RF5-retrain']['net'])
        sgr.build(c); sgr.check_cfg(c); self.assertEqual(c['kernels']['emu_s303']['net'], '../drive_structure/OUT/pred/models/AR4-RF7_s3/net.pt')
        for edit, msg in ((lambda c: c['kernels']['emu_s101'].update(net='x'), 'differ from what'), (lambda c: c.update(groups=dict(G=7)), 'multiple of 3 G')):
            c = json.loads(json.dumps(CFG)); edit(c); self.assertRaisesRegex(RuntimeError, msg, sgr.check_cfg, c)
        cn = json.loads(json.dumps(CFG)); cn['kernels']['emu_s101']['sha256'] = None; sgr._K.clear()   # audit 12-05: the production cfg is pinned now
        self.assertRaisesRegex(RuntimeError, 'null', sgr.kernel_of, cn, 'emu_s101'); sgr._K.clear()

    def test_loader_and_freeze(self):
        c = smoke_sgr.tiny_cfg(SCR / 'ld'); sgr._K.clear(); k, sha = sgr.kernel_of(c, 'emu_s101'); self.assertEqual((k.ar, k.hist), (4, 1))
        mc = c['kernels']['emu_s102']
        for over, msg in ((dict(contract_id='0' * 64), 'contract id'), (dict(rf=7), 'structure'), (dict(train_sizes=[16]), 'full recipe'), (dict(net_sha256='0' * 64), 'net hash')):
            smoke_sgr.fake_n13_net(Path(mc['net']).parent, mc['key'], mc['seed'], mc['struct'], c, over); sgr._K.clear()
            self.assertRaisesRegex(RuntimeError, msg, sgr.kernel_of, c, 'emu_s102')
        sgr._K.clear()
        code = sgr.install(CFG).lock_code(CFG, str(HERE / 'cfg.json'))
        for f in ('sgr.py', 'sgr_post.py'):   # PLAN.md: not released
            self.assertIn(str(HERE / f), code)
        self.assertIn(str(sgr.WSP_PY), code); self.assertIn(str(sgr.FMODEL_PY), code)
        fl = sgr.freeze_list(HERE / 'cfg.json')
        for f in ('tests_sgr.py', 'smoke_sgr.py', 'run_sgr.sh', 'cfg.json'):
            self.assertIn(str(HERE / f), fl)
        cn = json.loads(json.dumps(CFG)); cn['net_sha256'].pop('AR4-RF5-retrain_s1'); sgr.build(cn); (SCR / 'cfg_null.json').write_text(json.dumps(cn))   # audit 12-05: the production cfg is pinned now
        self.assertRaisesRegex(RuntimeError, 'null net hashes', sgr.freeze_check, SCR / 'none.json', SCR / 'cfg_null.json')
        c.update(chains=1320, nboot=400, groups=dict(G=40)); c['emu'] = dict(c['emu'], L=128); cp = SCR / 'ld' / 'cfg_pinned.json'; cp.write_text(json.dumps(dict(c, n13=dict(c['n13'], standin=True))))
        _m = SCR / ('std_' + cp.parent.name + '.json'); _m.write_text(json.dumps(dict(files={})))
        self.assertRaisesRegex(RuntimeError, 'standin', sgr.freeze_check, _m, cp)   # stand-in nets are refused by the freeze
        c['n13'] = dict(c['n13'], standin=False, out=fake_n13_records(SCR / 'ld', c)); cp.write_text(json.dumps(c))
        man = SCR / 'ld' / 'FM.json'; sgr.freeze(cp, man); self.assertGreater(sgr.freeze_check(man, cp), 40)
        m = json.loads(man.read_text()); m['files']['studies/spatial_groups/sgr_post.py'] = '0' * 64; (SCR / 'ld' / 'bad.json').write_text(json.dumps(m))
        self.assertWarnsRegex(UserWarning, 'differ', sgr.freeze_check, SCR / 'ld' / 'bad.json', cp)   # code pinning: warning only

    @unittest.skipUnless((HERE / 'run_sgr.sh').exists(), 'launch script not released')
    def test_launcher_refuses_without_freeze(self):
        self.assertFalse((HERE / 'FREEZE_MANIFEST.json').exists())
        r = subprocess.run(['bash', str(HERE / 'run_sgr.sh'), '0'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1); self.assertIn('FREEZE_MANIFEST.json missing', r.stdout)
        txt = (HERE / 'run_sgr.sh').read_text(); self.assertNotIn('kill', txt.replace('killed', ''))
        self.assertIsNone(re.search(r'\bdxi\.py +(plan|worker|driver|small|emu|lock|truth|score)', txt))

    def test_rng_labels_unique(self):
        mine = {CFG['rng_root'], CFG['boot_label']}; hits = []
        for f in sgr.NEXT.glob('*/cfg*.json'):
            if f.parent == HERE:
                continue
            try:
                c = json.loads(f.read_text())
            except Exception:
                continue
            if isinstance(c, dict) and ({c.get('rng_root'), c.get('boot_label')} & mine):
                hits.append(str(f))
        self.assertEqual(hits, [])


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
import sgr as A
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
    @unittest.skipUnless((HERE / 'run_sgr.sh').exists(), 'cluster operations code not released')
    def test_launcher_pins_by_uuid(self):
        check_launcher_card_pinning(self, HERE / LAUNCHER, WORKER_ARGS, SCR / 'cardpin')

    @unittest.skipUnless((HERE / 'run_sgr.sh').exists(), 'cluster operations code not released')
    def test_busy_query_failure_is_not_idle(self):   # Audit re-audit 12-05 R04
        check_launcher_busy_query_failure(self, HERE / LAUNCHER, WORKER_ARGS, SCR / 'cardpin_busyrc')

    def test_forced_cuda_without_card_is_card_unusable(self):   # Audit re-audit 12-05 R02
        check_forced_cuda_without_card(self, SCR / 'forced_cuda')

    @unittest.skipUnless((HERE / 'run_sgr.sh').exists(), 'cluster operations code not released')
    def test_launcher_nodeC_guard(self):   # user decision 2026-12-05: production on nodeC GPUs 4-7, mirror /home/user/mirror
        check_launcher_host_guard(self, HERE / LAUNCHER, SCR / 'hostguard')

    def test_card_uuid_from_pinned_env(self):
        """sgr.card_uuid (fail / done records) returns the pinned UUID itself, without calling nvidia-smi -i <UUID>."""
        old = (sgr.DEV, os.environ.get('CUDA_VISIBLE_DEVICES'))
        try:
            sgr.DEV = 'cuda'; os.environ['CUDA_VISIBLE_DEVICES'] = 'GPU-fake-4'; self.assertEqual(sgr.card_uuid(), 'GPU-fake-4')
        finally:
            sgr.DEV = old[0]; os.environ['CUDA_VISIBLE_DEVICES'] = old[1] if old[1] is not None else ''


LAUNCHER, WORKER_ARGS = 'run_sgr.sh', 'sgr.py worker'

if __name__ == '__main__':
    print('device', DEV, 'scratch', SCR, flush=True)
    unittest.main(verbosity=2)
