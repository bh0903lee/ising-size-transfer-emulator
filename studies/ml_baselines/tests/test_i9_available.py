"""N3-05: the I9 'available' branch through the REAL stage_score_i9 + frozen proto.cycles_report on synthetic
periodic-stationary loops (Audit fixture audit/new_experiments_20261019/test_n3_available.py, made a regular
test), plus: one method abnormal, one seed missing, truth window failure, method order change, pair reversal, and
the official frozen I9 result kept separate from the re-bootstrap. Only file / integrity adapters are mocked; no
main truth or model output is read."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlb  # noqa: E402
import proto  # noqa: E402

P = {'name': 'hyst', 'kind': 'periodic', 'period': 40, 'n_periods': 8, 'window_start': 2, 'rec_every': 2, 'T_mid': 2.27, 'amp': .25}
KERNELS = ['emu', 'emu_s2', 'emu_s3']
B = 60


class Files:
    def __init__(self, lp, base):
        self.base = Path(base); self.rec = {'predictions': {}}

    def npz(self, rel):
        return dict(np.load(self.base / rel))

    def json(self, rel):
        return {'gpfss': {'Tc': 2.27}} if rel.endswith('classical_info.json') else {}


def curve(scale, seed, trend=0.):
    Tk, rec, ts = proto.schedule(P); T = Tk[rec]; phase = 2 * np.pi * ts / 40; rng = np.random.RandomState(seed)
    amp = 1 + rng.normal(0, .01, B); grow = 1 + trend * ts / ts.max()
    m2 = .3 + scale * .04 * np.cos(phase[:, None]) * amp[None, :] * grow[:, None]
    ec = -.4 + scale * .02 * np.cos(phase[:, None]) * amp[None, :] * grow[:, None]
    return {'t': ts, 'T': T, 'm': np.sqrt(m2), 'ec': ec}


def run(cfg, root, abnormal=None, missing=None, truth_trend=0., frozen_score=None, primaries=None):
    root = Path(root); out = root / 'out'; ext = root / 'external'
    for d in (ext / 'truth', ext / 'pred', out / 'i9/pred'):
        d.mkdir(parents=True, exist_ok=True)
    Tk, rec, ts = proto.schedule(P); T = Tk[rec]
    ic = {'kernels': dict.fromkeys(KERNELS, {}), 'primary': {'protocol': 'hyst', 'L': 128, 'metric': 'A_m_rel', 'pair': ['emu', 'fss_t']},
          'replication_methods': KERNELS, 'periodic': dict(proto.PERIODIC, delta_phase=.15, nb=30)}
    key = 'hyst_L128'
    np.savez(ext / 'truth' / f'truth_{key}.npz', **curve(1., 1, truth_trend)); np.savez(ext / 'truth' / f'pilot_{key}.npz', **curve(1., 2, truth_trend))
    for i, n in enumerate(KERNELS):
        np.savez(ext / 'pred' / f'{n}_{key}.npz', **curve(1.03, 10 + i))
    for i, n in enumerate(sorted(mlb.methods(cfg))):   # file content fixed per method NAME (independent of cfg order)
        if n == missing:
            continue
        np.savez(out / 'i9/pred' / f'{n}_{key}.npz', **curve(1.4 if n.startswith('dilres') else 1.2, 20 + i, trend=.8 if n == abnormal else 0.))
    for n in ('relax', 'fss_t'):
        d = curve(2., 30); np.savez(ext / 'pred' / f'{n}_{key}.npz', t=ts, T=T, m2=(d['m'] ** 2).mean(1), ec=d['ec'].mean(1))
    if frozen_score is not None:
        (ext / 'score.json').write_text(json.dumps(frozen_score))
    pats = [patch.object(mlb, 'i9_setup', return_value=(proto, ext, ic, {'sizes': [128]}, [P])),
            patch.object(mlb, 'our_integrity', return_value={'ok': True, 'problems': {}, 'lock_sha256': 'fixture'}),
            patch.object(mlb.lock, 'verify', return_value={'ok': True, 'lock_sha256': 'fixture'}),
            patch.object(mlb.lock, 'verify_truth_manifest', return_value={'ok': True}),
            patch.object(mlb.lock, 'Locked', Files), patch.object(mlb, 'binding_now', return_value={'fixture': True})]
    if primaries is not None:
        pats.append(patch.object(mlb, 'i9_primaries', primaries))
    for p in pats:
        p.start()
    try:
        mlb.stage_score_i9(cfg, out)
    finally:
        for p in pats:
            p.stop()
    return json.loads((out / 'i9/score_i9.json').read_text())


CFG = {'families': {'dilres': {}, 'mpnn': {}}, 'model_seeds': [1, 2, 3], 'nboot_i9': 30}


class TestI9Available(unittest.TestCase):
    def test_audit_fixture_all_available(self):
        with tempfile.TemporaryDirectory() as d:
            r = run(CFG, d); prim = r['primaries']
            self.assertEqual(len(prim), 9)
            for n, v in prim.items():
                self.assertIsNotNone(v['primary'].get('point'), n); self.assertTrue(np.isfinite(v['primary']['sd']), n)
            for f in CFG['families']:
                dist = prim[f'{f}_vs_fss_t']['distribution']; self.assertEqual((dist['n_units'], dist['n_available']), (3, 3))
                for s in (1, 2, 3):
                    self.assertGreater(prim[f'{f}_s{s}_vs_{"emu" if s == 1 else f"emu_s{s}"}']['primary']['point'], 0)

    def test_one_method_abnormal(self):
        with tempfile.TemporaryDirectory() as d:
            prim = run(CFG, d, abnormal='dilres_s2')['primaries']
            self.assertIn('not available', prim['dilres_s2_vs_emu_s2']['primary'].get('status', ''))
            dist = prim['dilres_vs_fss_t']['distribution']; self.assertEqual((dist['n_units'], dist['n_available']), (3, 2))
            self.assertIsNotNone(prim['dilres_s1_vs_emu']['primary'].get('point')); self.assertIsNotNone(prim['mpnn_s2_vs_emu_s2']['primary'].get('point'))

    def test_one_seed_missing_no_score(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                run(CFG, d, missing='mpnn_s3')
            self.assertFalse((Path(d) / 'out/i9/score_i9.json').exists())   # -> decide: I9 score missing -> p = 1, PARTIAL

    def test_truth_window_failure(self):
        with tempfile.TemporaryDirectory() as d:
            r = run(CFG, d, truth_trend=.8)
            self.assertTrue(all('not available' in v['primary'].get('status', '') for v in r['primaries'].values()))
            with patch.object(mlb, 'binding_problems', return_value=[]), patch.object(mlb, 'load_score', side_effect=lambda c, o, t, k=None: (r, []) if t == 'i9' else (None, ['missing'])):
                cfg = dict(CFG, contract_seeds=[0], decision={'i5_stat': 'E_m2_L128'}, i5_runs={'0': d})
                Path(d, 'cfg_effective.json').write_text(json.dumps({'methods': {}}))
                dec = mlb.stage_decide(cfg, Path(d))
            self.assertEqual(dec['I9_dilres_vs_emu']['p_raw'], 1.); self.assertEqual(dec['I9_dilres_vs_emu']['n_emu_better'], 0)

    def test_method_order_change_identical(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            a = run(CFG, d1)
            b = run(dict(CFG, families={'mpnn': {}, 'dilres': {}}, model_seeds=[3, 1, 2]), d2)
            self.assertEqual(json.dumps(a['primaries'], sort_keys=True), json.dumps(b['primaries'], sort_keys=True))
            self.assertEqual(json.dumps(a['protocols'], sort_keys=True), json.dumps(b['protocols'], sort_keys=True))

    def test_pair_reversal(self):
        def rev(cfg, ic):
            out = mlb.i9_primaries.__wrapped__(cfg, ic) if hasattr(mlb.i9_primaries, '__wrapped__') else ORIG(cfg, ic)
            return out + [('rev_dilres_s1', dict(ic['primary'], pair=['emu', 'dilres_s1']), None)]
        with tempfile.TemporaryDirectory() as d:
            prim = run(CFG, d, primaries=rev)['primaries']
            a, b = prim['dilres_s1_vs_emu']['primary'], prim['rev_dilres_s1']['primary']
            self.assertAlmostEqual(a['point'], -b['point'], places=12); self.assertAlmostEqual(a['sd'], b['sd'], places=12)
            self.assertAlmostEqual(a['ci95'][0], -b['ci95'][1], places=12)

    def test_frozen_official_kept_separate(self):
        fz = {'protocols': {}, 'primary_result': {'point': -12.6, 'ci95': [-20., -5.], 'note': 'official'}}
        with tempfile.TemporaryDirectory() as d:
            r = run(CFG, d, frozen_score=fz)
            self.assertEqual(r['frozen_official']['primary_result'], fz['primary_result'])
            self.assertIn('diagnostic only', r['rebootstrap_frozen_pair']['note'])
            self.assertNotEqual(r['rebootstrap_frozen_pair']['primary'].get('point'), -12.6)


ORIG = mlb.i9_primaries

if __name__ == '__main__':
    unittest.main()
