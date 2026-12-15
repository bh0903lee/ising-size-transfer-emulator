"""N3-01 / N3-03: the decision always uses the FIXED 4-test Holm family; missing / failed / unavailable / NaN /
integrity-failed tests get p = 1 and their units count against the claim; partial results are flagged as progress
only; duplicate and unknown units are rejected; a score counts only if its binding to the current lock / truth /
scorer / config state verifies (the real binding check is exercised end-to-end in test_e2e_smoke.py)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlb  # noqa: E402

CFG = {'families': {'dilres': {}, 'mpnn': {}}, 'model_seeds': [1, 2, 3], 'contract_seeds': [0], 'decision': {'i5_stat': 'E_m2_L128'}}


def setup(root, i5=True, i9='ok', delta=2.3, se=1., i9delta=-.03, i9sd=.01, drop_unit=None, extra=None):
    root = Path(root); cfg = dict(CFG, i5_runs={'0': str(root / 'external')})
    (root / 'external').mkdir(parents=True, exist_ok=True)
    (root / 'external' / 'cfg_effective.json').write_text(json.dumps({'methods': {f'emu_s{s}': {'type': 'p2', 'seed': s} for s in (1, 2, 3)}}))
    if i5:
        pairs = {f'{f}_s{s}__vs__emu_s{s}': {'E_m2_L128': {'delta': delta, 'se': se, 'ci95': [delta - 1.96 * se, delta + 1.96 * se]}}
                 for f in ('dilres', 'mpnn') for s in (1, 2, 3) if f'{f}_s{s}' != drop_unit}
        pairs.update(extra or {})
        (root / 's0').mkdir(parents=True, exist_ok=True)
        (root / 's0' / 'score_i5.json').write_text(json.dumps(dict(schema='mlb_score_v2', task='i5', contract_seed=0, equilibrium=dict(pair_contrasts=pairs),
                                                                    frozen_point_reproduction=dict(passed=True))))
    if i9 is not None:
        pr = {}
        for f in ('dilres', 'mpnn'):
            for s in (1, 2, 3):
                e = 'emu' if s == 1 else f'emu_s{s}'
                if i9 == 'ok':
                    pr[f'{f}_s{s}_vs_{e}'] = dict(primary=dict(point=-i9delta, sd=i9sd, ci95=[-i9delta - .02, -i9delta + .02]))
                elif i9 == 'unavailable':
                    pr[f'{f}_s{s}_vs_{e}'] = dict(primary=dict(status='not available'))
                elif i9 == 'nan':
                    pr[f'{f}_s{s}_vs_{e}'] = dict(primary=dict(point=float('nan'), sd=float('nan')))
        (root / 'i9').mkdir(parents=True, exist_ok=True)
        (root / 'i9' / 'score_i9.json').write_text(json.dumps(dict(schema='mlb_score_v2', task='i9', primaries=pr, frozen_point_reproduction=dict(passed=True))))
    return cfg


def decide(cfg, root, i9_problem=None):
    def bp(cfg_, out, task, k, sc):
        return [i9_problem] if (task == 'i9' and i9_problem) else []
    with patch.object(mlb, 'binding_problems', bp):
        return mlb.stage_decide(cfg, Path(root))


class TestFixedFamily(unittest.TestCase):
    def test_audit_counterexample_without_binding_gives_no_win(self):
        """Audit N3-01 inputs (score files without binding): unverifiable -> p = 1, no win, PARTIAL, family size 4."""
        for i9 in (None, 'unavailable_audit'):
            with tempfile.TemporaryDirectory() as d:
                cfg = setup(d, i9=None)
                (Path(d) / 's0' / 'score_i5.json').write_text(json.dumps({'equilibrium': {'pair_contrasts': json.loads(
                    (Path(d) / 's0' / 'score_i5.json').read_text())['equilibrium']['pair_contrasts']}}))   # Audit: no schema / binding
                if i9:
                    (Path(d) / 'i9').mkdir(); (Path(d) / 'i9' / 'score_i9.json').write_text(json.dumps({'primaries': {}}))
                dec = mlb.stage_decide(cfg, Path(d))
                self.assertEqual(dec['_holm_family']['size'], 4)
                for t in ('I5_dilres', 'I5_mpnn', 'I9_dilres', 'I9_mpnn'):
                    self.assertEqual(dec[f'{t}_vs_emu']['p_holm'], 1.); self.assertEqual(dec[f'{t}_vs_emu']['verdict'], 'no reliable ordering')
                self.assertTrue(dec['_status'].startswith('PARTIAL'))

    def test_family_size_invariant_to_i9_state(self):
        """Same I5 data: I9 file missing / present but unavailable / NaN / integrity failure -> identical I5 Holm p."""
        ps = {}
        for state in ('missing', 'unavailable', 'nan', 'integrity'):
            with tempfile.TemporaryDirectory() as d:
                cfg = setup(d, i9=None if state == 'missing' else ('ok' if state == 'integrity' else state))
                dec = decide(cfg, d, i9_problem='our lock does not verify now' if state == 'integrity' else None)
                ps[state] = (dec['I5_dilres_vs_emu']['p_holm'], dec['I5_dilres_vs_emu']['verdict'], dec['_holm_family']['size'], dec['I9_dilres_vs_emu']['p_holm'])
                self.assertTrue(dec['_status'].startswith('PARTIAL') if state in ('missing', 'integrity') else dec['_status'] == 'final', (state, dec['_status']))
        self.assertEqual(len(set(ps.values())), 1, ps)
        p, verdict, size, p9 = ps['missing']
        self.assertEqual(size, 4); self.assertEqual(p9, 1.)
        self.assertAlmostEqual(p, 0.08579288017340654)   # = Audit's 4-test value (2 x p_raw), not the 2-test 0.0429
        self.assertEqual(verdict, 'no reliable ordering')

    def test_all_four_valid(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = setup(d, delta=4., i9delta=-.05, i9sd=.01); dec = decide(cfg, d)
            self.assertEqual(dec['_status'], 'final')
            for t in ('I5_dilres', 'I5_mpnn', 'I9_dilres', 'I9_mpnn'):
                self.assertEqual(dec[f'{t}_vs_emu']['verdict'], 'emulator better', t)

    def test_missing_seed_counts_against(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = setup(d, delta=4., drop_unit='dilres_s3'); dec = decide(cfg, d)
            u = {x['method']: x for x in dec['I5_dilres_vs_emu']['units']}
            self.assertEqual(u['dilres_s3']['status'], 'not available'); self.assertEqual(dec['I5_dilres_vs_emu']['n_planned'], 3)
            self.assertEqual(dec['I5_dilres_vs_emu']['n_emu_better'], 2)
        with tempfile.TemporaryDirectory() as d:   # headline unit missing -> p = 1, no claim
            cfg = setup(d, delta=4., drop_unit='dilres_s1'); dec = decide(cfg, d)
            self.assertEqual(dec['I5_dilres_vs_emu']['p_raw'], 1.); self.assertEqual(dec['I5_dilres_vs_emu']['verdict'], 'no reliable ordering')

    def test_nan_se_is_p1(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = setup(d, delta=4., se=float('nan')); dec = decide(cfg, d)
            self.assertEqual(dec['I5_dilres_vs_emu']['p_raw'], 1.); self.assertEqual(dec['I5_dilres_vs_emu']['n_emu_better'], 0)

    def test_duplicate_unknown_and_stale_scores_rejected(self):
        with tempfile.TemporaryDirectory() as d:   # unknown baseline unit (not planned)
            cfg = setup(d, delta=4., extra={'dilres_s4__vs__emu_s1': {'E_m2_L128': {'delta': 9., 'se': 1.}}}); dec = decide(cfg, d)
            self.assertTrue(any('unknown baseline units' in x for x in dec['_validity']['i5_s0']))
            self.assertEqual(dec['I5_dilres_vs_emu']['p_holm'], 1.)
        with tempfile.TemporaryDirectory() as d:   # duplicated unit key
            cfg = setup(d, delta=4.); p = Path(d) / 's0' / 'score_i5.json'; t = p.read_text()
            k = '"dilres_s1__vs__emu_s1": {"E_m2_L128": {"delta": 4.0, "se": 1.0, "ci95": [2.04, 5.96]}}'
            self.assertIn(k, t); p.write_text(t.replace(k, k + ', ' + k.replace('4.0', '-4.0'), 1))
            dec = decide(cfg, d); self.assertTrue(any('duplicate key' in x for x in dec['_validity']['i5_s0']))
            self.assertEqual(dec['I5_dilres_vs_emu']['verdict'], 'no reliable ordering')
        with tempfile.TemporaryDirectory() as d:   # stale schema
            cfg = setup(d, delta=4.); p = Path(d) / 's0' / 'score_i5.json'; o = json.loads(p.read_text()); o['schema'] = 'old'; p.write_text(json.dumps(o))
            dec = mlb.stage_decide(cfg, Path(d)); self.assertIn('score schema', dec['_validity']['i5_s0'][0])

    def test_gate_failure_invalidates(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = setup(d, delta=4.)
            sc = dict(schema='mlb_score_v2', task='i5', contract_seed=0, frozen_point_reproduction=dict(passed=False, reason='max diff 1e-3 > tol'))
            with patch.object(mlb, 'binding_now', lambda *a, **k: dict(our_lock_ok=True, ext_lock_ok=True, ext_truth_ok=True, smoke_external_allowed=False)):
                self.assertTrue(any('frozen point reproduction gate' in x for x in mlb.binding_problems(cfg, Path(d), 'i5', 0, dict(sc, binding=dict(our_lock_ok=True, ext_lock_ok=True, ext_truth_ok=True, smoke_external_allowed=False)))))

    def test_r301_semantic_check_and_history(self):
        """R3-01 (unit level; the runner path is tested in test_e2e_smoke 4-8): a decision is done only if it equals the
        decision recomputed from the current scores with the recorded input SHAs; old decisions are archived, never
        overwritten; Audit's forged final (no scores, no binding) is rejected."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); cfg = setup(d, delta=4., i9delta=-.05, i9sd=.01)
            (root / 'decision.json').write_text(json.dumps({'_status': 'final', 'I5_dilres_vs_emu': {'verdict': 'emulator better'}}))
            ok = lambda: mlb.stage_decide(cfg, root, check=True)   # noqa: E731
            with patch.object(mlb, 'binding_problems', lambda *a: []):
                self.assertFalse(ok())                                                # forged final
                dec = mlb.stage_decide(cfg, root); self.assertEqual(dec['_status'], 'final'); self.assertTrue(ok())
                h = root / 'decision_history' / 'HISTORY.jsonl'; self.assertEqual(len(h.read_text().splitlines()), 1)
                mlb.stage_decide(cfg, root); self.assertEqual(len(h.read_text().splitlines()), 1)   # identical: kept, no archive
                p = root / 's0' / 'score_i5.json'; good = p.read_text(); o = json.loads(good)
                o['equilibrium']['pair_contrasts']['dilres_s1__vs__emu_s1']['E_m2_L128']['delta'] = -4.; p.write_text(json.dumps(o))
                self.assertFalse(ok()); self.assertTrue(any('input i5_s0' in x for x in mlb.decision_problems(cfg, root)))
                mlb.stage_decide(cfg, root, retire=True); self.assertFalse((root / 'decision.json').exists())
                self.assertEqual(len(h.read_text().splitlines()), 2)
                mlb.stage_decide(cfg, root); self.assertTrue(ok()); p.write_text(good); self.assertFalse(ok())
                mlb.stage_decide(cfg, root); self.assertTrue(ok()); self.assertEqual(len(h.read_text().splitlines()), 3)
                (root / 'i9' / 'score_i9.json').unlink(); self.assertFalse(ok())       # deleted score
                dec = mlb.stage_decide(cfg, root); self.assertTrue(dec['_status'].startswith('PARTIAL')); self.assertFalse(ok())
                self.assertEqual(dec['_holm_family']['size'], 4); self.assertEqual(dec['I9_dilres_vs_emu']['p_holm'], 1.)
            with patch.object(mlb, 'binding_problems', lambda *a: ['our lock does not verify now']):
                setup(d, delta=4., i9delta=-.05, i9sd=.01); self.assertFalse(ok())   # binding fails now -> stale
            self.assertEqual(len(list((root / 'decision_history').glob('decision.*.json'))), len(h.read_text().splitlines()))

    def test_holm_fixed_order_ties(self):
        a = mlb.holm({'I5_dilres': .01, 'I5_mpnn': 1., 'I9_dilres': 1., 'I9_mpnn': 1.})
        self.assertAlmostEqual(a['I5_dilres'], .04); self.assertEqual(a['I9_mpnn'], 1.)


if __name__ == '__main__':
    unittest.main()
