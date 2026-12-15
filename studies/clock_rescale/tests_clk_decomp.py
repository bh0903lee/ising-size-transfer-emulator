#!/usr/bin/env python
"""CPU tests of clk_decomp.py (audit M02): synthetic units through the frozen dstr.contrast -> clk.reading and through
clk_decomp.decomposition.   CUDA_VISIBLE_DEVICES= python -B tests_clk_decomp.py"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clk_decomp as D  # noqa: E402
from clk_decomp import clk, dstr  # noqa: E402

CFG = json.loads((HERE / 'cfg.json').read_text())
CFG = dict(CFG, decomposition={'RF5': CFG['decomposition']['RF5']})
H1, H2, H1c, H2c = 'AR4-RF5', 'AR4-RF5-H2', 'AR4-RF5-clk', 'AR4-RF5-H2-clk'
SEEDS = [1, 2, 3, 4, 5, 6]; NB = 64


def make_rep(vals, elig, rng=None):
    """vals[st][seed] -> point (both metrics), elig[st][seed] -> bool; replicates = point + shared-reference noise."""
    rng = rng or np.random.default_rng(0); ref = rng.normal(0, .05, NB); rep = {}
    for st in vals:
        for s in SEEDS:
            v = vals[st][s]; b = v + ref + rng.normal(0, .02, NB)
            rep[f'{st}_s{s}'] = {X: (v, b) for X in CFG['contrasts']['metrics']}; rep[f'{st}_s{s}']['eligible'] = elig[st][s]
    return rep


def res_of(rep):
    T = D.terms_of(CFG); cn = set(CFG['decomposition']['RF5'].values())
    return dict(P={'200': dict(contrasts={c: {X: dstr.contrast(rep, T[c], dstr.common_seeds(CFG, list(T[c]), rep), X) for X in CFG['contrasts']['metrics']} for c in cn})})


def all_true():
    return {st: {s: True for s in SEEDS} for st in (H1, H2, H1c, H2c)}


class T(unittest.TestCase):
    def test_audit_counterexample_is_undefined(self):
        vals = {H1: {s: 1. for s in SEEDS}, H1c: {s: 1. for s in SEEDS}}
        vals[H2] = {s: (0. if s <= 3 else 1.) for s in SEEDS}; vals[H2c] = dict(vals[H2])   # raw = clocked per seed: -1 (s1-3), 0 (s4-6)
        el = all_true()
        for s in SEEDS:
            el[H1c][s] = el[H2c][s] = s > 3; el[H1][s] = el[H2][s] = s <= 3
        rep = make_rep(vals, el); old = clk.reading(CFG, res_of(rep))['steady_state']['RF5']['P200|E_m2_phase']
        self.assertEqual(old['share_removed'], 1.0)   # the audit's reproduction: the frozen reading reports 100 % removed
        new = D.decomposition(CFG, {'200': rep})['steady_state']['RF5']['P200|E_m2_phase']
        self.assertEqual(new['n'], 0); self.assertEqual(new['common_seeds'], []); self.assertIsNone(new['share_removed']); self.assertIn('< 2', new['share_reason'])

    def test_all_eligible_equals_clk_reading(self):
        rng = np.random.default_rng(3); vals = {st: {s: float(rng.normal(1 + .3 * i, .1)) for s in SEEDS} for i, st in enumerate((H1, H2, H1c, H2c))}
        vals[H2] = {s: vals[H1][s] - .5 + float(rng.normal(0, .05)) for s in SEEDS}
        rep = make_rep(vals, all_true()); old = clk.reading(CFG, res_of(rep)); new = D.decomposition(CFG, {'200': rep})
        for rd in D.READINGS:
            for k, q in old[rd]['RF5'].items():
                n = new[rd]['RF5'][k]; self.assertEqual(n['common_seeds'], SEEDS)
                for role in D.ROLES:
                    for f in ('mean', 'ci95', 'df', 'position', 'n_seeds', 'boot_ci95', 'signs_agree'):
                        self.assertEqual(n[role][f], q[role][f], (rd, k, role, f))
                self.assertEqual(n['share_removed'], q['share_removed'])
                self.assertIsNotNone(n['share_removed'])

    def _removal(self, f, el):
        rng = np.random.default_rng(7); raw = {s: -1 + float(rng.normal(0, .05)) for s in SEEDS}
        vals = {H1: {s: 2. for s in SEEDS}, H1c: {s: 1.5 for s in SEEDS}}
        vals[H2] = {s: 2 + raw[s] for s in SEEDS}; vals[H2c] = {s: 1.5 + (1 - f) * raw[s] for s in SEEDS}
        q = D.decomposition(CFG, {'200': make_rep(vals, el)})['steady_state']['RF5']['P200|abs_r']
        return q

    def test_removal_0_50_100_on_partial_intersection(self):
        el = all_true(); el[H1][2] = False; el[H2c][5] = False   # partial intersection: seeds 1, 3, 4, 6
        for f in (0., .5, 1.):
            q = self._removal(f, el)
            self.assertEqual(q['common_seeds'], [1, 3, 4, 6]); self.assertEqual(q['n'], 4)
            for role in D.ROLES:
                self.assertEqual(q[role]['n_seeds'], 4)
            self.assertAlmostEqual(q['share_removed'], f, places=12)
            self.assertLess(q['identity_residual']['interaction_minus_clocked_plus_raw'], 1e-12)
            self.assertLess(q['identity_residual']['interaction_minus_h2clock_plus_h1clock'], 1e-12)

    def test_raw_interval_includes_zero_or_n_below_2(self):
        vals = {st: {s: 1. for s in SEEDS} for st in (H1, H1c, H2c)}
        vals[H2] = {s: 1 + .5 * (-1) ** s for s in SEEDS}   # raw = +-0.5, mean 0
        q = D.decomposition(CFG, {'200': make_rep(vals, all_true())})['steady_state']['RF5']['P200|abs_r']
        self.assertEqual(q['raw']['position'], 'includes 0'); self.assertIsNone(q['share_removed']); self.assertIn('includes 0', q['share_reason'])
        el = {st: {s: s == 1 for s in SEEDS} for st in (H1, H2, H1c, H2c)}
        q = self._removal(.5, el); self.assertEqual(q['n'], 1); self.assertIsNone(q['share_removed']); self.assertIn('< 2', q['share_reason'])

    def test_rep_from_score_shape(self):
        res = dict(P={'200': dict(units={'AR4-RF5_s1': {'abs_r': dict(point=.1), 'E_m2_phase': dict(point=.2), 'eligible': True}})})
        r = D.rep_from_score(res, CFG['contrasts']['metrics'])
        self.assertEqual(r['200']['AR4-RF5_s1']['abs_r'], (.1, None)); self.assertTrue(r['200']['AR4-RF5_s1']['eligible'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
