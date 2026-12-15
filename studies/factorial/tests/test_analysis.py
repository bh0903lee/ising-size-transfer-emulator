"""Analysis / selector tests on synthetic factorials with known effects (F06/M7, F08). CPU only.

Checks: C3 interaction detected when present and nominal type-I rate under the null (null simulation); C1 contrast sign and
power; C4 TOST equivalence passes for no effect and fails for an effect beyond the margin; C5 non-inferiority rejects the
Audit counterexample (slope 1 with a wide interval is NOT 'stable'); Holm; missing / NaN models make a family 'incomplete';
the selector picks the known best cell, excludes cells with a missing seed or NLL degradation beyond delta, resolves ties by NLL.
"""
import os, sys, math, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analysis  # noqa: E402

DESIGN = dict(rf=[3, 5, 7, 9], ar=[1, 2, 4], hist=[1, 2, 3, 4])
SEEDS = [1, 2, 3]


def synth(rs, inter=0.0, r1=0.0, hist_eff=0.0, noise=0.1, arms=('nllm', 'nllm_r1'), L=64, LB=128):
    """log P1 = base + a_rf + b_ar + inter * [ar=4 and rf>=5] + hist effect + noise; P2 proportional."""
    tab = {}
    for rf in DESIGN['rf']:
        for ar in DESIGN['ar']:
            for hh in DESIGN['hist']:
                for an in arms:
                    for s in SEEDS:
                        y = -3 + 0.1 * (rf - 3) - 0.2 * ar + inter * (ar == 4 and rf >= 5) + hist_eff * (hh > 1) + noise * rs.randn()
                        p1 = math.exp(y) * (1 + (r1 if an == 'nllm_r1' else 0))
                        for LL in (16, 32, L, LB):
                            tab[(f'rf{rf}_ar{ar}_h{hh}', an, s, LL)] = dict(P1=p1 * (LL / 64) ** 0.1, P2=100 * p1, floor=0.002)
    return tab


ACFG = dict(seeds=SEEDS, r1_arm='nllm_r1', control_arm='nllm', c3_arm='nllm', stageA_L=64,
            stageB=dict(L=128, structs=[f'rf{rf}_ar4_h{h}' for rf in (3, 5, 7, 9) for h in (1, 2)]), design=DESIGN,
            c4_rfs=[5, 7, 9], delta_hist=0.005, delta_slope=0.003, floor0=0.002)


class TestFamilies(unittest.TestCase):
    def test_interaction_power_and_null(self):
        rs = np.random.RandomState(0)
        p = analysis.c3_interaction(synth(rs, inter=-1.0), DESIGN, 'nllm', SEEDS, 64, 0.002)
        self.assertEqual(p['status'], 'ok')
        self.assertLess(p['p'], 1e-6)
        rej = [analysis.c3_interaction(synth(np.random.RandomState(k)), DESIGN, 'nllm', SEEDS, 64, 0.002)['p'] < 0.05 for k in range(300)]
        rate = np.mean(rej)
        print(f'C3 null rejection rate {rate:.3f} (nominal 0.05, 300 simulations)')
        self.assertTrue(0.02 <= rate <= 0.09)

    def test_contrast_and_holm(self):
        rs = np.random.RandomState(1)
        tab = synth(rs, r1=-0.3)
        c1 = analysis.c_contrast(tab, ACFG['stageB']['structs'], 'nllm_r1', 'nllm', SEEDS, 128, 'P1')
        self.assertEqual(c1['status'], 'ok')
        self.assertLess(c1['effect'], 0)
        self.assertLess(c1['p'], 0.01)
        tab0 = synth(np.random.RandomState(2), r1=0.0, noise=0.0)
        c0 = analysis.c_contrast(tab0, ACFG['stageB']['structs'], 'nllm_r1', 'nllm', SEEDS, 128, 'P1')
        self.assertEqual(c0['effect'], 0.0)
        h = analysis.holm(dict(C1=0.01, C2=0.04, C3=0.03, C4=0.5, C5=0.6))
        self.assertEqual(h['holm_status'], 'complete')
        self.assertAlmostEqual(h['C1']['p_holm'], 0.05)                 # 5 x 0.01 (family of 5, never smaller)
        self.assertFalse(h['C1']['reject'])
        # A04 (i): Audit counterexample holm_incomplete -- C1 p = .02 alone must NOT be rejected
        h = analysis.holm(dict(C1=0.02, C2=None, C3=None, C4=None, C5=None))
        self.assertEqual(h['holm_status'], 'incomplete')
        self.assertTrue(all(h[k]['reject'] is None and h[k]['p_holm'] is None for k in analysis.FAMILY))
        self.assertEqual(h['missing'], ['C2', 'C3', 'C4', 'C5'])

    def test_zero_se_policy(self):
        """A04 (ii)-(iv): Audit probes constant_worsening_contrast / constant_improving_contrast / constant_bad_slope."""
        structs = ['a', 'b']
        for val in (+1.0, -1.0):
            tab = {}
            for sn in structs:
                for s in SEEDS:
                    tab[(sn, 'r1', s, 128)] = dict(P1=val)
                    tab[(sn, 'c', s, 128)] = dict(P1=0.0)
            r = analysis.c_contrast(tab, structs, 'r1', 'c', SEEDS, 128, 'P1')
            self.assertEqual(r['status'], 'degenerate')
            self.assertEqual(r['effect'], val)
            self.assertIsNone(r['p'])
        series = {s: [(16, 0.0, 0), (32, 0.1, 0), (64, 0.2, 0), (128, 0.3, 0)] for s in SEEDS}
        r = analysis.c5_slope(series, SEEDS, 0.0011)
        self.assertEqual(r['status'], 'degenerate')
        self.assertAlmostEqual(r['effect'], 0.1)
        self.assertIsNone(r['p'])
        tab = {}
        for rf in (5, 7, 9):
            for hh in (1, 2, 3, 4):
                for s in SEEDS:
                    tab[(f'rf{rf}_ar4_h{hh}', 'nllm', s, 64)] = dict(P1=0.01 + 0.002 * (hh > 1))
        r = analysis.c4_tost(tab, [5, 7, 9], 'nllm', SEEDS, 64, 0.005)
        self.assertEqual(r['status'], 'degenerate')
        # a degenerate family member makes Holm incomplete
        self.assertEqual(analysis.holm(dict(C1=0.01, C2=0.01, C3=0.01, C4=None, C5=0.01))['holm_status'], 'incomplete')

    def test_tost_and_slope(self):
        rs = np.random.RandomState(3)
        eq = analysis.c4_tost(synth(rs, noise=0.02), [5, 7, 9], 'nllm', SEEDS, 64, delta=0.005)
        self.assertLess(eq['p'], 0.05)                                  # no hist effect, small noise -> equivalent
        ne = analysis.c4_tost(synth(rs, hist_eff=1.5, noise=0.02), [5, 7, 9], 'nllm', SEEDS, 64, delta=0.005)
        self.assertGreater(ne['p'], 0.5)
        # Audit H4 counterexample: positive slope 1 with huge uncertainty must not be declared stable
        series = {s: [(16, 0.0, 0), (32, 1.0 + 3 * e, 0), (64, 2.0 + 3 * e, 0)] for s, e in zip(SEEDS, (-1.0, 0.1, 1.0))}
        r = analysis.c5_slope(series, SEEDS, 0.003)
        self.assertGreater(r['p'], 0.5)
        flat = {s: [(16, 0.010, 0.002), (32, 0.010, 0.002), (64, 0.0101, 0.002)] for s in SEEDS}
        flat[2] = [(16, 0.010, 0.002), (32, 0.0099, 0.002), (64, 0.0100, 0.002)]
        self.assertLess(analysis.c5_slope(flat, SEEDS, 0.003)['p'], 0.05)

    def test_incomplete_and_failures(self):
        rs = np.random.RandomState(4)
        tab = synth(rs)
        del tab[('rf5_ar4_h1', 'nllm_r1', 2, 128)]
        tab[('rf9_ar1_h3', 'nllm', 1, 64)]['P1'] = float('nan')
        out = analysis.analyze(tab, ACFG)
        self.assertEqual(out['C1']['status'], 'incomplete')
        self.assertEqual(out['C3']['status'], 'incomplete')
        self.assertFalse(out['complete'])
        self.assertEqual(out['holm']['holm_status'], 'incomplete')
        self.assertIsNone(out['holm']['C1']['p_holm'])
        # A07: C5 is computed on the prespecified stage-B structures (r1 arm), not on a selected cell
        full = synth(np.random.RandomState(5))
        out = analysis.analyze(full, ACFG)
        self.assertEqual(out['C5']['status'], 'ok')
        self.assertEqual(out['C5']['structs'], ACFG['stageB']['structs'])
        self.assertNotIn('selected_slope', out)
        sel_series = {s: [(L, 0.01, 0.002) for L in (16, 32, 64, 128)] for s in SEEDS}
        out = analysis.analyze(full, ACFG, selected=dict(struct='x', arm='nllm_r1'), slope_series=sel_series)
        self.assertTrue(out['selected_slope']['exploratory'])
        self.assertEqual(out['holm']['m'], 5)
        one = analysis.c_contrast(synth(rs), ACFG['stageB']['structs'], 'nllm_r1', 'nllm', [1], 128, 'P1')
        self.assertEqual(one['status'], 'insufficient_df')                 # one seed: no test, no p-value
        tab[('rf5_ar4_h1', 'nllm', 1, 128)]['nonstationary'] = True
        self.assertFalse(analysis.cell_pass(tab, 'rf5_ar4_h1', 'nllm', SEEDS, 128, thr_u4=1, thr_tc=1e9)['passed'])


class TestSeedBlock(unittest.TestCase):
    """N2: the round-2 verifier's simulation (studies/verification/factorial/round2/r2_stats.py): a seed effect shared by
    all structures (d_ks = b_s + e_ks, rho_b = var b / (var b + var e)) inflated the v2 fixed-effects C1 to 0.10-0.22 type-I.
    With seed as a random block the rate must stay nominal."""

    def sim_c1(self, rho, nsim=3000, seed=0):
        rs = np.random.RandomState(seed)
        structs = [f's{k}' for k in range(8)]
        rej = fe_rej = 0
        for _ in range(nsim):
            b = rs.randn(3) * math.sqrt(rho)
            tab = {}
            for sn in structs:
                for q, s in enumerate(SEEDS):
                    tab[(sn, 'r1', s, 128)] = dict(P1=b[q] + rs.randn() * math.sqrt(1 - rho))
                    tab[(sn, 'c', s, 128)] = dict(P1=0.0)
            r = analysis.c_contrast(tab, structs, 'r1', 'c', SEEDS, 128, 'P1')
            rej += r['p'] < 0.05
            fe_rej += stats_t_cdf(r['effect'] / r['fe_se'], r['fe_df']) < 0.05
        return rej / nsim, fe_rej / nsim

    def sim_c3(self, rho, nsim=1500, seed=0):
        rs = np.random.RandomState(seed)
        rej = 0
        for _ in range(nsim):
            b = rs.randn(1, 1, 1, 3) * math.sqrt(rho)
            bi = rs.randn(4, 3, 1, 3) * math.sqrt(rho)
            e = rs.randn(4, 3, 4, 3) * math.sqrt(1 - rho)
            Y = np.exp(-4 + 0.3 * (b + bi + e))
            tab = {}
            for i, rf in enumerate(DESIGN['rf']):
                for j, ar in enumerate(DESIGN['ar']):
                    for k, hh in enumerate(DESIGN['hist']):
                        for q, s in enumerate(SEEDS):
                            tab[(f'rf{rf}_ar{ar}_h{hh}', 'nllm', s, 64)] = dict(P1=float(Y[i, j, k, q]))
            rej += analysis.c3_interaction(tab, DESIGN, 'nllm', SEEDS, 64, 0.0)['p'] < 0.05
        return rej / nsim

    def test_type1_with_seed_blocks(self):
        for rho in (0.0, 0.3, 0.5):
            r, fe = self.sim_c1(rho)
            print(f'C1 type-I rho_b={rho}: seed-block {r:.3f}  (fixed-effects v2 {fe:.3f})')
            self.assertTrue(0.03 <= r <= 0.07, (rho, r))
        for rho in (0.0, 0.3):
            r = self.sim_c3(rho)
            print(f'C3 type-I seed x (rf,ar) share {rho}: {r:.3f}')
            self.assertTrue(0.03 <= r <= 0.075, (rho, r))

    def test_missing_floor_is_incomplete(self):
        """F7: a NaN margin / floor0 makes the family incomplete, never 'ok' with p = NaN."""
        rs = np.random.RandomState(9)
        tab = synth(rs)
        acfg = dict(ACFG, delta_hist={'mult': 1.0, 'L': 64}, delta_slope={'mult': 1.0, 'L': 128, 'per': 3},
                    delta_ni={'mult': 0.5, 'L': 128}, floor0=float('nan'), good_structs=ACFG['stageB']['structs'][2:])
        out = analysis.analyze(tab, acfg, floors={})
        for k in ('C3', 'C4', 'C5', 'H3_NI'):
            self.assertEqual(out[k]['status'], 'incomplete', k)
            self.assertNotIn('p', {kk: v for kk, v in out[k].items() if v is not None and kk == 'p'})
        self.assertEqual(out['holm']['holm_status'], 'incomplete')
        self.assertIn('C1', out)
        self.assertEqual(out['C1']['status'], 'ok')
        self.assertEqual(analysis.c5_slope({s: [(16, 0.01, 0), (32, 0.011 + 0.001 * s, 0)] for s in SEEDS}, SEEDS, float('nan'))['status'], 'incomplete')

    def test_margins_from_floors(self):
        self.assertAlmostEqual(analysis.margin({'mult': 1.0, 'L': 128, 'per': 3}, {128: 0.0032}), 0.0032 / 3)
        self.assertTrue(math.isnan(analysis.margin({'mult': 1.0, 'L': 64}, {})))
        self.assertEqual(analysis.margin(0.004, None), 0.004)


def stats_t_cdf(t, df):
    from scipy import stats
    return stats.t.cdf(t, df)


class TestSelector(unittest.TestCase):
    def rows(self, scores, nll=None, drop=()):
        out = []
        for (sn, an), sc in scores.items():
            for s in SEEDS:
                if (sn, an, s) in drop:
                    continue
                out.append(dict(struct=sn, arm=an, seed=s, val=dict(R_L24=sc + 0.01 * s, R_unbiased_se_L24=0.01),
                                val_nll_Tc=(nll or {}).get((sn, an), 0.8)))
        return out

    def test_select_rules(self):
        cfg = dict(candidate_arms=['nllm', 'nllm_r1'], required_seeds=SEEDS, size=24, tie_k=1.0, nll_control={'nllm_r1': 'nllm'},
                   delta_nll=0.005)
        sc = {('a', 'nllm'): 2.0, ('b', 'nllm'): 1.0, ('b', 'nllm_r1'): 0.5, ('c', 'nll'): 0.1}
        sel = analysis.select(self.rows(sc), cfg)
        self.assertEqual(sel['chosen']['key'], 'b|nllm_r1')            # 'c|nll' is not a candidate arm
        sel = analysis.select(self.rows(sc, nll={('b', 'nllm_r1'): 0.81}), cfg)
        self.assertEqual(sel['chosen']['key'], 'b|nllm')               # NLL degradation 0.01 > 0.005 -> inadmissible
        sel = analysis.select(self.rows(sc, drop={('b', 'nllm_r1', 2)}), cfg)
        self.assertIn('b|nllm_r1', sel['ineligible'])
        # A03: Audit probe selector_missing_control -- an R1 cell without a complete NLL control is inadmissible
        sel = analysis.select(self.rows({('x', 'nllm_r1'): 1.0}, nll={('x', 'nllm_r1'): 100.0}), cfg)
        self.assertIsNone(sel['chosen'])
        self.assertIn('control missing', sel['table']['x|nllm_r1']['inadmissible'])
        sel = analysis.select(self.rows({('x', 'nllm_r1'): 1.0, ('x', 'nllm'): 2.0, ('y', 'nllm'): 1.5}, drop={('x', 'nllm', 2)}), cfg)
        self.assertEqual(sel['chosen']['key'], 'y|nllm')
        self.assertIn('control missing', sel['table']['x|nllm_r1']['inadmissible'])
        tie = {('a', 'nllm'): 1.000, ('b', 'nllm'): 1.005}
        sel = analysis.select(self.rows(tie, nll={('a', 'nllm'): 0.9, ('b', 'nllm'): 0.8}), cfg)
        self.assertEqual(sel['chosen']['key'], 'b|nllm')               # tie within SE -> lower held-out NLL


if __name__ == '__main__':
    unittest.main()
