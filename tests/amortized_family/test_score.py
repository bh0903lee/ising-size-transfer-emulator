"""Scoring tests on synthetic per-chain data with a known population.

Synthetic estimator: per chain, nrec Gaussian magnetisation records m ~ N(0, s_T^2) -> m2, m4 time averages and
halves. Population values: U4 = 1 - 3 s^4 / (3 s^4) = 0, log m2 = log s^2, so an exact point predictor is known.
"""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

import isingemu  # noqa: E402

isingemu.use('amortized_family')
from fam import score  # noqa: E402

S = np.array([.3, .2, .12])
T = np.array([2.9, 3.0, 3.1])


def chains(rs, C=48, nrec=40, drift=0.):
    m = rs.normal(size=(3, C, nrec)) * S[:, None, None]
    if drift:
        m[:, :, :nrec // 2] *= np.sqrt(1 + drift)  # first half has larger m^2
    q = lambda x: (x ** 2).mean(-1)
    f = lambda x: (x ** 4).mean(-1)
    h = nrec // 2
    return dict(m2=q(m), m4=f(m), m2h1=q(m[..., :h]), m2h2=q(m[..., h:]))


def tab(pc=None, ok=None, U4=None, lm=None):
    ok = np.ones(3, bool) if ok is None else np.asarray(ok)
    if pc is not None:
        a, b = pc['m2'].mean(1), pc['m4'].mean(1)
        U4, lm = 1 - b / (3 * a * a), np.log(a)
    U4 = np.where(ok, U4, np.nan)
    lm = np.where(ok, lm, np.nan)
    return dict(T=T.copy(), ok=ok, U4=np.asarray(U4, float), logm2=np.asarray(lm, float), pc=pc)


class Noise(unittest.TestCase):
    def test_exact_point_predictor_has_zero_mean_excess(self):
        rs = np.random.RandomState(0)
        ex, D, floor_half = [], [], []
        for _ in range(40):
            tr = chains(rs)
            sc = score.Scorer(tab(tr), n_boot=200)
            r = sc.method('exact', tab(U4=np.zeros(3), lm=np.log(S ** 2)))
            ex.append(r['D2ex_U4']); D.append(r['D_U4'])
        ex = np.array(ex)
        self.assertLess(abs(ex.mean()), 3 * ex.std() / np.sqrt(len(ex)) + 1e-12)  # unbiased within MC error
        self.assertGreater(np.mean(D), 0)  # raw D is positive although the predictor is exact

    def test_independent_emulator_has_zero_mean_excess(self):
        rs = np.random.RandomState(1)
        ex = []
        for _ in range(40):
            sc = score.Scorer(tab(chains(rs)), n_boot=200)
            ex.append(sc.method('emu', tab(chains(rs)))['D2ex_U4'])
        ex = np.array(ex)
        self.assertLess(abs(ex.mean()), 3 * ex.std() / np.sqrt(len(ex)))

    def test_biased_predictor_detected(self):
        rs = np.random.RandomState(2)
        sc = score.Scorer(tab(chains(rs, C=96)), n_boot=300)
        r = sc.method('biased', tab(U4=np.full(3, .3), lm=np.log(S ** 2)))
        self.assertGreater(r['D2ex_U4_ci'][0], 0)
        self.assertAlmostEqual(r['D_debiased_U4'], np.sqrt(max(r['D2ex_U4'], 0)))


def gamma_draw(rng, n, nT):
    """Independent synthetic population without clipping: m2 ~ theta_T Gamma(3), m4 = m2^2 R,
    R ~ U(1, 1.6). Exact population: U4 = 1 - E[m4] / (3 E[m2]^2) = 1 - 15.6 / 27, log m2 = log(3 theta_T)."""
    th = np.linspace(.05, .02, nT)[:, None]
    m2 = rng.gamma(3., 1., (nT, n)) * th
    m4 = m2 ** 2 * rng.uniform(1., 1.6, (nT, n))
    return dict(m2=m2, m4=m4, m2h1=m2.copy(), m2h2=m2.copy()), np.full(nT, 1 - 15.6 / 27), np.log(3 * th[:, 0])


def gtab(pc, nT):
    a, b = pc['m2'].mean(1), pc['m4'].mean(1)
    return dict(T=np.linspace(2.9, 3.1, nT), ok=np.ones(nT, bool), U4=1 - b / (3 * a * a), logm2=np.log(a), pc=pc)


def ptab(U, M, nT, ok=None):
    ok = np.ones(nT, bool) if ok is None else np.asarray(ok)
    return dict(T=np.linspace(2.9, 3.1, nT), ok=ok, U4=np.where(ok, U, np.nan), logm2=np.where(ok, M, np.nan), pc=None)


class Calibration(unittest.TestCase):
    """Regression: 95% intervals of D2_excess must exclude 0 for an EXACT point predictor and for a
    PERFECT emulator (independent chains of the same population) in about 5% of trials (accepted 2-9%, 300 trials),
    at chains 24 / 192 and nT 5 / 15; the jackknife bias correction must remove the O(1/C) U4 ratio bias; paired
    Delta intervals must be calibrated on both sides. Deterministic (fixed generator seeds)."""
    N = 300
    CASES = [(5, 24), (15, 24), (5, 192), (15, 192)]

    def run_case(self, nT, C, seed):
        rng = np.random.default_rng(seed)
        out = dict(pt=[], emu=[], pt_ex=[], pt_E=[], EP=[], EE=[], EPd=[], EEb=[])
        for _ in range(self.N):
            tpc, U, M = gamma_draw(rng, C, nT)
            S = score.Scorer(gtab(tpc, nT))
            exact = ptab(U, M, nT)
            ea, eb = gtab(gamma_draw(rng, C, nT)[0], nT), gtab(gamma_draw(rng, C, nT)[0], nT)
            r = S.method('exact', exact)
            out['pt'].append(r['D2ex_U4_ci'][0] > 0 or r['D2ex_U4_ci'][1] < 0)
            out['pt_ex'].append(r['D2ex_U4'])
            out['pt_E'].append(r['Dnoise_U4'] ** 2)
            r = S.method('emuA', ea)
            out['emu'].append(r['D2ex_U4_ci'][0] > 0 or r['D2ex_U4_ci'][1] < 0)
            for k, (a, b) in dict(EP=(ea, exact), EE=(ea, eb)).items():
                lo, hi = S.pair('emuA', a, 'other' + k, b)['delta_D2ex_U4_ci']
                out[k].append((lo > 0, hi < 0))
            # true Delta = 0 but delta != 0: emulator shifted by +s, exact point predictor shifted by -s (EPd) or both
            # by +s (EEb); evaluated with the same delta_ci the Scorer uses
            (eA, vA, _), tU, tV = S._pred('emuA', ea), S.tj['est'][0], S.tj['var'][0]
            for k, (sa, sb) in dict(EPd=(.03, -.03), EEb=(.05, .05)).items():
                lo, hi = score.delta_ci(eA[0] + sa - tU, vA[0], U + sb - tU, 0 * U, tV, eA[0] + sa - U - sb)[1]
                out[k].append((lo > 0, hi < 0))
        return out

    def test_method_and_pair_calibration(self):
        report = {}
        for i, (nT, C) in enumerate(self.CASES):
            o = self.run_case(nT, C, 100 + i)
            f = lambda x: float(np.mean(x))
            report[(nT, C)] = dict(pt=f(o['pt']), emu=f(o['emu']),
                                   **{k: (f([a for a, _ in o[k]]), f([b for _, b in o[k]])) for k in ('EP', 'EE', 'EPd', 'EEb')})
            ex = np.array(o['pt_ex'])
            with self.subTest(nT=nT, C=C):
                self.assertTrue(.02 <= f(o['pt']) <= .09, report[(nT, C)])
                self.assertTrue(.02 <= f(o['emu']) <= .09, report[(nT, C)])
                # jackknife bias correction: exact predictor's mean D2_excess ~ 0. Strict (4 SE) at C = 192; at C = 24 a
                # documented residual remains (jackknife variance ~10% low for this skewed ratio estimator), bounded
                # here by 15% of E_noise (without the correction: O(1/C) ratio bias ~20% of E_noise)
                if C >= 192:
                    self.assertLess(abs(ex.mean()), 4 * ex.std() / np.sqrt(len(ex)), report[(nT, C)])
                else:
                    self.assertLess(abs(ex.mean()), .15 * np.mean(o['pt_E']), (ex.mean(), np.mean(o['pt_E'])))
                for k in ('EP', 'EE', 'EPd', 'EEb'):
                    lo, hi = report[(nT, C)][k]
                    self.assertLessEqual(lo, .07, (k, report[(nT, C)]))
                    self.assertLessEqual(hi, .07, (k, report[(nT, C)]))
                    self.assertLessEqual(lo + hi, .10, (k, report[(nT, C)]))
        print('calibration', report)

    def test_coverage_under_alternative(self):
        """A predictor with a constant U4 offset 0.05: the interval covers the true mean_T delta^2 = 0.0025 in
        >= 91% of trials (nominal 95%)."""
        for i, (nT, C) in enumerate(self.CASES):
            rng = np.random.default_rng(200 + i)
            cov = []
            for _ in range(self.N):
                tpc, U, M = gamma_draw(rng, C, nT)
                lo, hi = score.Scorer(gtab(tpc, nT)).method('b', ptab(U + .05, M, nT))['D2ex_U4_ci']
                cov.append(lo <= .0025 <= hi)
            self.assertGreaterEqual(np.mean(cov), .91, (nT, C, np.mean(cov)))


class Pairs(unittest.TestCase):
    def setUp(self):
        rs = np.random.RandomState(3)
        self.truth = tab(chains(rs))
        self.A = tab(chains(rs))
        self.B = tab(U4=np.zeros(3), lm=np.log(S ** 2))
        self.C = tab(U4=np.zeros(3), lm=np.log(S ** 2), ok=[True, True, False])  # abstains at the last T

    def test_third_method_cannot_change_a_pair(self):
        """Regression: adding / scoring a failing method first leaves pair(A, B) unchanged."""
        s1 = score.Scorer(self.truth, n_boot=200)
        p1 = s1.pair('A', self.A, 'B', self.B)
        s2 = score.Scorer(self.truth, n_boot=200)
        s2.method('C', self.C)
        s2.pair('C', self.C, 'A', self.A)
        p2 = s2.pair('A', self.A, 'B', self.B)
        self.assertEqual(p1, p2)
        self.assertEqual(p1['n_common'], 3)

    def test_pairwise_mask_and_coverage(self):
        sc = score.Scorer(self.truth, n_boot=100)
        p = sc.pair('A', self.A, 'C', self.C)
        self.assertEqual(p['n_common'], 2)
        self.assertAlmostEqual(p['coverage_b'], 2 / 3)
        self.assertEqual(p['A']['n_scored'], 2)
        full = sc.method('A', self.A)
        self.assertEqual(full['n_scored'], 3)  # the method's own full-grid score is separate

    def test_insufficient_common_support(self):
        D = tab(U4=np.zeros(3), lm=np.log(S ** 2), ok=[True, False, False])
        p = score.Scorer(self.truth, n_boot=50).pair('A', self.A, 'D', D)
        self.assertEqual(p['status'], 'insufficient_common_support')

    def test_grid_mismatch_refused(self):
        bad = copy.deepcopy(self.B)
        bad['T'] = bad['T'] * 1.02
        with self.assertRaises(ValueError):
            score.Scorer(self.truth, n_boot=10).method('bad', bad)


class Stationarity(unittest.TestCase):
    def test_drift_flagged_and_propagated(self):
        rs = np.random.RandomState(4)
        clean = score.stationarity(chains(rs, C=96, nrec=200))
        self.assertTrue(clean['ok'].all())
        dr = chains(rs, C=96, nrec=200, drift=.3)
        st = score.stationarity(dr)
        self.assertFalse(st['ok'].any())
        sc = score.Scorer(tab(chains(rs, C=96, nrec=200)), n_boot=50)
        r = sc.method('drifting', tab(dr))
        self.assertFalse(r['stationarity_ok'])


class Aggregate(unittest.TestCase):
    def unit(self, seed, rep, fp='f', path=None):
        return dict(method='m', seed=seed, rep=rep, target='t', L=16, fingerprint=fp, path=path or f'p{seed}{rep}',
                    score=dict(status='ok', coverage=1., D2ex_U4=.1 * seed, D_debiased_U4=.1, D_U4=.2, D2ex_logm2=0.,
                               stationarity_ok=True))

    def test_duplicates_and_mixed_configs_refused(self):
        ok = score.aggregate([self.unit(1, 0), self.unit(2, 0)])
        self.assertEqual(ok['m|t|16']['n_units'], 2)
        with self.assertRaises(ValueError):
            score.aggregate([self.unit(1, 0), self.unit(1, 0, path='other')])  # same unit twice
        with self.assertRaises(ValueError):
            score.aggregate([self.unit(1, 0), self.unit(2, 0, path='p10')])  # same file counted twice
        with self.assertRaises(ValueError):
            score.aggregate([self.unit(1, 0), self.unit(2, 0, fp='g')])  # different configurations


class HeterogeneousCoverage(unittest.TestCase):
    """Regression (heterogeneous coverage): Gaussian model d_i ~ N(delta_i, v_i),
    v = [1e-4, 1e-6, 1e-6, 1e-6, 1e-6]. A common-delta^2 variance covers the noisiest-T bias case in only ~65%.
    Required: within [93, 97.5]% (MC SE ~0.3%) for constant, noisiest-T, two-T, mixed, near-zero and tiny biases,
    point and stochastic predictors; the quiet-T case and the constant-bias stochastic case (bias ~ noise at
    every T) are covered conservatively (>= 95%, documented in score.excess_ci)."""
    N = 4000
    V = np.array([1e-4, 1e-6, 1e-6, 1e-6, 1e-6])

    def cover(self, delta, v, seed, stochastic=False):
        rng = np.random.default_rng(seed)
        delta = np.asarray(delta, float)
        true = float(np.mean(delta ** 2))
        hits = []
        for _ in range(self.N):
            d = delta + rng.normal(size=len(v)) * np.sqrt(v)
            vv = v.copy()
            if stochastic:  # predictor with its own estimator noise equal to the truth's: v_pred + v_truth
                d = d + rng.normal(size=len(v)) * np.sqrt(v)
                vv = 2 * v
            ex, (lo, hi) = score.excess_ci(d, vv)
            hits.append(lo <= true <= hi)
        return float(np.mean(hits))

    def test_method_interval_cases(self):
        cases = dict(constant=[.02] * 5, noisiest=[.05, 0, 0, 0, 0], two=[.02, .02, 0, 0, 0], mixed=[.03, .01, .005, .005, .005],
                     zero=[0] * 5, tiny=[.003] * 5, noisiest_small=[.01, 0, 0, 0, 0])
        rep = {}
        for i, (k, dl) in enumerate(cases.items()):
            rep[k] = self.cover(dl, self.V, 300 + i)
            rep[k + '_stoch'] = self.cover(dl, self.V, 400 + i, stochastic=True)
        for k, c in rep.items():
            with self.subTest(case=k):
                if k == 'constant_stoch':  # documented conservative case (signal ~ noise at every T): >= 95%
                    self.assertGreaterEqual(c, .95, (k, c))
                else:
                    self.assertTrue(.93 <= c <= .975, (k, c))  # MC SE ~0.3% at N = 4000
        v15 = np.r_[1e-4, np.full(14, 2e-6)]
        for k, dl in dict(noisiest=[.05] + [0] * 14, mixed=[.03, .01] + [.005] * 13).items():
            c = self.cover(dl, v15, 500)
            with self.subTest(case='nT15_' + k):
                self.assertTrue(.93 <= c <= .97, (k, c))
        print('heterogeneous coverage', {k: round(v, 3) for k, v in rep.items()})

    def test_quiet_temperature_is_conservative(self):
        c = self.cover([0, .05, 0, 0, 0], self.V, 600)
        self.assertGreaterEqual(c, .95, c)

    def test_pair_interval_heterogeneous(self):
        """delta_ci with shared truth: A biased at the noisiest T vs exact point B and vs stochastic B -> 93-98%;
        same-bias / zero cases conservative (>= 95%)."""
        rng = np.random.default_rng(700)
        v = self.V
        z = np.zeros(5)

        def cov(dA, dB, b_point):
            hits = []
            for _ in range(self.N):
                t = rng.normal(size=5) * np.sqrt(v)
                a = dA + rng.normal(size=5) * np.sqrt(v)
                b = dB + (0 if b_point else rng.normal(size=5) * np.sqrt(v))
                vB = z if b_point else v
                ex, (lo, hi) = score.delta_ci(a - t, v, b - t, vB, v, a - b)
                hits.append(lo <= float(np.mean(dA ** 2 - dB ** 2)) <= hi)
            return float(np.mean(hits))
        noisy = np.array([.05, 0, 0, 0, 0])
        c1, c2 = cov(noisy, z, True), cov(noisy, z, False)
        self.assertTrue(.93 <= c1 <= .98, c1)
        self.assertTrue(.93 <= c2 <= .99, c2)
        self.assertGreaterEqual(cov(noisy, noisy, False), .95)
        self.assertGreaterEqual(cov(z, z, True), .95)
        self.assertGreaterEqual(cov(np.array([.03, 0, 0, 0, 0]), np.array([-.03, 0, 0, 0, 0]), False), .95)


class M6RuleIndependence(unittest.TestCase):
    """F rule with the ACTUAL functions (trajectory_rule_check.unit_pair -> score._f_holds).
    Boundary (true RMS gap = eps_rms = 0.01) false-pass must be <= 5% (nominal target 2.5%) for amortised RMS r in
    {0, .005, .02, .04}, v in {2e-6, 2e-5}, homogeneous and heterogeneous per-T variance; gap 0.02 <= 1%; power at
    gap 0 and main noise (2e-6) >= 0.9 for every r (independent of r; abs_D2ex is not). 400 trials per cell
    (MC SE at 2.5% ~ 0.8%). Full table: trajectory_rule_check.py -> m6_rule_check.json."""
    N = 400

    def rates(self, v, het, gaps, rules):
        import trajectory_rule_check as mrc
        return mrc.pass_rates(rules, gaps=gaps, v=v, heterogeneous=het, n_trials=self.N, seed=11 + int(het) + int(v * 1e7))

    def test_boundary_false_pass(self):
        for v in (2e-6, 2e-5):
            for het in (False, True):
                rates = self.rates(v, het, (.01, .02), dict(rms_gap=dict(f_rule='rms_gap')))['rms_gap']
                for r in (0., .005, .02, .04):
                    with self.subTest(v=v, het=het, r=r):
                        self.assertLessEqual(rates[f'r{r}_gap0.01'], .05, rates)
                        self.assertLessEqual(rates[f'r{r}_gap0.02'], .01, rates)

    def test_power_independent_of_r_at_main_noise(self):
        rates = self.rates(2e-6, False, (0.,), dict(rms_gap=dict(f_rule='rms_gap'), abs_D2ex=dict(f_rule='abs_D2ex')))
        for r in (0., .005, .02, .04):
            self.assertGreaterEqual(rates['rms_gap'][f'r{r}_gap0.0'], .9, rates['rms_gap'])
        self.assertLessEqual(rates['abs_D2ex']['r0.04_gap0.0'], .5, rates['abs_D2ex'])  # the shrinking-margin problem, for contrast
        self.assertGreaterEqual(rates['plugin_old']['r0.0_gap0.0'], .9)
        self.assertEqual(score.M6_RULES['f_rule'], 'rms_gap')

    def test_old_plugin_rule_failed_at_boundary(self):
        """The naive plug-in rule (not a rule option) passes ~14% at the boundary when r = 0; rms_gap stays <= 5%."""
        rates = self.rates(2e-6, False, (.01,), dict(rms_gap=dict(f_rule='rms_gap')))
        self.assertGreaterEqual(rates['plugin_old']['r0.0_gap0.01'], .08)
        self.assertLessEqual(rates['rms_gap']['r0.0_gap0.01'], .05)


class DocumentedCoverageLimits(unittest.TestCase):
    """excess_ci is not a general exact 95% interval. Pin the documented limits so a change is
    noticed: nT 15 / 21, bias at the noisiest T, 10x variance ratio -> ~91.5% / ~90% (not < 88%, not claimed >= 93%)."""

    def cover(self, delta, v, n=2000, seed=21):
        rng = np.random.default_rng(seed)
        delta, v = np.asarray(delta), np.asarray(v)
        true = float(np.mean(delta ** 2))
        hits = 0
        for _ in range(n):
            d = delta + rng.normal(size=len(v)) * np.sqrt(v)
            ex, (lo, hi) = score.excess_ci(d, v)
            hits += lo <= true <= hi
        return hits / n

    def test_limits(self):
        c15 = self.cover([.02] + [0] * 14, [1e-4] + [1e-5] * 14)
        c21 = self.cover([.02] + [0] * 20, [1e-4] + [1e-5] * 20)
        self.assertTrue(.88 <= c15 <= .945, c15)
        self.assertTrue(.87 <= c21 <= .94, c21)


class DecisionRuleDetails(unittest.TestCase):
    """Degeneracy, precondition options, power diagnostic, T-condition calibration."""

    def test_frozen_and_near_degenerate_fail(self):
        rng = np.random.default_rng(41)
        tpc, U, M = gamma_draw(rng, 48, 5)
        S = score.Scorer(gtab(tpc, 5))
        one = np.ones((5, 48))
        frozen = gtab(dict(m2=one, m4=one, m2h1=one, m2h2=one), 5)
        st = score.stationarity(frozen['pc'])
        self.assertTrue(st['frozen'].all() and not st['ok'].any())
        p = S.pair('fo', frozen, 'am', gtab(dict(m2=one.copy(), m4=one.copy(), m2h1=one, m2h2=one), 5))
        self.assertTrue(p['degenerate'] and not p['stationarity_ok'])
        mu = tpc['m2'].mean(1, keepdims=True)
        m2d = mu + (tpc['m2'] - mu) * 1e-6
        near = gtab(dict(m2=m2d, m4=m2d ** 2 * 1.05, m2h1=m2d, m2h2=m2d), 5)
        self.assertTrue(S.method('near', near)['degenerate'])
        self.assertFalse(S.method('ok', gtab(gamma_draw(rng, 48, 5)[0], 5))['degenerate'])
        pairs = [dict(p, D2ex_U4_b=p['B']['D2ex_U4'], D2ex_U4_b_ci=p['B']['D2ex_U4_ci'], D_U4_b=p['B']['D_U4'],
                      target='J025', L=32, a=f'family_amortised_{k}_s1_r0', b='family_amortised_s1_r0',
                      **({'delta_D2ex_U4_ci': [1e-3, 2e-3]} if k == 'tonly' else {})) for k in ('framesonly', 'tonly')]
        r = score.m6_decision(pairs, {'J025': 'interp'}, dict(sizes=[32]))
        self.assertEqual((r['per_L']['32']['frac_F'], r['per_L']['32']['frac_T']), (0.0, 0.0))

    def test_precondition_options(self):
        import trajectory_rule_check as mrc
        bad = dict(abs_005=1., a_abs_002=0., b_oracle_k2=0.)
        for name, want in bad.items():
            got = mrc.decision_b4(.045, 0., .065, 0., mrc.B4_OPTIONS[name], trials=10).get('trajectory_inference_supported', 0.)
            self.assertEqual(got, want, name)
        with self.assertRaises(ValueError):
            score.m6_decision([dict(target='J025', L=32, a='family_amortised_framesonly_s1_r0', b='family_amortised_s1_r0',
                                    status='ok', stationarity_ok=True, delta_D2ex_U4_ci=[0, 1e-5], D2ex_U4_b=1e-4,
                                    D2ex_U4_b_ci=[5e-5, 2e-4], D_U4_b=.01)], {'J025': 'interp'}, dict(precondition='x'))

    def test_power_diagnostic_and_oracle_record(self):
        mk = lambda kind, ci, L=32: dict(target='J025', L=L, a=f'family_amortised_{kind}_s1_r0', b='family_amortised_s1_r0',
                                         status='ok', stationarity_ok=True, delta_D2ex_U4_ci=ci, D2ex_U4_b=1e-4,
                                         D2ex_U4_b_ci=[0., 2e-4], D_U4_b=.01)
        wide = [mk('framesonly', [-5e-4, 5e-4]), mk('tonly', [1e-3, 2e-3]),
                dict(target='J025', L=32, a='family_amortised_s1_r0', b='family_oracle_s1_r0', D2ex_U4_b=4e-5)]
        r = score.m6_decision(wide, {'J025': 'interp'}, dict(sizes=[32]))
        self.assertEqual(r['verdict'], 'not_supported')
        self.assertEqual(r['underpowered_failing_sizes'], [32])
        self.assertAlmostEqual(r['per_L']['32']['amortised_minus_oracle_D2ex_median'], 6e-5)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / 'out_smoke7' / 'pred' / 'truth_micro_J025.npz').exists(), 'smoke5')
    def test_T_condition_chain_table_false_positive(self):
        """Realistic chain tables (truth chains of a local smoke run resampled, 192 chains; skipped when that run is
        absent): false-positive rate of the T condition (tonly == amortised, both biased by r) is 5.8% at r = 0.03
        (jackknife variance ~15% low for the non-Gaussian U4). Documented limit; pinned here at <= 9% (300 trials)."""
        rng = np.random.default_rng(7)
        z = np.load(Path(__file__).resolve().parents[1] / 'out_smoke7' / 'pred' / 'truth_micro_J025.npz')
        P2, P4 = np.r_[z['m2_L32'], z['m2_L32'][:2]], np.r_[z['m4_L32'], z['m4_L32'][:2]]

        def chains(bias):
            i = rng.integers(0, P2.shape[1], (5, 192)); rr = np.arange(5)[:, None]
            m2, m4 = P2[rr, i], P4[rr, i]
            m4 = m4 - 3 * bias * m2.mean(1, keepdims=True) ** 2
            return dict(T=np.arange(5.), ok=np.ones(5, bool), U4=1 - m4.mean(1) / (3 * m2.mean(1) ** 2),
                        logm2=np.log(m2.mean(1)), pc=dict(m2=m2, m4=m4, m2h1=m2.copy(), m2h2=m2.copy()))
        fp = 0
        for _ in range(300):
            S = score.Scorer(chains(0.))
            fp += S.pair('to', chains(.03), 'am', chains(.03))['delta_D2ex_U4_ci'][0] > 0
        self.assertLessEqual(fp / 300, .09, fp / 300)


class FrozenRules(unittest.TestCase):
    def test_frozen_defaults(self):
        """Preregistered defaults: rms_gap eps 0.01; oracle-relative precondition kappa 2, eps 4e-4."""
        r = score.M6_RULES
        self.assertEqual((r['f_rule'], r['eps_rms'], r['precondition'], r['kappa_oracle'], r['eps_abs_oracle'], r['min_frac']),
                         ('rms_gap', .01, 'oracle_relative', 2.0, 4e-4, .8))


class Headline(unittest.TestCase):
    def test_headline_excludes_nonstationary_and_variability_split(self):
        """All-unit and HEADLINE (stationarity-passing) means are both reported; seed-level and
        realisation-level variability are separated."""
        us = []
        for seed in (1, 2):
            for rep in (0, 1, 2):
                st = not (seed == 2 and rep == 2)
                us.append(dict(method='m', seed=seed, rep=rep, target='t', L=16, fingerprint='f', path=f'p{seed}{rep}',
                               score=dict(status='ok', coverage=1., D2ex_U4=seed + .1 * rep + (10 if not st else 0),
                                          D_debiased_U4=0., D_U4=0., D2ex_logm2=0., stationarity_ok=st)))
        row = score.aggregate(us)['m|t|16']
        self.assertEqual((row['n_units'], row['n_headline']), (6, 5))
        self.assertAlmostEqual(row['headline_D2ex_U4_mean'], np.mean([1, 1.1, 1.2, 2, 2.1]))
        self.assertGreater(row['D2ex_U4_mean'], row['headline_D2ex_U4_mean'])
        v = row['variability_D2ex_U4']
        self.assertEqual(v['n_seeds'], 2)
        self.assertIsNotNone(v['sd_seed_of_realisation_means'])
        self.assertIsNotNone(v['sd_realisation_within_seed'])
        self.assertEqual(score.HEADLINE, 'units with status ok and stationarity_ok')


class FamilyDecision(unittest.TestCase):
    """The preregistered numeric rule. These synthetic pairs carry no oracle pairs, so the decision
    flow is exercised with the absolute precondition (explicit; the frozen default is oracle_relative, tested in
    DecisionRuleDetails and FrozenRules)."""

    def setUp(self):
        old = score.m6_decision
        score.m6_decision = lambda pairs, split_of, rules=None: old(pairs, split_of, dict(dict(precondition='abs'), **(rules or {})))
        self.addCleanup(setattr, score, 'm6_decision', old)

    def pairs(self, f_hi, t_lo, n=5, L=32, stat=True, status='ok', am_ex=4e-4, am_rms=.02, am_lo=None):
        am_lo = .5 * am_ex if am_lo is None else am_lo  # lower bound of the amortised D2ex interval on the mask
        out = []
        for k in range(n):
            for kind, ci in (('framesonly', [-1e-3, f_hi[k]]), ('tonly', [t_lo[k], 1e-2])):
                out.append(dict(target='J025', L=L, a=f'family_amortised_{kind}_s1_r{k}', b=f'family_amortised_s1_r{k}',
                                status=status, stationarity_ok=stat, delta_D2ex_U4_ci=ci, D2ex_U4_b=am_ex, D_U4_b=am_rms,
                                D2ex_U4_b_ci=[am_lo, 1.5 * am_ex]))
        return out

    def test_supported_and_not(self):
        """Generic verdict flow, exercised with the abs_D2ex rule (explicit; the default is rms_gap)."""
        split = {'J025': 'interp'}
        old = score.m6_decision
        score.m6_decision = lambda pairs, split_of, rules=None: old(pairs, split_of, dict(dict(f_rule='abs_D2ex'), **(rules or {})))
        self.addCleanup(setattr, score, 'm6_decision', old)
        good = self.pairs([5e-5] * 5, [1e-4] * 5)
        self.assertEqual(score.m6_decision(good, split)['verdict'], 'trajectory_inference_supported')
        bad_f = self.pairs([5e-5, 5e-5, 5e-5, 2e-4, 2e-4], [1e-4] * 5)  # 3/5 = 0.6 < 0.8
        r = score.m6_decision(bad_f, split)
        self.assertEqual(r['verdict'], 'not_supported')
        self.assertAlmostEqual(r['per_L']['32']['frac_F'], .6)
        bad_t = self.pairs([5e-5] * 5, [1e-4, 1e-4, 1e-4, 1e-4, -1e-5])  # 4/5 = 0.8 >= 0.8 -> holds
        self.assertEqual(score.m6_decision(bad_t, split)['verdict'], 'trajectory_inference_supported')
        nonstat = self.pairs([5e-5] * 5, [1e-4] * 5, stat=False)
        self.assertEqual(score.m6_decision(nonstat, split)['verdict'], 'not_supported')  # failures count against
        self.assertEqual(score.m6_decision(good, {'J025': 'extrap'})['verdict'], 'incomplete')  # no interp units
        both = good + self.pairs([5e-5] * 5, [-1e-4] * 5, L=64)
        r = score.m6_decision(both, split)
        self.assertEqual((r['verdict'], r['failing_sizes']), ('not_supported', [64]))

    def test_missing_required_size_is_incomplete(self):
        """Explicit sizes [32, 64] with pairs only at L32 must not be 'supported'."""
        split = {'J025': 'interp'}
        good32 = self.pairs([5e-5] * 5, [1e-4] * 5, L=32)
        r = score.m6_decision(good32, split, dict(sizes=[32, 64]))
        self.assertEqual(r['verdict'], 'incomplete')
        self.assertEqual(r['missing_sizes'], [64])
        self.assertEqual(r['failing_sizes'], [])
        self.assertFalse(r['per_L']['64']['complete'])
        # only F pairs at a size (no T pairs) is also incomplete
        onlyF = [p for p in good32 if 'framesonly' in p['a']]
        self.assertEqual(score.m6_decision(onlyF, split, dict(sizes=[32]))['verdict'], 'incomplete')
        self.assertEqual(score.m6_decision([], split)['verdict'], 'incomplete')
        self.assertEqual(score.m6_decision(good32, split, dict(sizes=[32]))['verdict'], 'trajectory_inference_supported')

    def test_D1_f_rules_and_precondition(self):
        split = {'J025': 'interp'}
        # abs rule: upper 5e-5 < 1e-4 passes regardless of amortised's own excess
        self.assertEqual(score.m6_decision(self.pairs([5e-5] * 5, [1e-4] * 5, am_ex=4e-3), split)['verdict'],
                         'trajectory_inference_supported')
        # rms_gap rule (profile test): pass iff Delta_hi < eps^2 + 2 eps sqrt(max(am_lo, 0)). am_lo = 2e-3 ->
        # threshold 1e-4 + 2 * .01 * .0447 = 9.9e-4: upper 5e-4 passes, upper 2e-3 fails; am_lo <= 0 -> threshold 1e-4
        self.assertEqual(score.m6_decision(self.pairs([5e-4] * 5, [1e-4] * 5, am_ex=4e-3, am_lo=2e-3), split,
                                           dict(f_rule='rms_gap'))['verdict'], 'trajectory_inference_supported')
        self.assertEqual(score.m6_decision(self.pairs([2e-3] * 5, [1e-4] * 5, am_ex=4e-3, am_lo=2e-3), split,
                                           dict(f_rule='rms_gap'))['verdict'], 'not_supported')
        self.assertEqual(score.m6_decision(self.pairs([5e-4] * 5, [1e-4] * 5, am_ex=4e-3, am_lo=-1e-3), split,
                                           dict(f_rule='rms_gap'))['verdict'], 'not_supported')  # noisy am: no credit
        self.assertEqual(score.m6_decision(self.pairs([5e-5] * 5, [1e-4] * 5, am_ex=4e-3, am_lo=-1e-3), split,
                                           dict(f_rule='rms_gap'))['verdict'], 'trajectory_inference_supported')
        self.assertTrue(score.rms_gap_test(9e-4, 2e-3, .01) and not score.rms_gap_test(1.1e-3, 2e-3, .01))
        self.assertFalse(score.rms_gap_test(1.5e-4, -5., .01))  # floor at 0 -> eps^2
        with self.assertRaises(KeyError):
            bad = self.pairs([5e-5] * 5, [1e-4] * 5)
            for q in bad:
                q.pop('D2ex_U4_b_ci')
            score.m6_decision(bad, split, dict(f_rule='rms_gap'))
        # relative rule: upper 5e-5 < .25 * 4e-4 = 1e-4 passes; upper 2e-4 fails; floor eps_U4 when am_ex tiny
        self.assertEqual(score.m6_decision(self.pairs([5e-5] * 5, [1e-4] * 5), split, dict(f_rule='relative'))['verdict'],
                         'trajectory_inference_supported')
        self.assertEqual(score.m6_decision(self.pairs([2e-4] * 5, [1e-4] * 5), split, dict(f_rule='relative'))['verdict'],
                         'not_supported')
        self.assertEqual(score.m6_decision(self.pairs([2e-5] * 5, [1e-4] * 5, am_ex=1e-6), split,
                                           dict(f_rule='relative'))['verdict'], 'trajectory_inference_supported')
        # precondition: amortised RMS above the threshold fails F even when the abs rule passes
        self.assertEqual(score.m6_decision(self.pairs([5e-5] * 5, [1e-4] * 5, am_rms=.2), split)['verdict'], 'not_supported')
        self.assertEqual(score.m6_decision(self.pairs([5e-5] * 5, [1e-4] * 5, am_rms=.2), split,
                                           dict(amortised_rms_max=.5))['verdict'], 'trajectory_inference_supported')
        with self.assertRaises(ValueError):
            score.m6_decision(self.pairs([5e-5] * 5, [1e-4] * 5), split, dict(f_rule='bogus'))


if __name__ == '__main__':
    unittest.main()
