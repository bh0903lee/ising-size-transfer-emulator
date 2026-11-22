"""Scoring of prediction files against the same-size microscopic truth (pre-registered rules in SCORING_RULES).

Inputs are prediction objects of schema p3_family_pred_v2 (fam/evaluate.py). A method with per-chain arrays
(emulator, truth) carries its own estimator noise; a point predictor (GP-FSS) carries none.

Per (method, target, L):
  coverage    fraction of the requested T grid with status 'ok' (primary metric, reported separately)
  estimates   per-chain tables (truth, emulators): delete-one-chain jackknife, bias-corrected U4 and log m2 (removes the
              O(1/C) ratio bias) with jackknife variances v; point predictors (GP-FSS): given values, v = 0
  D_U4        RMS over scored T of U4_pred - U4_truth; same for log m2
  E_noise     expected D^2 from estimator noise alone = mean_T(v_pred + v_truth)
  D2_excess   D^2 - E_noise (signed; > 0 means error beyond estimator noise), 95% interval by test inversion of the
              Gaussian model (excess_ci; calibrated on synthetic data with known population);
  D_debiased  sqrt(max(D2_excess, 0)).
Pairs (A, B): scored ONLY on the T points where both A and B are 'ok' (pairwise mask). No other method can change a
pair's mask or score. Delta = D2_excess_A - D2_excess_B with the delta-method
interval of delta_ci (shared truth error handled analytically). Everything is deterministic (no resampling seeds).
Stationarity: for truth and every per-chain method, per T: first-minus-second-half m^2 drift and
cold-minus-hot start m^2 difference; a T fails if either has |z| > STAT_Z and |relative size| > STAT_REL. A pair or
method cell whose scored T include any failing T is flagged stationarity_ok = False and excluded from headlines.
Identifiers: M6 / m6 (M6_RULES, m6_decision) = the trajectory-inference decision rule of the family study.
"""
import math

import numpy as np

from .sim import start_types

STAT_Z = 4.0
STAT_REL = 0.02
MIN_COMMON_FRAC = 0.6
SCORING_RULES = dict(
    grid='requested grid per (target, L) = Tref_small * (1 + eval offsets), fixed in the config before truth exists',
    pair_mask='pair (A, B) scored on T points where both A and B have status ok; no third method enters',
    coverage='per method: fraction of the requested (L, T) cells with status ok; reported as a primary metric',
    insufficient='a pair cell with fewer than ceil(MIN_COMMON_FRAC * nT) common points is reported unavailable',
    noise='jackknife bias-corrected estimates and variances; E_noise = mean_T(v_pred + v_truth), v_pred = 0 for point '
          'predictors; report D, sqrt(E_noise), D2_excess = D^2 - E_noise with the test-inversion 95% interval '
          '(excess_ci), D_debiased; pairs: Delta D2_excess with the delta-method interval (delta_ci)',
    headline='headline numbers = means over units with status ok AND stationarity_ok (HEADLINE); all-unit means are '
             'reported beside them',
    stationarity=f'per T: half drift and cold-vs-hot start difference of m2; fail if |z| > {STAT_Z} and '
                 f'|rel| > {STAT_REL}; failing cells flagged and excluded from headlines',
    units='uncertainty unit = (model seed x context realisation); aggregate mean/sd over units, duplicates refused',
    min_common_frac=MIN_COMMON_FRAC, stat_z=STAT_Z, stat_rel=STAT_REL)


def _u4_lm(m2, m4):
    a, b = m2.mean(-1), m4.mean(-1)
    return 1 - b / (3 * a * a), np.log(a)


def jackknife(pc):
    """Delete-one-chain jackknife of (U4, log m2) per T. Returns dict(est=(U4_bc, logm2_bc), var=(vU, vM), raw=...).
    est is the jackknife bias-corrected estimate C * theta - (C - 1) * mean(theta_-i), which removes the O(1/C) ratio
    bias of U4 = 1 - <m4> / (3 <m2>^2); var is the jackknife variance (C - 1)/C * sum (theta_-i - mean)^2.
    Deterministic (no resampling seed)."""
    m2, m4 = pc['m2'], pc['m4']
    C = m2.shape[1]
    a = (m2.sum(1, keepdims=True) - m2) / (C - 1)
    b = (m4.sum(1, keepdims=True) - m4) / (C - 1)
    loo = (1 - b / (3 * a * a), np.log(a))
    raw = _u4_lm(m2, m4)
    est, var = [], []
    for th, li in zip(raw, loo):
        mbar = li.mean(1)
        est.append(C * th - (C - 1) * mbar)
        var.append((C - 1) / C * ((li - mbar[:, None]) ** 2).sum(1))
    return dict(est=tuple(est), var=tuple(var), raw=raw)


Z95 = 1.959963984540054


SHAPE_C = 0.5  # upper-leaning per-T signal plug-in (|d| + SHAPE_C sqrt(v))^2 used for the variance SHAPE only


def _signal_shape(d, v):
    """Per-temperature signal weights w_i (mean 1) for the variance term 4 sum_i delta_i^2 v_i. The point plug-in
    max(d_i^2 - v_i, 0) is too noisy at the noisiest T (its error is correlated with the interval miss), so the shape
    uses the upper-leaning (|d_i| + SHAPE_C sqrt(v_i))^2 instead; only the SHAPE enters, the scale comes from test
    inversion (excess_ci) or from the point plug-in sum (delta_ci)."""
    up = (np.abs(d) + SHAPE_C * np.sqrt(v)) ** 2
    return up / up.mean() if up.sum() > 0 else np.ones(len(d))


def excess_ci(d, v):
    """D2_excess = mean(d^2) - mean(v) and its 95% interval for mean_T(delta_T^2) by test inversion under the Gaussian
    model d_T ~ N(delta_T, v_T). With heterogeneous bias Var(D2ex) = (2 sum v^2 + 4 sum delta_i^2 v_i) / n^2
    (a common delta^2 under-covers when the bias sits at the noisiest T, 65% coverage). We write
    delta_i^2 = x w_i with the per-T shape w from _signal_shape (mean 1) and the scale x = mean delta^2 as the inverted
    parameter: Var(x) = (2 sum v^2 + 4 x sum w_i v_i) / n^2, interval = {x : |D2ex - x| <= z sqrt(Var(x))} (roots of a
    quadratic). At x = 0 this is the null variance (exact predictor excludes 0 in ~5%).
    Monte Carlo calibration (tests/amortized_family/test_score.py HeterogeneousCoverage, nT = 5): 93-97% for most
    bias patterns; conservative (98-100%) when the bias sits at a quiet T or equals the noise at every T.
    Limit: NOT a general exact 95% interval. With many temperatures and a 10x variance ratio, bias at the noisiest T
    is under-covered (nT = 15: ~91.5%, nT = 21: ~90%; DocumentedCoverageLimits). The registered main grid has nT = 5."""
    n = len(d)
    ex = float(np.mean(d * d) - np.mean(v))
    w = _signal_shape(d, v)
    A = Z95 ** 2 * 2 * np.sum(w * v) / n ** 2
    B = Z95 ** 2 * 2 * np.sum(v * v) / n ** 2
    disc = 2 * ex * A + A * A + B
    if disc < 0:  # observed D^2 far below its noise expectation: report the null-width interval around the estimate
        return ex, [ex - math.sqrt(B), ex + math.sqrt(B)]
    r = math.sqrt(disc)
    return ex, [ex + A - r, ex + A + r]


def delta_ci(dA, vA, dB, vB, vt, AB):
    """Paired Delta = D2ex_A - D2ex_B on a common mask (shared truth). d_X = X - truth, AB = A - B.
    Var per T (Gaussian model, shared truth error): null part 2vA^2 + 2vB^2 + 4vt(vA + vB) plus the signal part
    4 dA2 vA + 4 dB2 vB + 4 vt (dA - dB)^2. The signal plug-ins are the upper-leaning (|d| + SHAPE_C sqrt(var))^2 of
    the corresponding difference (per T, so heterogeneous bias is kept; the unbiased plug-in d^2 - var under-covers
    at 92% when A's bias sits at the noisiest T). Wald interval, total floored at the null part.
    Monte Carlo (tests/amortized_family/test_score.py): 95-97% when one or both predictors are biased at the noisiest T, 97-98% for a
    stochastic A vs an exact B, and 99-100% (conservative) when the true Delta is ~0 or the biases cancel. Near zero
    the interval is therefore conservative, which only makes the preregistered family claims harder."""
    n = len(dA)
    ex = float(np.mean(dA * dA - dB * dB) - np.mean(vA - vB))
    null = 2 * vA * vA + 2 * vB * vB + 4 * vt * (vA + vB)
    a2 = (np.abs(dA) + SHAPE_C * np.sqrt(vA + vt)) ** 2
    b2 = (np.abs(dB) + SHAPE_C * np.sqrt(vB + vt)) ** 2
    ab2 = (np.abs(AB) + SHAPE_C * np.sqrt(vA + vB)) ** 2
    dp = 4 * a2 * vA + 4 * b2 * vB + 4 * vt * ab2
    sd = math.sqrt(max(float((null + dp).sum()), float(null.sum()))) / n
    return ex, [ex - Z95 * sd, ex + Z95 * sd]


def table(obj, npz=None):
    """Per-L arrays of a prediction object: {L: dict(T, ok, U4, logm2, pc (per-chain dict or None))}."""
    out = {}
    for r in obj['records']:
        d = out.setdefault(int(r['L']), dict(T=[], ok=[], U4=[], logm2=[]))
        d['T'].append(r['T']); d['ok'].append(r['status'] == 'ok')
        d['U4'].append(r.get('U4', np.nan)); d['logm2'].append(r.get('logm2', np.nan))
    for L, d in out.items():
        o = np.argsort(d['T'])
        for k in ('T', 'ok', 'U4', 'logm2'):
            d[k] = np.asarray(d[k])[o]
        d['pc'] = None
        if npz is not None and f'm2_L{L}' in npz:
            assert np.allclose(np.asarray(npz[f'T_L{L}']), d['T'], rtol=1e-9, atol=0), 'npz / json T mismatch'
            d['pc'] = {k: np.asarray(npz[f'{k}_L{L}']) for k in ('m2', 'm4', 'm2h1', 'm2h2')}
    return out


def assert_same_grid(a, b, what):
    """Refuse to compare predictions made at different temperatures."""
    if a.shape != b.shape or not np.allclose(a, b, rtol=1e-9, atol=0):
        raise ValueError(f'temperature grids differ ({what}): {a} vs {b}')


def stationarity(pc):
    """Per-T stationarity diagnostics of per-chain arrays. Returns dict of arrays and ok [nT]."""
    m2, d = pc['m2'], pc['m2h1'] - pc['m2h2']
    C = m2.shape[1]
    mean = m2.mean(1)
    dz = d.mean(1) / np.maximum(d.std(1, ddof=1) / math.sqrt(C), 1e-300)
    drel = d.mean(1) / mean
    st = start_types(C)
    cold, hot = m2[:, st < 2], m2[:, st == 2]
    diff = cold.mean(1) - hot.mean(1)
    se = np.sqrt(cold.var(1, ddof=1) / cold.shape[1] + hot.var(1, ddof=1) / hot.shape[1])
    sz, srel = diff / np.maximum(se, 1e-300), diff / mean
    ok = ~((np.abs(dz) > STAT_Z) & (np.abs(drel) > STAT_REL)) & ~((np.abs(sz) > STAT_Z) & (np.abs(srel) > STAT_REL))
    # zero chain spread makes every z above 0 (0 / 1e-300); a frozen table is never 'stationary-ok'
    frozen = m2.std(1) <= 1e-12 * np.maximum(np.abs(mean), 1e-300)
    ok = ok & ~frozen
    return dict(half_z=dz, half_rel=drel, start_z=sz, start_rel=srel, frozen=frozen, ok=ok)


DEGENERATE_VAR_RATIO = 0.01  # v_pred(U4) < 0.01 v_truth(U4) at any scored T -> degenerate


class Scorer:
    """Scores methods / pairs for one (target, L) against one truth table (deterministic jackknife, no seeds).
    Per-chain predictors (emulators) carry jackknife variances; point predictors (GP-FSS) carry none."""

    def __init__(self, truth_L, n_boot=None, seed=None):  # n_boot / seed are accepted and ignored
        self.t = truth_L
        self.tj = jackknife(truth_L['pc'])
        self.tstat = stationarity(truth_L['pc'])
        self._cache = {}

    def _pred(self, key, p):
        """(estimates (U4, logm2), variances (vU, vM), stationarity or None) of a prediction table."""
        assert_same_grid(p['T'], self.t['T'], key)
        if p['pc'] is None:
            z = np.zeros(len(p['T']))
            return (p['U4'], p['logm2']), (z, z), None
        if key not in self._cache:
            j = jackknife(p['pc'])
            self._cache[key] = (j['est'], j['var'], stationarity(p['pc']))
        return self._cache[key]

    def method(self, key, p, mask=None):
        est, var, st = self._pred(key, p)
        ok = p['ok'] if mask is None else mask
        if st is not None:
            dg = st['frozen'] | (var[0] < DEGENERATE_VAR_RATIO * self.tj['var'][0])
            degenerate = bool(dg[ok].any()) if ok.any() else False
        else:
            degenerate = False  # point predictors carry no estimator noise by construction
        res = dict(coverage=float(p['ok'].mean()), n_requested=len(ok), n_scored=int(ok.sum()), degenerate=degenerate,
                   truth_degenerate=bool(self.tstat['frozen'][ok].any()) if ok.any() else False,
                   truth_stationarity_ok=bool(self.tstat['ok'][ok].all()) if ok.any() else None,
                   method_stationarity_ok=(bool(st['ok'][ok].all()) if ok.any() else None) if st is not None else 'n/a')
        if not ok.any():
            return dict(res, status='no_ok_points')
        for j, obs in enumerate(('U4', 'logm2')):
            d = (est[j] - self.tj['est'][j])[ok]
            v = (var[j] + self.tj['var'][j])[ok]
            ex, ci = excess_ci(d, v)
            res.update({f'D_{obs}': float(np.sqrt(np.mean(d * d))), f'Dnoise_{obs}': float(np.sqrt(np.mean(v))),
                        f'D2ex_{obs}': ex, f'D2ex_{obs}_ci': ci, f'D_debiased_{obs}': float(math.sqrt(max(ex, 0)))})
        res['status'] = 'ok'
        res['stationarity_ok'] = bool(res['truth_stationarity_ok'] and res['method_stationarity_ok'] in (True, 'n/a')
                                      and not res['degenerate'] and not res['truth_degenerate'])
        return res

    def pair(self, ka, pa, kb, pb_):
        """Pairwise comparison on the common ok set of A and B only (no other method enters)."""
        mask = pa['ok'] & pb_['ok']
        need = math.ceil(MIN_COMMON_FRAC * len(mask))
        out = dict(a=ka, b=kb, n_common=int(mask.sum()), n_requested=len(mask),
                   coverage_a=float(pa['ok'].mean()), coverage_b=float(pb_['ok'].mean()))
        if mask.sum() < need:
            return dict(out, status='insufficient_common_support')
        A, B = self.method(ka, pa, mask), self.method(kb, pb_, mask)
        (eA, vA, _), (eB, vB, _) = self._pred(ka, pa), self._pred(kb, pb_)
        out.update(status='ok', A=A, B=B, stationarity_ok=bool(A['stationarity_ok'] and B['stationarity_ok']),
                   degenerate=bool(A['degenerate'] or B['degenerate'] or A['truth_degenerate']))
        for j, obs in enumerate(('U4', 'logm2')):
            t = self.tj['est'][j]
            ex, ci = delta_ci((eA[j] - t)[mask], vA[j][mask], (eB[j] - t)[mask], vB[j][mask], self.tj['var'][j][mask],
                              (eA[j] - eB[j])[mask])
            out[f'delta_D2ex_{obs}'], out[f'delta_D2ex_{obs}_ci'] = ex, ci
        return out


HEADLINE = 'units with status ok and stationarity_ok'


def _split_var(us, key):
    """Seed-level vs realisation-level variability of `key`: mean over seeds of the SD across
    realisations within that seed, and SD across seeds of the per-seed mean over realisations."""
    by = {}
    for u in us:
        if u['score'].get('status') == 'ok' and u['seed'] is not None:
            by.setdefault(u['seed'], []).append(u['score'][key])
    within = [np.std(v, ddof=1) for v in by.values() if len(v) > 1]
    means = [np.mean(v) for v in by.values()]
    return dict(sd_realisation_within_seed=float(np.mean(within)) if within else None,
                sd_seed_of_realisation_means=float(np.std(means, ddof=1)) if len(means) > 1 else None,
                n_seeds=len(by), n_realisations_per_seed=sorted({len(v) for v in by.values()}))


def aggregate(unit_scores):
    """unit_scores: list of dict(method, seed, rep, target, L, fingerprint, path, score). Refuses duplicate units and
    duplicate paths. Per (method, target, L): all-unit and HEADLINE (stationarity-passing) means/SDs, and the
    seed- vs realisation-level split of D2ex_U4."""
    keys, paths = set(), set()
    groups = {}
    for u in unit_scores:
        k = (u['method'], u['seed'], u['rep'], u['target'], u['L'])
        if k in keys:
            raise ValueError(f'duplicate unit {k}')
        if (u['path'], u['L']) in paths:
            raise ValueError(f'same prediction file counted twice: {u["path"]}')
        keys.add(k); paths.add((u['path'], u['L']))
        groups.setdefault((u['method'], u['target'], u['L']), []).append(u)
    out = {}
    for g, us in groups.items():
        fps = {u['fingerprint'] for u in us}
        if len(fps) != 1:
            raise ValueError(f'units of {g} come from different configurations: {fps}')
        sc = [u['score'] for u in us if u['score'].get('status') == 'ok']
        hl = [s for s in sc if s['stationarity_ok']]
        row = dict(n_units=len(us), n_ok=len(sc), n_headline=len(hl),
                   coverage_mean=float(np.mean([u['score']['coverage'] for u in us])),
                   stationarity_ok_all=bool(all(s['stationarity_ok'] for s in sc)) if sc else None)
        for k in ('D2ex_U4', 'D_debiased_U4', 'D_U4', 'D2ex_logm2'):
            for tag, ss in (('', sc), ('headline_', hl)):
                v = np.array([s[k] for s in ss])
                row[f'{tag}{k}_mean'] = float(v.mean()) if len(v) else None
                row[f'{tag}{k}_sd'] = float(v.std(ddof=1)) if len(v) > 1 else None
        row['variability_D2ex_U4'] = _split_var(us, 'D2ex_U4')
        out['|'.join(map(str, g))] = row
    return out


# ---------------------------------------------------------------------- family decision rule (preregistered)
M6_RULES = dict(
    # F rule (trajectories suffice), one of:
    #   'rms_gap'   registered default. Non-inferiority of framesonly to amortised on the RMS-U4 scale with margin
    #               eps_rms: reject the boundary hypothesis sqrt(x_fo) - sqrt(x_am) = eps_rms for EVERY x_am in the
    #               amortised confidence set (profile / intersection-union test, see _f_holds).
    #   'abs_D2ex'  alternative, not used: Delta D2ex_U4 upper bound < eps_U4 (allowed RMS gap sqrt(r^2 + eps) - r
    #               shrinks with amortised's own RMS r)
    #   'relative'  alternative, not used: Delta_hi < kappa * max(D2ex_am, eps_U4)
    # The rule is part of the eval fingerprint.
    f_rule='rms_gap',
    eps_U4=1e-4,        # abs_D2ex margin on D2_excess(U4); = RMS 0.01 only if amortised's own excess is 0
    eps_rms=0.01,       # rms_gap margin on the RMS-U4 scale
    kappa=0.25,         # relative margin
    # absolute amortised-quality precondition: a unit counts for F only if amortised's own RMS U4 error on the
    # common mask is <= amortised_rms_max (otherwise 'close to amortised' is meaningless) and the pair is stationary
    amortised_rms_max=0.05,
    # precondition options (stationarity and the degeneracy rule apply in both):
    #   'oracle_relative'  registered default: amortised D2ex_U4 <= kappa_oracle * D2ex_U4(oracle, same target / L /
    #                      seed) + eps_abs_oracle
    #   'abs'              alternative: amortised RMS U4 (common mask) <= amortised_rms_max
    # in every case the oracle-relative numbers are recorded in the verdict
    precondition='oracle_relative',
    kappa_oracle=2.0,
    eps_abs_oracle=4e-4,
    min_frac=0.8,       # fraction of prespecified units in which each condition must hold
    splits=['interp'],  # holdout splits the decision is made on (extrap is descriptive)
    sizes=None,         # None = every evaluated size at which the pairs exist; a list = REQUIRED sizes
    registered='2026-10-14; F rule 2026-10-15; precondition 2026-10-15; frozen 2026-10-15 before any main-run result')


def rms_gap_test(delta_hi, am_lo, eps_rms):
    """Non-inferiority test of A = framesonly vs B = amortised on the RMS-U4 scale.
    Estimands x_A = mean_T delta_A^2, x_B = mean_T delta_B^2; claim sqrt(x_A) - sqrt(x_B) < eps_rms.
    Boundary hypothesis for a given x_B = s: x_A - x_B = eps^2 + 2 eps sqrt(s) (increasing in s). The pair interval
    gives the 97.5% one-sided upper bound Delta_hi of x_A - x_B; the method interval of B gives the 97.5% one-sided
    lower bound am_lo of x_B (floored at 0: the sqrt is never applied to a noisy estimate near 0, only to a confidence
    bound, so the max(., 0) degenerates the test to Delta_hi < eps^2 instead of passing it). Pass iff the boundary is
    rejected for every s in the confidence set, i.e. at its hardest point s = am_lo:
        Delta_hi < eps^2 + 2 eps sqrt(max(am_lo, 0)).
    Noise of both methods and the shared truth enters through Delta_hi (delta_ci) and am_lo (excess_ci). Nominal
    boundary false-pass target: <= 2.5% (Delta bound alone) and <= 5% crude union bound; Monte Carlo with the actual
    functions (trajectory_rule_check.py; test class M6RuleIndependence): <= 2.3% over gap = eps, amortised RMS
    r in {0, .005, .02, .04}, v in {2e-6, 2e-5}, homogeneous and heterogeneous per-T variance. Power at gap 0 and main
    noise (v 2e-6): 1.00 homogeneous, 0.93-1.00 heterogeneous; at smoke noise (2e-5) and r = 0 only 0.14."""
    return delta_hi < eps_rms ** 2 + 2 * eps_rms * math.sqrt(max(am_lo, 0.))


def _f_holds(p, r):
    lo, hi = p['delta_D2ex_U4_ci']
    am = p.get('D2ex_U4_b')
    if am is None:
        return False
    if r['f_rule'] == 'abs_D2ex':
        return hi < r['eps_U4']
    if r['f_rule'] == 'rms_gap':
        if p.get('D2ex_U4_b_ci') is None:
            raise KeyError('rms_gap needs the amortised D2ex interval on the common mask (D2ex_U4_b_ci)')
        return rms_gap_test(hi, p['D2ex_U4_b_ci'][0], r['eps_rms'])
    if r['f_rule'] == 'relative':
        return hi < r['kappa'] * max(am, r['eps_U4'])
    raise ValueError(r['f_rule'])


def m6_decision(pairs, split_of, rules=None):
    """Preregistered family decision. Units: (target in rules splits, seed, rep) at each size L; context repeats are
    units of the SAME model, not independent models (the denominator is prespecified target x seed x context).
      F (trajectories suffice): rule f_rule (default rms_gap_test) on the pair (framesonly, amortised), AND amortised
        RMS U4 on the common mask <= amortised_rms_max (precondition)
      T (Tref alone insufficient): Delta D2ex_U4(tonly - amortised) interval lower bound > 0
    A unit whose pair is not 'ok', not stationarity_ok or degenerate (a frozen / zero-variance table at
    any scored T, or v_pred < DEGENERATE_VAR_RATIO v_truth) counts as failing that condition (denominator = all
    prespecified units). Verdict:
      'trajectory_inference_supported'  frac(F) >= min_frac AND frac(T) >= min_frac at every prespecified size
      'incomplete'                      a prespecified size (rules['sizes']) has no F or no T units
      'not_supported'                   otherwise (failing sizes listed)."""
    r = dict(M6_RULES, **(rules or {}))
    rows, power, orel = {}, {}, {}
    oracle = {}  # (target, L, seed) -> D2ex_U4 of the oracle, from the amortised-vs-oracle pairs
    for p in pairs:
        if p['a'].startswith('family_amortised_s') and p['b'].startswith('family_oracle_s') and p.get('D2ex_U4_b') is not None:
            oracle[(p['target'], p['L'], p['a'].split('_s')[1].split('_r')[0])] = p['D2ex_U4_b']
    for p in pairs:
        if split_of.get(p['target']) not in r['splits'] or not p['b'].startswith('family_amortised_s'):
            continue
        kind = 'F' if p['a'].startswith('family_amortised_framesonly_') else (
            'T' if p['a'].startswith('family_amortised_tonly_') else None)
        if kind is None or (r['sizes'] is not None and p['L'] not in r['sizes']):
            continue
        good = p['status'] == 'ok' and p.get('stationarity_ok') is True and not p.get('degenerate', False)
        seed = p['b'].split('_s')[1].split('_r')[0]
        o = oracle.get((p['target'], p['L'], seed))
        if kind == 'F' and p['status'] == 'ok':  # diagnostics for every F unit (also failing / degenerate ones)
            if o is not None and p.get('D2ex_U4_b') is not None:
                orel.setdefault(p['L'], []).append(p['D2ex_U4_b'] - o)
            if r['f_rule'] == 'rms_gap' and p.get('D2ex_U4_b_ci') is not None:
                # power diagnostic: half-width of the Delta interval vs the allowance; 'underpowered' if even a Delta
                # point estimate of 0 could not pass
                lo, hi = p['delta_D2ex_U4_ci']
                allow = r['eps_rms'] ** 2 + 2 * r['eps_rms'] * math.sqrt(max(p['D2ex_U4_b_ci'][0], 0.))
                power.setdefault(p['L'], []).append(.5 * (hi - lo) >= allow)
        if good:
            if kind == 'F':
                if r['precondition'] == 'abs':
                    pre = p.get('D_U4_b') is not None and p['D_U4_b'] <= r['amortised_rms_max']
                elif r['precondition'] == 'oracle_relative':
                    pre = o is not None and p.get('D2ex_U4_b') is not None and \
                        p['D2ex_U4_b'] <= r['kappa_oracle'] * max(o, 0.) + r['eps_abs_oracle']
                else:
                    raise ValueError(r['precondition'])
                good = pre and _f_holds(p, r)
            else:
                good = p['delta_D2ex_U4_ci'][0] > 0
        rows.setdefault(p['L'], {}).setdefault(kind, []).append(bool(good))
    per_L, fail, missing = {}, [], []
    required = list(r['sizes']) if r['sizes'] is not None else sorted(rows)
    for L in required:
        d = rows.get(L, {})
        f = {k: (float(np.mean(v)), len(v)) for k, v in d.items()}
        complete = 'F' in f and 'T' in f
        ok = complete and all(f[k][0] >= r['min_frac'] for k in ('F', 'T'))
        per_L[str(L)] = dict(frac_F=f.get('F', (None, 0))[0], n_F=f.get('F', (None, 0))[1],
                             frac_T=f.get('T', (None, 0))[0], n_T=f.get('T', (None, 0))[1], holds=ok, complete=complete,
                             frac_F_underpowered=float(np.mean(power[L])) if power.get(L) else None,
                             amortised_minus_oracle_D2ex_median=float(np.median(orel[L])) if orel.get(L) else None)
        if not complete:
            missing.append(L)
        elif not ok:
            fail.append(L)
    if not required or missing:
        verdict = 'incomplete'
    else:
        verdict = 'trajectory_inference_supported' if not fail else 'not_supported'
    under = [L for L in fail if per_L[str(L)]['frac_F_underpowered'] is not None
             and per_L[str(L)]['frac_F_underpowered'] > 1 - r['min_frac']]
    return dict(rules=r, per_L=per_L, failing_sizes=fail, missing_sizes=missing, verdict=verdict,
                underpowered_failing_sizes=under,
                note='a failing size in underpowered_failing_sizes means F could not have passed in enough units even '
                     'at Delta = 0: read not_supported there as undetermined')
