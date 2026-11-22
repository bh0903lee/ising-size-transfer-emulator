"""Pre-registered error metrics and decision rules of the quench study . Pure functions.
Method codes M1..M5: legend in jobs.py."""
import numpy as np

RIVALS_B1 = ('M3', 'M4')          # verdicts 1 and 2: M1 must beat both, for both targets
REPORT_RIVALS = ('M2', 'M3', 'M4', 'M5')


def err_q1(pred, truth):
    """mean over target times of |log <m^2>_pred - log <m^2>_true|."""
    d = np.abs(np.asarray(pred['logm2']) - np.asarray(truth['logm2']))
    return float(d.mean()) if np.all(np.isfinite(d)) else float('nan')


def err_R(pred, truth):
    d = np.abs(np.asarray(pred['logR']) - np.asarray(truth['logR']))
    return float(d.mean()) if np.all(np.isfinite(d)) else float('nan')


def err_S(pred, truth):
    """mean over target times and shells j = 1 .. L/4 of |log S_pred - log S_true|."""
    d = np.abs(np.asarray(pred['logS']) - np.asarray(truth['logS']))
    return float(d.mean()) if np.all(np.isfinite(d)) else float('nan')


METRICS = {'Q1': {'Em': err_q1}, 'Q2': {'ER': err_R, 'ES': err_S}}


def family_error(per_seed_preds, truth, fn):
    """Mean over the family's members (emulator / M3 seeds) of the member errors; NaN if any member is missing."""
    e = [fn(p, truth) if p is not None else float('nan') for p in per_seed_preds]
    return float(np.mean(e)) if e and np.all(np.isfinite(e)) else float('nan')


def classify(delta, se, n_se):
    """delta = E_rival - E_M1 (> 0: M1 better). M1_better iff delta > n_se * se; M1_worse iff delta < -n_se * se; else tie.
    'missing' if delta or se is not finite or se < 0."""
    if not (np.isfinite(delta) and np.isfinite(se)) or se < 0:
        return 'missing'
    if delta > n_se * se:
        return 'M1_better'
    if delta < -n_se * se:
        return 'M1_worse'
    return 'tie'


def holm_any_worse(comps, alpha):
    """Holm step-down over the comparisons of one verdict, one-sided H0_i: M1 not worse than rival i (z_i = delta_i / se_i).
    Any Holm rejection happens iff the smallest p-value passes the first step, i.e. min_i z_i < -z_{1 - alpha/m}."""
    from scipy.stats import norm
    z = [c['delta'] / c['se'] for c in comps if np.isfinite(c.get('delta', np.nan)) and np.isfinite(c.get('se', np.nan)) and c['se'] > 0]
    if not z:
        return False
    return bool(min(z) < -norm.ppf(1 - alpha / len(comps)))


def verdict(comps, alpha=0.05):
    """comps: list of dict(cls, delta, se) that must all be M1_better.
    INCOMPLETE if any is missing (takes precedence); PASS if all are M1_better (each 2 SE: an intersection-union test, size
    <= 0.023 one-sided); FAIL if Holm (family alpha 0.05, one-sided) finds M1 worse in at least one comparison (|z| above
    2.24 for 4 comparisons, 2.50 for 8); NOT_SHOWN otherwise. A single 2-SE 'M1_worse' class is reported but does not make
    FAIL by itself (false-FAIL probability under equality would be about m x 0.023: 9% for 4, 18% for 8 comparisons)."""
    comps = [c if isinstance(c, dict) else dict(cls=c, delta=np.nan, se=np.nan) for c in comps]
    if not comps or any(c['cls'] == 'missing' for c in comps):
        return 'INCOMPLETE'
    if all(c['cls'] == 'M1_better' for c in comps):
        return 'PASS'
    if holm_any_worse(comps, alpha):
        return 'FAIL'
    return 'NOT_SHOWN'


def pilot_decision(e_m1, e_m2):
    """STOP iff the mean pilot Q1 error of M1 is larger than that of M2 (or cannot be computed); GO otherwise (ties go)."""
    if not (np.isfinite(e_m1) and np.isfinite(e_m2)):
        return 'STOP'
    return 'STOP' if e_m1 > e_m2 else 'GO'
