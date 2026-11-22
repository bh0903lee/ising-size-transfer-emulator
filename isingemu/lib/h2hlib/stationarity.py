"""Stationarity diagnostics for scored cells, shared by the matched comparison (equilibrium cells) and the
temperature-gradient study (profiles).

Each scored (method or truth) cell is classified from chain-bootstrap 95% CIs of drift statistics against PRESPECIFIED
tolerances (cfg 'stationarity'; defaults below), equivalence-style (not "no drift detected"):
  signed statistic with CI [lo, hi] and tolerance tol:  'stationary' if -tol <= lo and hi <= tol;
                                                         'nonstationary' if lo > tol or hi < -tol; else 'undetermined'.
  non-negative statistic (spread):                      'stationary' if hi <= tol; 'nonstationary' if lo > tol; else 'undetermined'.
  A cell is nonstationary if any statistic is; stationary if all are; else undetermined.
Equilibrium cell (one temperature): drift_m2 = (<m2>_2nd half - <m2>_1st half) / <m2>; dU4 = U4(2nd) - U4(1st);
  group spread: theta = between-group variance of the three initial-condition group means of the per-chain
  <m2> minus its Monte-Carlo part (pooled within-group variance / n_g) - an unbiased estimate of the true variance of
  the group expectations; tested in squared units with a delete-one-chain jackknife CI against (tol_group_sd <m2>)^2.
  (A (max - min)/<m2> statistic is not used: it is positive under the null and falsely excludes ~5% of exactly
  stationary cells at n = 24.) Z2-even observables only.
Gradient profile: drift_a = RMS_X(<a>_2nd - <a>_1st) and drift_q likewise; group_spread_a = RMS_X over groups of
  (<a>_group - <a>) (aligned profile: the signed magnetisation is never used for these checks).
POLICY (scorer): truth 'nonstationary' cells are EXCLUDED from scoring and listed; any such cell sets
'extension_required' (rerun with longer burn/record, prespecified factor 2); method 'nonstationary' cells are scored but
flagged (the method's own stationary state is not reached), and counts propagate to score tables and aggregate.
"""
import numpy as np

DEFAULT = dict(tol_m2=.05, tol_U4=.02, tol_group_sd=.06, tol_a=.02, tol_group_a=.03, nb=200)


def _ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) > 1 else (np.nan, np.nan)


def signed_status(ci, tol):
    lo, hi = ci
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'undetermined'
    if -tol <= lo and hi <= tol:
        return 'stationary'
    if lo > tol or hi < -tol:
        return 'nonstationary'
    return 'undetermined'


def pos_status(ci, tol):
    lo, hi = ci
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'undetermined'
    return 'stationary' if hi <= tol else 'nonstationary' if lo > tol else 'undetermined'


def combine(statuses):
    if 'nonstationary' in statuses:
        return 'nonstationary'
    return 'stationary' if all(s == 'stationary' for s in statuses) else 'undetermined'


def _groups(n):
    return [np.arange(k, n, 3) for k in range(3)] if n % 3 == 0 and n >= 6 else None


def eq_cell_stats(m2_h1, m2_h2, m4_h1, m4_h2, m2):
    """Signed point statistics for one temperature from per-chain arrays (chains,) (bootstrap-safe)."""
    a1, a2 = m2_h1.mean(), m2_h2.mean(); b1, b2 = m4_h1.mean(), m4_h2.mean(); M = m2.mean()
    return dict(drift_m2=(a2 - a1) / M, dU4=(1 - b2 / (3 * a2 * a2)) - (1 - b1 / (3 * a1 * a1)))


def _between(x, groups):
    """Unbiased between-group variance of the group expectations: var of group means - pooled within var / n_g."""
    means = np.array([x[g].mean() for g in groups]); n = np.array([len(g) for g in groups], float)
    within = np.sum([((x[g] - x[g].mean()) ** 2).sum() for g in groups]) / (n.sum() - len(groups))
    return float(means.var(ddof=1) - within * np.mean(1 / n))


def group_theta(x):
    """(theta, jackknife SE) of the group-variance statistic for per-chain values x (len % 3 == 0)."""
    g = _groups(len(x))
    if g is None:
        return np.nan, np.nan
    th = _between(x, g); n = len(x); jk = []
    for i in range(n):
        keep = np.r_[0:i, i + 1:n]; xi = x[keep]; lab = (keep % 3)
        jk.append(_between(xi, [np.flatnonzero(lab == k) for k in range(3)]))
    jk = np.array(jk); return th, float(np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2)))


def eq_diagnostics(d, cfg=None, seed=20261018):
    """d: per-chain dict with m2, m2_h1, m2_h2, m4_h1, m4_h2 [nT, chains]. Returns per-T statuses and CIs."""
    c = dict(DEFAULT, **(cfg or {})); rs = np.random.RandomState(seed)
    if 'm2_h1' not in d:
        return dict(available=False, status=['undetermined'] * len(d['m2']), reason='no half-moment arrays stored')
    nT, n = d['m2'].shape; res = []
    for i in range(nT):
        arr = {k: d[k][i] for k in ('m2', 'm2_h1', 'm2_h2', 'm4_h1', 'm4_h2')}
        pt = eq_cell_stats(arr['m2_h1'], arr['m2_h2'], arr['m4_h1'], arr['m4_h2'], arr['m2'])
        bs = []
        for _ in range(c['nb']):
            j = np.concatenate([g[rs.randint(0, len(g), len(g))] for g in _groups(n)]) if _groups(n) else rs.randint(0, n, n)
            bs.append(eq_cell_stats(*(arr[k][j] for k in ('m2_h1', 'm2_h2', 'm4_h1', 'm4_h2', 'm2'))))
        ci = {k: _ci([b[k] for b in bs]) for k in pt}
        st = [signed_status(ci['drift_m2'], c['tol_m2']), signed_status(ci['dU4'], c['tol_U4'])]
        th, se = group_theta(arr['m2'])
        if np.isfinite(th):
            lim = (c['tol_group_sd'] * arr['m2'].mean()) ** 2
            st.append('stationary' if th + 1.96 * se <= lim else 'nonstationary' if th - 1.96 * se > lim else 'undetermined')
            pt['group_sd_rel'] = float(np.sqrt(max(th, 0.)) / arr['m2'].mean()); ci['group_theta'] = (th - 1.96 * se, th + 1.96 * se)
        res.append(dict(point={k: float(v) for k, v in pt.items()}, ci=ci, status=combine(st)))
    return dict(available=True, cells=res, status=[r['status'] for r in res], tolerances=c)


def profile_stats(a_h1, a_h2, q_h1, q_h2, a):
    out = dict(drift_a=float(np.sqrt(np.mean((a_h2.mean(0) - a_h1.mean(0)) ** 2))),
               drift_q=float(np.sqrt(np.mean((q_h2.mean(0) - q_h1.mean(0)) ** 2))))
    g = _groups(a.shape[0]); m = a.mean(0)
    out['group_spread_a'] = float(np.sqrt(np.mean([(a[i].mean(0) - m) ** 2 for i in g]))) if g else np.nan
    return out


def profile_diagnostics(d, cfg=None, seed=20261019):
    """d: dict with a, a_h1, a_h2, q_h1, q_h2 [chains, l] (per-chain time averages)."""
    c = dict(DEFAULT, **(cfg or {})); rs = np.random.RandomState(seed)
    if 'a_h1' not in d:
        return dict(available=False, status='undetermined', reason='no half profiles stored')
    n = d['a'].shape[0]; keys = ('a_h1', 'a_h2', 'q_h1', 'q_h2', 'a')
    pt = profile_stats(*(d[k] for k in keys)); bs = []
    for _ in range(c['nb']):
        j = np.concatenate([g[rs.randint(0, len(g), len(g))] for g in _groups(n)]) if _groups(n) else rs.randint(0, n, n)
        bs.append(profile_stats(*(d[k][j] for k in keys)))
    ci = {k: _ci([b[k] for b in bs]) for k in pt}
    st = [pos_status(ci['drift_a'], c['tol_a']), pos_status(ci['drift_q'], c['tol_a'])]
    if np.isfinite(pt['group_spread_a']):
        st.append(pos_status(ci['group_spread_a'], c['tol_group_a']))
    return dict(available=True, point=pt, ci=ci, status=combine(st), tolerances=c)
