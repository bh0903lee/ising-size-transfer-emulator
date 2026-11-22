"""Precision diagnostics of the Tc-precision study ("tc" = isingemu/reference/diag_tc_precision, tc.py; "main" = the
calibration study, diag_calibration). Existing experiment directories are always read-only.

Bootstrap consumes completed ecurve summaries on CPU. Direct validation is a dry
plan unless BOTH --execute and --device are supplied. Pilot defaults do not
establish convergence. No command overwrites an existing output directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

import isingemu

SIM_PY = isingemu.path('lib/legacy_core/sim.py')
SIZES = (32, 64, 128, 256)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def native(x):
    if isinstance(x, dict):
        return {str(k): native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [native(v) for v in x]
    if isinstance(x, np.generic):
        return native(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_result(output, result):
    """Create a fresh result directory exclusively; never overwrite artifacts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'results.json').open('x') as f:
        json.dump(native(result), f, indent=2, allow_nan=False)


def safe_output(output, data):
    output, data = Path(output).resolve(), Path(data).resolve()
    if output.exists():
        raise FileExistsError(output)
    # New artifacts cannot be placed in any existing experiment's directory.
    protected = [data.parent]
    if any(output == p or p in output.parents for p in protected):
        raise ValueError('Output must be outside original experiment directories')
    return output


def validate_curves(curves):
    if set(curves) != set(SIZES):
        raise ValueError(f'Expected sizes {SIZES}')
    for L, d in curves.items():
        t, m2, m4 = (np.asarray(d[k]) for k in ('T', 'm2c', 'm4c'))
        if (t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all()
                or not (np.diff(t) > 0).all() or len(np.unique(np.round(t, 6))) != len(t)):
            raise ValueError(f'L{L}: temperature grid must be finite and strictly increasing at 1e-6 precision')
        if m2.ndim != 2 or m2.shape != m4.shape or m2.shape[0] != len(t) or m2.shape[1] < 6:
            raise ValueError(f'L{L}: moments need matching [temperature, chain] shape and >=6 chains')
        if not np.isfinite(m2).all() or not np.isfinite(m4).all() or (m2 <= 0).any() or (m4 < 0).any():
            raise ValueError(f'L{L}: invalid moments')


def chain_indices(n, rng):
    """Resample independent chains within the recorded cold+/cold-/hot strata."""
    if n < 6:
        raise ValueError('At least six chains required: each of three initial-state strata needs >=2 chains')
    k = n // 3
    return np.concatenate([rng.integers(a, b, b-a) for a, b in ((0, k), (k, 2*k), (2*k, n))])


def draw_curves(curves, rng):
    """Draw the FULL temperature-by-chain array once per size, before slicing.

    Temperature cells have independent trajectories; indices differ across rows.
    Each row's m2/m4 draw and all adjacent crossings share that exact draw.
    """
    out = {}
    for L, d in curves.items():
        nT, n = d['m2c'].shape
        ix = np.stack([chain_indices(n, rng) for _ in range(nT)])
        out[L] = dict(T=d['T'], **{k: np.take_along_axis(d[k], ix, axis=1) for k in ('m2c', 'm4c')})
    return out


def binder(m2, m4):
    return 1 - np.mean(m4, axis=-1) / (3 * np.mean(m2, axis=-1)**2)


def strict_crossing(T, Ua, Ub):
    """Main-style local quadratic crossing with explicit root validity checks.

    No nearest-centre root selection, boundary extrapolation or silent linear
    fallback. Multiple sign changes/touching zeros are ambiguous and withheld.
    """
    t = np.asarray(T, float)
    d = np.asarray(Ua, float) - np.asarray(Ub, float)
    res = dict(value=None, status='missing', common_temperatures=len(t), sign_changes=0, fit_roots=0)
    if len(t) < 3:
        res['status'] = 'insufficient_overlap'
        return res
    if not np.isfinite(d).all():
        res['status'] = 'nonfinite'
        return res
    # Numerical zeros from an exactly linear synthetic curve are treated equally.
    z = np.isclose(d, 0, atol=1e-13, rtol=0)
    changes = [(i, d[i] < d[i+1]) for i in range(len(d)-1) if not z[i] and not z[i+1] and d[i]*d[i+1] < 0]
    for j in np.flatnonzero(z):
        if j == 0 or j == len(d)-1:
            res['status'] = 'boundary_root'
            return res
        if z[j-1] or z[j+1] or d[j-1]*d[j+1] >= 0:
            res['status'] = 'ambiguous'
            return res
        changes.append((j-1, d[j-1] < d[j+1]))
    res['sign_changes'] = len(changes)
    if len(changes) != 1:
        res['status'] = 'ambiguous' if changes else 'missing'
        return res
    i, increasing = changes[0]
    if not increasing:
        res['status'] = 'wrong_direction'
        return res
    lo, hi = max(i-2, 0), min(i+4, len(t))
    centre = float((t[i]+t[i+1])/2)
    coef = np.polyfit(t[lo:hi]-centre, d[lo:hi], 2)
    roots = np.roots(coef)
    roots = roots[np.isreal(roots)].real + centre
    roots = roots[(roots >= t[lo]) & (roots <= t[hi-1])]
    res['fit_roots'] = len(roots)
    if len(roots) != 1:
        res['status'] = 'ambiguous' if len(roots) > 1 else 'fit_missing'
        return res
    res.update(value=float(roots[0]), status='ok', fit_window=[float(t[lo]), float(t[hi-1])])
    return res


def tc_crossing(T, Ua, Ub):
    """Verbatim legacy_core/calib.py:crossing (used by tc.py job_ecal), plus diagnostics.

    Increasing sign change d[i]<0<=d[i+1] nearest the grid centre, local quadratic
    fit on [i-2, i+4), real root in the window nearest the cell midpoint, else
    linear interpolation in the cell. Decreasing sign changes are ignored.
    """
    T = np.asarray(T, float); d = np.asarray(Ua) - np.asarray(Ub)
    res = dict(value=None, status='missing', common_temperatures=len(T), sign_changes=0, fit_roots=0)
    if len(T) < 2:
        res['status'] = 'insufficient_overlap'
        return res
    sc = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
    res['sign_changes'] = int(len(sc))
    if not len(sc):
        return res
    i = int(sc[np.argmin(abs(sc - len(d) / 2))])
    lo, hi = max(i - 2, 0), min(i + 4, len(d))
    r = np.roots(np.polyfit(T[lo:hi], d[lo:hi], 2)); r = r[np.isreal(r)].real
    r = r[(r >= T[lo]) & (r <= T[hi - 1])]
    res['fit_roots'] = int(len(r)); res['fit_window'] = [float(T[lo]), float(T[hi - 1])]
    multi = '_nearest_of_multiple' if len(sc) > 1 else ''
    if len(r):
        res.update(value=float(r[np.argmin(abs(r - .5 * (T[i] + T[i + 1])))]), status='ok' + multi)
    else:
        res.update(value=float(T[i] - d[i] * (T[i + 1] - T[i]) / (d[i + 1] - d[i])), status='linear_fallback' + multi)
    if not np.isfinite(res['value']):
        res.update(value=None, status='nonfinite')
    return res


def tc_extrapolate(cr):
    """Verbatim calib.extrapolate_crossings: non-finite crossings are dropped first."""
    c = [x for x in cr if x is not None and np.isfinite(x)]
    if len(c) < 3:
        return (c[-1], 'tc_fewer_than_three_finite_last_finite') if c else (None, 'tc_no_finite_crossing')
    d12, d23 = c[-3] - c[-2], c[-2] - c[-1]
    if d23 != 0 and d12 * d23 > 0 and abs(d12) > 1.5 * abs(d23):
        corr = d23 / (d12 / d23 - 1)
        corr = np.sign(corr) * min(abs(corr), abs(d23))
        return float(c[-1] - corr), 'capped_geometric_extrapolation'
    return float(c[-1]), 'largest_crossing_no_extrapolation_by_registered_rule'


ROOT_RULES = ('tc', 'strict')


def strict_extrapolate(cr):
    if not all(x is not None for x in cr):
        return None, 'withheld_missing_or_ambiguous_crossing'
    d12, d23 = cr[0]-cr[1], cr[1]-cr[2]
    if d23 != 0 and d12*d23 > 0 and abs(d12) > 1.5*abs(d23):
        corr = d23 / (d12/d23 - 1)
        corr = np.sign(corr)*min(abs(corr), abs(d23))
        return cr[-1]-float(corr), 'capped_geometric_extrapolation'
    return cr[-1], 'largest_crossing_no_extrapolation_by_registered_rule'


def pair_curves(curves, a, b):
    A, B = curves[a], curves[b]
    t, ia, ib = np.intersect1d(np.round(A['T'], 6), np.round(B['T'], 6), return_indices=True)
    return t, binder(A['m2c'][ia], A['m4c'][ia]), binder(B['m2c'][ib], B['m4c'][ib])


def crossing_estimates(curves, root_rule='tc', pair_source=None):
    """Adjacent crossings and the estimators E128 / E256 (64-128 and 128-256 crossings) and Eext (their extrapolation).

    root_rule='tc' reproduces tc.py job_ecal exactly; 'strict' is the
    sensitivity rule (one sign change of either direction, one fitted root).
    pair_source(a, b) may supply per-crossing curve dicts (split resampling).
    """
    if root_rule not in ROOT_RULES:
        raise ValueError(f'root_rule must be one of {ROOT_RULES}')
    cross = tc_crossing if root_rule == 'tc' else strict_crossing
    diag = []
    for a, b in zip(SIZES[:-1], SIZES[1:]):
        src = curves if pair_source is None else pair_source(a, b)
        r = cross(*pair_curves(src, a, b))
        r['pair'] = [a, b]
        diag.append(r)
    cr = [x['value'] for x in diag]
    ext, rule = (tc_extrapolate if root_rule == 'tc' else strict_extrapolate)(cr)
    est = dict(E128=cr[1], E256=cr[2], Eext=ext)
    return dict(root_rule=root_rule, crossings=cr, crossing_diagnostics=diag, estimators=est, extrapolation_rule=rule)


def draw_split(curves, rng):
    """tc.py boot_pick semantics: every curve participating in a crossing is
    resampled afresh for that crossing (cache keys ('a',L)/('b',L)), so a size
    shared by two adjacent crossings is resampled independently for each."""
    def source(a, b):
        return draw_curves({a: curves[a], b: curves[b]}, rng)
    return source


def stream_seed(base, emulator_seed, scheme):
    labels = (int(base), 'audit_e1a_bootstrap', None if emulator_seed is None else int(emulator_seed), scheme)
    return int.from_bytes(hashlib.sha256(repr(labels).encode()).digest()[:8], 'little') % (2**62), repr(labels)


COLUMNS = ['crossing_32_64', 'crossing_64_128', 'crossing_128_256', 'E128', 'E256', 'Eext', 'drift_12', 'drift_23']


def draw_row(d):
    c = [np.nan if v is None else v for v in d['crossings']]
    e = [np.nan if d['estimators'][k] is None else d['estimators'][k] for k in ('E128', 'E256', 'Eext')]
    return c + e + [c[0]-c[1], c[1]-c[2]]


def column_stats(arr, n_total):
    stat = {}
    for j, key in enumerate(COLUMNS):
        vals = arr[np.isfinite(arr[:, j]), j]
        stat[key] = dict(valid=int(len(vals)), invalid_rate=1-len(vals)/n_total,
                         sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                         ci95=np.quantile(vals, [.025, .975]).tolist() if len(vals) else None,
                         median=float(np.median(vals)) if len(vals) else None)
    return stat


def scheme_summary(draws, n):
    """Statistics of the first n draws of one resampling scheme."""
    draws = draws[:n]
    arr = np.array([draw_row(d) for d in draws], float)
    valid = np.isfinite(arr[:, :6]).all(axis=1)
    cr = arr[valid][:, :3]
    with np.errstate(invalid='ignore', divide='ignore'):  # zero-variance crossing -> null entries
        corr = np.corrcoef(cr, rowvar=False) if valid.sum() > 2 else None
    counts = [dict(Counter(d['crossing_diagnostics'][j]['status'] for d in draws)) for j in range(3)]
    return dict(replicates=n, statistics=column_stats(arr, n), joint_valid_replicates=int(valid.sum()),
                covariance=np.cov(arr[valid][:, :6], rowvar=False, ddof=1) if valid.sum() > 1 else None,
                crossing_correlation=corr, crossing_status_counts=counts,
                eext_invalid=int(n - np.isfinite(arr[:, 5]).sum()),
                extrapolation_rule_counts=dict(Counter(d['extrapolation_rule'] for d in draws)),
                draws=arr)


def parse_ladder(text):
    if text in (None, ''):
        return []
    ladder = sorted({int(x) for x in str(text).split(',')})
    if any(n < 2 for n in ladder):
        raise ValueError('Ladder sizes must be >=2')
    return ladder


def bootstrap_curves(curves, replicates=200, rng_seed=20261008, root_rule='tc', emulator_seed=None, ladder=(), split=True):
    """Joint (covariance-preserving) and tc-style split bootstrap of the crossings in one run.

    Joint: one draw of the FULL temperature-by-chain array per size, shared by all
    adjacent crossings. Split: tc.py's per-crossing independent resampling. Both
    use the same root rule, so their difference isolates the shared-curve covariance.
    """
    validate_curves(curves)
    if replicates < 2:
        raise ValueError('At least two bootstrap replicates required')
    if root_rule not in ROOT_RULES:
        raise ValueError(f'root_rule must be one of {ROOT_RULES}')
    ladder = sorted(set(int(n) for n in ladder))
    if any(n < 2 for n in ladder):
        raise ValueError('Ladder sizes must be >=2')
    total = max([replicates] + ladder)
    point = crossing_estimates(curves, root_rule)
    seeds = {s: stream_seed(rng_seed, emulator_seed, s) for s in ('joint', 'split')}
    rj = np.random.default_rng(seeds['joint'][0])
    joint = [crossing_estimates(draw_curves(curves, rj), root_rule) for _ in range(total)]
    schemes = {'joint': joint}
    if split:
        rs = np.random.default_rng(seeds['split'][0])
        schemes['split'] = [crossing_estimates(curves, root_rule, draw_split(curves, rs)) for _ in range(total)]
    summ = {k: scheme_summary(v, replicates) for k, v in schemes.items()}
    pvals = draw_row(point)
    comparison = {}
    for j, key in enumerate(COLUMNS):
        sj = summ['joint']['statistics'][key]['sd']
        ss = summ['split']['statistics'][key]['sd'] if split else None
        comparison[key] = dict(point=None if not np.isfinite(pvals[j]) else float(pvals[j]), sd_joint=sj, sd_split_tc_style=ss,
                               ratio_joint_over_split=(sj/ss) if (sj is not None and ss) else None)
    lad = {}
    for n in ladder:
        lad[str(n)] = {}
        for k, v in schemes.items():
            s = scheme_summary(v, n)
            lad[str(n)][k] = dict(valid=s['joint_valid_replicates'],
                                  **{c: dict(sd=s['statistics'][c]['sd'], ci95=s['statistics'][c]['ci95'])
                                     for c in ('crossing_32_64', 'crossing_64_128', 'crossing_128_256', 'Eext')})
    J = summ['joint']
    return native(dict(
        mode='bootstrap', root_rule=root_rule, point=point, replicates=replicates, columns=COLUMNS,
        rng=dict(base_seed=rng_seed, emulator_seed=emulator_seed, total_draws_per_scheme=total,
                 streams={k: dict(seed=v[0], labels=v[1]) for k, v in seeds.items()},
                 derivation='sha256(repr((base, "audit_e1a_bootstrap", emulator_seed, scheme)))[:8] little-endian mod 2**62'),
        comparison=comparison, joint=J, split=summ.get('split'),
        # Top-level aliases of the joint-scheme results.
        statistics=J['statistics'], joint_valid_replicates=J['joint_valid_replicates'], joint_covariance=J['covariance'],
        invalid_rates={k: J['statistics'][k]['invalid_rate'] for k in COLUMNS},
        crossing_status_counts=J['crossing_status_counts'], draws=dict(crossings=J['draws'][:, :3], estimators=J['draws'][:, 3:6]),
        ladder=dict(sizes=ladder, design='nested prefixes of one draw sequence per scheme; main statistics use the first `replicates` draws',
                    results=lad) if ladder else None,
        limitations=['Conditional on stored chains and fixed temperature grids; no finite-size or fit-window systematic uncertainty.',
                     'Statistics of a column use the draws where that column is finite; covariance/correlation use draws with all crossings and estimators finite. Validity counts are reported, never silently dropped.',
                     'Split scheme reproduces tc.py boot_pick semantics (independent resample of a shared size per crossing) in distribution, not its exact RNG stream.',
                     'root_rule=tc reproduces tc.py/calib.crossing exactly, including nearest-centre choice among multiple sign changes and silent linear fallback; strict is a sensitivity rule.']))


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def moment_pair(m2, m4):
    return np.array([float(binder(m2, m4)), float(np.mean(m2))])


def validate_prediction_curve(pc):
    t = np.asarray(pc['T'], float)
    m2, m4 = np.asarray(pc['m2c'], float), np.asarray(pc['m4c'], float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError('Prediction temperature grid must be finite and increasing')
    if m2.ndim != 2 or m2.shape != m4.shape or m2.shape[0] != len(t) or m2.shape[1] < 6:
        raise ValueError('Prediction moments need matching [temperature, chain] shapes and >=6 chains')
    if not np.isfinite(m2).all() or not np.isfinite(m4).all() or (m2 <= 0).any() or (m4 < 0).any():
        raise ValueError('Prediction curve contains invalid moments')
    return t, m2, m4


def outside_grid(pc, tin):
    t = np.asarray(pc['T'], float)
    return bool(not np.isfinite(tin) or tin < t[0] or tin > t[-1])


def interpolate_pair(pc, tin):
    t, m2, m4 = validate_prediction_curve(pc)
    if outside_grid(pc, tin):
        raise ValueError('Frozen input temperature outside completed prediction grid')
    return np.array([np.interp(tin, t, binder(m2, m4)),
                     np.exp(np.interp(tin, t, np.log(m2.mean(axis=1))))])


def compare_prediction(m, pc, tin, amplitude=1., replicates=200, rng_seed=0, rhat_max=1.1, ess_min=100):
    """Independent, stratified whole-chain bootstrap of direct and grid noise.

    Conditional on frozen T_in/amplitude. All time samples of a selected direct
    chain remain together. Calibration uncertainty and interpolation bias are
    intentionally not folded into the Monte Carlo CI being used to measure them.
    """
    m = np.asarray(m, float)
    if m.ndim != 2 or m.shape[1] < 6 or not np.isfinite(m).all():
        raise ValueError('Expected finite raw [time, chain] magnetization with >=6 chains')
    if replicates < 2 or not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError('Invalid replicates/amplitude')
    d2, d4 = (m*m).mean(0), (m**4).mean(0)
    direct, interp = moment_pair(d2, d4), interpolate_pair(pc, tin)
    rng = np.random.default_rng(rng_seed)
    db, pb = [], []
    for _ in range(replicates):
        ix = chain_indices(len(d2), rng)
        db.append(moment_pair(d2[ix], d4[ix]))
        ixp = np.stack([chain_indices(pc['m2c'].shape[1], rng) for _ in pc['T']])
        dp = {k: np.take_along_axis(pc[k], ixp, axis=1) for k in ('m2c', 'm4c')}
        dp['T'] = pc['T']
        pb.append(interpolate_pair(dp, tin))
    db, pb = np.array(db), np.array(pb)
    for a in (direct, interp, db, pb):
        a[..., 1] *= amplitude
    def with_logm2(a):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.concatenate([a, np.log(a[..., 1:2])], axis=-1)
    direct, interp, db, pb = map(with_logm2, (direct, interp, db, pb))
    stats = {}
    for prefix, samples in (('direct', db), ('interpolated', pb), ('difference', db-pb)):
        for j, key in enumerate(('U4', 'm2', 'logm2')):
            vals = samples[:, j]
            finite = bool(np.isfinite(vals).all())
            stats[f'{prefix}_{key}'] = dict(sd=float(np.std(vals, ddof=1)) if finite else None,
                                            ci95=np.quantile(vals, [.025, .975]).tolist() if finite else [None, None],
                                            status='RESOLVED' if finite else 'UNRESOLVED')
    t = pc['T']; j = int(np.searchsorted(t, tin)); a, b = max(j-1, 0), min(j, len(t)-1)
    ok = bool(all(pc['rhat_m2'][i] < rhat_max and pc['ess_m2'][i] >= ess_min for i in (a, b)))
    fmt = lambda x: native(dict(zip(('U4', 'm2', 'logm2'), map(float, x))))
    return dict(direct=fmt(direct), interpolated=fmt(interp), difference=fmt(direct-interp),
                relative_m2_difference=float(direct[1]/interp[1]-1), uncertainty=stats,
                prediction_mixing_passed=ok, bracketing_indices=[a, b], bootstrap_replicates=replicates,
                limitations=['Monte Carlo intervals conditional on frozen calibration; no claim of convergence or interpolation equivalence from a CI containing zero.',
                             'Whole chains are resampled within initial-state strata; burn-in bias is not removed by this bootstrap.'])


def equivalence(uncertainty, direct_ok, prediction_ok, margin_u4=.005, margin_logm2=.02):
    """Prospective equivalence criterion, distinct from the preregistered rules of the main and tc studies.

    Both two-sided 95% difference CIs must lie entirely inside the specified
    practical margins. A zero-containing but wide CI does not pass.
    """
    margins = {'U4': margin_u4, 'logm2': margin_logm2}
    if not all(np.isfinite(v) and v > 0 for v in margins.values()):
        raise ValueError('Finite positive equivalence margins required')
    met = {}; finite = True
    for key, margin in margins.items():
        ci = uncertainty.get(f'difference_{key}', {}).get('ci95')
        ok = bool(ci is not None and len(ci) == 2 and all(x is not None and np.isfinite(x) for x in ci))
        finite = finite and ok
        met[key] = bool(ok and -margin <= ci[0] <= ci[1] <= margin)
    resolved = bool(finite and direct_ok and prediction_ok)
    passed = bool(resolved and all(met.values()))
    return dict(passed=passed, status='UNRESOLVED' if not resolved else ('EQUIVALENT_WITHIN_MARGINS' if passed else 'EQUIVALENCE_NOT_ESTABLISHED'),
                margins=margins, ci_level=.95, interval_within_margin=met,
                direct_mixing_passed=bool(direct_ok), prediction_mixing_passed=bool(prediction_ok),
                criterion='Prospective audit G1 criterion; does not alter original main/tc preregistered decisions.')


def direct_mixing(m, summary, rhat_max=1.1, ess_min=100., rank_rhat_max=1.01):
    """Require original m2 diagnostics plus rank/folded split Rhat of m and m2."""
    from .metrics import rank_rhat
    vals = {'rank_folded_rhat_m': rank_rhat(m), 'rank_folded_rhat_m2': rank_rhat(np.asarray(m)**2)}
    finite = all(np.isfinite(v) for v in vals.values())
    old_ok = bool(np.isfinite(summary['rhat_m2']) and np.isfinite(summary['ess_m2'])
                  and summary['rhat_m2'] < rhat_max and summary['ess_m2'] >= ess_min)
    passed = bool(finite and old_ok and all(v < rank_rhat_max for v in vals.values()))
    return dict(**{k: float(v) if np.isfinite(v) else None for k, v in vals.items()},
                rank_rhat_max=rank_rhat_max, passed=passed, status='RESOLVED' if passed else 'UNRESOLVED',
                note='Prediction-curve raw time series are unavailable; its gate uses stored m2 Rhat/ESS only. Modern rank diagnostics apply to new direct trajectories.')


def production_check(cfg, args):
    """Compare requested lengths (physical sweeps) with tc's production len_pred for this L."""
    ref = cfg.get('len_pred', {}).get(str(args.size))
    requested = dict(burn=args.burn, nrec=args.samples, stride=args.stride)
    if ref is None:
        return dict(reference=None, requested=requested, below=['no_production_reference_for_size'],
                    run_class='pilot', production_chains=None)
    f = cfg.get('scale', 1.0)  # identical to legacy_core jobs.lens
    ref = {k: (max(int(v * f), 8) if k in ('burn', 'nrec') else v) for k, v in ref.items()}
    below = [k for k in ('burn', 'nrec', 'stride') if requested[k] < ref[k]]
    return dict(reference=ref, requested=requested, below=below, run_class='pilot' if below else 'production',
                production_chains=cfg.get('epred_chains', {}).get(str(args.size)),
                note='Chains are not gated; production length is not evidence of mixing.')


def direct_plan(args):
    if args.chains < 6:
        raise ValueError('Direct validation needs >=6 chains, with >=2 per initial-state stratum')
    data = Path(args.data).resolve()
    cfg_path = Path(args.config).resolve() if args.config else data.parent/'state/config_frozen.json'
    cfg = json.loads(cfg_path.read_text())
    sim_id = f'emu{args.seed}'
    cal_path = data/f'cal_{sim_id}_{args.target}.json'
    cal = json.loads(cal_path.read_text())
    if cal['sim'] != sim_id or cal['target'] != args.target:
        raise ValueError('Calibration identity mismatch')
    lock = data.parent/'state'/f'cal_{sim_id}_{args.target}.done'
    if not lock.exists() or json.loads(lock.read_text()).get('lock_sha256') != sha256(cal_path):
        raise ValueError('Calibration is not locked or its digest changed')
    pc_path = data/f'epred_{sim_id}_L{args.size}.npz'
    if not pc_path.exists():
        ckpt = pc_path.with_suffix('.ckpt')
        raise ValueError(f'Completed prediction curve required; running checkpoint is not evaluation data: {ckpt}')
    pc = load_npz(pc_path)
    meta_path = pc_path.with_suffix('.json')
    meta = json.loads(meta_path.read_text())
    if int(meta['seed']) != args.seed or int(meta['L']) != args.size:
        raise ValueError('Prediction curve identity mismatch')
    if not np.array_equal(np.asarray(meta['T']), pc['T']):
        raise ValueError('Prediction JSON and NPZ temperature grids disagree')
    old = args.seed in cfg['seeds_old']
    if not old and args.seed not in cfg['seeds_new']:
        raise ValueError('Seed absent from frozen configuration')
    weights = (Path(cfg['main_data']) if old else data)/f'train_s{args.seed}.pt'
    weights = weights.resolve()
    validate_prediction_curve(pc)
    prod = production_check(cfg, args)
    paths = [Path(__file__).resolve(), Path(__file__).with_name('metrics.py'), SIM_PY, cfg_path, cal_path, lock, pc_path, meta_path, weights]
    hashes = {str(p): sha256(p) for p in paths}
    variants = args.variants.split(',')
    offsets = [float(x) for x in args.x.split(',')]
    cases = []
    for variant in variants:
        d = cal['variants'][variant]
        for x in offsets:
            target_t = float(cal['Tref'])*(1+x)
            ids = np.flatnonzero(np.isclose(np.asarray(cal['T']), target_t, rtol=0, atol=1e-8))
            if len(ids) != 1:
                raise ValueError(f'x={x} is not uniquely present in frozen calibration')
            tin = float(d['T_in'][int(ids[0])])
            amplitude = float(d['amp'])
            labels = (args.rng_seed, 'audit_g1_direct', args.seed, args.target, args.size, variant, x)
            seed = int.from_bytes(hashlib.sha256(repr(labels).encode()).digest()[:8], 'little') % (2**62)
            case = dict(variant=variant, x=x, target_T=target_t, T_in=tin, amplitude=amplitude, independent_rng_seed=seed, status='PLANNED')
            if outside_grid(pc, tin):
                # tc.analyse abstains (reason outside_grid); never extrapolate, never drop the case.
                case.update(status='ABSTAIN', reason='T_in_outside_prediction_grid',
                            prediction_grid=[float(pc['T'][0]), float(pc['T'][-1])])
            cases.append(case)
    return dict(mode='execute' if args.execute else 'dry_plan', cases=cases, source_sha256=hashes,
                n_planned=sum(c['status'] == 'PLANNED' for c in cases), n_abstain=sum(c['status'] == 'ABSTAIN' for c in cases),
                run_class=prod['run_class'], production_lengths=prod, pilot=bool(args.pilot),
                model_checkpoint=str(weights), prediction_curve=str(pc_path), frozen_config=str(cfg_path),
                size=args.size, device=args.device, burn_sweeps=args.burn, samples=args.samples,
                stride_sweeps=args.stride, chains=args.chains, output=str(args.output),
                pilot_defaults_warning='Defaults are a wiring/precision pilot, not the registered long-run convergence budget. CPU LUT construction may still be expensive.',
                mixing_thresholds=cfg['mixing'], bootstrap_replicates=args.replicates,
                audit_equivalence_margins=dict(U4=args.margin_u4, logm2=args.margin_logm2), rank_rhat_max=args.rank_rhat_max,
                criterion='Prospective audit G1 criterion, not an amendment to old experiment gates.',
                execution_authorized=args.execute)


def load_main_sim(device):
    """Load the legacy_core simulator read-only; caller must authorize any rollout."""
    # Write no bytecode next to the imported sources even if a caller omitted -B.
    sys.dont_write_bytecode = True
    path = SIM_PY
    spec = importlib.util.spec_from_file_location('audit_precision_main_sim', path)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    S.DEV = device
    return S


def execute_direct(args, plan):
    """Use the legacy_core sim.Table/EmuSim API; never resume checkpoints of the original runs."""
    # torch is imported only after an explicit execution request and device.
    sys.dont_write_bytecode = True
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(1)
    if args.device != 'cpu':
        if not torch.cuda.is_available():
            raise ValueError('Explicit CUDA device unavailable; no automatic fallback')
        torch.cuda.set_device(torch.device(args.device))
    if plan['run_class'] != 'production' and not args.pilot:
        raise ValueError(f"Run lengths below tc production len_pred ({plan['production_lengths']['below']}); pass --pilot explicitly")
    S = load_main_sim(args.device)
    if args.burn % S.TAU or args.stride % S.TAU:
        raise ValueError('Burn and stride must be exact multiples of the emulator two-sweep step')
    # Recheck all frozen sources after planning, before loading model weights.
    for path, expected in plan['source_sha256'].items():
        if sha256(path) != expected:
            raise ValueError(f'Source changed after planning: {path}')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    with (output/'plan.json').open('x') as f:
        json.dump(native(plan), f, indent=2, allow_nan=False)
    pc = load_npz(plan['prediction_curve'])
    net = S.Emu().to(args.device)
    net.load_state_dict(torch.load(plan['model_checkpoint'], map_location=args.device, weights_only=True))
    net.eval()
    rows = []; t0 = time.monotonic()
    for j, case in enumerate(plan['cases']):
        if case.get('status') == 'ABSTAIN':
            row = dict(**case, resolved=False, equivalence=dict(passed=False, status='ABSTAIN', reason=case['reason']))
            rows.append(row)
            with (output/f'comparison_{j:03d}.json').open('x') as f:
                json.dump(native(row), f, indent=2, allow_nan=False)
            continue
        table = S.Table(net, [case['T_in']])
        gen = torch.Generator(device=args.device)
        gen.manual_seed(case['independent_rng_seed'])
        sim = S.EmuSim(table, args.size//2, np.zeros(args.chains, dtype=np.int64), gen)
        m = S.run_chains(sim, args.chains, args.burn//S.TAU, args.samples, args.stride//S.TAU,
                         ckpt=str(output/f'direct_{j:03d}.ckpt'), group=args.chains)
        raw_path = output/f'raw_direct_{j:03d}.npz'
        np.savez_compressed(raw_path, m=m, T_in=case['T_in'], target_T=case['target_T'],
                            stride_sweeps=args.stride, burn_sweeps=args.burn,
                            rng_seed=case['independent_rng_seed'], amplitude=case['amplitude'])
        summ = S.summarize(m)
        mx = plan['mixing_thresholds']
        comp = compare_prediction(m, pc, case['T_in'], case['amplitude'], args.replicates,
                                  case['independent_rng_seed'], mx['rhat_max'], mx['ess_min'])
        diag = {k: native(summ[k]) for k in ('rhat_m2', 'ess_m2', 'tau_m2', 'tau_m2_closed', 'tau_m', 'tau_m_closed')}
        modern = direct_mixing(m, summ, mx['rhat_max'], mx['ess_min'], args.rank_rhat_max)
        direct_ok = modern['passed']
        eq = equivalence(comp['uncertainty'], direct_ok, comp['prediction_mixing_passed'], args.margin_u4, args.margin_logm2)
        row = dict(**case, **comp, direct_diagnostics=diag, direct_mixing_passed=direct_ok,
                   rank_diagnostics=modern, equivalence=eq,
                   resolved=direct_ok and comp['prediction_mixing_passed'], raw_file=raw_path.name, raw_sha256=sha256(raw_path))
        rows.append(row)
        with (output/f'comparison_{j:03d}.json').open('x') as f:
            json.dump(native(row), f, indent=2, allow_nan=False)
        del sim, table
    pilot = bool(args.pilot or plan['run_class'] != 'production')
    source_changes = [p for p, expected in plan['source_sha256'].items() if sha256(p) != expected]
    result = dict(plan=plan, rows=rows, runtime_seconds=time.monotonic()-t0, torch_version=torch.__version__,
                  numpy_version=np.__version__, source_changes_during_execution=source_changes,
                  status='SOURCE_CHANGED' if source_changes else ('COMPLETED_PILOT' if pilot else 'COMPLETED_PROSPECTIVE_AUDIT'),
                  run_class='pilot' if pilot else 'production', pilot=pilot,
                  n_abstain=sum(r.get('status') == 'ABSTAIN' for r in rows),
                  all_cases_equivalent=bool(not source_changes and rows and all(r['equivalence']['passed'] for r in rows)),
                  note='Equivalence is the prospective audit G1 criterion. It does not change old preregistration. Pilot defaults do not establish convergence.')
    with (output/'results.json').open('x') as f:
        json.dump(native(result), f, indent=2, allow_nan=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('bootstrap', help='CPU bootstrap of completed ecurve chain moments')
    d = sub.add_parser('direct', help='Plan, or explicitly execute, fixed-calibration interpolation checks')
    for p in (b, d):
        p.add_argument('--data', required=True, type=Path)
        p.add_argument('--seed', required=True, type=int)
        p.add_argument('--replicates', type=int, default=200)
        p.add_argument('--rng-seed', type=int, default=20261008)
        p.add_argument('--output', required=True, type=Path)
    d.add_argument('--config', type=Path)
    d.add_argument('--target', required=True)
    d.add_argument('--size', type=int, required=True)
    d.add_argument('--variants', default='v1,v2')
    d.add_argument('--x', default='0', help='Comma-separated frozen evaluation offsets')
    d.add_argument('--burn', type=int, default=2048, help='Physical sweeps; pilot default')
    d.add_argument('--samples', type=int, default=512)
    d.add_argument('--stride', type=int, default=20, help='Physical sweeps between records')
    d.add_argument('--chains', type=int, default=24)
    d.add_argument('--margin-u4', type=float, default=.005, help='Prospective audit U4 equivalence margin')
    d.add_argument('--margin-logm2', type=float, default=.02, help='Prospective audit log(m2) equivalence margin')
    d.add_argument('--rank-rhat-max', type=float, default=1.01, help='Prospective audit rank/folded Rhat threshold for direct m and m2')
    d.add_argument('--execute', action='store_true')
    d.add_argument('--pilot', action='store_true', help='Allow --execute below tc production len_pred; output is marked pilot')
    b.add_argument('--root-rule', choices=ROOT_RULES, default='tc', help='tc: exact tc.py/calib.crossing rule; strict: audit sensitivity rule')
    b.add_argument('--replicates-ladder', default='', help='e.g. 500,2000,8000: SD/quantile stability on nested prefixes')
    d.add_argument('--device', help='Required with --execute: cpu or cuda:N (explicit ordinal)')
    args = parser.parse_args(argv)
    if args.replicates < 2:
        raise ValueError('--replicates must be at least 2')
    if args.command == 'direct':
        if args.execute and not args.device:
            raise ValueError('--execute requires an explicit --device cpu or cuda:N')
        if args.device is not None and not re.fullmatch(r'cpu|cuda:[0-9]+', args.device):
            raise ValueError('Device must be cpu or cuda:N')
        if args.size < 4 or args.size % 2 or args.chains < 6 or args.samples < 8 or args.burn < 0 or args.stride < 2:
            raise ValueError('Invalid size/chains/run lengths')
        if args.burn % 2 or args.stride % 2:
            raise ValueError('Burn and stride must be multiples of two physical sweeps')
        if not all(np.isfinite(v) and v > 0 for v in (args.margin_u4, args.margin_logm2)) or not np.isfinite(args.rank_rhat_max) or args.rank_rhat_max <= 1:
            raise ValueError('Margins must be finite positive; rank Rhat threshold must exceed one')
    safe_output(args.output, args.data)
    if args.command == 'bootstrap':
        paths = [args.data/f'ecurve_emu{args.seed}_L{L}.npz' for L in SIZES]
        hashes = {str(p.resolve()): sha256(p) for p in paths+[Path(__file__)]}
        curves = {L: load_npz(p) for L, p in zip(SIZES, paths)}
        result = bootstrap_curves(curves, args.replicates, args.rng_seed, root_rule=args.root_rule,
                                  emulator_seed=args.seed, ladder=parse_ladder(args.replicates_ladder))
        if any(sha256(p) != h for p, h in hashes.items()):
            raise ValueError('Bootstrap source changed while reading or computing')
        result['source_sha256'] = hashes
        result['numpy_version'] = np.__version__
        result['input_mixing'] = {str(L): dict(max_rhat=float(c['rhat_m2'].max()), min_ess=float(c['ess_m2'].min())) for L, c in curves.items()}
        write_result(args.output, result)
        print(json.dumps(dict(output=str(args.output), root_rule=args.root_rule, joint_valid_replicates=result['joint_valid_replicates'],
                              Eext=result['comparison']['Eext'])))
    else:
        plan = direct_plan(args)
        if args.execute and plan['run_class'] != 'production' and not args.pilot:
            raise ValueError(f"Run lengths below tc production len_pred ({plan['production_lengths']['below']}); pass --pilot explicitly")
        if not args.execute:
            print(json.dumps(native(plan), indent=2, allow_nan=False))
        else:
            result = execute_direct(args, plan)
            print(json.dumps(dict(output=str(args.output), status=result['status'], cases=len(result['rows']))))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, FileExistsError, FileNotFoundError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(2)
