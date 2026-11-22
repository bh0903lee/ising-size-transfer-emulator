"""Temperature-gradient profile statistics (score_geometry and its helpers) on per-chain profile arrays."""
import math

import numpy as np
from scipy.optimize import curve_fit

from verify.ports.periodic import paired_ci, strat_halves, strat_resample


def column_T(geo):
    l = geo['L'] // 2
    u = (np.arange(l) + 0.5) / l
    if geo.get('profile', 'triangle') != 'triangle':
        raise ValueError('only the triangle profile is implemented')
    return geo['T_lo'] + (geo['T_hi'] - geo['T_lo']) * (1 - np.abs(2 * u - 1))


def fold(p):
    p = np.asarray(p)
    return 0.5 * (p[..., :p.shape[-1] // 2] + p[..., ::-1][..., :p.shape[-1] // 2])


def half(p, geo):
    p = np.asarray(p)
    if geo.get('clamp'):
        return p[..., 1:p.shape[-1] // 2 + 1]
    return fold(p)


def _first_cross(h, level):
    h = np.asarray(h, float)
    for i in range(len(h) - 1):
        if h[i] >= level > h[i + 1]:
            return i + (h[i] - level) / (h[i] - h[i + 1])
    return np.nan


def interface_free(h):
    (hi, lo) = (float(h[0]), float(h[-1]))
    d = hi - lo
    if not d > 0:
        return dict(X50=np.nan, W1090=np.nan)
    (x90, x50, x10) = (_first_cross(h, lo + f * d) for f in (0.9, 0.5, 0.1))
    return dict(X50=x50, W1090=x10 - x90)


def tanh_prof(x, A, x0, w, c):
    return A / 2 * (1 - np.tanh((x - x0) / w)) + c


def fit_interface(a_half):
    x = np.arange(len(a_half), dtype=float)
    a = np.asarray(a_half, float)
    try:
        (p, _) = curve_fit(tanh_prof, x, a, p0=[max(a[0] - a[-1], 0.1), len(a) / 2, 2.0, a[-1]], bounds=([0, -len(a), 0.05, -1], [2, 2 * len(a), 10 * len(a), 1]), maxfev=5000)
        return dict(A=float(p[0]), X0=float(p[1]), W=float(p[2]), c=float(p[3]))
    except (RuntimeError, ValueError):
        return dict(A=np.nan, X0=np.nan, W=np.nan, c=np.nan)


def prof_errors(hp, ht, qp=None, qt=None):
    e = dict(E_a=float(np.sqrt(np.mean((hp - ht) ** 2))))
    if qp is not None:
        e['E_q'] = float(np.sqrt(np.mean((qp - qt) ** 2)))
    (fp, ft) = (interface_free(hp), interface_free(ht))
    e.update(dX50=abs(fp['X50'] - ft['X50']), dW1090_rel=abs(fp['W1090'] / ft['W1090'] - 1), X50=fp['X50'], W1090=fp['W1090'])
    (tp, tt) = (fit_interface(hp), fit_interface(ht))
    e.update(dX0_tanh=abs(tp['X0'] - tt['X0']), dW_tanh_rel=abs(tp['W'] / tt['W'] - 1))
    return e


def oracle_lea(hom, TX):
    Th = np.asarray(hom['Ts'])
    ia = np.array([int(np.argmin(np.abs(Th - t))) for t in TX])
    return (hom['mabs'].mean(1)[ia], np.sqrt(hom['m2'].mean(1)[ia]))


METRICS = ('E_a', 'E_q', 'dX50', 'dW1090_rel', 'dX0_tanh', 'dW_tanh_rel')


CLASSICAL = ('lea_fair', 'lea_xi', 'lea_selected')


def score_geometry(geo, truth, kern, pts, hom, nb, rs, ref='emu'):
    TX = column_T(geo)
    H = lambda p: half(p, geo)
    C_ = truth['a'].shape[0]

    def errs(ti, ki, hi):
        (ht, qt) = (H(truth['a'][ti].mean(0)), H(truth['q'][ti].mean(0)))
        r = {n: prof_errors(H(k['a'][ki[n]].mean(0)), ht, H(k['q'][ki[n]].mean(0)), qt) for (n, k) in kern.items()}
        r.update({n: prof_errors(H(a), ht) for (n, a) in pts.items()})
        (oa, orr) = oracle_lea(dict(Ts=hom['Ts'], mabs=hom['mabs'][:, hi], m2=hom['m2'][:, hi]), TX)
        r['oracle_lea_abs'] = prof_errors(H(oa), ht)
        r['oracle_lea_rms'] = prof_errors(H(orr), ht)
        r['lea_envelope'] = {k: np.nanmin([r['lea_fair'][k], r['lea_xi'][k]]) for k in METRICS if k in r['lea_fair']}
        return r
    ar = lambda n: np.arange(n)
    point = errs(ar(C_), {n: ar(k['a'].shape[0]) for (n, k) in kern.items()}, ar(hom['m2'].shape[1]))
    boots = [errs(strat_resample(rs, C_), {n: strat_resample(rs, k['a'].shape[0]) for (n, k) in kern.items()}, strat_resample(rs, hom['m2'].shape[1])) for _ in range(nb)]
    summ = {}
    for (m, r) in point.items():
        summ[m] = {}
        for k in METRICS:
            if k not in r:
                continue
            bs = np.array([b[m][k] for b in boots], float)
            fin = np.isfinite(bs)
            summ[m][k] = dict(point=_f(r[k]), se=_f(bs[fin].std(ddof=1)) if fin.sum() > 1 else None, ci95=[_f(x) for x in np.percentile(bs[fin], [2.5, 97.5])] if fin.sum() > 1 else None, nan_rate=float(1 - fin.mean()))
    deltas = {}
    if ref in point:
        for m in point:
            if m == ref:
                continue
            deltas[m] = {}
            for k in METRICS:
                if k not in point[m] or k not in point[ref]:
                    continue
                d = np.array([b[m][k] - b[ref][k] for b in boots], float)
                fin = np.isfinite(d)
                pt_ = point[m][k] - point[ref][k]
                (lo, hi, sd) = paired_ci(pt_, d)
                deltas[m][k] = dict(delta=_f(pt_), ci95=[lo, hi] if lo is not None else None, sd=sd, ci95_percentile=[_f(x) for x in np.percentile(d[fin], [2.5, 97.5])] if fin.sum() > 1 else None, share_method_better=float(np.mean(d[fin] < 0)) if fin.any() else None)
    paired_vs_classical = {}
    for c_ in CLASSICAL:
        if c_ not in point:
            continue
        paired_vs_classical[c_] = {}
        for m in kern:
            d = np.array([b[c_]['E_a'] - b[m]['E_a'] for b in boots], float)
            pt_ = point[c_]['E_a'] - point[m]['E_a']
            (lo, hi, sd) = paired_ci(pt_, d)
            paired_vs_classical[c_][m] = dict(delta=_f(pt_), ci95=[lo, hi] if lo is not None else None, sd=sd)
    names = [m for m in point if m != 'lea_envelope']
    first = [min(names, key=lambda m: b[m]['E_a'] if np.isfinite(b[m]['E_a']) else np.inf) for b in boots]
    rank_stability = {m: first.count(m) / len(first) for m in names}
    fl = []
    for _ in range(100):
        (a, b) = strat_halves(rs, C_)
        e = prof_errors(H(truth['a'][a].mean(0)), H(truth['a'][b].mean(0)), H(truth['q'][a].mean(0)), H(truth['q'][b].mean(0)))
        fl.append([e[k] for k in ('E_a', 'E_q', 'dX50', 'dW1090_rel')])
    fl = np.nanmean(np.array(fl, float), 0)
    floor = {k: dict(half_split=_f(v), rollout=_f(v / math.sqrt(2)), point=_f(v / 2)) for (k, v) in zip(('E_a', 'E_q', 'dX50', 'dW1090_rel'), fl)}
    return (summ, floor, deltas, rank_stability, paired_vs_classical)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None
