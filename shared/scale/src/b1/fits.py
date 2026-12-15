"""Pure numpy/scipy fitting code of B1: time interpolation of simulator curves, the scalar clock factor, and the classical
dynamic-scaling baseline M4 (Q1 and Q2). Pre-registered in PREREGISTRATION_B1.md sections 3 and 5."""
import math
import numpy as np
from scipy.optimize import least_squares


# ------------------------------------------------------------------------------------------------ time interpolation

def interp_time(tq, ts, Y):
    """Value of a simulator curve at target times tq (nominal sweeps). ts: record times (sweeps, increasing, ts[0] = 0),
    Y: [len(ts), ...] values in log space. Between 0 and the first positive record time: linear in t; beyond: linear in
    log t; outside [0, ts[-1]]: NaN."""
    tq = np.atleast_1d(np.asarray(tq, float)); ts = np.asarray(ts, float); Y = np.asarray(Y, float)
    if ts[0] != 0 or np.any(np.diff(ts) <= 0) or len(ts) < 3:
        raise ValueError('record times must start at 0, increase, and have at least 3 points')
    ext = (slice(None),) + (None,) * (Y.ndim - 1)
    lin = tq <= ts[1]; bad = (tq < 0) | (tq > ts[-1] * (1 + 1e-12))
    lt = np.log(ts[1:]); Yp = Y[1:]
    lq = np.log(np.where(lin, ts[1], np.clip(tq, ts[1], ts[-1])))
    j = np.clip(np.searchsorted(lt, lq), 1, len(lt) - 1); w = (lq - lt[j - 1]) / (lt[j] - lt[j - 1])
    out = (1 - w)[ext] * Yp[j - 1] + w[ext] * Yp[j]
    wl = np.clip(tq / ts[1], 0, 1)
    out = np.where(lin[ext], (1 - wl)[ext] * Y[0] + wl[ext] * Y[1], out)
    return np.where(bad[ext], np.nan, out)


# ------------------------------------------------------------------------------------------------ clock

def fit_clock(pairs, bounds, n_grid=281, free_shift=False):
    """Scalar clock factor c (target sweeps per simulator nominal sweep) and log shift s: minimises the mean squared
    difference between Y_true(t) and Y_sim(t / c) + s over every pair (pooled over sizes). pairs: list of
    (t_target, Y_true[nt, ...], ts_sim, Y_sim[nts, ...], shift). With free_shift=False the shift of each pair is fixed (e.g.
    the tc log amplitude); with free_shift=True one common shift s is fitted (closed form for each c, the pair shifts are
    ignored). Grid search in log c (n_grid points over the bounds), then a parabolic refinement.
    at_bound = the grid minimum lies on a bound OR next to a grid point where the prediction is undefined (t/c beyond the
    simulator's record: the true minimum may lie outside the searchable range). Returns dict(c, shift, loss, at_bound)."""
    lc = np.linspace(math.log(bounds[0]), math.log(bounds[1]), n_grid)

    def loss(l, want_shift=False):
        c = math.exp(l); D = []
        for t, Yt, ts, Ys, sh in pairs:
            d = interp_time(np.asarray(t, float) / c, ts, Ys) - np.asarray(Yt, float)
            if not free_shift:
                d = d + sh
            if not np.all(np.isfinite(d)):
                return (np.inf, np.nan) if want_shift else np.inf
            D.append(d.ravel())
        D = np.concatenate(D); s_ = -float(D.mean()) if free_shift else float('nan')
        v = float(np.mean((D + (s_ if free_shift else 0.)) ** 2))
        return (v, s_) if want_shift else v
    Lg = np.array([loss(l) for l in lc]); i = int(np.argmin(Lg))
    if not np.isfinite(Lg[i]):
        return dict(c=float('nan'), shift=float('nan'), loss=float('nan'), at_bound=True)
    best = lc[i]
    if 0 < i < n_grid - 1 and np.all(np.isfinite(Lg[i - 1:i + 2])):
        a, b, cc = Lg[i - 1], Lg[i], Lg[i + 1]; den = a - 2 * b + cc
        if den > 0:
            best = lc[i] + 0.5 * (a - cc) / den * (lc[1] - lc[0])
    edge = i in (0, n_grid - 1) or (i > 0 and not np.isfinite(Lg[i - 1])) or (i < n_grid - 1 and not np.isfinite(Lg[i + 1]))
    v, s_ = loss(best, True)
    if not free_shift:
        s_ = float(pairs[0][4]) if len({float(p[4]) for p in pairs}) == 1 else float('nan')
    return dict(c=float(math.exp(best)), shift=s_, loss=float(v), at_bound=bool(edge))


# ------------------------------------------------------------------------------------------------ M4, Q1: critical quench

Q1_NAMES = ['two_beta_nu', 'z', 'lnC', 'lnFinf', 'lnr', 'c_omega', 't0']


def m4q1_logm2(th, t, L, omega):
    """log <m^2>(t, L) = -a log L + log F((t + t0) / L^z) + log(1 + c_omega L^-omega),
    F(x) = [(C x^p)^-r + Finf^-r]^(-1/r), p = (2 - a)/z (short-time law <m^2> ~ t^((d - 2beta/nu)/z) L^-d for a
    random start with m0 = 0), a = 2 beta/nu."""
    a, z, lnC, lnF, lnr, cw, t0 = th
    t = np.asarray(t, float); L = np.asarray(L, float)
    p = (2 - a) / z; r = math.exp(lnr)
    lx = np.log(t + t0) - z * np.log(L)
    lnS = lnC + p * lx
    lnFx = -np.logaddexp(-r * lnS, -r * lnF) / r
    return -a * np.log(L) + lnFx + np.log1p(cw * L ** (-omega))


def m4q1_bounds(omega, Lmin):
    lo = [0.05, 1.5, -20., -10., math.log(0.2), -0.9 * Lmin ** omega, 0.]
    hi = [0.6, 3.0, 20., 10., math.log(10.), 9. * Lmin ** omega, 20.]
    return np.array(lo), np.array(hi)


def fit_m4q1(t, Ls, Y, se, omega, starts=None):
    """Weighted least squares of m4q1_logm2 to Y[iL, it] = log <m^2> at sizes Ls and times t. se: same shape."""
    t = np.asarray(t, float); Ls = np.asarray(Ls, float); Y = np.asarray(Y, float); se = np.maximum(np.asarray(se, float), 5e-3)
    TT, LL = np.meshgrid(t, Ls); lo, hi = m4q1_bounds(omega, Ls.min())

    def res(th):
        return ((m4q1_logm2(th, TT, LL, omega) - Y) / se).ravel()
    best = None
    for z0 in (1.8, 2.2, 2.6):
        for a0 in (0.15, 0.25, 0.4):
            p0 = (2 - a0) / z0; lx = math.log(t[0] + 1.) - z0 * math.log(Ls[-1])
            lnC0 = float(Y[-1, 0] + a0 * math.log(Ls[-1]) - p0 * lx); lnF0 = float(np.median(Y[:, -1] + a0 * np.log(Ls)))
            th0 = np.clip([a0, z0, lnC0, lnF0, math.log(2.), 0., 1.], lo + 1e-9, hi - 1e-9)
            try:
                f = least_squares(res, th0, bounds=(lo, hi), max_nfev=400)
            except ValueError:
                continue
            if best is None or f.cost < best.cost:
                best = f
    for th0 in (starts or []):
        try:
            f = least_squares(res, np.clip(th0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), max_nfev=400)
        except ValueError:
            continue
        if best is None or f.cost < best.cost:
            best = f
    if best is None:                                  # every start failed: reported as a missing M4 prediction
        return dict(theta=[float('nan')] * len(Q1_NAMES), names=Q1_NAMES, chi2=float('nan'), n=int(Y.size), omega=float(omega), at_bound=[], failed=True)
    th = best.x; frac = np.minimum((th - lo) / (hi - lo), (hi - th) / (hi - lo))
    return dict(theta=th.tolist(), names=Q1_NAMES, chi2=float(2 * best.cost), n=int(Y.size), omega=float(omega),
                at_bound=[Q1_NAMES[i] for i in np.flatnonzero(frac < 1e-3)])


# ------------------------------------------------------------------------------------------------ M4, Q2: coarsening

def q2_window(R_true, L, frac, min_points):
    """Pre-saturation window: the CONTIGUOUS run of times from the first one up to and EXCLUDING the first time where
    R_true > frac * L, and up to and INCLUDING the time of the maximum of R_true, whichever ends first; at least the first
    `min_points` times."""
    R = np.asarray(R_true, float); n = len(R)
    over = np.flatnonzero(~(R <= frac * L)); end = int(over[0]) if len(over) else n
    end = min(end, int(np.nanargmax(R)) + 1 if np.any(np.isfinite(R)) else n)
    end = max(end, min(min_points, n))
    return np.arange(end, dtype=int)


def fit_R(t, R, exponent=0.5, free_exponent=False):
    """R(t) = A (t + t0)^n, n = 0.5 or free in [0.05, 1.0] (v1.2); least squares in log R. t0 in [0, 50]."""
    t = np.asarray(t, float); lR = np.log(np.asarray(R, float))

    def model(p):
        n = p[2] if free_exponent else exponent
        return p[0] + n * np.log(t + p[1])
    lo = [-10., 0.] + ([0.05] if free_exponent else []); hi = [10., 50.] + ([1.0] if free_exponent else [])
    best = None
    for t0 in (0., 2., 10.):
        p0 = [float(lR[0] - exponent * math.log(t[0] + t0)), t0] + ([exponent] if free_exponent else [])
        p0 = np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        f = least_squares(lambda p: model(p) - lR, p0, bounds=(lo, hi))
        if best is None or f.cost < best.cost:
            best = f
    p = best.x
    return dict(lnA=float(p[0]), t0=float(p[1]), n=float(p[2] if free_exponent else exponent))


def R_model(fit, t):
    return np.exp(fit['lnA'] + fit['n'] * np.log(np.asarray(t, float) + fit['t0']))


def collapse_F(x, y, bin_w):
    """Binned collapse ln F(ln x): mean of ln y in bins of ln x of width bin_w (bins with data only)."""
    lx = np.log(np.asarray(x, float).ravel()); ly = np.log(np.asarray(y, float).ravel())
    ok = np.isfinite(lx) & np.isfinite(ly); lx, ly = lx[ok], ly[ok]
    b = np.floor(lx / bin_w).astype(int); ub = np.unique(b)
    cx = np.array([lx[b == u].mean() for u in ub]); cy = np.array([ly[b == u].mean() for u in ub])
    o = np.argsort(cx)
    return dict(lnx=cx[o].tolist(), lnF=cy[o].tolist())


def F_eval(Fc, x, porod):
    """ln F at x: linear interpolation inside the data range; constant below; Porod tail F ~ x^-porod above."""
    lx = np.log(np.asarray(x, float)); cx = np.asarray(Fc['lnx']); cy = np.asarray(Fc['lnF'])
    out = np.interp(lx, cx, cy)
    hi = lx > cx[-1]; out[hi] = cy[-1] - porod * (lx[hi] - cx[-1])
    return out


def m4q2_predict(fitR, Fc, t, k, porod):
    """S(k, t) = R(t)^2 F(k R(t)) and R(t) at the target times t, wave numbers k (physical)."""
    R = R_model(fitR, t)
    lnS = 2 * np.log(R)[:, None] + F_eval(Fc, (R[:, None] * np.asarray(k)[None, :]).ravel(), porod).reshape(len(R), len(k))
    return R, lnS
