"""Calibration numerics for the calibration experiment. Pure numpy; every routine works on per-chain moments so that
the same code runs on point estimates and on chain-bootstrap resamples."""
import numpy as np
from scipy.optimize import least_squares


def pava_dec(y):
    """Least-squares non-increasing projection (pool adjacent violators)."""
    blocks = []
    for v in np.asarray(y, float):
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            b = blocks.pop(); a = blocks.pop(); n = a[1] + b[1]
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / n, n])
    return np.concatenate([np.repeat(v, n) for v, n in blocks])


class Curve:
    """Monotone (non-increasing in temperature) curve on a grid; linear interpolation, no extrapolation."""

    def __init__(self, T, y):
        self.T = np.asarray(T, float); self.raw = np.asarray(y, float)
        self.y = pava_dec(self.raw) - 1e-10 * np.arange(len(self.T))  # strict, so the inverse is defined

    def __call__(self, t):
        t = np.asarray(t, float)
        out = np.interp(t, self.T, self.y)
        return np.where((t < self.T[0] - 1e-9) | (t > self.T[-1] + 1e-9), np.nan, out)

    def inv(self, v):
        v = np.asarray(v, float)
        out = np.interp(-v, -self.y, self.T)
        return np.where((v > self.y[0]) | (v < self.y[-1]), np.nan, out)

    def slope(self, t, h=None):
        h = h or (self.T[1] - self.T[0])
        return (self(t + h) - self(t - h)) / (2 * h)


def cell_U(m2c, m4c):
    """Binder cumulant per grid cell from per-chain moments [..., chains]."""
    return 1 - m4c.mean(-1) / (3 * m2c.mean(-1) ** 2)


def crossing(T, Ua, Ub):
    """Temperature where two Binder curves cross (a = smaller size, b = larger): local quadratic fit of the
    difference around its sign change closest to the grid centre."""
    T = np.asarray(T, float); d = np.asarray(Ua) - np.asarray(Ub)
    sc = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
    if not len(sc):
        return np.nan
    i = int(sc[np.argmin(abs(sc - len(d) / 2))])
    lo, hi = max(i - 2, 0), min(i + 4, len(d))
    r = np.roots(np.polyfit(T[lo:hi], d[lo:hi], 2)); r = r[np.isreal(r)].real
    r = r[(r >= T[lo]) & (r <= T[hi - 1])]
    if len(r):
        return float(r[np.argmin(abs(r - .5 * (T[i] + T[i + 1])))])
    return float(T[i] - d[i] * (T[i + 1] - T[i]) / (d[i + 1] - d[i]))


def extrapolate_crossings(c):
    """Pre-specified rule: geometric extrapolation of the drift of successive crossings, capped at one last step."""
    c = [x for x in c if np.isfinite(x)]
    if len(c) < 3:
        return c[-1] if c else np.nan
    d12, d23 = c[-3] - c[-2], c[-2] - c[-1]
    if d23 != 0 and d12 * d23 > 0 and abs(d12) > 1.5 * abs(d23):
        corr = d23 / (d12 / d23 - 1)
        corr = np.sign(corr) * min(abs(corr), abs(d23))
        return c[-1] - corr
    return c[-1]


def boot_idx(n, B, rng):
    """Stratified chain resampling: cold+, cold-, hot thirds stay balanced."""
    k = n // 3
    parts = [np.arange(0, k), np.arange(k, 2 * k), np.arange(2 * k, n)]
    return np.concatenate([rng.choice(p, (B, len(p))) for p in parts], axis=1)


def resample(arr, idx):
    """arr [..., chains], idx [chains] -> same shape resampled along the last axis."""
    return arr[..., idx]


def fit_affine(curvesU, curvesM, truthU, truthM, seU, seM, dT, bounds):
    """Small-size multi-size affine matching: T_in = a0 + slope*dT, amplitude exp(loga).
    curvesU/curvesM: {size: Curve} for U4 and log m2 of the simulator; truth*: {size: array over temperatures}."""
    sizes = sorted(curvesU)

    def res(p):
        a0, sl, la = p; r = []
        for s in sizes:
            ti = a0 + sl * dT
            u = curvesU[s](ti); m = curvesM[s](ti) + 2 * la
            r.extend(np.nan_to_num((u - truthU[s]) / np.maximum(seU[s], .002), nan=50.))
            r.extend(np.nan_to_num((m - truthM[s]) / np.maximum(seM[s], .006), nan=50.))
        return np.array(r)
    lo, hi = np.array(bounds, float).T
    best = None
    for a0 in np.linspace(lo[0], hi[0], 9)[1:-1]:
        for sl in (.3, .6, 1.):
            f = least_squares(res, [a0, sl, 0.], bounds=(lo, hi), max_nfev=200)
            if best is None or f.cost < best.cost:
                best = f
    p = best.x
    frac = np.minimum((p - lo) / (hi - lo), (hi - p) / (hi - lo))
    return dict(a0=float(p[0]), slope=float(p[1]), loga=float(p[2]), cost=float(2 * best.cost), boundary=bool(frac.min() < .02))
