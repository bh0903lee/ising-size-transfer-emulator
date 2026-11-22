"""Correlation length under driving: xi_12 from the two lowest axial structure-factor modes, the half-decay
radius of the radial correlation function, bootstrap intervals and per-key seeded resampling weights."""
import hashlib
import math

import numpy as np

from verify.ports.periodic import strat_resample


def shell_map(l):
    f = np.fft.fftfreq(l) * l
    (nx, ny) = np.meshgrid(f, f, indexing='ij')
    nn = np.hypot(nx, ny)
    J = l // 2
    j = np.rint(nn).astype(np.int64)
    j[(j > J) | (nn == 0)] = 0
    return (j, nn, J)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def ci(point, boots, kind='pct', min_frac=0.0):
    b = np.asarray(boots, float).ravel()
    nt = int(b.size)
    b = b[np.isfinite(b)]
    point = _f(point)
    if point is None or len(b) < 2 or len(b) < min_frac * nt:
        return dict(point=point, sd=None, ci95=None, n_boot=int(len(b)), n_boot_total=nt)
    sd = float(b.std(ddof=1))
    (lo, hi) = np.percentile(b, [2.5, 97.5]) if kind == 'pct' else (point - 1.96 * sd, point + 1.96 * sd)
    return dict(point=point, sd=sd, ci95=[float(lo), float(hi)], n_boot=int(len(b)), n_boot_total=nt)


def xi12(S1, S2, l):
    (k1, k2) = (4 * math.sin(math.pi / l) ** 2, 4 * math.sin(2 * math.pi / l) ** 2)
    with np.errstate(all='ignore'):
        rho = S1 / S2
        (num, den) = (rho - 1, k2 - rho * k1)
        return np.where((num > 0) & (den > 0), 2 * np.sqrt(np.abs(num / den)), np.nan)


def r_half(Sk, l):
    C = np.fft.irfft2(Sk, s=(l, l)).reshape(len(Sk), -1)
    (j, nn, J) = shell_map(l)
    (j, nn) = (j.ravel(), nn.ravel())
    cnt = np.bincount(j, minlength=J + 1).astype(float)
    cnt[0] = 1
    rad = np.bincount(j, nn, J + 1) / cnt
    rad[0] = 0
    prof = np.array([np.bincount(j, c, J + 1) / cnt for c in C])
    prof[:, 0] = C[:, 0]
    out = np.full(len(C), np.nan)
    for (i, pr) in enumerate(prof):
        b = np.where(pr < pr[0] / 2)[0]
        if len(b) and pr[0] > 0:
            b = b[0]
            out[i] = 2 * (rad[b - 1] + (pr[b - 1] - pr[0] / 2) / (pr[b - 1] - pr[b]) * (rad[b] - rad[b - 1]))
    return out


def seed_of(*lab):
    return int.from_bytes(hashlib.sha256(repr(lab).encode()).digest()[:8], 'little') % 2 ** 62
