"""Estimators. tau_int / tau_int_sym / split_rhat / summarize_series are copied verbatim (logic) from
legacy_core/sim.py (the code that produced the tsm_* GP-FSS inputs of the Tc-precision study), so that the GP-FSS input
gates (rhat < 1.1, ESS >= 100) mean the same thing as in that study. Not imported, to avoid importing that module's
module-level device/state."""
import numpy as np


def tau_int(x, c=6.0):
    """Integrated autocorrelation time of x[nrec, B] in record units, chain-centred. Returns (tau, closed)."""
    n = x.shape[0]
    y = x - x.mean(0)
    f = np.fft.rfft(y, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), n=2 * n, axis=0)[:n].mean(1) / (n - np.arange(n))
    if ac[0] <= 1e-14:
        return float('nan'), False
    rho = ac / ac[0]; tau = .5
    for w in range(1, n // 2):
        tau += rho[w]
        if w >= c * max(tau, .5):
            return float(tau), True
    return float(tau), False


def split_rhat(x):
    n = x.shape[0] // 2
    s = np.concatenate([x[:n], x[-n:]], axis=1)
    w = s.var(0, ddof=1).mean(); b = n * s.mean(0).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / max(w, 1e-30)))


def summarize_series(m):
    """Per-chain moments and mixing diagnostics of a magnetisation series m[nrec, chains] (legacy_core summarize subset)."""
    m = np.asarray(m, np.float64); m2 = m * m
    t2, closed2 = tau_int(m2)
    n, B = m.shape
    ess = n * B / (2 * max(t2, .5)) if closed2 else 0.
    return dict(m2c=m2.mean(0), m4c=(m2 * m2).mean(0), mabsc=np.abs(m).mean(0), tau_m2=t2, tau_m2_closed=bool(closed2),
                rhat_m2=split_rhat(m2), ess_m2=float(ess), nrec=n, chains=B)


def U4(m2, m4, axis=-1):
    """Binder cumulant of chain-averaged moments: 1 - <m^4> / (3 <m^2>^2)."""
    return 1 - np.mean(m4, axis) / (3 * np.mean(m2, axis) ** 2)


def crossing_info(T, u_small, u_large):
    """U4 crossing with explicit bracket validity. A bracket is two ADJACENT grid temperatures with finite
    differences d = U4(large) - U4(small), d[i] > 0 >= d[i+1]; the first such bracket gives Tx by linear interpolation
    (rule of studies/pilot_output_structure/boot.py). Missing values are never bridged: if the only sign change spans a NaN gap the crossing is
    unavailable (status 'gap', with the gap width in temperature reported), else 'none' if no sign change at all."""
    T = np.asarray(T, float); d = np.asarray(u_large, float) - np.asarray(u_small, float)
    fin = np.isfinite(d)
    for i in range(len(d) - 1):
        if fin[i] and fin[i + 1] and d[i] > 0 >= d[i + 1]:
            return dict(Tx=float(T[i] + d[i] / (d[i] - d[i + 1]) * (T[i + 1] - T[i])), status='ok', gap=0.)
    idx = np.flatnonzero(fin)
    for a, b in zip(idx[:-1], idx[1:]):
        if b > a + 1 and d[a] > 0 >= d[b]:
            return dict(Tx=float('nan'), status='gap', gap=float(T[b] - T[a]))
    return dict(Tx=float('nan'), status='none', gap=float('nan'))


def crossing(T, u_small, u_large):
    """Tx of crossing_info (NaN when unavailable; never interpolates across missing temperatures)."""
    return crossing_info(T, u_small, u_large)['Tx']


def boot_indices(rs, n, nb):
    """nb resamples of n chain indices with replacement."""
    return rs.randint(0, n, size=(nb, n))
