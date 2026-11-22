"""Stochastic Ginzburg-Landau baseline: standardized residuals of the small-system fit."""
import math

import numpy as np


OBS = ('lm2', 'U4', 'ec', 'q2')


def static_loss(val_m, se_m, targ, scales):
    S = targ['static']
    s = np.array([scales[o] for o in OBS])
    r = (val_m - S['val']) / np.sqrt(S['se'] ** 2 + se_m ** 2 + s ** 2)
    r = np.where(np.isfinite(r), r, 1000.0)
    return (float(np.mean(r ** 2)), r)


def quench_resid(gam0, mq, targ, sizes):
    q = targ['quench']
    out = []
    for L in sizes:
        (s, lm) = mq[L]
        sk = gam0 * q['k']
        pred = np.interp(np.log(sk), np.log(np.maximum(s[1:], 1e-12)), lm[1:], left=np.nan, right=np.nan)
        r = (pred - q[f'lm2_L{L}']) / np.sqrt(q[f'se_L{L}'] ** 2 + 0.05 ** 2)
        out.append(np.where(np.isfinite(r), r, 10.0))
    return np.concatenate(out)


def tau_resid(gam0, g1, mt, targ, sizes, Tc, scale):
    tt = targ['tau']
    ok = np.isin(tt['L'], sizes) & mt['closed']
    pred = mt['ltau_s'][ok] - math.log(gam0) - g1 * (Tc / tt['T'][ok] - 1)
    return (pred - tt['ltau'][ok]) / scale
