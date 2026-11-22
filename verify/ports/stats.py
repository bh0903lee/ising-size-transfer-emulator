"""Shared estimators: Holm step-down adjustment and equilibrium moments of a chain set."""
import numpy as np


def holm(ps):
    order = sorted(ps, key=lambda n: (ps[n], n))
    m = len(order)
    adj = {}
    run = 0.0
    for (i, n) in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[n]))
        adj[n] = run
    return adj


def moments(m2, m4, mabs, L, Ts, idx=None):
    if idx is not None:
        (m2, m4, mabs) = (m2[:, idx], m4[:, idx], None if mabs is None else mabs[:, idx])
    (a, b) = (m2.mean(1), m4.mean(1))
    Ts = np.asarray(Ts, float)
    out = dict(m2=a, U4=1 - b / (3 * a * a), chi=L * L * a / Ts)
    out['chic'] = L * L * (a - mabs.mean(1) ** 2) / Ts if mabs is not None else np.full(len(Ts), np.nan)
    return out
