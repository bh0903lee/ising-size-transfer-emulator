"""Amortized family model scoring: bias-corrected jackknife of (U4, log m2), the excess-error interval and the
paired difference interval."""
import math

import numpy as np


def _u4_lm(m2, m4):
    (a, b) = (m2.mean(-1), m4.mean(-1))
    return (1 - b / (3 * a * a), np.log(a))


def jackknife(pc):
    (m2, m4) = (pc['m2'], pc['m4'])
    C = m2.shape[1]
    a = (m2.sum(1, keepdims=True) - m2) / (C - 1)
    b = (m4.sum(1, keepdims=True) - m4) / (C - 1)
    loo = (1 - b / (3 * a * a), np.log(a))
    raw = _u4_lm(m2, m4)
    (est, var) = ([], [])
    for (th, li) in zip(raw, loo):
        mbar = li.mean(1)
        est.append(C * th - (C - 1) * mbar)
        var.append((C - 1) / C * ((li - mbar[:, None]) ** 2).sum(1))
    return dict(est=tuple(est), var=tuple(var), raw=raw)


Z95 = 1.959963984540054


SHAPE_C = 0.5


def _signal_shape(d, v):
    up = (np.abs(d) + SHAPE_C * np.sqrt(v)) ** 2
    return up / up.mean() if up.sum() > 0 else np.ones(len(d))


def excess_ci(d, v):
    n = len(d)
    ex = float(np.mean(d * d) - np.mean(v))
    w = _signal_shape(d, v)
    A = Z95 ** 2 * 2 * np.sum(w * v) / n ** 2
    B = Z95 ** 2 * 2 * np.sum(v * v) / n ** 2
    disc = 2 * ex * A + A * A + B
    if disc < 0:
        return (ex, [ex - math.sqrt(B), ex + math.sqrt(B)])
    r = math.sqrt(disc)
    return (ex, [ex + A - r, ex + A + r])


def delta_ci(dA, vA, dB, vB, vt, AB):
    n = len(dA)
    ex = float(np.mean(dA * dA - dB * dB) - np.mean(vA - vB))
    null = 2 * vA * vA + 2 * vB * vB + 4 * vt * (vA + vB)
    a2 = (np.abs(dA) + SHAPE_C * np.sqrt(vA + vt)) ** 2
    b2 = (np.abs(dB) + SHAPE_C * np.sqrt(vB + vt)) ** 2
    ab2 = (np.abs(AB) + SHAPE_C * np.sqrt(vA + vB)) ** 2
    dp = 4 * a2 * vA + 4 * b2 * vB + 4 * vt * ab2
    sd = math.sqrt(max(float((null + dp).sum()), float(null.sum()))) / n
    return (ex, [ex - Z95 * sd, ex + Z95 * sd])
