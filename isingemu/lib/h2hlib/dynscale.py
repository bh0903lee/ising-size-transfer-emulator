"""Dynamic-scaling baseline M4 for the critical quench, reusing the quench study's fits.py
(isingemu/reference/diag_quench/quench_study/fits.py) unchanged.

fits.py is pure numpy/scipy. It is loaded by file path (importlib) so that the quench_study package (which imports the
legacy_core simulator) is NOT executed.

Model (quench-study preregistration, fits.m4q1_logm2): log <m^2>(t, L) = -a log L + log F((t + t0)/L^z) + log(1 + c_w L^-omega),
F(x) = [(C x^p)^-r + Finf^-r]^(-1/r), p = (2 - a)/z, a = 2 beta/nu. Fitted by weighted least squares to the contract's
small-system (L in {8, 16, 24}) quench curves log <m^2>(t) (chain means; SE = chain SD / sqrt(n) / mean, floored at 5e-3
inside fit_m4q1); omega = 1 (primary), 0.5 / 2 as sensitivities.
What M4 sees: only the quench magnetisation series derived from the contract's small-system quench trajectories.
"""
import importlib.util
from pathlib import Path

import numpy as np

import isingemu

FITS_PY = isingemu.path('reference/diag_quench/quench_study/fits.py')
_FITS = None


def fits():
    global _FITS
    if _FITS is None:
        spec = importlib.util.spec_from_file_location('quench_fits_readonly', FITS_PY)
        _FITS = importlib.util.module_from_spec(spec); spec.loader.exec_module(_FITS)
    return _FITS


def fit(t, curves, omega=1.0):
    """t: record times (sweeps) shared by all sizes; curves: {L: m[len(t), chains]} quench magnetisation series.
    Returns the fits.fit_m4q1 dict plus the sizes used."""
    F = fits(); Ls = sorted(curves)
    Y, se = [], []
    for L in Ls:
        m2 = np.asarray(curves[L], np.float64) ** 2
        Y.append(np.log(m2.mean(1))); se.append(m2.std(1) / np.sqrt(m2.shape[1]) / m2.mean(1))
    res = F.fit_m4q1(np.asarray(t, float), np.asarray(Ls, float), np.array(Y), np.array(se), omega)
    res['sizes'] = Ls
    return res


def predict(res, L, t):
    """Predicted log <m^2>(t) at size L (NaN if the fit failed)."""
    if res.get('failed'):
        return np.full(len(t), np.nan)
    return fits().m4q1_logm2(res['theta'], np.asarray(t, float), np.full(len(t), float(L)), res['omega'])
