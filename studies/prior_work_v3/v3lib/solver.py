"""DPM-Solver-v3 (Zheng, Lu, Chen, Zhu, NeurIPS 2023, arXiv:2310.13268), ported from the official code
github.com/thu-ml/DPM-Solver-v3 (commit b615d707, MIT licence): `codebases/edm/samplers/dpm_solver_v3.py` (class
DPM_Solver_v3: weighted_cumsumexp_trapezoid, get_g, compute_exponential_coefficients_high_order,
compute_high_order_derivatives, multistep_predictor_update, multistep_corrector_update, sample). PLAN.md s3.

What is the same as the official code (line by line):
  * precomputation on the EMS grid lambda_0..lambda_N (uniform in lambda = log(alpha/sigma)):
        L = cumtrapz(l),  S = cumtrapz(s),  I = cumtrapz(e^{L+S}),  B = cumtrapz(e^{-S} b),  C = cumtrapz(e^{L+S} B);
  * sampling steps are snapped to EMS grid indexes (round), the step lambdas are recomputed from the indexes;
  * f_i = (sigma_i eps_i - l_i x_i) / alpha_i,  g_i = e^{S_s - S_i} f_i - e^{S_s} (B_i - B_s);
  * predictor  x_t = alpha_t/alpha_s e^{L_s - L_t} x_s - alpha_t e^{-L_t - S_s} (I_t - I_s) g_s
                     - alpha_t e^{-L_t} (C_t - C_s - B_s (I_t - I_s))
                     - sum_{k=1}^{order-1} alpha_t e^{L_s - L_t} [trapz_{s..t} e^{L+S-L_s-S_s} (lambda-lambda_s)^k / k!] g^(k);
    g^(k) from the multistep values (Vandermonde solve, or divided differences for the 'pseudo' order);
  * corrector (UniPC-style) with the same formulas, and its replacement of the cached model output;
  * order schedule: step < order -> order step; lower_order_final -> min(order, steps + 1 - step);
  * 'degenerated' EMS l = 1, s = 0, b = 0 (= DPM-Solver++, paper App. A.2).
What differs (adaptations; PLAN.md s3.3):
  * the noise schedule is passed as a pair of functions of lambda (alpha(lambda), sigma(lambda)); the official EDM
    codebase uses alpha = 1, sigma = t (NoiseScheduleEDM), i.e. exactly our VE case alpha = 1, sigma = Sigma = e^{-lambda}
    (no change of variables is needed; the VP form is kept only for the invariance test);
  * the EMS may be scalars per lambda (our model: site averages, PLAN s3.2) or arrays broadcast against x (tests);
  * everything runs in lambda directly (the model is called with lambda; our adapter turns it into Sigma = e^{-lambda});
  * coefficients are float64 and cast to the dtype of x at use; no .cuda() hard-coding; no printing.
"""
import math

import numpy as np
import torch


# --------------------------------------------------------------------------------------------- noise schedules

class VE:
    """alpha = 1, sigma = e^{-lambda} (our model: sigma = Sigma(s) of the VE SDE; official NoiseScheduleEDM)."""
    name = 'VE'

    @staticmethod
    def alpha(lam):
        return np.ones_like(np.asarray(lam, np.float64))

    @staticmethod
    def sigma(lam):
        return np.exp(-np.asarray(lam, np.float64))

    @staticmethod
    def dlogalpha(lam):
        return np.zeros_like(np.asarray(lam, np.float64))


class VP:
    """alpha^2 + sigma^2 = 1, lambda = log(alpha / sigma): alpha^2 = sigmoid(2 lambda). Tests only (change of variables)."""
    name = 'VP'

    @staticmethod
    def alpha(lam):
        return np.sqrt(1 / (1 + np.exp(-2 * np.asarray(lam, np.float64))))

    @staticmethod
    def sigma(lam):
        return np.sqrt(1 / (1 + np.exp(2 * np.asarray(lam, np.float64))))

    @staticmethod
    def dlogalpha(lam):
        return VP.sigma(lam) ** 2                       # d log alpha / d lambda = sigma^2


# --------------------------------------------------------------------------------------------- trapezoid sums

def wcte(a, x, b, cumsum=True):
    """Official weighted_cumsumexp_trapezoid: int b e^a dx by the trapezoid rule on the grid x (axis 0), y_0 = 0."""
    a = np.asarray(a, np.float64); x = np.asarray(x, np.float64)
    x = x.reshape(x.shape + (1,) * (a.ndim - x.ndim))
    amax = np.amax(a, axis=0, keepdims=True)
    tmp = np.exp(a - amax) if b is None else np.asarray(b, np.float64) * np.exp(a - amax)
    out = 0.5 * (x[1:] - x[:-1]) * (tmp[1:] + tmp[:-1])
    if not cumsum:
        return np.sum(out, axis=0) * np.exp(amax[0])
    out = np.cumsum(out, axis=0) * np.exp(amax)
    return np.concatenate([np.zeros_like(out[[0]]), out], axis=0)


# --------------------------------------------------------------------------------------------- solver

class DPMSolverV3:
    """ems: dict(lam [N+1] increasing (lambda_T .. lambda_0), l, s, b [N+1, ...]). steps = NFE (multistep).
    Sampling runs from lam[0] (largest noise) to lam[-1]."""

    def __init__(s, ems, sched=VE, steps=32, degenerated=False):
        lam = np.asarray(ems['lam'], np.float64); l = np.asarray(ems['l'], np.float64); sv = np.asarray(ems['s'], np.float64); b = np.asarray(ems['b'], np.float64)
        if not (lam.ndim == 1 and np.all(np.diff(lam) > 0) and l.shape[0] == sv.shape[0] == b.shape[0] == lam.shape[0]):
            raise ValueError('EMS: lam must be increasing and l, s, b must have len(lam) rows')
        if not all(np.all(np.isfinite(v)) for v in (lam, l, sv, b)):
            raise ValueError('EMS: non-finite values')
        if degenerated:
            l, sv, b = np.ones_like(l), np.zeros_like(sv), np.zeros_like(b)
        s.sched, s.steps, s.N = sched, int(steps), lam.shape[0] - 1
        s.lam, s.l, s.s, s.b = lam, l, sv, b
        z, o = np.zeros_like(l), np.ones_like(l)
        s.L = wcte(z, lam, l); s.S = wcte(z, lam, sv)
        s.I = wcte(s.L + s.S, lam, o); s.B = wcte(-s.S, lam, b); s.C = wcte(s.L + s.S, lam, s.B)
        s.lambda_T, s.lambda_0 = float(lam[0]), float(lam[-1])
        want = np.linspace(s.lambda_T, s.lambda_0, s.steps + 1)                       # logSNR-uniform steps (Tan S5)
        s.indexes = [int(i) for i in np.round(s.N * (want - s.lambda_T) / (s.lambda_0 - s.lambda_T)).astype(np.int64)]
        if len(set(s.indexes)) != len(s.indexes):
            raise ValueError(f'EMS grid ({s.N} intervals) too coarse for {s.steps} steps')
        s.step_lams = [float(lam[i]) for i in s.indexes]
        s.snapped = bool(s.N % s.steps)                                                # True: steps are not exactly uniform
        s._hc = {}

    # coefficient helpers (float64 numpy -> torch like x)
    def _t(s, v, like):
        return torch.as_tensor(np.asarray(v, np.float64), dtype=like.dtype, device=like.device)

    def a_(s, i):
        return float(s.sched.alpha(s.lam[i]))

    def sg_(s, i):
        return float(s.sched.sigma(s.lam[i]))

    def get_g(s, f_t, i_s, i_t):
        return s._t(np.exp(s.S[i_s] - s.S[i_t]), f_t) * f_t - s._t(np.exp(s.S[i_s]) * (s.B[i_t] - s.B[i_s]), f_t)

    def hcoef(s, i_s, i_t, order):
        key = (i_s, i_t, order)
        if key not in s._hc:
            n = order - 1
            a = s.L[i_s:i_t + 1] + s.S[i_s:i_t + 1] - s.L[i_s] - s.S[i_s]
            x = s.lam[i_s:i_t + 1]
            bb = ((x - x[0]) ** n / math.factorial(n)).reshape((-1,) + (1,) * (a.ndim - 1)) * np.ones_like(a)
            s._hc[key] = wcte(a, x, bb, cumsum=False)
        return s._hc[key]

    @staticmethod
    def derivatives(n, lam0n, g0n, pseudo=False):
        """g^(1..n) at lam0n[0] from values g0n at lam0n (official compute_high_order_derivatives)."""
        if pseudo:
            D = [list(g0n)]
            for i in range(1, n + 1):
                D.append([(D[i - 1][j] - D[i - 1][j + 1]) / (lam0n[j] - lam0n[i + j]) for j in range(n - i + 1)])
            return [D[i][0] * math.factorial(i) for i in range(1, n + 1)]
        R = np.stack([(np.asarray(lam0n[1:]) - lam0n[0]) ** i for i in range(1, n + 1)]).T          # [n, n]
        Rinv = np.linalg.inv(R)
        G = torch.stack([g - g0n[0] for g in g0n[1:]])                                              # [n, ...]
        sol = torch.einsum('ij,j...->i...', torch.as_tensor(Rinv, dtype=G.dtype, device=G.device), G)
        return [sol[i - 1] * math.factorial(i) for i in range(1, n + 1)]

    def _update(s, x0n, eps0n, idx0n, i_t, order, pseudo):
        """Shared body of the predictor (target index i_t) and corrector (official formulas)."""
        n = order - 1; i_s = idx0n[0]; x_s = x0n[0]
        g0n = []
        for x_i, e_i, ii in zip(x0n, eps0n, idx0n):
            f_i = (s._t(s.sg_(ii), x_i) * e_i - s._t(s.l[ii], x_i) * x_i) / s._t(s.a_(ii), x_i)
            g0n.append(s.get_g(f_i, i_s, ii))
        a_s, a_t = s.a_(i_s), s.a_(i_t); L, S, I, B, C = s.L, s.S, s.I, s.B, s.C
        x_t = (s._t(a_t / a_s * np.exp(L[i_s] - L[i_t]), x_s) * x_s
               - s._t(a_t * np.exp(-L[i_t] - S[i_s]) * (I[i_t] - I[i_s]), x_s) * g0n[0]
               - s._t(a_t * np.exp(-L[i_t]) * (C[i_t] - C[i_s] - B[i_s] * (I[i_t] - I[i_s])), x_s))
        if order > 1:
            gd = s.derivatives(n, [float(s.lam[i]) for i in idx0n], g0n, pseudo=pseudo)
            for k in range(order - 1):
                x_t = x_t - s._t(a_t * np.exp(L[i_s] - L[i_t]) * s.hcoef(i_s, i_t, k + 2), x_s) * gd[k]
        return x_t

    @torch.no_grad()
    def sample(s, eps_fn, x, order=3, p_pseudo=False, use_corrector=False, c_pseudo=False, lower_order_final=True, counter=None):
        """eps_fn(x, lam: float) -> noise prediction. x: initial state at lam[0] (x = alpha_T x0 + sigma_T eps; for VE
        x ~ N(0, Sigma_max^2) up to the data). Returns x at lam[-1]. NFE = steps."""
        cx, ce, ci = [], [], []; p_ord = 0
        for step in range(1, s.steps + 1):
            i_prev = s.indexes[step - 1]
            cx.append(x); ce.append(eps_fn(x, float(s.lam[i_prev]))); ci.append(i_prev)
            if counter is not None:
                counter.nfe += 1
            if use_corrector:
                c_ord = p_ord + int(c_pseudo)
                if c_ord > 1:
                    ids = [-2, -1] + [-(k + 1) for k in range(2, c_ord)]
                    x_new = s._update([cx[k] for k in ids], [ce[k] for k in ids], [ci[k] for k in ids], ci[-1], c_ord, c_pseudo)
                    sg_t = s._t(s.sg_(ci[-1]), x); l_t = s._t(s.l[ci[-1]], x)
                    N_old = sg_t * ce[-1] - l_t * cx[-1]
                    cx[-1] = x_new; ce[-1] = (N_old + l_t * cx[-1]) / sg_t
            p_ord = step if step < order else order
            if lower_order_final:
                p_ord = min(p_ord, s.steps + 1 - step)
            ids = [-(k + 1) for k in range(p_ord)]
            x = s._update([cx[k] for k in ids], [ce[k] for k in ids], [ci[k] for k in ids], s.indexes[step], p_ord, p_pseudo)
        return x
