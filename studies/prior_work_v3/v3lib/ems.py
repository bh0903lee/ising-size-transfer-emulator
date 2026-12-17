"""Empirical model statistics (EMS) of DPM-Solver-v3, after the official `compute_EMS_scoresde.py`
(github.com/thu-ml/DPM-Solver-v3, commit b615d707: compute_l, compute_l_d, compute_f, compute_sb; paper App. C.1.1).
PLAN.md s3.2.

Official procedure (per lambda on a grid uniform in lambda, K data samples x0, fresh z per lambda):
  x = alpha x0 + sigma z,  eps = eps_theta(x, lambda)
  l   = E[ sigma (J_x eps v) * v ]                          (Hutchinson, Rademacher v; = sigma diag(d eps / d x))
  l_d = d l / d lambda: central differences on the grid, then a moving average of half-width 5 (official window)
  a   = (sigma eps - l x) / alpha
  b   = e^{-lambda} ((l - 1) eps + eps_d) - l_d x / alpha     (= d a / d lambda along the probability-flow ODE)
        eps_d = total derivative of eps along the ODE: tangent dx/dlambda = (d log alpha / d lambda) x - sigma eps,
        dlambda/dlambda = 1 (official get_noise_and_total_derivative: VP has d log alpha / d lambda = sigma^2)
  s   = (E[ab] - E[a]E[b]) / (E[a^2] - E[a]^2),   b_coef = E[b] - s E[a]
Official expectations run over the batch only, PER DIMENSION (one value per pixel and channel). ADAPTATION (PLAN
s3.2): our kernel runs on lattices of any size (coarse 8 and 12 in training, 64 at L = 128), so per-site statistics
of the training lattices cannot be used at L = 128. The data are translation invariant (periodic lattices), so the
per-site optimum has the same expectation at every site; we pool the expectation over samples AND sites (one scalar
per lambda; reduce='sites'). reduce='none' keeps the official per-dimension form (tests: Gaussian toy).
Pooling over lattice sizes: each size (entry) contributes sums over its samples and sites; the moments are pooled
with weights proportional to the number of samples x sites (the draw is uniform over the training pool, so sizes
enter in proportion to the pool). Per-size statistics are kept for the report.

eps_fn(x, lam_tensor[B]) must be differentiable in forward mode with respect to x and lam (torch.func.jvp).
"""
import numpy as np
import torch
from torch.func import jvp

from .solver import VE


def lam_grid(lam_T, lam_0, n):
    return np.linspace(float(lam_T), float(lam_0), int(n) + 1)


def smooth_derivative(l, lam, window=5):
    """Official compute_l_d: one-sided differences at the ends, central inside, then a moving average whose window is
    truncated at the ends exactly as the official loop does."""
    l = np.asarray(l, np.float64); n = len(l); gap = (lam[-1] - lam[0]) / (n - 1); d = np.empty_like(l)
    d[0] = (l[1] - l[0]) / gap; d[-1] = (l[-1] - l[-2]) / gap; d[1:-1] = (l[2:] - l[:-2]) / (2 * gap)
    out = np.empty_like(d)
    for i in range(n):
        if i < window:
            out[i] = d[:i + window + 1].sum(0) / (i + window + 1)
        elif i >= n - window:
            out[i] = d[i - window:n].sum(0) / (n - i + window)
        else:
            out[i] = d[i - window:i + window + 1].sum(0) / (2 * window + 1)
    return out


def _red(t, reduce):
    """Sum over the batch (and sites) in float64; returns (sum, count)."""
    t = t.double()
    if reduce == 'sites':
        return t.sum(), t.numel()
    return t.sum(0), t.shape[0]


def eps_and_jvp_x(eps_fn, x, lam, v):
    """(eps, J_x eps . v) at fixed lambda (official get_noise_and_jvp_x)."""
    return jvp(lambda xx: eps_fn(xx, lam), (x,), (v,))


def eps_and_total_derivative(eps_fn, x, lam, sched=VE):
    """(eps, d eps / d lambda along the probability-flow ODE) (official get_noise_and_total_derivative, in lambda)."""
    lv = float(lam[0]); eps = eps_fn(x, lam)
    vx = float(sched.dlogalpha(lv)) * x - float(sched.sigma(lv)) * eps
    _, ed = jvp(eps_fn, (x, lam), (vx.detach(), torch.ones_like(lam)))
    return eps.detach(), ed.detach()


@torch.no_grad()
def compute(eps_fn_of, batches, lam, sched=VE, seed=0, reduce='sites', window=5, log=None):
    """EMS on the grid `lam` (increasing). batches: list of (key, x0 [B, ...]) - fixed data samples, one entry per lattice
    size (key) or one entry for tests; eps_fn_of(key) -> eps_fn(x, lam[B]) for that entry (conditioning bound inside).
    Noise z and Rademacher v come from one torch.Generator(seed) on the device of x0, drawn in a fixed order (pass l:
    for every lambda, for every entry: v then z; pass f: for every lambda, for every entry: z).
    Returns dict(lam, l, l_d, s, b, per_entry={key: dict(l, s, b)}, moments) as float64 numpy."""
    dev = batches[0][1].device; g = torch.Generator(device=dev).manual_seed(int(seed)); n = len(lam)
    keys = [k for k, _ in batches]
    # pass 1: l
    lsum = {k: [] for k in keys}; lcnt = {k: 0 for k in keys}
    for j, lv in enumerate(lam):
        a_, s_ = float(sched.alpha(lv)), float(sched.sigma(lv))
        for k, x0 in batches:
            v = torch.randint(0, 2, x0.shape, generator=g, device=dev).to(x0.dtype) * 2 - 1
            z = torch.randn(x0.shape, generator=g, device=dev, dtype=x0.dtype)
            x = a_ * x0 + s_ * z; lt = torch.full((x0.shape[0],), float(lv), device=dev, dtype=x0.dtype)
            _, jv = eps_and_jvp_x(eps_fn_of(k), x, lt, v)
            sm, c = _red(s_ * jv * v, reduce); lsum[k].append(sm.cpu().numpy()); lcnt[k] = c
        if log and (j % 200 == 0 or j == n - 1):
            log(f'EMS pass l: {j + 1}/{n}')
    per_l = {k: np.stack(lsum[k]) / lcnt[k] for k in keys}
    W = {k: lcnt[k] for k in keys}; Wt = sum(W.values())
    l = sum(per_l[k] * W[k] for k in keys) / Wt
    l_d = smooth_derivative(l, lam, window)
    # pass 2: moments of a and b
    M = {k: dict(a=[], b=[], aa=[], ab=[]) for k in keys}; cnt = {k: 0 for k in keys}
    for j, lv in enumerate(lam):
        a_, s_ = float(sched.alpha(lv)), float(sched.sigma(lv))
        for k, x0 in batches:
            z = torch.randn(x0.shape, generator=g, device=dev, dtype=x0.dtype)
            x = a_ * x0 + s_ * z; lt = torch.full((x0.shape[0],), float(lv), device=dev, dtype=x0.dtype)
            eps, ed = eps_and_total_derivative(eps_fn_of(k), x, lt, sched)
            lj = torch.as_tensor(l[j], dtype=torch.float64, device=dev); ldj = torch.as_tensor(l_d[j], dtype=torch.float64, device=dev)
            xd, ep, edd = x.double(), eps.double(), ed.double()
            A = (s_ * ep - lj * xd) / a_
            Bv = np.exp(-lv) * ((lj - 1) * ep + edd) - ldj * xd / a_
            for nm, t in (('a', A), ('b', Bv), ('aa', A * A), ('ab', A * Bv)):
                sm, c = _red(t, reduce); M[k][nm].append(sm.cpu().numpy())
            cnt[k] = c
        if log and (j % 200 == 0 or j == n - 1):
            log(f'EMS pass f: {j + 1}/{n}')
    mom = {nm: sum(np.stack(M[k][nm]) for k in keys) / sum(cnt[k] for k in keys) for nm in ('a', 'b', 'aa', 'ab')}
    s, ng = s_of(mom); b = mom['b'] - s * mom['a']
    per = {}
    for k in keys:
        mk = {nm: np.stack(M[k][nm]) / cnt[k] for nm in M[k]}
        sk, _ = s_of(mk)
        per[k] = dict(l=per_l[k], s=sk, b=mk['b'] - sk * mk['a'], n=cnt[k])
    for nm, v in (('l', l), ('s', s), ('b', b)):
        if not np.all(np.isfinite(v)):
            raise ValueError(f'EMS {nm}: non-finite values')
    return dict(lam=np.asarray(lam, np.float64), l=l, l_d=l_d, s=s, b=b, per_entry=per, moments=mom, n_var_guard=ng)


VAR_REL = 1e-12


def s_of(m):
    """s = Cov(a, b) / Var(a). GUARD (not in the official code, which divides unconditionally): where Var(a) <=
    VAR_REL * E[a^2] (a constant: the linear part already captures the model exactly, e.g. a Gaussian toy with
    per-dimension l) s is set to 0; the number of guarded entries is returned and reported."""
    var = m['aa'] - m['a'] ** 2; bad = ~(var > VAR_REL * np.maximum(m['aa'], 1e-300))
    s = np.where(bad, 0., (m['ab'] - m['a'] * m['b']) / np.where(bad, 1., var))
    return s, int(bad.sum())


def save(path, ems, meta):
    import json
    import os
    flat = dict(lam=ems['lam'], l=ems['l'], l_d=ems['l_d'], s=ems['s'], b=ems['b'])
    for k, d in ems['per_entry'].items():
        for nm in ('l', 's', 'b'):
            flat[f'per_{k}_{nm}'] = d[nm]
    for nm, v in ems['moments'].items():
        flat[f'mom_{nm}'] = v
    flat['meta'] = np.array(json.dumps(meta, sort_keys=True, default=float))
    tmp = str(path) + '.tmp.npz'; np.savez(tmp, **flat); os.replace(tmp, path)


def load(path):
    import json
    z = np.load(path, allow_pickle=False)
    return dict(lam=z['lam'], l=z['l'], l_d=z['l_d'], s=z['s'], b=z['b']), json.loads(str(z['meta']))
