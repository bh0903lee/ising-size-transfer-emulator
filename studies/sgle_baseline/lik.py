"""N17 likelihood stage (PLAN.md section 5.2-5.3): Gaussian quasi-likelihood of coarse frame pairs at lag 1 block.

Observed field = identity on the 5 values y = (v - 2) / 2. Per site, conditionally on the previous frame:
  L1 (Euler-Maruyama):  y' ~ N(mu, s2),  mu = y + b,  s2 = 2 G,         b = G f(y), f = -dF/dpsi
  L2 (finite-lag):      mu = y + b phi1(lam) + 1/2 [G K1 nn(b) + G K2 dg(b) - G^2 V'''(y)],
                        s2 = 2 G phi1(2 lam),  lam = d b_i / d y_i = -G [V''(y) + 4 (K1 + K2)],  phi1(x) = expm1(x) / x
  i.e. the second-order stochastic Taylor (Kessler 1997) mean with its self term b (1 + lam / 2) resummed by local
  linearisation (Ozaki / Shoji) so that stiff sites do not overshoot, and the local-linearisation (OU) variance.
  L0 (diagnostic, convex): per-temperature OLS of dy on [y, y^3, nn - 4y, dg - 4y].
Total objective = w_eq * mean_site NLL(eq pairs) + w_q * mean_site NLL(quench pairs) (w_q = 0.25).
On the 5-point support only the psi and psi^3 force coefficients are identifiable (PLAN 5.1): a6 = a8 = 0 here.
The quasi-NLL is NOT comparable with the emulator's categorical NLL.
"""
import math

import numpy as np
import torch
import torch.utils.checkpoint

import sgle

F64 = torch.float64
CHECKPOINT_RK = True   # gradient checkpointing of the moment-closure RK steps (identical values; less memory)
MC_K_MAX = 4096        # M06 (audit 2026-12-01): compute budget of the adaptive moment-closure substeps (512 x the default K = 8);
                       # a point that needs more is a numerical trial failure, never a silently truncated K


class NumericalTrialError(FloatingPointError):
    """M06: a predictable numerical failure of the objective at a parameter point (non-finite stiffness lam0, or the
    substep count it requires exceeds the budget). fit_lbfgs's closure turns it into its existing trial-point rejection;
    at the returned solution it propagates as a FloatingPointError (L2 -> recorded L1 fallback in n17.likelihood_stage).
    Only this class is caught: other errors (implementation bugs) still propagate."""
    def __init__(self, msg, kind):
        super().__init__(msg); self.kind = kind   # 'nonfinite_lam0' | 'substep_budget'


def dev():
    return sgle.DEV


def to_y(fr):
    """int8 contract values 0..4 -> (v - 2) / 2; float input (synthetic continuous data) passes through."""
    fr = fr.to(dev())
    return (fr.to(F64) - 2) / 2 if fr.dtype == torch.int8 else fr.to(F64)


def build_pairs(entries, stride, max_t=None):
    """entries [(frames int8 [nf,B,l,l], T [B], kind)] -> list of dict(y0, y1 int8 [n,B,l,l], T [B], kind)."""
    out = []
    for fr, T, kind in entries:
        nf = fr.shape[0] if max_t is None else min(fr.shape[0], max_t + 1)
        t = torch.arange(0, nf - 1, stride)
        out.append(dict(y0=fr[t], y1=fr[t + 1], T=torch.as_tensor(T, dtype=F64), kind=kind, l=fr.shape[-1]))
    return out


def n_sites(pairs):
    return {k: sum(p['y0'].numel() for p in pairs if p['kind'] == k) for k in ('eq', 'quench')}


# ------------------------------------------------------------------------------------------------ parameters

def pack_spec(nnn, deg=3):
    """Free parameters of the likelihood: polynomial coefficients of a2, a4, K1, (K2), lG."""
    keys = ['a2', 'la4', 'K1'] + (['K2'] if nnn else []) + ['lG']
    return dict(keys=keys, deg=deg)


def unpack(vec, spec):
    th, i, n = {}, 0, spec['deg'] + 1
    for k in spec['keys']:
        th[k] = vec[i:i + n]; i += n
    z = torch.zeros(n, dtype=vec.dtype)
    th.setdefault('K2', z)
    th['a6'] = torch.zeros((), dtype=vec.dtype); th['a8'] = torch.zeros((), dtype=vec.dtype)
    return th


def pack(th, spec):
    return torch.cat([torch.as_tensor(th[k], dtype=F64) for k in spec['keys']])


def th_to_json(th):
    return {k: (np.asarray(v.detach() if torch.is_tensor(v) else v, float).tolist()) for k, v in th.items()}


# ------------------------------------------------------------------------------------------------ objective

def _coef_frames(th, T, Tc):
    """Coefficients per chain, shaped [1, B, 1, 1] to broadcast over [n, B, l, l]; differentiable."""
    u = sgle.ufeat(T, Tc)
    c = {k: sgle.poly(th[k], u) for k in ('a2', 'K1', 'K2', 'lG')}
    c['a4'] = torch.exp(sgle.poly(th['la4'], u)) if 'la4' in th else sgle.poly(th['a4'], u)
    c['G'] = torch.exp(c.pop('lG'))
    c['a6'] = th['a6'] + 0 * u; c['a8'] = th['a8'] + 0 * u
    return {k: v.reshape(1, -1, 1, 1) for k, v in c.items()}


def phi1(x):
    small = x.abs() < 1e-6
    xs = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1 + x / 2, torch.expm1(xs) / xs)


def mc_steps(lam0, K, k_max=None):
    """M06: substep count max(K, ceil(2 lam0)) with explicit checks (no OverflowError / ValueError from ceil / int of a
    non-finite lam0; no silent truncation of a huge finite lam0)."""
    k_max = MC_K_MAX if k_max is None else k_max; lam0 = float(lam0)
    if not math.isfinite(lam0):
        raise NumericalTrialError(f'non-finite moment-closure stiffness lam0 = {lam0}', 'nonfinite_lam0')
    need = 2 * lam0
    if need > k_max:   # compared as a float first: int(ceil(.)) of a huge finite value is never formed
        raise NumericalTrialError(f'moment closure needs {need:.4g} > budget {k_max} substeps (lam0 = {lam0:.4g})', 'substep_budget')
    return max(K, int(math.ceil(need)))


def mc_moments(y, c, K, k_max=None):
    """Gaussian moment closure over one block, K RK4 substeps (cross-covariances neglected):
        dm/dt = G [f(m) - v V'''(m) / 2],   dv/dt = 2 lam(m) v + 2 G,   lam = -G [V''(m) + 4 (K1 + K2)],
    from m = y, v = 0 (f uses the neighbours' means). Agrees with the Kessler mean to O(lag^2)."""
    G = c['G']
    with torch.no_grad():   # adaptive substeps: |lam| dt <= 1/2 at the data (PLAN change log r1); never fewer than K
        lam0 = (G * (sgle.Vpp(y, c) + 4 * (c['K1'] + c['K2']))).abs().max()
        K = mc_steps(lam0, K, k_max)   # M06: finiteness + budget checked before ceil / int
    dt = 1. / K

    def rhs(m, v):
        lam = -G * (sgle.Vpp(m, c) + 4 * (c['K1'] + c['K2']))
        return G * (sgle.force(m, c) - .5 * v * sgle.Vppp(m, c)), 2 * lam * v + 2 * G
    def rk4(m, v):
        k1m, k1v = rhs(m, v); k2m, k2v = rhs(m + .5 * dt * k1m, v + .5 * dt * k1v)
        k3m, k3v = rhs(m + .5 * dt * k2m, v + .5 * dt * k2v); k4m, k4v = rhs(m + dt * k3m, v + dt * k3v)
        return m + dt / 6 * (k1m + 2 * k2m + 2 * k3m + k4m), v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    m, v = y, torch.zeros_like(y)
    ckpt = torch.is_grad_enabled() and CHECKPOINT_RK   # r3 (m13): recompute each RK step in backward (memory ~ 1 step)
    for _ in range(K):
        m, v = torch.utils.checkpoint.checkpoint(rk4, m, v, use_reentrant=False) if ckpt else rk4(m, v)
    return m, v


def site_nll(y, y1, c, mode, K=8, k_max=None):
    """Per-site Gaussian NLL [n, B, l, l] for one chunk. mode: 'em' (L1), 'kessler' (L2k), 'mc' (L2, primary)."""
    G = c['G']
    if mode == 'mc':
        mu, s2 = mc_moments(y, c, K, k_max)
        s2 = s2.clamp(min=1e-12)
        return .5 * (torch.log(2 * math.pi * s2) + (y1 - mu) ** 2 / s2)
    b = G * sgle.force(y, c)
    if mode == 'em':
        mu = y + b; s2 = 2 * G * torch.ones_like(y)
    elif mode == 'kessler':
        lam = -G * (sgle.Vpp(y, c) + 4 * (c['K1'] + c['K2']))
        mu = y + b * phi1(lam) + .5 * (G * c['K1'] * sgle.nn_sum(b) + G * c['K2'] * sgle.dg_sum(b) - G * G * sgle.Vppp(y, c))
        s2 = 2 * G * phi1(2 * lam)
    else:
        raise ValueError(mode)
    return .5 * (torch.log(2 * math.pi * s2) + (y1 - mu) ** 2 / s2)


def objective(th, pairs, Tc, mode, w_q=.25, chunk=64, backward=False, scale=1., K=8, k_max=None):
    """Weighted mean NLL; with backward=True accumulates gradients chunk by chunk (memory-bounded). Returns
    (total, per-kind mean) as floats."""
    ns = n_sites(pairs); w = {'eq': (1 - w_q) if ns['quench'] else 1., 'quench': w_q if ns['eq'] else 1.}
    tot = 0.; per = {'eq': 0., 'quench': 0.}
    for P in pairs:
        if ns[P['kind']] == 0:
            continue
        Td = P['T'].to(dev())
        for i in range(0, P['y0'].shape[0], chunk):
            c = _coef_frames({k: v.to(dev()) for k, v in th.items()}, Td, Tc)   # per chunk: no retained graph (r3, m13)
            y, y1 = to_y(P['y0'][i:i + chunk]), to_y(P['y1'][i:i + chunk])
            s = site_nll(y, y1, c, mode, K, k_max).sum()
            part = w[P['kind']] * s / ns[P['kind']] * scale
            if backward:
                part.backward()
            tot += part.item(); per[P['kind']] += s.item() / ns[P['kind']]
    return tot, per


GTOL = 1e-4   # pre-specified convergence criterion (r2a, M03): max |d objective / d parameter| at the returned point


def fit_lbfgs(th0, spec, pairs, Tc, mode, iters, w_q=.25, log=print, tol=1e-10, K=8, chunk=64, gtol=None, k_max=None):
    """L-BFGS (strong Wolfe) on the packed free parameters. Returns (th, history). history records (r2a, M03) the
    final objective and gradient (recomputed at the returned point), iterations / evaluations used, the budget, whether
    it was exhausted, the stop reason and `converged` = max |gradient| <= gtol (pre-specified, GTOL unless given)."""
    v = pack(th0, spec).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([v], lr=1, max_iter=iters, history_size=20, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-9, tolerance_change=tol)
    hist = []; rejected = [0]; rej_kind = {}

    def closure():
        opt.zero_grad()
        th = unpack(v, spec)
        try:
            tot, per = objective(th, pairs, Tc, mode, w_q, backward=True, K=K, chunk=chunk, k_max=k_max)
            bad = None if math.isfinite(tot) and v.grad is not None and torch.isfinite(v.grad).all() else 'nonfinite_objective'
        except NumericalTrialError as e:   # M06: explicit numerical-trial failure -> the same rejection as a non-finite value
            bad = e.kind
        if bad is not None:   # trial point outside the stable region:
            rej_kind[bad] = rej_kind.get(bad, 0) + 1
            v.grad = torch.zeros_like(v); hist.append(float('inf')); rejected[0] += 1   # reject it (line search shrinks)
            if rejected[0] > 50:
                raise FloatingPointError(f'non-finite {mode} objective (50 rejected trial points)')
            return torch.tensor(1e10, dtype=F64)
        hist.append(tot)
        if len(hist) % 10 == 1:
            log(f'  lbfgs[{mode}] eval {len(hist)}: {tot:.6f} {per}')
        return torch.tensor(tot, dtype=F64)
    opt.step(closure)
    th = {k: (t.detach().clone() if torch.is_tensor(t) else t) for k, t in unpack(v.detach(), spec).items()}
    fin = [x for x in hist if math.isfinite(x)]
    st = opt.state[opt._params[0]]; n_iter = int(st.get('n_iter', 0)); budget_hit = n_iter >= iters
    w = pack(th, spec).clone().requires_grad_(True)
    final, _ = objective(unpack(w, spec), pairs, Tc, mode, w_q, backward=True, K=K, chunk=chunk, k_max=k_max)   # NumericalTrialError propagates (M06)
    if not math.isfinite(final) or w.grad is None or not torch.isfinite(w.grad).all():
        raise FloatingPointError(f'non-finite {mode} objective at the L-BFGS solution')
    gmax = float(w.grad.abs().max()); g = GTOL if gtol is None else gtol; conv = gmax <= g
    reason = 'gradient tolerance met' if conv else ('iteration budget exhausted' if budget_hit else 'stopped by tolerance_change / line search before the gradient tolerance')
    return th, dict(n_evals=len(hist), n_rejected=rejected[0], rejected_by_kind=dict(rej_kind), first=fin[0] if fin else None, last=final, n_iter=n_iter, max_iter=iters,
                    budget_exhausted=bool(budget_hit), grad_max_abs=gmax, gtol=g, converged=bool(conv), stop_reason=reason)


def choose_base(L):
    """Pre-specified likelihood base (r2a, M03; PLAN 5.3): the L2 (moment closure) solution if it is finite and
    converged (gradient criterion); else the L1 solution if converged; else the L2 solution, labelled budget-limited.
    L: dict of stage records with 'opt' (fit_lbfgs history) and the key of the final L2 ('L2' entry name)."""
    l2 = L.get('L2_final'); l1 = L.get('L1_em')
    if l2 is not None and l2['opt'].get('converged'):
        return 'L2', False
    if l1 is not None and l1['opt'].get('converged'):
        return 'L1', False
    if l2 is not None:
        return 'L2', True
    return 'L1', True


# ------------------------------------------------------------------------------------------------ L0 (convex)

def ols_by_T(pairs, nnn, chunk=64):
    """Per-temperature OLS (Euler-Maruyama, unit lag). Keys (kind, T). Returns dict of rows with the implied
    coefficients a2, a4, K1, K2, G (per temperature, no smoothing) and n."""
    acc = {}
    for P in pairs:
        Tn = P['T'].cpu().numpy()
        for i in range(0, P['y0'].shape[0], chunk):
            y, y1 = to_y(P['y0'][i:i + chunk]), to_y(P['y1'][i:i + chunk]); d = y1 - y
            cols = [y, y ** 3, sgle.nn_sum(y) - 4 * y] + ([sgle.dg_sum(y) - 4 * y] if nnn else [])
            X = torch.stack(cols, -1)                         # [n, B, l, l, k]
            XtX = torch.einsum('nbijk,nbijm->bkm', X, X); Xtd = torch.einsum('nbijk,nbij->bk', X, d)
            XtX, Xtd = XtX.cpu(), Xtd.cpu()
            dd = (d * d).sum((0, 2, 3)).cpu(); nn = torch.full((len(Tn),), float(d[:, 0].numel()), dtype=F64)
            for t in np.unique(Tn):
                sel = torch.as_tensor(Tn == t); key = (P['kind'], round(float(t), 7))
                a = acc.setdefault(key, [0, 0, 0, 0])
                a[0] = a[0] + XtX[sel].sum(0); a[1] = a[1] + Xtd[sel].sum(0); a[2] = a[2] + dd[sel].sum(); a[3] += float(nn[sel].sum())
    rows = {}
    for key, (XtX, Xtd, dd, n) in sorted(acc.items()):
        beta = torch.linalg.solve(XtX, Xtd); rss = float(dd - 2 * beta @ Xtd + beta @ XtX @ beta)
        G = rss / n / 2
        r = dict(kind=key[0], T=key[1], n=n, G=G, a2=-float(beta[0]) / G, a4=-float(beta[1]) / G, K1=float(beta[2]) / G,
                 K2=float(beta[3]) / G if nnn else 0., resid_var=rss / n)
        rows[f'{key[0]}|{key[1]}'] = r
    return rows


def poly_init(rows, Tc, nnn, deg=3):
    """Least-squares cubic-in-u fit of the per-temperature equilibrium OLS coefficients (log G for the mobility)."""
    eq = [r for r in rows.values() if r['kind'] == 'eq']
    u = np.array([float(sgle.ufeat(torch.tensor(r['T'], dtype=F64), Tc)) for r in eq])
    A = np.vander(u, deg + 1, increasing=True); th = {}
    for k in ('a2', 'K1', 'K2', 'lG'):
        yk = np.array([math.log(r['G']) if k == 'lG' else r[k] for r in eq])
        th[k] = torch.as_tensor(np.linalg.lstsq(A, yk, rcond=None)[0], dtype=F64)
    pos = np.array([r['a4'] > 0 for r in eq])
    th['la4'] = torch.as_tensor(np.linalg.lstsq(A[pos], np.log([r['a4'] for r in np.array(eq)[pos]]), rcond=None)[0], dtype=F64)
    if not nnn:
        th['K2'] = torch.zeros(deg + 1, dtype=F64)
    th['a6'] = torch.zeros((), dtype=F64); th['a8'] = torch.zeros((), dtype=F64)
    return th


def a4_positive(th, Tc, T_range=(1.6, 3.6), n=201):
    if 'la4' in th:
        return True
    T = torch.linspace(T_range[0], T_range[1], n, dtype=F64)
    return bool((sgle.poly(torch.as_tensor(th['a4'], dtype=F64), sgle.ufeat(T, Tc)) > 0).all())
