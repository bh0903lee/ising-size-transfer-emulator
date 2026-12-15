"""Convex maximum-likelihood fit of a kernel on contract training chains (PLAN.md section 4).

Objective (the expectation of the emulator's training loss, h2hlib.kernels.train_kernel, over its sampling scheme):
    J(theta) = sum_e w_e NLL_e(theta) + lam sum_{i not intercept} (s_i theta_i)^2,
    w_e = (1 - qf) / n_eq for equilibrium entries, qf / n_q for quench entries (qf = quench_fraction = 0.25),
    NLL_e = mean per-site NLL over a FIXED subsample of n_frames target frames of entry e (all training chains of the
    entry; target index t >= 2 as first_target in train_kernel; input = frame t - 1),
drawn without replacement by RandomState(seed + 7919 e).

Standardised penalty (audit r1 S2). s_i = sqrt(sum_e w_e mean_sites (t^d psi_f)^2) is the root-mean-square of the regressor
of coefficient i on the fit subsample (training chains only; LocalKernel; s_i = 1 for models without a feature layout, i.e.
B0 = ParamKernel), so lam penalises the coefficients of unit-RMS regressors; the intercepts (constant feature at t^0;
ParamKernel: alpha[:, 0]) are not penalised. The optimiser works in u = s * theta (a diagonal preconditioner); the MODEL
stores theta and contains no normalisation, so the exact Z2 equivariance and the B0 correspondence are untouched.

Convergence (audit r1 B2). L-BFGS-B (scipy) from theta = 0. A fit is ACCEPTED as converged iff
    (a) scipy reports success (projected gradient <= gtol or relative decrease <= ftol), or
    (b) J decreased by less than tol_window (1e-6) over the last `window` (100) iterations.
A line-search stop without (a) or (b) restarts the optimiser from the current point (at most max_restarts times);
reaching maxiter iterations in total without (a) or (b) leaves converged = False (lk.py continues such a fit from the
saved coefficients when the candidate is run again, and select never chooses an unconverged candidate).
"""
import hashlib
import time

import numpy as np
import torch
from scipy.optimize import minimize

DEFAULT_OPT = dict(maxiter=20000, maxcor=30, ftol=1e-13, gtol=1e-7, window=100, tol_window=1e-6, max_restarts=5)
RULE = 'converged iff scipy success (pgtol / ftol) or J decrease over the last `window` iterations < tol_window'


def fit_data(entries, n_frames, seed, device, first_target=2):
    """entries: [(frames int8 [nf, B, l, l] cpu, T [B], kind)] (training chains). Returns list of dicts on device."""
    out = []
    for e, (fr, T, kind) in enumerate(entries):
        nf = fr.shape[0]; rs = np.random.RandomState(seed + 7919 * e)
        idx = np.sort(rs.choice(np.arange(first_target, nf), size=min(n_frames, nf - first_target), replace=False))
        it = torch.as_tensor(idx)
        out.append(dict(prev=fr[it - 1].to(device), tgt=fr[it].to(device), T=torch.as_tensor(T, dtype=torch.float32).to(device),
                        kind=kind, l=fr.shape[-1], B=fr.shape[1], idx=idx,
                        idx_sha256=hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()))
    return out


def weights_of(data, qf):
    ne = sum(d['kind'] == 'eq' for d in data); nq = sum(d['kind'] == 'quench' for d in data)
    if not ne:
        raise ValueError('at least one equilibrium entry is required')
    return [((1 - qf) / ne if nq else 1. / ne) if d['kind'] == 'eq' else qf / nq for d in data]


def _chunks(d, chunk_sites, dtype):
    n, B, l = d['prev'].shape[0], d['B'], d['l']; fpc = max(1, int(chunk_sites) // (B * l * l))
    for i in range(0, n, fpc):
        k = min(fpc, n - i)
        p = (d['prev'][i:i + k].reshape(-1, l, l).to(dtype) - 2) / 2
        tg = d['tgt'][i:i + k].reshape(-1, l, l).long()
        yield p, d['T'].to(dtype).repeat(k), tg, k * B * l * l  # frame-major flattening: chain index f * B + b; T in the fit dtype


def nll_sums(model, d, chunk_sites, dtype):
    """Yields (per-chunk NLL sum tensor (graph attached), n sites) over the subsample of one entry."""
    l = d['l']
    for p, T, tg, n in _chunks(d, chunk_sites, dtype):
        if hasattr(model, 'nll_sum_per_chain'):
            s = model.nll_sum_per_chain(p[:, None], T, tg)
        else:                                                  # e.g. h2hlib ParamKernel (B0): mean per site per chain
            s = model.nll_per_chain(p[:, None], T, tg) * (l * l)
        yield s.double().sum(), n


def data_nll(model, data, qf, chunk_sites=4e6, grad=False):
    """Weighted data part of J (and per-entry mean NLLs). With grad=True gradients are accumulated in .grad."""
    w = weights_of(data, qf); dtype = next(model.parameters()).dtype; tot = 0.; per = []
    for we, d in zip(w, data):
        n_sites = d['prev'].shape[0] * d['B'] * d['l'] ** 2; s_e = 0.
        for s, _ in nll_sums(model, d, chunk_sites, dtype):
            if grad:
                (s * (we / n_sites)).backward()
            s_e += float(s.detach())
        per.append(s_e / n_sites); tot += we * s_e / n_sites
    return tot, per


def get_vec(model):
    return torch.cat([p.detach().reshape(-1).double() for p in model.parameters()]).cpu().numpy()


def set_vec(model, x):
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel(); p.copy_(torch.as_tensor(x[i:i + n]).view_as(p).to(p.dtype)); i += n


def penalty_mask(model):
    """1 for penalised coefficients, 0 for the intercepts and for the unused (masked) degree slots; get_vec order."""
    out = []
    for name, p in model.named_parameters():
        m = torch.ones(p.shape, dtype=torch.float64)
        if hasattr(model, 'stage_feats'):
            k = int(name.split('.')[-1]); m = getattr(model, f'mask{k}').detach().cpu().double().expand(p.shape).clone()
            for i, (f, _, _) in enumerate(model.stage_feats[k]):
                if f == '1':
                    m[i, 0] = 0
        elif name == 'alpha':                                 # ParamKernel: alpha[i, 0] are the t^0 class offsets
            m[:, 0] = 0
        out.append(m.reshape(-1))
    return torch.cat(out).numpy()


@torch.no_grad()
def param_scales(model, data, qf, chunk_sites=4e6):
    """RMS of every coefficient's regressor on the fit subsample (module docstring), get_vec order; 1 where undefined."""
    if not hasattr(model, 'feature_sq_sums'):
        return np.ones(len(get_vec(model)))
    w = weights_of(data, qf); dtype = next(model.parameters()).dtype; nst = len(model.W)
    acc = [torch.zeros(model.W[k].shape[:2], dtype=torch.float64, device=model.W[k].device) for k in range(nst)]
    for we, d in zip(w, data):
        ent = [torch.zeros_like(a) for a in acc]; cnt = [0] * nst
        for p, T, tg, _ in _chunks(d, chunk_sites, dtype):
            new = (tg.to(dtype) - 2) / 2
            for k in range(nst):
                s, n = model.feature_sq_sums(p, T, new, k); ent[k] += s; cnt[k] += n
        for k in range(nst):
            acc[k] += we * ent[k] / cnt[k]
    out = []
    for k in range(nst):
        s = acc[k].sqrt() * getattr(model, f'mask{k}')[:, :, 0].double(); s = torch.where(s > 1e-12, s, torch.ones_like(s))
        out.append(s[:, :, None].expand(model.W[k].shape).reshape(-1).cpu())
    return torch.cat(out).numpy()


def objective(model, data, lam, qf, chunk_sites=4e6, scale=None, pen=None):
    """(J, grad wrt theta [float64], data part, per-entry NLL). scale = s (default 1), pen = penalty mask (default
    penalty_mask(model))."""
    model.zero_grad(set_to_none=False)
    for p in model.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    tot, per = data_nll(model, data, qf, chunk_sites, grad=True)
    g = torch.cat([p.grad.reshape(-1).double() for p in model.parameters()]).cpu().numpy(); reg = 0.
    if lam:
        th = get_vec(model); s = np.ones_like(th) if scale is None else scale; pm = penalty_mask(model) if pen is None else pen
        reg = lam * float(np.sum(pm * (s * th) ** 2)); g = g + 2 * lam * pm * s * s * th
    return tot + reg, g, tot, per


def window_ok(hist, window, tol):
    return len(hist) > window and hist[-1 - window] - hist[-1] < tol


def fit(model, data, lam, qf=.25, opt=None, chunk_sites=4e6, log=None, warm=None):
    """Minimise J from theta = 0 (or continue from warm = dict(x=theta, nit=..., nfev=...)). Returns a record."""
    opt = {**DEFAULT_OPT, **(opt or {})}; t0 = time.time(); calls = [0]
    scale = param_scales(model, data, qf, chunk_sites); pen = penalty_mask(model)
    th0 = np.zeros_like(scale) if warm is None else np.asarray(warm['x'], float).copy()
    nit0 = 0 if warm is None else int(warm.get('nit', 0)); nfev0 = 0 if warm is None else int(warm.get('nfev', 0))
    hist = []; u = th0 * scale; nit = 0; restarts = 0; converged = False; why = ''; msgs = []

    def fun(v):
        set_vec(model, v / scale); f, g, _, _ = objective(model, data, lam, qf, chunk_sites, scale, pen); calls[0] += 1
        return f, g / scale

    def cb(intermediate_result):
        hist.append(float(intermediate_result.fun))
        if log and len(hist) % 50 == 0:
            log(f'  iter {nit0 + len(hist)} J {hist[-1]:.8f} dJ/{opt["window"]} {hist[-1 - opt["window"]] - hist[-1] if len(hist) > opt["window"] else float("nan"):.2e} ({time.time() - t0:.0f} s)')
        if window_ok(hist, opt['window'], opt['tol_window']):
            raise StopIteration
    model.train()
    while True:
        left = opt['maxiter'] - len(hist)
        if left <= 0:
            why = 'maxiter'; break
        n_before = len(hist)
        r = minimize(fun, u, jac=True, method='L-BFGS-B', callback=cb,
                     options=dict(maxiter=left, maxfun=10 * left + 100, maxcor=opt['maxcor'], ftol=opt['ftol'], gtol=opt['gtol']))
        u = np.asarray(r.x, float); msgs.append(str(r.message))
        if window_ok(hist, opt['window'], opt['tol_window']):
            converged = True; why = 'window'; break
        if r.success:
            converged = True; why = 'scipy'; break
        if len(hist) >= opt['maxiter']:
            why = 'maxiter'; break
        restarts += 1                                           # line-search stop: restart from the current point
        if restarts > opt['max_restarts'] or len(hist) == n_before:
            why = 'line search stopped without progress'; break
    nit = len(hist)
    set_vec(model, u / scale); model.eval()
    f, g, tot, per = objective(model, data, lam, qf, chunk_sites, scale, pen); model.zero_grad(set_to_none=True)
    gu = g / scale
    return dict(J=float(f), train_nll=float(tot), train_nll_per_entry=per, lam=lam, quench_fraction=qf, nit=nit0 + nit, nfev=nfev0 + calls[0],
                converged=bool(converged), stop=why, rule=RULE, restarts=restarts, success=bool(converged), message='; '.join(msgs[-2:]),
                dJ_window=float(hist[-1 - opt['window']] - hist[-1]) if len(hist) > opt['window'] else None,
                J_hist_every50=[hist[i] for i in range(49, len(hist), 50)],
                grad_max_scaled=float(np.abs(gu).max()), grad_norm_scaled=float(np.linalg.norm(gu)),
                n_vec=int(len(u)), n_penalised=int(pen.sum()), scale_min=float(scale.min()), scale_max=float(scale.max()),
                scale_sha256=hashlib.sha256(np.ascontiguousarray(scale).tobytes()).hexdigest(),
                penalty='lam * sum over non-intercept coefficients of (RMS(regressor) * theta)^2; RMS on the fit subsample',
                fit_s=time.time() - t0, warm_start=warm is not None, optimizer=dict(method='scipy L-BFGS-B, variables u = RMS * theta', **opt),
                frames=[dict(kind=d['kind'], l=d['l'], B=d['B'], n=int(len(d['idx'])), idx_sha256=d['idx_sha256']) for d in data])
