"""Fitting the TDGL baseline from the matched-comparison contract only (L <= 24 coarse frames + known Tc).  POST-HOC, EXPLORATORY.

Every function here receives contract arrays or model simulations; none takes a path to a driven-protocols output file. The rules (targets,
weights, boxes, budgets, selection) are fixed in the study plan (record A registration/baseline_tdgl) and in the 'fit' block of the config.

TARGETS (contract_targets)
  static  per equilibrium cell (tag wide/fine, L, T): log<m^2>, U4, <e_c>, q2 = <y_I^2>; chain-group jackknife SEs.
  quench  per L: log<m^2>(k) of the critical quench (infinite-T start, T = Tq) at log-spaced blocks 1..K_q.
  tau     per closed equilibrium cell: log tau_int(m^2) in blocks (Contract.eq_cells, closed cells only).
STATIC FIT  theta_s = (a0, a1, b, K) in a prespecified box, sigmoid-reparametrised; loss = mean over cells and the four
  observables of r^2, r = (model - data) / sqrt(se_d^2 + se_m^2 + s_obs^2); model = exact Metropolis sampling of
  exp(-beta F) with common random numbers (fixed RNG labels, so the loss is a deterministic function of theta);
  Sobol design (n_sobol points) -> Nelder-Mead from the best point (maxfev) -> final re-evaluation with a fresh RNG
  label and doubled chains (reported residuals).
KINETIC FIT (theta_s fixed)  gamma0, g1 by least squares on (i) quench log m^2 curves and (ii) log tau_int; the model
  is simulated ONCE per size at the fine Euler step and mapped to blocks by the Langevin-time rescaling
  s = gamma(T) k (exact for fixed T), so the (gamma0, g1) grid search needs no re-simulation.
  Variant selection (contract-internal validation): constant mobility (g1 = 0) vs Arrhenius-like (g1 free), each fitted
  on L in fit_sizes_val and scored on the held-out size; the lower held-out loss wins, ties (< tie_rel) -> g1 = 0.
  The chosen variant is refitted on all contract sizes. NOTE: L24 is held out ONLY for this kinetic
  variant choice; the static coefficients were already fitted on all contract sizes including L24, so this is not a
  size holdout of the whole model.
INTEGRATOR CHECK  the production integrator (checkerboard MALA, tdgl.langevin) has exact statics; its dynamics are
  checked for convergence in h: smallest-size quench curve at h/2 vs h (mapped with the fitted gamma0), mean
  |d log m^2| <= int_tol_dyn; on failure h_max is halved and the kinetic fit repeated (at most max_halvings times).
  The comparison is made only on the data blocks whose Langevin time lies inside BOTH simulated ranges (no end-value
  extension); a max_substeps cap is recorded per run. This is a check at one small size and one temperature (Tq); it
  does not by itself guarantee dynamic accuracy over the whole protocol temperature range or at L = 128.
GATES (kinetic_gates)  integrator resolved, finite positive mobility on the checked T range, quench
  mapping of the chosen gamma0 covered by every simulated quench range, model tau support (closed-cell fraction and at
  least one closed cell per size). A failed gate is a hard stop in main mode (tdgl_pipeline.stage_fit).
"""
import math

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import qmc

from h2hlib.sim import DEV, TAU, coarse_energy, gen
from h2hlib.stats import tau_int

import tdgl

OBS = ('lm2', 'U4', 'ec', 'q2')


# ------------------------------------------------------------------------------------------------ targets

def _group_stats(m2c, m4c, ecc, q2c, groups):
    """Cell statistics from per-chain time means [C] with a delete-one-group jackknife SE."""
    def stat(i):
        m2, m4 = m2c[i].mean(), m4c[i].mean()
        return np.array([math.log(m2), 1 - m4 / (3 * m2 ** 2), ecc[i].mean(), q2c[i].mean()])
    C = len(m2c); full = stat(np.arange(C)); idx = np.array_split(np.arange(C), groups)
    jk = np.array([stat(np.setdiff1d(np.arange(C), g)) for g in idx]); G = len(idx)
    se = np.sqrt((G - 1) / G * ((jk - jk.mean(0)) ** 2).sum(0))
    return full, se


def chain_means_from_frames(frames, chunk=200):
    """Per-chain time means of m^2, m^4, e_c, q2 from int8 frames [nf, B, l, l] (value 2y + 2)."""
    nf, B = frames.shape[:2]; acc = np.zeros((4, B))
    for i in range(0, nf, chunk):
        y = (frames[i:i + chunk].float() - 2) / 2
        m = y.mean((2, 3)).double()
        ec = torch.stack([coarse_energy(y[j]) for j in range(y.shape[0])]).double()
        q2 = (y ** 2).mean((2, 3)).double()
        acc += torch.stack([(m ** 2).sum(0), (m ** 4).sum(0), ec.sum(0), q2.sum(0)]).numpy()
    return acc / nf


def contract_targets(C, cfg_fit):
    """All fit targets from a Contract object (h2hlib.contract.Contract). Returns a plain dict of numpy arrays."""
    G = cfg_fit['jk_groups']; st = dict(L=[], T=[], tag=[], val=[], se=[]); tau = dict(L=[], T=[], ltau=[]); tau_drop = []
    for L in C.sizes:
        for tag in ('wide', 'fine'):
            d = C.load(f'eq_{tag}_L{L}'); Cn = d['chains']; cm = chain_means_from_frames(d['frames'])
            for i, T in enumerate(d['grid']):
                sl = slice(i * Cn, (i + 1) * Cn); v, s = _group_stats(*(cm[j, sl] for j in range(4)), G)
                st['L'].append(L); st['T'].append(T); st['tag'].append(tag); st['val'].append(v); st['se'].append(s)
            c = C.eq_cells(tag, L)
            for T, ta, closed in zip(c['T'], c['tau_m2'], c['tau_closed']):
                if closed and np.isfinite(ta) and ta > 0:
                    tau['L'].append(L); tau['T'].append(float(T)); tau['ltau'].append(math.log(ta))
                else:
                    tau_drop.append(dict(L=int(L), T=float(T), tag=tag))
    Kq = cfg_fit['quench_blocks']; ks = np.unique(np.round(np.geomspace(1, Kq, cfg_fit['quench_points'])).astype(int))
    q = dict(k=ks, Tq=None)
    for L in C.sizes:
        d = C.load(f'quench_L{L}')                              # frame k = state after k blocks (frame 0 = start)
        m = ((d['frames'][torch.as_tensor(ks)].float() - 2) / 2).mean((2, 3)).double().numpy()
        q['Tq'] = float(d['grid'][0]); m2 = m ** 2
        mean = m2.mean(1); se = m2.std(1, ddof=1) / math.sqrt(m2.shape[1])
        q[f'lm2_L{L}'] = np.log(mean); q[f'se_L{L}'] = se / mean
        q[f'y0_L{L}'] = ((d['frames'][0, :cfg_fit['quench_chains']].float() - 2) / 2).numpy()
    return dict(static=dict(L=np.array(st['L']), T=np.array(st['T']), tag=np.array(st['tag']),
                            val=np.array(st['val']), se=np.array(st['se'])),
                tau={k: np.array(v) for k, v in tau.items()}, tau_data_dropped=tau_drop, quench=q, sizes=list(C.sizes))


# ------------------------------------------------------------------------------------------------ static fit

def box_map(z, box):
    lo = np.array([box[k][0] for k in tdgl.STATIC]); hi = np.array([box[k][1] for k in tdgl.STATIC])
    return dict(zip(tdgl.STATIC, lo + (hi - lo) / (1 + np.exp(-np.asarray(z, float)))))


def box_unmap(th, box):
    out = []
    for k in tdgl.STATIC:
        lo, hi = box[k]; f = np.clip((th[k] - lo) / (hi - lo), 1e-6, 1 - 1e-6); out.append(math.log(f / (1 - f)))
    return np.array(out)


def model_static(th, targ, Tc, sim, label):
    """Model cell statistics (same layout as targ['static']['val']) by exact sampling; CRN via the RNG label."""
    S = targ['static']; val = np.zeros_like(S['val']); se = np.zeros_like(S['se'])
    for L in sorted(set(S['L'].tolist())):
        sel = np.where(S['L'] == L)[0]; Ts = S['T'][sel]
        g = gen('b2_static', label, int(L))
        o = tdgl.static_sample(th, Ts, L // 2, sim['chains'], sim['n_eq'], sim['n_meas'], g, Tc)
        for j, i in enumerate(sel):
            val[i], se[i] = _group_stats(o['m2'][j], o['m4'][j], o['ec'][j], o['q2'][j], sim['jk_groups'])
    return val, se


def static_loss(val_m, se_m, targ, scales):
    S = targ['static']; s = np.array([scales[o] for o in OBS])
    r = (val_m - S['val']) / np.sqrt(S['se'] ** 2 + se_m ** 2 + s ** 2)
    r = np.where(np.isfinite(r), r, 1e3)
    return float(np.mean(r ** 2)), r


def fit_static(targ, cfg_fit, Tc, log=print):
    box = cfg_fit['box']; sim = cfg_fit['static_sim']; scales = cfg_fit['scales']; hist = []

    def loss_z(z):
        th = box_map(z, box)
        try:
            v, s = model_static(th, targ, Tc, sim, 'crn')
            L_, _ = static_loss(v, s, targ, scales)
        except FloatingPointError:
            L_ = 1e6
        hist.append(dict(th=th, loss=L_))
        if len(hist) % 10 == 0:
            log(f'  static eval {len(hist)} loss {L_:.4g} best {min(h["loss"] for h in hist):.4g}')
        return L_
    sob = qmc.Sobol(4, scramble=True, seed=cfg_fit['sobol_seed']).random(cfg_fit['n_sobol'])
    zs = [np.log(np.clip(u, 1e-4, 1 - 1e-4) / (1 - np.clip(u, 1e-4, 1 - 1e-4))) for u in sob]
    ls = [loss_z(z) for z in zs]; z0 = zs[int(np.argmin(ls))]
    res = minimize(loss_z, z0, method='Nelder-Mead', options=dict(maxfev=cfg_fit['nm_maxfev'], xatol=1e-3, fatol=1e-4))
    best = min(hist, key=lambda h: h['loss']); th = best['th']
    fin = dict(sim, chains=2 * sim['chains'])
    v, s = model_static(th, targ, Tc, fin, 'final'); Lf, r = static_loss(v, s, targ, scales)
    S = targ['static']
    resid = {o: dict(rms=float(np.sqrt(np.mean(r[:, j] ** 2))),
                     by_L={int(L): float(np.sqrt(np.mean(r[S['L'] == L, j] ** 2))) for L in sorted(set(S['L'].tolist()))})
             for j, o in enumerate(OBS)}
    at_edge = {k: bool(min(th[k] - box[k][0], box[k][1] - th[k]) < 1e-3 * (box[k][1] - box[k][0])) for k in tdgl.STATIC}
    return dict(theta={k: float(v_) for k, v_ in th.items()}, crn_loss=float(best['loss']), final_loss=Lf, residual_rms=resid,
                n_evals=len(hist), nm_message=str(res.message), at_box_edge=at_edge,
                model_val=v.tolist(), model_se=s.tolist()), hist


# ------------------------------------------------------------------------------------------------ kinetic fit

@torch.no_grad()
def model_quench(th_s, y0, Tq, Tc, h, s_max, n_rec, g, max_substeps):
    """Langevin quench at fixed T from the contract's own first quench frame y0 [C, l, l]. Records log<m^2> at n_rec
    geometrically spaced substep counts. Returns (s grid, log<m^2>(s), capped)."""
    phi = torch.as_tensor(y0, dtype=torch.float32, device=DEV); T = torch.full((phi.shape[0],), float(Tq), device=DEV)
    A, b, Kc = tdgl.coeffs(th_s, T, Tc); n_tot = min(int(math.ceil(s_max / h)), max_substeps)
    marks = np.unique(np.round(np.geomspace(1, n_tot, n_rec)).astype(int))
    s, lm = [0.], [math.log(float((phi.mean((1, 2)) ** 2).mean()))]; done = 0
    for mk in marks:
        phi = tdgl.langevin(phi, A, b, Kc, h, int(mk - done), g); done = int(mk)
        s.append(done * h); lm.append(math.log(float((phi.mean((1, 2)) ** 2).mean())))
    if not torch.isfinite(phi).all():
        raise FloatingPointError('quench run non-finite')
    return np.array(s), np.array(lm), bool(n_tot == max_substeps and n_tot * h < s_max)


def quench_resid(gam0, mq, targ, sizes):
    """Residuals of log m^2 over the quench points of the given sizes for mobility gam0 (rescaling s = gam0 k)."""
    q = targ['quench']; out = []
    for L in sizes:
        s, lm = mq[L]; sk = gam0 * q['k']
        pred = np.interp(np.log(sk), np.log(np.maximum(s[1:], 1e-12)), lm[1:], left=np.nan, right=np.nan)
        r = (pred - q[f'lm2_L{L}']) / np.sqrt(q[f'se_L{L}'] ** 2 + .05 ** 2)
        out.append(np.where(np.isfinite(r), r, 10.))      # beyond the simulated range: prespecified penalty residual
    return np.concatenate(out)


@torch.no_grad()
def model_tau(th_s, targ, Tc, cfg_kin, s_rec, h, label):
    """Euler (production integrator) equilibrium runs at every closed contract cell, started from exact Metropolis states.
    Returns per cell: log tau_int(m^2) in Langevin time, Euler statics (m2, q2, ec) and Metropolis statics for the check."""
    tt = targ['tau']; out = dict(L=[], T=[], ltau_s=[], closed=[], euler=[], metro=[])
    nsub = max(1, int(round(s_rec / h))); hh = s_rec / nsub
    for L in sorted(set(tt['L'].tolist())):
        sel = np.where(tt['L'] == L)[0]; Ts = tt['T'][sel]; C = cfg_kin['tau_chains']; g = gen('b2_tau', label, int(L))
        met, phi = tdgl.static_sample(th_s, Ts, L // 2, C, cfg_kin['tau_metro_eq'], cfg_kin['tau_metro_meas'], g, Tc, return_state=True)
        T = torch.as_tensor(Ts, dtype=torch.float32, device=DEV).repeat_interleave(C); A, b, Kc = tdgl.coeffs(th_s, T, Tc)
        phi = tdgl.langevin(phi, A, b, Kc, hh, nsub * cfg_kin['tau_burn_rec'], g)
        rec_m = []; q2 = torch.zeros(len(T), device=DEV); ec = torch.zeros(len(T), device=DEV)
        for _ in range(cfg_kin['tau_nrec']):
            phi = tdgl.langevin(phi, A, b, Kc, hh, nsub, g); rec_m.append(phi.mean((1, 2)))
            q2 += (phi ** 2).mean((1, 2)); ec += coarse_energy(phi)
        if not torch.isfinite(phi).all():
            raise FloatingPointError('tau run non-finite')
        M = torch.stack(rec_m).view(len(rec_m), len(Ts), C).cpu().double().numpy(); n = cfg_kin['tau_nrec']
        q2 = (q2 / n).view(len(Ts), C).cpu().double().numpy(); ec = (ec / n).view(len(Ts), C).cpu().double().numpy()
        for j, Tv in enumerate(Ts):
            ta, cl = tau_int(M[:, j] ** 2)
            out['L'].append(int(L)); out['T'].append(float(Tv)); out['closed'].append(bool(cl and np.isfinite(ta) and ta > 0))
            out['ltau_s'].append(math.log(ta * s_rec) if out['closed'][-1] else np.nan)
            out['euler'].append([math.log((M[:, j] ** 2).mean()), q2[j].mean(), ec[j].mean()])
            out['metro'].append([math.log(met['m2'][j].mean()), met['q2'][j].mean(), met['ec'][j].mean()])
    return {k: np.array(v) for k, v in out.items()}


def tau_resid(gam0, g1, mt, targ, sizes, Tc, scale):
    tt = targ['tau']; ok = np.isin(tt['L'], sizes) & mt['closed']
    pred = mt['ltau_s'][ok] - math.log(gam0) - g1 * (Tc / tt['T'][ok] - 1)
    return (pred - tt['ltau'][ok]) / scale


def kinetic_grid(mq, mt, targ, sizes, Tc, cfg_kin, g_hat, variant):
    """Grid least squares; loss = mean(quench r^2) + mean(tau r^2) (equal family weights). Returns (gamma0, g1, loss, edge)."""
    G0 = g_hat * np.exp(np.linspace(-math.log(cfg_kin['gamma_span']), math.log(cfg_kin['gamma_span']), cfg_kin['gamma_grid']))
    G1 = np.linspace(*cfg_kin['g1_range'], cfg_kin['g1_grid']) if variant == 'arrhenius' else np.array([0.])
    best = None
    for g0 in G0:
        qr = np.mean(quench_resid(g0, mq, targ, sizes) ** 2)
        for g1 in G1:
            tr = tau_resid(g0, g1, mt, targ, sizes, Tc, cfg_kin['tau_scale']); L_ = qr + (np.mean(tr ** 2) if len(tr) else 0.)
            if best is None or L_ < best[2]:
                best = (float(g0), float(g1), float(L_))
    edge = dict(gamma0=bool(best[0] in (G0[0], G0[-1])), g1=bool(variant == 'arrhenius' and best[1] in (G1[0], G1[-1])))
    return best + (edge,)


def heldout_loss(g0, g1, mq, mt, targ, sizes, Tc, cfg_kin):
    qr = np.mean(quench_resid(g0, mq, targ, sizes) ** 2); tr = tau_resid(g0, g1, mt, targ, sizes, Tc, cfg_kin['tau_scale'])
    return float(qr + (np.mean(tr ** 2) if len(tr) else 0.))


def fit_kinetic(th_s, targ, cfg_kin, Tc, h, log=print):
    """Full kinetic fit at Euler step h: pilot mobility, quench runs, tau runs, variant selection, final refit."""
    q = targ['quench']; sizes = targ['sizes']; Kq = int(q['k'][-1]); tdgl.ACC.update(n=0, acc=0.)
    # pilot gamma_hat: time at which the smallest size reaches the midpoint of its data log m^2 rise (blocks vs Langevin)
    L0 = min(sizes); lm_d = q[f'lm2_L{L0}']; level = .5 * (lm_d[0] + lm_d[-1]); k_mid = float(q['k'][np.argmax(lm_d >= level)])
    s0, l0, _ = model_quench(th_s, q[f'y0_L{L0}'], q['Tq'], Tc, h, cfg_kin['pilot_s_max'], cfg_kin['quench_nrec'], gen('b2_quench_pilot', L0),
                             cfg_kin['max_substeps'])
    reach = np.where(l0 >= level)[0]
    pilot_reached = bool(len(reach))
    s_mid = float(s0[reach[0]]) if len(reach) else float(s0[-1])
    g_hat = s_mid / k_mid; log(f'  kinetic pilot: k_mid {k_mid:.1f} blocks, s_mid {s_mid:.3f}, gamma_hat {g_hat:.4g} (reached {pilot_reached})')
    mq, capped = {}, {}
    for L in sizes:
        s_max = cfg_kin['gamma_span'] * g_hat * Kq * 1.05
        s, lm, cap = model_quench(th_s, q[f'y0_L{L}'], q['Tq'], Tc, h, s_max, cfg_kin['quench_nrec'], gen('b2_quench', L), cfg_kin['max_substeps'])
        mq[L] = (s, lm); capped[L] = cap
    mt = model_tau(th_s, targ, Tc, cfg_kin, s_rec=g_hat, h=h, label='tau')
    # contract-internal selection on the held-out size
    tr_sizes, ho = cfg_kin['fit_sizes_val'], cfg_kin['heldout_size']; sel = {}
    for v in ('constant', 'arrhenius'):
        g0, g1, Lfit, edge = kinetic_grid(mq, mt, targ, tr_sizes, Tc, cfg_kin, g_hat, v)
        sel[v] = dict(gamma0=g0, g1=g1, fit_loss=Lfit, heldout_loss=heldout_loss(g0, g1, mq, mt, targ, [ho], Tc, cfg_kin), edge=edge)
    a, c_ = sel['arrhenius']['heldout_loss'], sel['constant']['heldout_loss']
    chosen = 'arrhenius' if a < c_ * (1 - cfg_kin['tie_rel']) else 'constant'
    g0, g1, Lfin, edge = kinetic_grid(mq, mt, targ, sizes, Tc, cfg_kin, g_hat, chosen)
    # (a) statics sanity: production-integrator statics vs exact Metropolis on the tau cells (exact in expectation;
    #     reported only). (b) prespecified DYNAMIC convergence check: the smallest-size quench curve at h/2 vs h, mapped
    #     with the fitted gamma0 onto the data blocks: mean |d log m^2| <= int_tol_dyn, else the caller halves h.
    d = mt['euler'] - mt['metro']
    chk = dict(statics_mean_dlm2=float(d[:, 0].mean()), statics_mean_dq2=float(d[:, 1].mean()), statics_mean_dec=float(d[:, 2].mean()))
    s_h, l_h = mq[L0]
    s2, l2, cap2 = model_quench(th_s, q[f'y0_L{L0}'], q['Tq'], Tc, h / 2, s_h[-1], cfg_kin['quench_nrec'], gen('b2_quench', L0),
                                cfg_kin['max_substeps'])
    chk.update(integrator_compare(g0 * q['k'], (s_h, l_h, capped[L0]), (s2, l2, cap2), cfg_kin['int_tol_dyn']))
    acc = tdgl.ACC; chk['mala_acceptance'] = float(acc['acc']) / max(acc['n'], 1); chk['h'] = h; chk['h_half'] = h / 2
    qres = {int(L): float(np.sqrt(np.mean(quench_resid(g0, mq, targ, [L]) ** 2))) for L in sizes}
    tres = {int(L): float(np.sqrt(np.mean(tau_resid(g0, g1, mt, targ, [L], Tc, cfg_kin['tau_scale']) ** 2))) for L in sizes}
    cover = {int(L): range_covered(g0 * q['k'], mq[L][0]) for L in sizes}
    tt = targ['tau']
    tau_support = dict(n_data_cells=int(len(mt['closed'])), n_model_closed=int(mt['closed'].sum()),
                       by_L={int(L): dict(n=int((mt['L'] == L).sum()), n_model_closed=int((mt['closed'] & (mt['L'] == L)).sum()))
                             for L in sizes},
                       model_unclosed_dropped=[dict(L=int(a), T=float(b)) for a, b, c in zip(mt['L'], mt['T'], mt['closed']) if not c],
                       data_unclosed_dropped=list(targ.get('tau_data_dropped', [])),
                       heldout_size_cells_used=int(np.sum(np.isin(tt['L'], [ho]) & mt['closed'])) if len(tt['L']) else 0)
    return dict(h=h, gamma_hat=g_hat, pilot_reached=pilot_reached, quench_capped=capped, quench_cover_chosen=cover,
                selection=sel, chosen=chosen, gamma0=g0, g1=g1, final_loss=Lfin, at_grid_edge=edge, quench_resid_rms=qres,
                tau_resid_rms=tres, n_tau_cells_model_closed=int(mt['closed'].sum()), n_tau_cells=int(len(mt['closed'])),
                tau_support=tau_support, integrator_check=chk)


def range_covered(s_query, s_sim):
    """Is every query Langevin time inside the simulated record range s_sim[1:] (the interpolation domain)?"""
    s_query = np.asarray(s_query, float); s = np.asarray(s_sim, float)[1:]
    ok = bool(len(s) and np.all(np.isfinite(s_query)) and s_query.min() >= s[0] * (1 - 1e-9) and s_query.max() <= s[-1] * (1 + 1e-9))
    return dict(covered=ok, query=[float(np.nanmin(s_query)), float(np.nanmax(s_query))] if len(s_query) else None,
                simulated=[float(s[0]), float(s[-1])] if len(s) else None)


def integrator_compare(s_query, run_h, run_h2, tol):
    """h vs h/2 comparison of log<m^2> at the query Langevin times. Only points inside BOTH simulated ranges count (no
    np.interp end-value extension); the comparison passes only if the whole query interval is covered by both runs, the
    error is finite and <= tol. max_substeps caps are recorded (a cap that truncates the range fails via coverage)."""
    (s_h, l_h, cap_h), (s2, l2, cap2) = run_h, run_h2
    ls = np.log(np.asarray(s_query, float))
    cov_h, cov_2 = range_covered(s_query, s_h), range_covered(s_query, s2)
    a_ = np.interp(ls, np.log(np.maximum(s_h[1:], 1e-300)), l_h[1:], left=np.nan, right=np.nan)
    b_ = np.interp(ls, np.log(np.maximum(s2[1:], 1e-300)), l2[1:], left=np.nan, right=np.nan)
    d = np.abs(a_ - b_)
    err = float(np.mean(d)) if cov_h['covered'] and cov_2['covered'] and np.all(np.isfinite(d)) else float('nan')
    reasons = []
    if not cov_h['covered']:
        reasons.append('comparison interval not covered by the h run' + (' (max_substeps cap)' if cap_h else ''))
    if not cov_2['covered']:
        reasons.append('comparison interval not covered by the h/2 run' + (' (max_substeps cap)' if cap2 else ''))
    if not math.isfinite(err):
        reasons.append('non-finite h vs h/2 error')
    elif err > tol:
        reasons.append(f'h vs h/2 error {err:.4g} > int_tol_dyn {tol}')
    return dict(dyn_mean_abs_dlm2_half_h=err, n_compare_points=int(np.isfinite(d).sum()), n_query_points=int(len(ls)),
                capped_h=bool(cap_h), capped_h_half=bool(cap2), cover_h=cov_h, cover_h_half=cov_2,
                passed=not reasons, fail_reasons=reasons)


def kinetic_gates(kin, th, Tc, T_range, min_closed_frac):
    """Hard gates of a finished kinetic fit. Returns dict(passed, reasons)."""
    reasons = []
    if not kin['integrator_check']['passed']:
        reasons.append('integrator unresolved: ' + '; '.join(kin['integrator_check'].get('fail_reasons', ['check failed'])))
    g0, g1 = kin['gamma0'], kin['g1']
    if not (math.isfinite(g0) and g0 > 0 and math.isfinite(g1)):
        reasons.append(f'non-finite or non-positive mobility gamma0={g0} g1={g1}')
    else:
        gam = [g0 * math.exp(g1 * (Tc / T - 1)) for T in np.linspace(min(T_range), max(T_range), 25)]
        if not all(math.isfinite(x) and x > 0 for x in gam):
            reasons.append('gamma(T) non-finite or non-positive on T_range_check')
    if not all(math.isfinite(th[k]) for k in tdgl.STATIC):
        reasons.append('non-finite static coefficient')
    for L, c in kin['quench_cover_chosen'].items():
        if not c['covered']:
            reasons.append(f'quench L{L}: chosen gamma0 maps the data blocks outside the simulated range {c}')
    ts = kin['tau_support']; n = ts['n_data_cells']
    if n == 0 or ts['n_model_closed'] < min_closed_frac * n:
        reasons.append(f"model tau support {ts['n_model_closed']}/{n} closed cells < {min_closed_frac:.2f}")
    for L, c in ts['by_L'].items():
        if c['n'] and c['n_model_closed'] == 0:
            reasons.append(f'model tau: no closed cell at L{L}')
    if not math.isfinite(kin['final_loss']):
        reasons.append('non-finite kinetic loss')
    return dict(passed=not reasons, reasons=reasons, min_tau_closed_frac=min_closed_frac)
