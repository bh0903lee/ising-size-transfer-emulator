"""N17 contract targets and simulation-based refinement (PLAN.md section 5.4-5.5).

Targets come from the TRAINING chains of the emulator's chain split only (validation chains are reserved for the gate).
Static refinement: a few parameters of F on top of the likelihood fit, matched to log<m^2> and U4 of every equilibrium
cell (L = 16, 24 x 36 T), model statistics from exact four-colour Metropolis sampling of exp(-F) with common random
numbers. Kinetic refinement: G_eff(u) = g0 exp(g1 u) G_lik(u), matched to the training quench log<m^2>(k) and to
log tau_int(m^2) of the equilibrium cells; at fixed T a mobility is an exact time rescaling, so the model runs once in
unit-mobility Langevin time and the (g0, g1) grid needs no re-simulation.
"""
import copy
import math

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import qmc

import sgle
from h2hlib.stats import summarize_series
from h2hlib.sim import seed_of

F64 = torch.float64


def gen(*lab, device=None):
    g = torch.Generator(device=device or sgle.DEV); g.manual_seed(seed_of('sgle_baseline', *lab)); return g


def mag(fr, chunk=200):
    """Lattice mean of y per frame and chain: int8 frames [nf, B, l, l] -> numpy [nf, B] float64."""
    out = []
    for i in range(0, fr.shape[0], chunk):
        out.append(((fr[i:i + chunk].double() - 2) / 2).mean((2, 3)))
    return torch.cat(out).numpy()


def jack(stat, X, groups):
    """Delete-one-group jackknife SE of stat(X[:, chains]) (X [..., B] chain-last)."""
    B = X.shape[-1]; idx = np.array_split(np.arange(B), groups)
    vals = np.array([stat(X[..., np.setdiff1d(np.arange(B), g)]) for g in idx])
    return float(np.sqrt((groups - 1) / groups * ((vals - vals.mean(0)) ** 2).sum(0)))


def eq_targets(entry, groups=8):
    """Per temperature of one equilibrium entry: log<m2>, U4 (+ jackknife SE), tau_int(m2) (blocks) and closure."""
    fr, T, kind = entry; assert kind == 'eq'
    m = mag(fr); Tn = np.asarray(T, float); grid = np.unique(np.round(Tn, 7)); rows = []
    for t in grid:
        mm = m[:, np.isclose(Tn, t)]; m2c = (mm ** 2).mean(0); m4c = (mm ** 4).mean(0)
        lm2 = lambda a: math.log(a.mean())
        u4 = lambda a: 1 - a[1].mean() / (3 * a[0].mean() ** 2)
        s = summarize_series(mm)
        rows.append(dict(T=float(t), lm2=math.log(m2c.mean()), se_lm2=jack(lambda a: lm2(a), m2c, groups),
                         U4=float(1 - m4c.mean() / (3 * m2c.mean() ** 2)), se_U4=jack(u4, np.stack([m2c, m4c]), groups),
                         m2=float(m2c.mean()), tau=float(s['tau_m2']), tau_closed=bool(s['tau_m2_closed']), n_chains=int(mm.shape[1])))
    return rows


def quench_ks(kmax=2500, n=40):
    return np.unique(np.round(np.geomspace(1, kmax, n)).astype(int))


def quench_targets(entry, ks, groups=8):
    """log<m2>(k) at frame indices ks (frame k = after k blocks) and jackknife SE; y0 = frame 0 (int8)."""
    fr, T, kind = entry; assert kind == 'quench'
    m = mag(fr[torch.as_tensor(ks)]); m2 = m ** 2
    se = np.array([jack(lambda a: math.log(a.mean()), m2[i], groups) for i in range(len(ks))])
    return dict(k=np.asarray(ks), lm2=np.log(m2.mean(1)), se=se, Tq=float(np.unique(np.asarray(T, float))[0]), y0=fr[0])


# ------------------------------------------------------------------------------------------------ parameter maps

def static_names(cand, a4_ok):
    n = ['alpha0', 'alpha1', 'logk']
    n += ['logs4'] if (cand['order'] > 4 or a4_ok) else ['z4']
    if cand['order'] == 6:
        n += ['z6']
    if cand['order'] == 8:
        n += ['a6', 'z8']
    if cand.get('alpha2'):   # r3 (m10): quadratic shift of a2(u), candidate A5 only
        n += ['alpha2']
    return n


BOX = dict(alpha0=(-4, 4), alpha1=(-4, 4), alpha2=(-4, 4), logk=(-2.5, 2.5), logs4=(-2.5, 2.5), z4=(-6, 3), z6=(-6, 3), z8=(-6, 3), a6=(-5, 5))
ZERO = dict(alpha0=0., alpha1=0., alpha2=0., logk=0., logs4=0., z4=0., z6=-2., z8=-2., a6=0.)   # the likelihood solution (+ small top term)


def compose(th_lik, z, names):
    """Full model parameters = likelihood solution modified by the static refinement vector z (names)."""
    th = {k: (torch.as_tensor(v, dtype=F64).clone()) for k, v in th_lik.items()}; d = dict(zip(names, map(float, z)))
    th['a2'][0] += d.get('alpha0', 0.); th['a2'][1] += d.get('alpha1', 0.); th['a2'][2] += d.get('alpha2', 0.)
    k = math.exp(d.get('logk', 0.)); th['K1'] = th['K1'] * k; th['K2'] = th['K2'] * k
    if 'z4' in d:
        th.pop('la4', None); th['a4'] = torch.tensor([math.exp(d['z4']), 0., 0., 0.], dtype=F64)
    elif 'la4' in th:
        th['la4'][0] += d.get('logs4', 0.)
    else:
        th['a4'] = th['a4'] * math.exp(d.get('logs4', 0.))
    if 'z6' in d:
        th['a6'] = torch.tensor(math.exp(d['z6']), dtype=F64)
    if 'a6' in d:
        th['a6'] = torch.tensor(d['a6'], dtype=F64)
    if 'z8' in d:
        th['a8'] = torch.tensor(math.exp(d['z8']), dtype=F64)
    return th


def with_kinetic(th, g0, g1):
    th = {k: torch.as_tensor(v, dtype=F64).clone() for k, v in th.items()}
    th['lG'][0] += math.log(g0); th['lG'][1] += g1
    return th


def top_positive(th, order, Tc, T_range=(1.6, 3.6)):
    if order == 8:
        return float(th['a8']) > 0
    if order == 6:
        return float(th['a6']) > 0
    if 'la4' in th:
        return True
    T = torch.linspace(T_range[0], T_range[1], 201, dtype=F64)
    return bool((sgle.poly(th['a4'], sgle.ufeat(T, Tc)) > 0).all())


# ------------------------------------------------------------------------------------------------ static refinement

def model_static(th, Tc, targ, sim, label):
    """Model log<m2>, U4 (+ chain-batch SE) for every cell of targ {L: rows}."""
    out = {}
    for L, rows in targ.items():
        Ts = [r['T'] for r in rows]; g = gen('static', label, L)
        o = sgle.static_sample(th, Tc, Ts, L // 2, sim['chains'], sim['n_eq'], sim['n_meas'], g)
        m2, m4 = o['m2'], o['m4']; G = 8; idx = np.array_split(np.arange(m2.shape[1]), G)   # r3 (m9): 8 batches
        lm2 = np.log(m2.mean(1)); U4 = 1 - m4.mean(1) / (3 * m2.mean(1) ** 2)
        bl = np.array([np.log(m2[:, i].mean(1)) for i in idx]); bu = np.array([1 - m4[:, i].mean(1) / (3 * m2[:, i].mean(1) ** 2) for i in idx])
        out[L] = dict(lm2=lm2, U4=U4, se_lm2=bl.std(0, ddof=1) / math.sqrt(G), se_U4=bu.std(0, ddof=1) / math.sqrt(G),
                      ec=o['ec'].mean(1), q2=o['q2'].mean(1), acc=float(o['acc'].mean()), strata_ok=bool(o['strata']['ok']),
                      strata_worst=o['strata']['worst'], swap_acc=o['swap_acc'].tolist(),
                      m2_by_stratum=[[r['mean'][j] for j in range(len(r['mean']))] for r in o['strata']['per_T']])
    return out


def static_resid(mod, targ, scales):
    r = []
    for L, rows in targ.items():
        for q in ('lm2', 'U4'):
            d = np.array([x[q] for x in rows]); sd = np.array([x['se_' + q] for x in rows])
            r.append((mod[L][q] - d) / np.sqrt(sd ** 2 + mod[L]['se_' + q] ** 2 + scales[q] ** 2))
    return np.concatenate(r)


def fit_static(th_lik, cand, a4_ok, targ, cfg, Tc, log=print):
    """Sobol (incl. the likelihood point) -> Nelder-Mead -> fresh-label re-evaluation; one box widening on an edge."""
    names = static_names(cand, a4_ok); box = {n: list(BOX[n]) for n in names}; attempts = []
    for attempt in range(2):
        lo = np.array([box[n][0] for n in names]); hi = np.array([box[n][1] for n in names]); nev = [0]; nstrat = [0]

        def loss(z):
            z = np.clip(z, lo, hi); th = compose(th_lik, z, names)
            if not top_positive(th, cand['order'], Tc):
                return 1e6
            try:
                mod = model_static(th, Tc, targ, cfg['sim'], 'crn'); r = static_resid(mod, targ, cfg['scales'])
            except FloatingPointError:
                return 1e6
            nev[0] += 1; nstrat[0] += int(not all(m['strata_ok'] for m in mod.values()))
            v = float(np.mean(r ** 2)); return v if np.isfinite(v) else 1e6
        z0 = np.clip(np.array([ZERO[n] for n in names]), lo, hi)
        pts = [z0] + list(qmc.scale(qmc.Sobol(len(names), seed=seed_of('sgle_sobol', cand['id'], attempt) % 2 ** 32).random(cfg['n_sobol']), lo, hi))
        vals = [loss(z) for z in pts]; i0 = int(np.argmin(vals))
        log(f'  static[{cand["id"]}] sobol best {vals[i0]:.3f} (likelihood point {vals[0]:.3f})')
        x0 = pts[i0]; sim = [x0] + [np.clip(x0 + np.eye(len(names))[i] * cfg.get('nm_simplex_frac', .1) * (hi - lo), lo, hi)
                                    if x0[i] + .1 * (hi[i] - lo[i]) <= hi[i] else x0 - np.eye(len(names))[i] * .1 * (hi - lo)
                                    for i in range(len(names))]   # simplex scaled to the box (scipy's default is ~0 at z = 0)
        res = minimize(loss, x0, method='Nelder-Mead', options=dict(maxfev=cfg['nm_maxfev'], xatol=1e-3, fatol=1e-4,
                                                                    initial_simplex=np.array(sim)))
        z = np.clip(res.x, lo, hi); edge = {n: bool(min(z[i] - lo[i], hi[i] - z[i]) < 1e-3 * (hi[i] - lo[i])) for i, n in enumerate(names)}
        attempts.append(dict(box=copy.deepcopy(box), z=z.tolist(), loss=float(res.fun), sobol_best=float(vals[i0]), lik_point_loss=float(vals[0]),
                             n_evals=nev[0], n_evals_strata_disagree=nstrat[0], nm_message=str(res.message), at_edge=edge))
        log(f'  static[{cand["id"]}] attempt {attempt}: loss {res.fun:.3f} z {np.round(z, 3).tolist()} edge {[n for n, e in edge.items() if e]}')
        if not any(edge.values()) or attempt == 1:
            break
        for i, n in enumerate(names):
            if edge[n]:
                w = hi[i] - lo[i]
                box[n] = [lo[i] - w, hi[i]] if z[i] - lo[i] < hi[i] - z[i] else [lo[i], hi[i] + w]
    th = compose(th_lik, z, names)
    sim2 = dict(cfg['sim'], chains=2 * cfg['sim']['chains']); mod = model_static(th, Tc, targ, sim2, 'final')
    r = static_resid(mod, targ, cfg['scales'])
    bad = {L: m['strata_worst'] for L, m in mod.items() if not m['strata_ok']}
    if bad:   # r3 (B1): the final static statistics must come from an equilibrated sampler - fail loudly
        raise RuntimeError(f'static sampler: start strata disagree at the final re-evaluation {bad}')
    return th, dict(names=names, z=z.tolist(), crn_loss=float(attempts[-1]['loss']), final_loss=float(np.mean(r ** 2)), attempts=attempts,
                    model_final={str(L): {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()} for L, m in mod.items()},
                    resid_rms={str(L): {q: float(np.sqrt(np.mean(((mod[L][q] - np.array([x[q] for x in rows])) /
                                                                  np.sqrt(np.array([x['se_' + q] for x in rows]) ** 2 + cfg['scales'][q] ** 2)) ** 2)))
                                       for q in ('lm2', 'U4')} for L, rows in targ.items()})


# ------------------------------------------------------------------------------------------------ kinetics

@torch.no_grad()
def langevin_quench(th, Tc, y0, Tq, h, s_max, n_rec, g, device=None, integrator='mala'):
    """Unit-mobility Langevin from y0 (int8 frame 0 of the quench chains) at Tq. Records <m2> at ~n_rec log-spaced
    Langevin times up to s_max. Returns (s [n], log<m2> [n])."""
    device = device or sgle.DEV
    p = ((y0.to(device).float() - 2) / 2).contiguous(); B = p.shape[0]
    c = {k: v.to(device) for k, v in sgle.coeffs(th, torch.full((B,), float(Tq), dtype=F64), Tc).items()}
    nsteps = int(math.ceil(s_max / h)); want = np.unique(np.round(np.geomspace(1, nsteps, n_rec)).astype(int))
    f = sgle.INTEGRATORS[integrator]; s_out, l_out = [], []; done = 0
    for w in want:
        p = f(p, c, h, int(w - done), g); done = int(w)
        s_out.append(done * h); l_out.append(math.log(float((p.mean((1, 2)).double() ** 2).mean())))
    if not torch.isfinite(p).all():
        raise FloatingPointError('non-finite quench')
    return np.array(s_out), np.array(l_out)


@torch.no_grad()
def langevin_tau(th, Tc, Ts, l, chains, n_eq, ds, n_rec, h, g, device=None, integrator='mala'):
    """Per temperature: Metropolis equilibrium start, then unit-mobility Langevin recording m every ds[T] (Langevin
    time). Returns tau_s [nT] (Langevin time units) and closure flags."""
    device = device or sgle.DEV
    _, p = sgle.static_sample(th, Tc, Ts, l, chains, n_eq, 1, g, return_state=True, device=device)
    B = p.shape[0]; T = torch.as_tensor(Ts, dtype=F64).repeat_interleave(chains)
    c = {k: v.to(device) for k, v in sgle.coeffs(th, T, Tc).items()}
    dsv = torch.as_tensor(np.repeat(ds, chains), dtype=torch.float32, device=device)[:, None, None]
    hT = np.broadcast_to(np.asarray(h, float), (len(Ts),))   # step per temperature
    n = max(1, int(math.ceil(float(np.max(np.asarray(ds) / hT))))); hv = dsv / n; f = sgle.INTEGRATORS[integrator]
    M = torch.zeros(n_rec, B, device=device, dtype=F64)
    for k in range(n_rec):
        p = f(p, c, hv, n, g); M[k] = p.mean((1, 2)).double()
    M = M.cpu().numpy(); tau, closed = [], []
    for i in range(len(Ts)):
        s = summarize_series(M[:, i * chains:(i + 1) * chains]); tau.append(s['tau_m2'] * ds[i]); closed.append(bool(s['tau_m2_closed']))
    return np.array(tau), np.array(closed)


def interp_log(s_query, s, lm2):
    """log<m2> at Langevin times s_query by interpolation in log s; NaN outside the simulated range (no extrapolation)."""
    q = np.asarray(s_query, float); out = np.interp(np.log(q), np.log(s), lm2)
    out[(q < s[0]) | (q > s[-1])] = np.nan
    return out


def kinetic_fit(th_s, th_lik_lG, Tc, qt, et, cfg, log=print, device=None):
    """Grid fit of (g0, g1) on top of G_lik(u). qt {L: quench targets}, et {L: eq rows}. Returns (g0, g1, report)."""
    kc = cfg['kinetic']; hs = kc['h_scale']; hcap = kc.get('h_cap', .05); uq = float(sgle.ufeat(torch.tensor(next(iter(qt.values()))['Tq'], dtype=F64), Tc))
    Glik = lambda u: math.exp(float(sgle.poly(torch.as_tensor(th_lik_lG, dtype=F64), torch.tensor(u, dtype=F64))))
    gq = Glik(uq); g0_grid = np.geomspace(kc['g0_range'][0], kc['g0_range'][1], kc['n_g0']); g1_grid = np.linspace(-4, 4, kc['n_g1'])
    s_max = g0_grid[-1] * math.exp(4 * abs(uq)) * gq * max(int(q['k'][-1]) for q in qt.values()) * 1.05
    mq = {}
    for L, q in qt.items():
        n = min(kc['quench_chains'], q['y0'].shape[0])
        mq[L] = langevin_quench(th_s, Tc, q['y0'][:n], q['Tq'], float(sgle.h_of(th_s, Tc, [q['Tq']], hs, hcap)[0]), s_max, kc['quench_nrec'], gen('quench', L), device)
        log(f'  kinetic: model quench L{L} done (s_max {s_max:.1f})')
    mt = {}
    for L, rows in et.items():
        rows_c = [r for r in rows if r['tau_closed'] and r['tau'] >= kc.get('tau_min_blocks', 3.)]; Ts = [r['T'] for r in rows_c]   # r3 (m8)
        ds = np.array([Glik(float(sgle.ufeat(torch.tensor(t, dtype=F64), Tc))) for t in Ts])   # one likelihood block
        tau_s, cl = langevin_tau(th_s, Tc, Ts, L // 2, kc['tau_chains'], kc['tau_n_eq'], ds, kc['tau_nrec'], sgle.h_of(th_s, Tc, Ts, hs, hcap), gen('tau', L), device)
        mt[L] = dict(T=np.array(Ts), u=np.array([float(sgle.ufeat(torch.tensor(t, dtype=F64), Tc)) for t in Ts]), tau_s=tau_s, closed=cl,
                     Glik=ds, ltau_d=np.log([r['tau'] for r in rows_c]))
        log(f'  kinetic: model tau L{L}: {int(cl.sum())}/{len(cl)} closed')

    def loss(g0, g1, sizes=None):
        rq, rt = [], []
        for L, q in qt.items():
            if sizes and L not in sizes:
                continue
            Ge = g0 * math.exp(g1 * uq) * gq; lm = interp_log(Ge * q['k'], *mq[L])
            r = (lm - q['lm2']) / np.sqrt(q['se'] ** 2 + kc['quench_extra_se'] ** 2); r[np.isnan(r)] = 10.; rq.append(r)
        for L, m in mt.items():
            if sizes and L not in sizes:
                continue
            ok = m['closed']; Ge = g0 * np.exp(g1 * m['u']) * m['Glik']
            rt.append((np.log(m['tau_s'][ok] / Ge[ok]) - m['ltau_d'][ok]) / kc['tau_scale'])
        rq, rt = np.concatenate(rq), np.concatenate(rt)
        return float(np.mean(rq ** 2) + (np.mean(rt ** 2) if len(rt) else 0.)), rq, rt
    Lgrid = np.array([[loss(a, b)[0] for b in g1_grid] for a in g0_grid]); i, j = np.unravel_index(np.argmin(Lgrid), Lgrid.shape)
    g0, g1 = float(g0_grid[i]), float(g1_grid[j]); best, rq, rt = loss(g0, g1)
    edge = dict(g0=bool(i in (0, len(g0_grid) - 1)), g1=bool(j in (0, len(g1_grid) - 1)))
    rep = dict(g0=g0, g1=g1, loss=best, quench_rms=float(np.sqrt(np.mean(rq ** 2))), tau_rms=float(np.sqrt(np.mean(rt ** 2))) if len(rt) else None,
               n_tau_cells={str(L): int(m['closed'].sum()) for L, m in mt.items()}, at_edge=edge, G_lik_at_Tq=gq, u_q=uq, s_max=s_max,
               model_quench={str(L): dict(s=v[0].tolist(), lm2=v[1].tolist()) for L, v in mq.items()})
    log(f'  kinetic: g0 {g0:.4g} g1 {g1:.3f} loss {best:.3f} edge {edge}')
    return g0, g1, rep


def noise_tol(base, same_h_diff):
    """h/2 tolerance (r1 quench, r3 tau): max(base, 2 x the difference of two same-h runs with different seeds)."""
    return max(base, 2 * same_h_diff)


def h_convergence(th, Tc, q, et_row_L24, cfg, hs, device=None):
    """Registered check (PLAN 5.5): L16 quench log<m2>(k) at h vs h/2 and L24 tau_int at the fine T nearest Tc_est."""
    kc = cfg['kinetic']; uq = float(sgle.ufeat(torch.tensor(q['Tq'], dtype=F64), Tc))
    Ge = math.exp(float(sgle.poly(th['lG'], torch.tensor(uq, dtype=F64)))); s_max = Ge * int(q['k'][-1]) * 1.01
    n = min(kc['quench_chains'], q['y0'].shape[0]); res = {}
    hcap = kc.get('h_cap', .05); hq = float(sgle.h_of(th, Tc, [q['Tq']], hs, hcap)[0])
    for name, hh, lab in (('h', hq, 'q'), ('h2', hq / 2, 'q'), ('h_rep', hq, 'q_rep')):   # h_rep: same h, other seed (noise)
        s, lm = langevin_quench(th, Tc, q['y0'][:n], q['Tq'], hh, s_max, kc['quench_nrec'], gen('hconv', lab), device)
        res[name] = interp_log(Ge * q['k'], s, lm)
    fin = all(np.isfinite(v).all() for v in res.values())
    dq = float(np.mean(np.abs(res['h'] - res['h2']))) if fin else float('nan')
    noise_q = float(np.mean(np.abs(res['h'] - res['h_rep']))) if fin else float('nan')
    tol_q = noise_tol(cfg['hconv']['tol_quench'], noise_q) if fin else float('nan')
    T = et_row_L24['T']; u = float(sgle.ufeat(torch.tensor(T, dtype=F64), Tc)); G = math.exp(float(sgle.poly(th['lG'], torch.tensor(u, dtype=F64))))
    tt = {}
    ht = float(sgle.h_of(th, Tc, [T], hs, hcap)[0])
    for name, hh, lab in (('h', ht, 't'), ('h2', ht / 2, 't'), ('h_rep', ht, 't_rep')):   # r3 (M2): same noise rule as the quench
        tau, cl = langevin_tau(th, Tc, [T], 12, kc['tau_chains'], kc['tau_n_eq'], np.array([G]), kc['tau_nrec'], hh, gen('hconv', lab), device)
        tt[name] = (float(tau[0] / G), bool(cl[0]))
    dt = abs(math.log(tt['h'][0] / tt['h2'][0])); noise_t = abs(math.log(tt['h'][0] / tt['h_rep'][0]))
    tol_t = noise_tol(cfg['hconv']['tol_ltau'], noise_t)
    ok = bool(dq <= tol_q and dt <= tol_t and all(v[1] for v in tt.values()))
    return dict(h_scale=hs, h_quench=hq, h_tau=ht, mean_abs_dlogm2_quench=dq, noise_same_h=noise_q, tol_quench_eff=tol_q, abs_dlogtau=dt,
                noise_same_h_tau=noise_t, tol_ltau_eff=tol_t, tau_blocks=tt, T_tau=T, ok=ok)
