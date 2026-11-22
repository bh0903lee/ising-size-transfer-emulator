"""Driven-protocols study: response of a large system to time-dependent temperature protocols never seen in training.

Usage:  python proto.py <stage> --cfg cfg.json --out OUTDIR [--only NAME ...]
        stages: kernels | classical | lock | truth | score | all
(The first call writes OUTDIR/cfg_effective.json; later stages must use the identical config; the lock hashes it.)
Names: h2h / h2hlib = head-to-head (the matched-comparison script and its library).

TARGET = BLOCK-HELD CONTROL PROTOCOL. A protocol function T(s) (s in sweeps) only
GENERATES the control sequence T_k = T(TAU k + TAU/2), k = 0..K-1; the task is the response to that sequence, each T_k
held over one TAU = 2-sweep block, for every method (microscopic reference: TAU heat-bath sweeps at T_k; kernels: one
step at T_k). The state recorded after block k is paired with the temperature APPLIED during that block, T_k (stored as
'T'); the record time is s = TAU (k + 1) ('t'). Initial condition: each method's own stationary state at the declared
initial temperature T_0 := T_k[0] (the first block's temperature; NOT T(s=0) - the two differ by half a block), i.e.
its usual start, then `burn` blocks at T_0. Resolution sensitivity is checked with SLOWER protocols (cfg), never a shorter TAU
(TAU is the kernels' training time unit).

PROTOCOLS (cfg 'protocols'; optional per-protocol 'sizes' and 'burn'):
  linear   T_start -> T_end over ramp_sweeps, then hold_sweeps at T_end
  power    T_start + (T_end - T_start) min(s / ramp, 1)^gamma
  pulse    T_base, raised to T_pulse for s in [s_on, s_on + width), total_sweeps
  periodic T_mid + amp sin(2 pi s / period), n_periods
OBSERVABLES: <m2>(t), coarse energy e_c(t). Periodic: per-cycle loop areas A_m(c) = |oint <m2> dT_k|, A_e(c) likewise,
  closed polygon over the records of cycle c (record times in (c P, (c+1) P]). With this pairing a quasi-static response
  y_k = f(T_k) has zero area for linear f exactly and a small chord (discretisation) area otherwise; the latter is
  reported separately for the quasi-static relax energy ('quasi_static_control_area').
PERIODIC STATIONARITY (equivalence-style, prespecified cfg 'periodic'): on a cycle window W (>= min_cycles)
  the bootstrap 95% CIs of (i) the per-cycle relative trend slope of A_m and A_e, (ii) the relative change between the
  first and second half of W, and (iii) the relative RMS change of the phase-resolved mean curves <m2>(phase), e_c(phase)
  between the halves must lie within +-delta_cycle, +-delta_window and [0, delta_phase]; areas are normalised by
  max(|mean area|, area_floor). The window is FIXED on an independent pilot microscopic run (RNG label 'pilot|...',
  generated with the truth, not scored): W = the earliest suffix of cycles of length >= min_cycles that passes, OR - if
  the protocol has 'window_start' - the prespecified window window_start..n-1 (the pilot is then only tested on it and
  reported; at L128 the earliest-suffix rule would start inside a slow transient, see precal_periodic.py). The scored
  truth and EVERY method are then tested on W; failing methods are 'not periodic-stationary' and get only a separate
  transient comparison (per-cycle absolute area differences over all cycles). No loop-area comparison if the pilot finds
  no window or the scored truth fails on W.
METRICS: E_m2 = mean_t |log m2_p - log m2_t|, split at Tc_GP into E_m2_dis (T_k > Tc_GP) / E_m2_ord; E_ec; E_m2_final;
  periodic: A_m_abs = |A_p - A_t| and A_m_rel = |A_p / A_t - 1| on W (window means) with bootstrap 95% CIs; same for A_e.
  Noise floors: half_split of the truth chains; rollout = half/sqrt2; point = half/2. Stratified bootstrap.
METHODS AND WHAT THEY SEE
  kernels  emu (the emulator, FieldEmu C4r5), m3, m3c4 (parametric kernels) - tier A, trained on the matched-comparison contract (provenance verified at load;
           the training data actually used - equilibrium and, if train_on_quench, the contract quench frames - are
           printed from the manifests in score.md). Homogeneous in space, so the temperature-channel ambiguity of
           the gradient study does not arise here.
  relax    tier A classical: single-time-scale relaxation of <m2> toward m2eq = h2hlib.eqcurve.EqCurve (GP-FSS on the
           contract, window cfg 'gpfss_relative_window'), tau from the contract's tau_int(m^2) collapse (closed cells
           only), energy quasi-static. Model ASSUMPTIONS, validated only on the slow-ramp / small-pulse controls in cfg;
           GL, nonlinear coarsening and multi-time-scale baselines are not implemented here.
  fss_t    tier B classical (MORE information than the kernels): small-system microscopic runs of the same protocol,
           per-time power-law FSS extrapolation.
  truth    microscopic reference, after the lock, RNG label with the LOCK.json digest; completion manifest.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402

HERE = Path(__file__).resolve().parent
isingemu.use('driven_protocols')
from h2hlib import fssw, lock  # noqa: E402
from h2hlib.contract import Contract  # noqa: E402
from h2hlib.eqcurve import EqCurve  # noqa: E402
from h2hlib.rollout import kernel_init_eq, kernel_run, micro_run  # noqa: E402
from h2hlib.score import strat_halves, strat_resample  # noqa: E402
from h2hlib.sim import DEV, TAU, Micro, coarse, coarse_energy, gen  # noqa: E402
import h2h  # noqa: E402
import inh  # noqa: E402  (kernel loading, task lock, truth preflight shared with the gradient study)

PERIODIC = dict(min_cycles=3, delta_cycle=.05, delta_window=.10, area_floor=.005, nb=200)   # delta_phase: REQUIRED in cfg


# ------------------------------------------------------------------------------------------------ protocols

def T_of_s(p, s):
    s = np.asarray(s, float); k = p['kind']
    if k in ('linear', 'power'):
        f = np.clip(s / p['ramp_sweeps'], 0, 1) ** (p.get('gamma', 1.) if k == 'power' else 1.)
        return p['T_start'] + (p['T_end'] - p['T_start']) * f
    if k == 'pulse':
        return np.where((s >= p['s_on']) & (s < p['s_on'] + p['width']), p['T_pulse'], p['T_base'])
    if k == 'periodic':
        return p['T_mid'] + p['amp'] * np.sin(2 * math.pi * s / p['period'])
    raise ValueError(k)


def total_sweeps(p):
    k = p['kind']
    if k in ('linear', 'power'):
        return p['ramp_sweeps'] + p.get('hold_sweeps', 0)
    if k == 'pulse':
        return p['total_sweeps']
    return p['period'] * p['n_periods']


def schedule(p):
    """Applied block temperatures T_k, record block indices and record times (sweeps)."""
    S = total_sweeps(p)
    if S % TAU:
        raise ValueError('protocol length must be a multiple of TAU sweeps')
    if p['kind'] == 'periodic' and p['period'] % (TAU * p.get('rec_every', 1)):
        raise ValueError('period must be a multiple of TAU * rec_every so every cycle has the same record phases')
    K = S // TAU; Tk = T_of_s(p, TAU * np.arange(K) + TAU / 2)
    rec = np.arange(p.get('rec_every', 1) - 1, K, p.get('rec_every', 1))
    if rec[-1] != K - 1:
        rec = np.r_[rec, K - 1]
    return Tk, rec, TAU * (rec + 1)


def burn_of(p, ev):
    return int(p.get('burn', ev['burn']))


def sizes_of(p, ev):
    return list(p.get('sizes', ev['sizes']))


@torch.no_grad()
def run_protocol(kind, kernel, L, p, chains, burn, tag, J2=0.):
    """Returns dict(t=[record time, sweeps], T=[temperature APPLIED in the recorded block], m=[nrec, B], ec=[nrec, B])."""
    Tk, rec, ts = schedule(p); g = gen('protocol', tag, p['name'], L); B = chains
    want = {int(k): i for i, k in enumerate(rec)}; M = torch.zeros(len(rec), B, device=DEV); E = torch.zeros(len(rec), B, device=DEV)
    Tt = [torch.full((B,), float(t), device=DEV) for t in Tk]

    def obs(k, y):
        k = k - burn
        if k in want:
            M[want[k]] = y.mean((1, 2)); E[want[k]] = coarse_energy(y)
    sched = lambda k: Tt[0] if k < burn else Tt[k - burn]
    if kind == 'truth':
        sm = Micro(L, np.full(B, Tk[0]), g, J2=J2); x = sm.init(B)
        micro_run(sm, x, burn + len(Tk), sched, lambda k, x: obs(k, coarse(x)))
    else:
        kernel_run(kernel, kernel_init_eq(B, L // 2, g), burn + len(Tk), sched, g, obs)
    return dict(t=ts, T=Tk[rec], m=M.cpu().numpy(), ec=E.cpu().numpy())


def cycle_of(t, p):
    """Cycle index of each record time (records in (c P, (c+1) P] belong to cycle c)."""
    return ((np.asarray(t) - 1) // p['period']).astype(int)


def cycle_areas(t, T, y, p):
    """|oint y dT| per complete cycle: closed polygon (shoelace) over the records of the cycle, T = applied temperature."""
    if p['kind'] != 'periodic':
        return None
    cyc = cycle_of(t, p); out = []
    for c in range(p['n_periods']):
        sel = cyc == c; x, v = np.asarray(T, float)[sel], np.asarray(y, float)[sel]
        out.append(float(abs(np.dot(x, np.roll(v, -1)) - np.dot(v, np.roll(x, -1))) / 2))
    return np.array(out)


def loop_area(T, y, p):
    """Area of the LAST cycle only."""
    Tk, rec, ts = schedule(p)
    return float(cycle_areas(ts, T, y, p)[-1])


# ------------------------------------------------------------------------------------------------ periodic stationarity

def phase_curves(t, y, p, cycles):
    """Mean of y over the given cycles at each record phase -> [n_phase]."""
    cyc = cycle_of(t, p); rows = [np.asarray(y)[cyc == c] for c in cycles]
    return np.mean(rows, 0)


def periodic_stats(t, T, m2, ec, p, window, area_floor):
    """Area-trend statistics on a cycle window (chain-mean curves m2, ec [nrec]); these are signed, linear-ish
    statistics, so their bootstrap CI is not biased by resampling. The phase-curve statistic is computed separately by
    phase_u."""
    Am, Ae = cycle_areas(t, T, m2, p)[window], cycle_areas(t, T, ec, p)[window]
    c = np.arange(len(window)); h = len(window) // 2; out = {}
    for nm, A in (('m', Am), ('e', Ae)):
        den = max(abs(A.mean()), area_floor)
        out[f'slope_{nm}'] = float(np.polyfit(c, A, 1)[0] / den) if len(A) > 1 else np.nan
        out[f'half_change_{nm}'] = float((A[-h:].mean() - A[:h].mean()) / den) if h else np.nan
    out['A_m'] = float(Am.mean()); out['A_e'] = float(Ae.mean())
    return out


def phase_u(t, y, yc, p, window):
    """Phase-curve change between the two halves of the window, as an UNBIASED U-statistic.
    Per chain i and phase f: D_i(f) = (mean over 2nd-half cycles) - (mean over 1st-half cycles) of the chain's curve.
    theta = mean_f (E D(f))^2 is estimated without bias by the pairwise cross products of distinct chains,
      U = mean_f [ (S_f^2 - Q_f) / (B (B - 1)) ],  S_f = sum_i D_i(f), Q_f = sum_i D_i(f)^2,
    (no Monte-Carlo variance is ever 'subtracted', so nothing is subtracted once and re-added by resampling). Its
    uncertainty is the delete-one-chain jackknife SE (closed form from S, Q), so no bootstrap is used for this statistic.
    The relative statistic is phase_change = sqrt(max(U, 0)) / scale, scale = RMS over phase of the centred chain-mean
    curve. Deterministic predictions (yc None): U = mean_f (b - a)^2 exactly, SE 0.
    Returns dict(U, se, scale, value)."""
    h = len(window) // 2
    a, b = phase_curves(t, y, p, window[:h]), phase_curves(t, y, p, window[-h:])
    scale = float(np.sqrt(np.mean((np.r_[a, b] - np.r_[a, b].mean()) ** 2)) + 1e-12)
    if yc is None:
        U = float(np.mean((b - a) ** 2)); return dict(U=U, se=0., scale=scale, value=float(np.sqrt(U) / scale))
    D = phase_curves(t, yc, p, window[-h:]) - phase_curves(t, yc, p, window[:h])     # [n_phase, B]
    B = D.shape[1]; S = D.sum(1); Q = (D ** 2).sum(1)
    U = float(np.mean((S ** 2 - Q) / (B * (B - 1))))
    Sj = S[:, None] - D; Qj = Q[:, None] - D ** 2                                       # leave chain i out
    Uj = np.mean((Sj ** 2 - Qj) / ((B - 1) * (B - 2)), 0)                              # [B]
    se = float(np.sqrt((B - 1) / B * np.sum((Uj - Uj.mean()) ** 2)))
    return dict(U=U, se=se, scale=scale, value=float(np.sqrt(max(U, 0.)) / scale))


def periodic_test(t, T, m, ec, p, window, cfg=None, rs=None, point=None):
    """Equivalence test of periodic stationarity on `window`. m, ec: per-chain [nrec, B] or None with
    point=(m2_curve, ec_curve) for deterministic predictions. Area trends: stratified bootstrap 95% CI within +-delta.
    Phase curves: U-statistic upper bound U + 1.96 SE_jackknife <= (delta_phase * scale)^2."""
    c = dict(PERIODIC, **(cfg or {}))
    if 'delta_phase' not in c:   # no silent default: the phase tolerance is a power-based choice frozen in the config
        raise ValueError("periodic stationarity needs cfg['periodic']['delta_phase'] (power-based tolerance from the pilot null; 0.15 in the smoke configs)")
    if len(window) < c['min_cycles']:
        return dict(passed=False, reason=f"window has {len(window)} < min_cycles={c['min_cycles']} cycles")
    if point is not None:
        pt = periodic_stats(t, T, point[0], point[1], p, window, c['area_floor']); ci = {k: (v, v) for k, v in pt.items()}
        ph = {x: phase_u(t, y, None, p, window) for x, y in (('m', point[0]), ('e', point[1]))}
    else:
        rs = rs or np.random.RandomState(20261021)
        pt = periodic_stats(t, T, (m ** 2).mean(1), ec.mean(1), p, window, c['area_floor']); B = m.shape[1]; bs = []
        for _ in range(c['nb']):
            j = strat_resample(rs, B)
            bs.append(periodic_stats(t, T, (m[:, j] ** 2).mean(1), ec[:, j].mean(1), p, window, c['area_floor']))
        ci = {k: tuple(np.percentile([b[k] for b in bs], [2.5, 97.5])) for k in pt}
        ph = {'m': phase_u(t, (m ** 2).mean(1), m ** 2, p, window), 'e': phase_u(t, ec.mean(1), ec, p, window)}
    ok = lambda k, d: abs(ci[k][0]) <= d and abs(ci[k][1]) <= d
    checks = {f'slope_{x}': ok(f'slope_{x}', c['delta_cycle']) for x in 'me'}
    checks.update({f'half_change_{x}': ok(f'half_change_{x}', c['delta_window']) for x in 'me'})
    checks.update({f'phase_change_{x}': ph[x]['U'] + 1.96 * ph[x]['se'] <= (c['delta_phase'] * ph[x]['scale']) ** 2 for x in 'me'})
    for x in 'me':
        pt[f'phase_change_{x}'] = ph[x]['value']
        hi = ph[x]['U'] + 1.96 * ph[x]['se']; lo = ph[x]['U'] - 1.96 * ph[x]['se']
        ci[f'phase_change_{x}'] = (float(np.sqrt(max(lo, 0.)) / ph[x]['scale']), float(np.sqrt(max(hi, 0.)) / ph[x]['scale']))
    return dict(passed=all(checks.values()), checks=checks, ci={k: [float(a), float(b)] for k, (a, b) in ci.items()}, point=pt,
                phase_u={x: ph[x] for x in 'me'}, window=list(map(int, window)), tolerances=c)


def select_window(t, T, m, ec, p, cfg=None):
    """Earliest suffix window (>= min_cycles) passing periodic_test on the PILOT run; None if none passes."""
    c = dict(PERIODIC, **(cfg or {}))
    if 'delta_phase' not in c:
        raise ValueError("cfg['periodic']['delta_phase'] is required")
    n = p['n_periods']; tried = []
    for start in range(0, n - c['min_cycles'] + 1):
        r = periodic_test(t, T, m, ec, p, list(range(start, n)), cfg)
        tried.append(dict(start=start, passed=r['passed']))
        if r['passed']:
            return list(range(start, n)), tried
    return None, tried


# ------------------------------------------------------------------------------------------------ classical tier A

def fit_tau(C, Tc, nu, deg=3):
    """Collapse fit of log tau_int(m^2) (in sweeps) over CLOSED contract cells. Returns a predictor tau(T, L)."""
    rows, skipped = [], 0
    for tag in ('wide', 'fine'):
        for L in C.sizes:
            c = C.eq_cells(tag, L)
            for T, ta, closed in zip(c['T'], c['tau_m2'], c['tau_closed']):
                if closed and np.isfinite(ta) and ta > 0:
                    rows.append((L, T, math.log(ta * TAU)))
                else:
                    skipped += 1
    R = np.array(rows); Ls, Ts, y = R[:, 0], R[:, 1], R[:, 2]; x = (Ts - Tc) * Ls ** (1 / nu)
    best = None
    for z in np.linspace(1.5, 2.8, 131):
        c = np.polyfit(x, y - z * np.log(Ls), deg); r = np.mean((np.polyval(c, x) - (y - z * np.log(Ls))) ** 2)
        if best is None or r < best[0]:
            best = (r, z, c)
    _, z, coef = best; xr = (x.min(), x.max()); Lb = max(C.sizes)
    bulk = R[R[:, 0] == Lb]; o = np.argsort(bulk[:, 1])

    def tau(T, L):
        xx = (T - Tc) * L ** (1 / nu)
        if xr[0] <= xx <= xr[1]:
            return math.exp(z * math.log(L) + np.polyval(coef, xx))
        return math.exp(np.interp(T, bulk[o, 1], bulk[o, 2]))
    return tau, dict(z=float(z), coef=coef.tolist(), x_range=list(map(float, xr)), mse=float(best[0]), n_cells=len(R),
                     n_skipped_not_closed=skipped)


def ec_eq_fn(C):
    """Quasi-static coarse energy of the largest contract size, linearly interpolated (np.interp) in T over the contract
    cell means (energy is intensive). On the periodic schedules the loop area of ANY globally
    smooth single-valued response vanishes to rounding (tanh, polynomials, sin: <= 1e-13), but a PIECEWISE interpolant
    of the coarse contract grid does not - the residual 'quasi-static control area' (~0.0006 per cycle for hyst, ~0.7%
    of the truth energy area) is therefore interpolation discretisation, not dynamics. Alternatives: PCHIP (C1 but
    piecewise) doubles it (0.00127); a C-infinity Gaussian-kernel smoother (bandwidth 0.05) removes it (1e-13) but
    biases the energy by 0.03 RMS on the grid - as large as the emulator's E_ec. Linear interpolation keeps the
    baseline accurate, and the artefact is reported separately."""
    Ls = max(C.sizes); T, e = [], []
    for tag in ('wide', 'fine'):
        d = C.load(f'eq_{tag}_L{Ls}'); y = (d['frames'].float() - 2) / 2
        ec = torch.stack([coarse_energy(y[i]) for i in range(y.shape[0])]).numpy()  # [nf, B]
        Cn = d['chains']
        for i, t in enumerate(d['grid']):
            T.append(t); e.append(ec[:, i * Cn:(i + 1) * Cn].mean())
    o = np.argsort(T); T, e = np.asarray(T)[o], np.asarray(e)[o]
    return lambda t: float(np.interp(t, T, e))


def relax_predict(p, L, eqc, tau, eceq):
    """eqc: object with m2(T) and fallback(T) (EqCurve). Starts at m2eq(T_0) (stationary at the declared T_0)."""
    Tk, rec, ts = schedule(p); m2 = eqc.m2(Tk[0]); out_m, out_e, nfb = [], [], 0
    for t in Tk:
        eq = eqc.m2(t); nfb += bool(eqc.fallback(t))
        m2 = eq + (m2 - eq) * math.exp(-TAU / tau(t, L))
        out_m.append(m2); out_e.append(eceq(t))
    return dict(t=ts, T=Tk[rec], m2=np.array(out_m)[rec], ec=np.array(out_e)[rec], fallback_fraction=nfb / len(Tk))


# ------------------------------------------------------------------------------------------------ classical tier B

def fss_t_predict(small, L):
    """small: {Ls: dict(m [nrec, B], ec [nrec, B])} same protocol. Per-time extrapolation to L."""
    Ls = np.array(sorted(small), float)
    lm = np.array([np.log((small[int(a)]['m'] ** 2).mean(1)) for a in Ls])     # [nL, nt]
    ec = np.array([small[int(a)]['ec'].mean(1) for a in Ls])
    A = np.c_[np.ones(len(Ls)), np.log(Ls)]; cm = np.linalg.lstsq(A, lm, rcond=None)[0]
    Ae = np.c_[np.ones(len(Ls)), Ls ** -2.]; ce = np.linalg.lstsq(Ae, ec, rcond=None)[0]
    return dict(m2=np.exp(cm[0] + cm[1] * math.log(L)), ec=ce[0] + ce[1] * L ** -2.)


# ------------------------------------------------------------------------------------------------ stages

def expected_predictions(cfg):
    r = ['pred/classical_info.json', 'pred/gpfss.json'] + [f'pred/{n}_info.json' for n in cfg['kernels']]
    for p in cfg['protocols']:
        for L in sizes_of(p, cfg['eval']):
            r += [f"pred/{n}_{p['name']}_L{L}.npz" for n in list(cfg['kernels']) + ['relax', 'fss_t']]
    return r


def expected_truth(cfg):
    r = []
    for p in cfg['protocols']:
        for L in sizes_of(p, cfg['eval']):
            r.append(f"truth/truth_{p['name']}_L{L}.npz")
            if p['kind'] == 'periodic':
                r.append(f"truth/pilot_{p['name']}_L{L}.npz")
    return r


def stage_kernels(cfg, out, only=None):
    C = Contract(inh.resolve_from(HERE, cfg['contract'])); pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True); ev = cfg['eval']
    kc = {n: m for n, m in cfg['kernels'].items() if not only or n in only}
    for name, (k, info) in inh.load_kernels_cfg(kc, C, pred, HERE).items():
        for p in cfg['protocols']:
            for L in sizes_of(p, ev):
                t0 = time.time(); r = run_protocol('emu', k, L, p, ev['chains'], burn_of(p, ev), name)
                np.savez(pred / f"{name}_{p['name']}_L{L}.npz", **r); info[f"roll_s_{p['name']}_L{L}"] = time.time() - t0
        (pred / f'{name}_info.json').write_text(json.dumps(info, indent=1)); print(name, json.dumps(info)[:500], flush=True)


def stage_classical(cfg, out):
    C = Contract(inh.resolve_from(HERE, cfg['contract'])); pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True)
    ev = cfg['eval']; t0 = time.time(); win = cfg.get('gpfss_relative_window', .25)
    tsm, gate = h2h.gpfss_input(C, pred / 'gpfss_input' / 'tsm_protocol.npz', win)
    Tall = np.concatenate([schedule(p)[0] for p in cfg['protocols']]); allL = sorted({L for p in cfg['protocols'] for L in sizes_of(p, ev)})
    Ls, Ts, _ = fssw.scan_pairs(allL, Tall.min() - .02, Tall.max() + .02, cfg.get('gpfss_scan_points', 161))
    res = fssw.run_gpfss(tsm, Ls, Ts, pred / 'gpfss.json', method=cfg.get('gpfss_method', 'all'), max_size=max(allL), relative_window=win)
    tab = fssw.table(res); par = res['model']['parameters']
    tau, tinfo = fit_tau(C, par['Tc'], par['nu']); eceq = ec_eq_fn(C)
    info = dict(gpfss=par, relative_window=win, **gate, tau_fit=tinfo, gpfss_s=time.time() - t0)
    eqcs = {L: EqCurve(C, tab, L) for L in allL}
    for L in allL:
        info[f'support_L{L}'] = [eqcs[L].T_lo, eqcs[L].T_hi]
    for p in cfg['protocols']:
        for L in sizes_of(p, ev):
            r = relax_predict(p, L, eqcs[L], tau, eceq)
            info[f"relax_fallback_{p['name']}_L{L}"] = r.pop('fallback_fraction')
            np.savez(pred / f"relax_{p['name']}_L{L}.npz", **r)
    t1 = time.time(); J2 = C.cfg['J2']
    for p in cfg['protocols']:
        small = {}
        for Ls_ in C.sizes:
            small[Ls_] = run_protocol('truth', None, Ls_, p, cfg['tierB']['chains'], burn_of(p, ev), 'tierB_small', J2=J2)
            np.savez(pred / f"small_{p['name']}_L{Ls_}.npz", **small[Ls_])
        for L in sizes_of(p, ev):
            s0 = small[C.sizes[0]]
            np.savez(pred / f"fss_t_{p['name']}_L{L}.npz", t=s0['t'], T=s0['T'], **fss_t_predict(small, L))
    info['tierB_s'] = time.time() - t1
    (pred / 'classical_info.json').write_text(json.dumps(info, indent=1)); print('classical ok', json.dumps(info)[:600], flush=True)


def stage_truth(cfg, out, lock_digest=None):
    tag, d = inh.truth_tag_checked(out, lock_digest)
    tr = out / 'truth'; tr.mkdir(exist_ok=True); ev = cfg['eval']; tm = {}
    J2 = Contract(inh.resolve_from(HERE, cfg['contract']), verify=False).cfg['J2']
    for p in cfg['protocols']:
        for L in sizes_of(p, ev):
            t0 = time.time(); r = run_protocol('truth', None, L, p, ev['chains'], burn_of(p, ev), tag, J2=J2)
            np.savez(tr / f"truth_{p['name']}_L{L}.npz", lock_sha=d, **r); tm[f"{p['name']}_L{L}"] = time.time() - t0
            if p['kind'] == 'periodic':   # independent pilot (not scored) that fixes the cycle window
                r = run_protocol('truth', None, L, p, ev['chains'], burn_of(p, ev), 'pilot|' + tag, J2=J2)
                np.savez(tr / f"pilot_{p['name']}_L{L}.npz", lock_sha=d, **r)
    (out / 'truth_timing.json').write_text(json.dumps(tm, indent=1))
    ms = lock.write_truth_manifest(out, expected_truth(cfg), d, digest_source='override' if lock_digest else 'lock'); print('truth ok', tag, 'manifest', ms[:16], tm, flush=True)


def errors(p, T, m2p, ecp, m2t, ect, Tc):
    d = np.abs(np.log(m2p) - np.log(m2t)); dis = np.asarray(T) > Tc
    return dict(E_m2=float(np.mean(d)), E_m2_dis=float(np.mean(d[dis])) if dis.any() else np.nan,
                E_m2_ord=float(np.mean(d[~dis])) if (~dis).any() else np.nan,
                E_ec=float(np.mean(np.abs(ecp - ect))), E_m2_final=float(abs(math.log(m2p[-1]) - math.log(m2t[-1]))))


def stage_score(cfg, out, check_code=True):
    v = lock.verify(out / 'LOCK.json', out, check_code=check_code); tmf = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tmf['ok']:
        raise RuntimeError(f'integrity failed: lock {json.dumps(v)[:800]} truth manifest {tmf}')
    P = lock.Locked(out / 'LOCK.json', out); tr = out / 'truth'; nb = cfg.get('nboot', 200); rs = np.random.RandomState(20261017)
    Tc = P.json('pred/classical_info.json')['gpfss']['Tc']
    infos = {n: P.json(f'pred/{n}_info.json') for n in cfg['kernels']}
    res = dict(lock=v, truth_manifest=tmf, Tc_split=Tc, primary=cfg.get('primary'), protocols={},
               provenance={n: dict(headline=i.get('headline'), sees=i.get('sees'), train_on_quench=i.get('train_on_quench'),
                                   quench_fraction=i.get('quench_fraction'), source=i.get('source')) for n, i in infos.items()},
               binding=dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tmf['manifest_sha256'], scorer_sha256=lock.sha256(Path(__file__))))
    for p in cfg['protocols']:
        for L in sizes_of(p, cfg['eval']):
            key = f"{p['name']}_L{L}"; t = dict(np.load(tr / f'truth_{key}.npz')); T = t['T']; ts = t['t']
            K = {n: P.npz(f'pred/{n}_{key}.npz') for n in cfg['kernels']}
            Q = {n: P.npz(f'pred/{n}_{key}.npz') for n in ('relax', 'fss_t')}
            B = t['m'].shape[1]

            def errs(ti, ki):
                m2t, ect = (t['m'][:, ti] ** 2).mean(1), t['ec'][:, ti].mean(1)
                r = {n: errors(p, T, (k['m'][:, ki[n]] ** 2).mean(1), k['ec'][:, ki[n]].mean(1), m2t, ect, Tc) for n, k in K.items()}
                r.update({n: errors(p, T, q['m2'], q['ec'], m2t, ect, Tc) for n, q in Q.items()})
                return r
            point = errs(np.arange(B), {n: np.arange(k['m'].shape[1]) for n, k in K.items()})
            boots = [errs(strat_resample(rs, B), {n: strat_resample(rs, k['m'].shape[1]) for n, k in K.items()}) for _ in range(nb)]
            summ = {}
            for m, r in point.items():
                summ[m] = {}
                for k_, x in r.items():
                    bs = np.array([b[m][k_] for b in boots], float); fin = np.isfinite(bs)
                    summ[m][k_] = dict(point=_f(x), se=_f(bs[fin].std(ddof=1)) if fin.sum() > 1 else None)
            fl = []
            for _ in range(100):
                a, b = strat_halves(rs, B)
                fl.append(errors(p, T, (t['m'][:, a] ** 2).mean(1), t['ec'][:, a].mean(1), (t['m'][:, b] ** 2).mean(1), t['ec'][:, b].mean(1), Tc))
            floor = {k_: dict(half_split=_f(np.nanmean([f[k_] for f in fl])), rollout=_f(np.nanmean([f[k_] for f in fl]) / math.sqrt(2)),
                              point=_f(np.nanmean([f[k_] for f in fl]) / 2)) for k_ in fl[0]}
            entry = dict(protocol=p, L=L, summary=summ, noise_floor=floor,
                         curves=dict(t=ts.tolist(), T_applied=T.tolist(), truth_m2=(t['m'] ** 2).mean(1).tolist(),
                                     **{f'{n}_m2': (k['m'] ** 2).mean(1).tolist() for n, k in K.items()},
                                     **{f'{n}_m2': q['m2'].tolist() for n, q in Q.items()}))
            if p['kind'] == 'periodic':
                pr = cfg.get('primary'); pr = pr if pr and pr.get('protocol') == p['name'] and pr.get('L') == L else None
                entry['cycles'] = cycles_report(p, t, dict(np.load(tr / f'pilot_{key}.npz')), K, Q, rs, nb, cfg.get('periodic'), pr,
                                                replication=cfg.get('replication_methods') if pr else None)
                if pr:
                    res['primary_result'] = entry['cycles']['primary']
                    if 'primary_distribution' in entry['cycles']:
                        res['primary_result'] = dict(res['primary_result'], distribution_over_units=entry['cycles']['primary_distribution'])
            res['protocols'][key] = entry
    (out / 'score.json').write_text(json.dumps(res, indent=1, default=_f))
    (out / 'score.md').write_text(report(res, cfg)); print(report(res, cfg), flush=True)


def cycles_report(p, t, pilot, K, Q, rs, nb, pcfg, primary=None, replication=None):
    """Periodic stationarity (pilot-fixed window, equivalence tests for truth and every method) and the loop-area
    comparison on the window: ONE truth resample per bootstrap replicate is shared by all methods;
    per method the SIGNED differences dA = A_method - A_truth and rel = A_method / A_truth - 1 (window means) get
    point-centred 95% intervals (point +- 1.96 SD), |rel| is reported as a point value only; the prespecified primary
    pair (e.g. emu vs fss_t on A_m_rel) gets the signed paired statistic |rel_a| - |rel_b| on the same truth resample.
    Non-stationary methods get a transient per-cycle comparison only.
    replication (cfg 'replication_methods'): the primary statistic |rel_u| - |rel_b| for
    every unit u (model seed x selected checkpoint) on the SAME truth resamples, reported as a distribution; a unit that
    is not periodic-stationary on the window stays in the denominator as 'not available'."""
    from h2hlib.score import paired_ci
    ts, T = t['t'], t['T']
    if 'window_start' in p:   # prespecified window (pre-freeze L128 calibration): no selection; the pilot test is reported only
        ws = int(p['window_start'])
        if not 0 <= ws < p['n_periods']:
            raise ValueError(f"protocol {p['name']}: window_start {ws} must satisfy 0 <= window_start < n_periods = {p['n_periods']}")
        W = list(range(ws, p['n_periods'])); pt_ = periodic_test(pilot['t'], pilot['T'], pilot['m'], pilot['ec'], p, W, pcfg, rs)
        tried = [dict(start=W[0], passed=pt_['passed'], rule='prespecified window_start; pilot test diagnostic only')]
    else:
        W, tried = select_window(pilot['t'], pilot['T'], pilot['m'], pilot['ec'], p, pcfg)
    At = cycle_areas(ts, T, (t['m'] ** 2).mean(1), p); Et = cycle_areas(ts, T, t['ec'].mean(1), p)
    out = dict(pilot_window=W, pilot_tried=tried, truth_A_m=At.tolist(), truth_A_e=Et.tolist(), methods={})
    out['quasi_static_control_area'] = dict(relax_energy=cycle_areas(ts, T, Q['relax']['ec'], p).tolist(),
                                            note='interpolation-discretisation area of the piecewise-linear quasi-static energy (0 for any smooth single-valued response)')
    W_eff = None
    if W is None:
        out['comparison'] = 'not available: pilot found no periodic-stationary window'
    else:
        tt = periodic_test(ts, T, t['m'], t['ec'], p, W, pcfg, rs); out['truth_test'] = tt
        W_eff = W if tt['passed'] else None
        out['comparison'] = 'periodic-stationary comparison on the pilot window' if tt['passed'] else 'not available: scored truth fails on the pilot window'
    meths = {}
    for n, k in list(K.items()) + list(Q.items()):
        roll = 'm' in k
        m2c = (k['m'] ** 2).mean(1) if roll else k['m2']; ecc = k['ec'].mean(1) if roll else k['ec']
        Am, Ae = cycle_areas(ts, T, m2c, p), cycle_areas(ts, T, ecc, p)
        r = dict(A_m=Am.tolist(), A_e=Ae.tolist(), transient_abs_dA_m=np.abs(Am - At).tolist(), transient_abs_dA_e=np.abs(Ae - Et).tolist())
        if W_eff is not None:
            mt = periodic_test(ts, T, k['m'] if roll else None, k['ec'] if roll else None, p, W_eff, pcfg, rs, point=None if roll else (m2c, ecc))
            r['stationary_test'] = dict(passed=mt['passed'], checks=mt.get('checks'))
            if mt['passed']:
                meths[n] = (k, roll)
            else:
                r['status'] = 'not periodic-stationary on the window: transient comparison only'
        out['methods'][n] = r
    if W_eff is not None and meths:
        B = t['m'].shape[1]; win = lambda m2, ec: (cycle_areas(ts, T, m2, p)[W_eff].mean(), cycle_areas(ts, T, ec, p)[W_eff].mean())
        at0, et0 = win((t['m'] ** 2).mean(1), t['ec'].mean(1)); pt, bs = {}, {n: [] for n in meths}
        for n, (k, roll) in meths.items():
            am, ae = win((k['m'] ** 2).mean(1), k['ec'].mean(1)) if roll else win(k['m2'], k['ec'])
            pt[n] = (am - at0, am / at0 - 1, ae - et0, ae / et0 - 1)
        for _ in range(nb):
            i = strat_resample(rs, B); at, et = win((t['m'][:, i] ** 2).mean(1), t['ec'][:, i].mean(1))   # shared truth resample
            for n, (k, roll) in meths.items():
                if roll:
                    j = strat_resample(rs, k['m'].shape[1]); am, ae = win((k['m'][:, j] ** 2).mean(1), k['ec'][:, j].mean(1))
                else:
                    am, ae = win(k['m2'], k['ec'])
                bs[n].append((am - at, am / at - 1, ae - et, ae / et - 1))
        for n in meths:
            b_ = np.array(bs[n]); r = out['methods'][n]
            for c_, nm in enumerate(('dA_m', 'rel_A_m', 'dA_e', 'rel_A_e')):
                lo, hi, sd = paired_ci(pt[n][c_], b_[:, c_]); r[nm] = float(pt[n][c_]); r[f'{nm}_ci95'] = [lo, hi]
            r['A_m_rel'] = abs(pt[n][1]); r['A_e_rel'] = abs(pt[n][3])
        if primary and all(x in meths for x in primary['pair']):
            a_, b2 = primary['pair']; col = 1 if primary.get('metric', 'A_m_rel') == 'A_m_rel' else 3
            d0 = abs(pt[a_][col]) - abs(pt[b2][col]); db = [abs(x[col]) - abs(y[col]) for x, y in zip(bs[a_], bs[b2])]
            lo, hi, sd = paired_ci(d0, db)
            out['primary'] = dict(spec=primary, statistic=f'|rel_{a_}| - |rel_{b2}| on the same truth resample', point=float(d0), ci95=[lo, hi], sd=sd)
        if primary and replication:
            b2 = primary['pair'][1]; col = 1 if primary.get('metric', 'A_m_rel') == 'A_m_rel' else 3; units = []
            for u in replication:
                if u in meths and b2 in meths:
                    d0 = abs(pt[u][col]) - abs(pt[b2][col]); lo, hi, sd = paired_ci(d0, [abs(x[col]) - abs(y[col]) for x, y in zip(bs[u], bs[b2])])
                    units.append(dict(method=u, delta=float(d0), ci95=[lo, hi], sd=sd))
                else:
                    units.append(dict(method=u, delta=None, status='not available (unit or comparator not periodic-stationary on the window, or missing)'))
            d = np.array([x['delta'] for x in units if x['delta'] is not None], float)
            out['primary_distribution'] = dict(n_units=len(units), n_available=int(len(d)), mean=float(d.mean()) if len(d) else None,
                                               sd=float(d.std(ddof=1)) if len(d) > 1 else None, min=float(d.min()) if len(d) else None,
                                               max=float(d.max()) if len(d) else None, frac_unit_better=float(np.mean(d < 0)) if len(d) else None,
                                               units=units, statistic=f'|rel_u| - |rel_{b2}| (negative: unit u closer to truth), paired on the same truth resample')
    if primary and 'primary' not in out:
        out['primary'] = dict(spec=primary, status='not available (no stationary window, or a primary method is not periodic-stationary)')
    if primary and replication and 'primary_distribution' not in out:
        out['primary_distribution'] = dict(n_units=len(replication), n_available=0, status='not available (no stationary window or no stationary method)',
                                           units=[dict(method=u, delta=None) for u in replication])
    return out


def report(res, cfg):
    lines = ['# Driven-protocols score (± = stratified chain-bootstrap SE; relax / fss_t conditional on their inputs; '
             f"E_m2 split at Tc_GP = {res['Tc_split']:.4f} by the APPLIED block temperature)",
             f"lock ok {res['lock']['ok']} {res['lock']['created_utc']} sha {res['lock']['lock_sha256'][:16]}; truth manifest ok {res['truth_manifest']['ok']}", '',
             f"primary comparison (prespecified): {json.dumps(res.get('primary'))}", '',
             '## training provenance (from locked info files)', '', '| method | headline | sees | train_on_quench | quench_fraction |', '|---|---|---|---|---|']
    for n, p in res['provenance'].items():
        lines.append(f"| {n} | {p['headline']} | {p['sees']} | {p['train_on_quench']} | {p['quench_fraction']} |")
    lines.append('')
    for key, r in res['protocols'].items():
        ks = ['E_m2', 'E_m2_dis', 'E_m2_ord', 'E_ec', 'E_m2_final']; fl = r['noise_floor']['E_m2']
        lines += [f"## {key}: {json.dumps(r['protocol'])}",
                  f"noise floor E_m2: half_split {fl['half_split']:.4f}, rollout {fl['rollout']:.4f}, point {fl['point']:.4f}", '',
                  '| method | ' + ' | '.join(ks) + ' |', '|' + '---|' * (len(ks) + 1)]
        for m, s in r['summary'].items():
            lines.append(f'| {m} | ' + ' | '.join('—' if s[k]['point'] is None else
                                                  f"{s[k]['point']:.4f} ± {s[k]['se']:.2g}" if s[k]['se'] is not None else f"{s[k]['point']:.4f}" for k in ks) + ' |')
        if 'cycles' in r:
            c = r['cycles']
            if 'primary' in c:
                lines.append(f"PRIMARY (prespecified): {json.dumps(c['primary'], default=_f)}")
            if 'primary_distribution' in c:
                lines.append(f"PRIMARY distribution over units: {json.dumps({k: v for k, v in c['primary_distribution'].items() if k != 'units'}, default=_f)}; "
                             f"units {[(u['method'], None if u['delta'] is None else round(u['delta'], 4)) for u in c['primary_distribution']['units']]}")
            lines += ['', f"pilot window: {c['pilot_window']} (tried {c['pilot_tried']}); {c['comparison']}",
                      f"truth per-cycle A_m: {[round(x, 4) for x in c['truth_A_m']]}; truth test on window: "
                      f"{c.get('truth_test', {}).get('passed')} {c.get('truth_test', {}).get('checks')}",
                      f"quasi-static control area (relax energy, per cycle): {[round(x, 5) for x in c['quasi_static_control_area']['relax_energy']]}"]
            for m, x in c['methods'].items():
                if 'dA_m' in x:
                    lines.append(f"- {m}: stationary; dA_m {x['dA_m']:.4f} {x['dA_m_ci95']}, rel_A_m {x['rel_A_m']:.3f} {x['rel_A_m_ci95']}; "
                                 f"rel_A_e {x['rel_A_e']:.3f} {x['rel_A_e_ci95']}")
                else:
                    lines.append(f"- {m}: {x.get('status', 'no window')}; stationarity test {x.get('stationary_test', {}).get('checks')}; "
                                 f"transient |ΔA_m| per cycle {[round(v, 4) for v in x['transient_abs_dA_m']]}")
        lines.append('')
    return '\n'.join(lines)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['kernels', 'classical', 'lock', 'truth', 'score', 'all'])
    ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*', help='kernels stage: subset of kernel names (one process per kernel)')
    ap.add_argument('--lock-digest', help='truth stage: hex digest used instead of LOCK.json (skips the lock preflight)')
    ap.add_argument('--no-code-hash', action='store_true', help='score stage: do not check code-file hashes in the lock')
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg, cfg_path = h2h.effective_cfg(a.cfg, out)
    lock.check_method_names(cfg['kernels'])
    for st in (['kernels', 'classical', 'lock', 'truth', 'score'] if a.stage == 'all' else [a.stage]):
        t0 = time.time()
        if st == 'kernels': stage_kernels(cfg, out, a.only)
        elif st == 'classical': stage_classical(cfg, out)
        elif st == 'lock': inh.task_lock(cfg, out, cfg_path, Path(__file__).resolve(), inh.resolve_from(HERE, cfg['contract']), HERE,
                                         None, expected_predictions(cfg))
        elif st == 'truth': stage_truth(cfg, out, a.lock_digest)
        elif st == 'score': stage_score(cfg, out, check_code=not a.no_code_hash)
        tp = out / 'timing.json'; tj = json.loads(tp.read_text()) if tp.exists() else {}; tj[st] = time.time() - t0
        tp.write_text(json.dumps(tj, indent=1))


if __name__ == '__main__':
    main()
