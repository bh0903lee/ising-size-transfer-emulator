"""Data generation from the microscopic family simulator.

Information contract (what each product may be used for; the per-method view is fam/model.py MODES):
  * tref_small(): small-size (L <= 16) micro scan -> U4 crossing Tref_small. Allowed for every system, including
    holdouts, because GP-FSS gets the same kind of small-size information. It places temperature grids, and it is
    therefore visible to every method that receives temperatures.
  * coarse_block(): continuous coarse 2x2 trajectories (frame every TAU sweeps) at one size and a temperature list.
  * micro_moments(): per-chain time-averaged m^2, m^4 (whole run and first / second half) and optionally the m
    series -> truth and FSS inputs.
Every call takes a block id from systems.block_id(); the random stream is make_gen(*block_id).
Chains per temperature must be a multiple of 3 (equal cold+ / cold- / hot thirds at every temperature).
Every block returns `budget` = chain-sweeps and site-updates actually simulated (for the fairness table).
"""
import time

import numpy as np
import torch

from .sim import LatticeModel, coarse_codes
from .systems import block_id
from .util import DEV, TAU, assert_finite_T, make_gen


def _model(sysm, L, T, chains):
    T = assert_finite_T(T, f'{sysm.name} L{L}')
    if chains % 3:
        raise ValueError(f'chains per temperature must be a multiple of 3 (got {chains})')
    Ts = np.repeat(T, chains)
    return LatticeModel(sysm.kind, L, L, T=Ts, Jx=sysm.Jx, Jy=sysm.Jy, J2=sysm.J2), Ts


def _budget(n_chains, sweeps, L):
    return dict(chain_sweeps=int(n_chains * sweeps), site_updates=int(n_chains * sweeps * L * L))


@torch.no_grad()
def coarse_block(sysm, role, L, T, chains, burn, nframes, tag='0', manifest=None):
    """Coarse trajectories. Returns dict(frames int8 [nframes, nT * chains, L/2, L/2] (cpu), T float32 [nT * chains],
    id, seconds, budget). Chain order: temperature-major (chain k belongs to T[k // chains])."""
    bid = block_id(sysm.name, role, L, tag)
    g = make_gen(*bid)
    t0 = time.time()
    model, Ts = _model(sysm, L, T, chains)
    x = model.init(g)
    for _ in range(burn):
        x = model.step(x, g)
    fr = []
    for _ in range(nframes):
        fr.append(coarse_codes(x, sysm.kind).cpu())
        for _ in range(TAU):
            x = model.step(x, g)
    bud = _budget(len(Ts), burn + nframes * TAU, L)
    out = dict(frames=torch.stack(fr), T=torch.as_tensor(Ts, dtype=torch.float32), id=bid, chains=chains,
               T_list=np.asarray(T, float).tolist(), L=L, seconds=time.time() - t0, budget=bud)
    if manifest is not None:
        manifest.append(dict(system=sysm.name, role=role, L=L, id=list(bid), T=out['T_list'], chains=chains,
                             burn=burn, nframes=nframes, kind='coarse', **bud))
    return out


@torch.no_grad()
def micro_moments(sysm, role, L, T, chains, burn, nrec, tag='0', series=False, manifest=None):
    """Per-chain time averages of m^2 and m^4 over nrec records spaced TAU sweeps (same estimator as the output-structure pilot).
    Returns dict(m2, m4 [nT, chains] whole-run averages; m2_h1, m2_h2, m4_h1, m4_h2 [nT, chains] first/second-half
    averages (stationarity diagnostics); half [nT] = mean_chains(m2_h1 - m2_h2); m (optional series
    [nrec, nT, chains], Ising signed m, Potts |order parameter|); T; budget; seconds)."""
    bid = block_id(sysm.name, role, L, tag)
    g = make_gen(*bid)
    t0 = time.time()
    model, Ts = _model(sysm, L, T, chains)
    if nrec < 2 or nrec % 2:
        raise ValueError('nrec must be even and >= 2 (two equal halves)')
    B = len(Ts)
    x = model.init(g)
    for _ in range(burn):
        x = model.step(x, g)
    acc = {k: torch.zeros(B, dtype=torch.float64, device=DEV) for k in ('m2_h1', 'm2_h2', 'm4_h1', 'm4_h2')}
    ser = []
    for r in range(nrec):
        for _ in range(TAU):
            x = model.step(x, g)
        q2 = model.order_sq(x).double()
        h = 'h1' if r < nrec // 2 else 'h2'
        acc['m2_' + h] += q2
        acc['m4_' + h] += q2 * q2
        if series:
            ser.append(x.mean((1, 2)).float().cpu() if sysm.kind == 'ising' else q2.float().sqrt().cpu())
    nT = len(T)
    sh = (nT, chains)
    hn = nrec // 2
    out = {k: (v / hn).view(sh).cpu().numpy() for k, v in acc.items()}
    out['m2'] = .5 * (out['m2_h1'] + out['m2_h2'])
    out['m4'] = .5 * (out['m4_h1'] + out['m4_h2'])
    out['half'] = (out['m2_h1'] - out['m2_h2']).mean(1)
    bud = _budget(B, burn + nrec * TAU, L)
    out.update(T=np.asarray(T, float), L=L, chains=chains, id=bid, seconds=time.time() - t0, budget=bud)
    if series:
        out['m'] = torch.stack(ser).view(nrec, nT, chains).numpy()
    if manifest is not None:
        manifest.append(dict(system=sysm.name, role=role, L=L, id=list(bid), T=out['T'].tolist(), chains=chains,
                             burn=burn, nrec=nrec, kind='micro', **bud))
    return out


def binder(m2, m4):
    """U4 = 1 - <m^4> / (3 <m^2>^2) over chains (axis -1)."""
    a, b = np.mean(m2, -1), np.mean(m4, -1)
    return 1 - b / (3 * a * a)


def binder_jack_var(m2, m4):
    """Delete-one-chain jackknife variance of U4 per T (chains on the last axis)."""
    C = m2.shape[-1]
    a = (m2.sum(-1, keepdims=True) - m2) / (C - 1)
    b = (m4.sum(-1, keepdims=True) - m4) / (C - 1)
    li = 1 - b / (3 * a * a)
    return (C - 1) / C * ((li - li.mean(-1, keepdims=True)) ** 2).sum(-1)


def crossing(T, ua, ub, se=None, guess=None, z=2.0):
    """U4 crossing temperature of d = ub - ua (ub = larger size): sign change from d > 0 (low T) to d <= 0, linear
    interpolation inside one bracket of adjacent grid points.
    A bracket i is a candidate only if the sign change is ESTABLISHED: some grid point at or below T_i has
    d > z * se and some grid point at or above T_{i+1} has d < -z * se (se = per-T standard error of d). A plain
    first sign change is fooled by low-T noise (|d| ~ 1e-3); without se every plain sign change is a candidate.
    Among candidates the one closest to `guess` (or the first if guess is None) is returned. NaN if none."""
    T, d = np.asarray(T, float), np.asarray(ub) - np.asarray(ua)
    se = np.zeros_like(d) if se is None else np.asarray(se, float)
    pos, neg = d > z * se, d < -z * se
    cand = []
    for i in np.where((d[:-1] > 0) & (d[1:] <= 0))[0]:
        if pos[:i + 1].any() and neg[i + 1:].any():
            cand.append(float(T[i] + d[i] / (d[i] - d[i + 1]) * (T[i + 1] - T[i])))
    if not cand:
        return float('nan')
    return cand[0] if guess is None else min(cand, key=lambda c: abs(c - guess))


TREF_SANITY = 0.3  # |Tref / guess - 1| above this -> not 'refined' (normal systems 1.00-1.18)


def tref_small(sysm, guess, cfg, manifest=None, keep_scan=False):
    """Small-size Tc reference: two-stage U4 crossing of L = cfg sizes (default 8, 16) on a micro scan.
    Stage 1: guess * (1 + linspace(-w1, w1, n1)); stage 2 around the stage-1 crossing with half-width w2.
    `guess` must not come from large-size truth (we use the Onsager value of (Jx + J2, Jy + J2), a closed form).
    status: 'refined' (both stages crossed and |Tref / guess - 1| <= TREF_SANITY), 'coarse_only' (stage 2 had no
    crossing, or the sanity check failed), 'failed' (Tref = NaN). Crossings are noise-thresholded and the one closest
    to the stage centre is used (crossing()).
    Only 'refined' systems are usable downstream (run.py enforces this).
    keep_scan: also return the stage-1 (refined) magnetisation series per size under key 'scan' (not json-able) so the
    GP-FSS arm 'gp_fss_tcscan' can reuse exactly these already-paid small-size data.
    Returns dict(Tref, status, stage0, stage1, seconds, budget[, scan])."""
    sizes = cfg.get('sizes', [8, 16])
    t0 = time.time()
    res = {}
    centre = guess
    bud = dict(chain_sweeps=0, site_updates=0)
    for stage, (w, n) in enumerate([(cfg.get('w1', .3), cfg.get('n1', 25)), (cfg.get('w2', .06), cfg.get('n2', 13))]):
        T = centre * (1 + np.linspace(-w, w, n))
        u = []
        for L in sizes:
            mm = micro_moments(sysm, 'tcscan', L, T, cfg['chains'], cfg['burn'], cfg['nrec'], tag=f'stage{stage}',
                               manifest=manifest, series=keep_scan and stage == 1)
            if keep_scan and stage == 1:
                res.setdefault('scan', dict(T=T, m={}, ids={}))
                res['scan']['m'][L] = mm['m']
                res['scan']['ids'][L] = list(mm['id'])
            for k in bud:
                bud[k] += mm['budget'][k]
            u.append((binder(mm['m2'], mm['m4']), binder_jack_var(mm['m2'], mm['m4'])))
        se = np.sqrt(u[0][1] + u[-1][1])
        c = crossing(T, u[0][0], u[-1][0], se=se, guess=centre)
        u = [x[0] for x in u]
        res[f'stage{stage}'] = dict(T=T.tolist(), U4=[x.tolist() for x in u], crossing=c)
        if not np.isfinite(c):
            break
        centre = c
    found = np.isfinite(res['stage0']['crossing'])
    res['status'] = 'refined' if found and np.isfinite(res.get('stage1', {}).get('crossing', np.nan)) else \
        ('coarse_only' if found else 'failed')
    res['Tref'] = float(centre) if found else float('nan')
    res['guess_ratio'] = float(centre / guess) if found else float('nan')
    if res['status'] == 'refined' and abs(res['guess_ratio'] - 1) > TREF_SANITY:
        res['status'] = 'coarse_only'
        res['sanity'] = f'|Tref/guess - 1| = {abs(res["guess_ratio"] - 1):.3f} > {TREF_SANITY}'
    res['guess'] = float(guess)
    res['seconds'] = time.time() - t0
    res['budget'] = bud
    return res


def onsager_guess(sysm):
    """Closed-form initial guess for the scan centre (no simulation, no truth): Onsager Tc of (Jx + J2, Jy + J2)."""
    from .sim import onsager_tc
    return onsager_tc(sysm.Jx + sysm.J2, sysm.Jy + sysm.J2)


def order_by_start_type(x, axis=-1):
    """Reorder chains so start types are contiguous thirds (cold+, cold-, hot), the layout fss.split_chains assumes."""
    from .sim import start_types
    n = x.shape[axis]
    if n % 3:
        raise ValueError('chain count must be a multiple of 3')
    idx = np.argsort(start_types(n), kind='stable')
    return np.take(x, idx, axis=axis)
