"""Relaxation-mode diagnostic: does the RG-calibrated emulator reproduce the spatial structure and the mode-resolved
relaxation times of the target at larger sizes, and does one clock factor suffice?

Reuses, read-only, the simulators (lib/legacy_core/sim.py), the trained emulators (train_s*.pt) and the locked
calibrations (calib_*.json) of the calibration experiment (data root: diag_calibration/data).
Names: main = the calibration experiment (config reference/diag_calibration, code lib/legacy_core); cal_RG = its
critical-point-alignment calibration variant, cal_RG_exactTc = the same with the exact critical temperature of the NN target.

Jobs:  dsmall_<target> | dsmallemu_<sim>_<target> | dfit_<sim>_<target> | dtruth_<target>_L<L> | deval_<sim>_<target>_L<L> | danalysis
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

import isingemu
isingemu.use('diag_relaxation_modes')
import sim as S          # noqa: E402  (simulation primitives of the calibration experiment, unchanged)
import jobs as MJ        # noqa: E402  (sim_factory / load_net / save helpers)

MODES = [(0, 0), (1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)]
CLASSES = {'m0': [0], 'm1': [1, 2], 'm2': [3, 4], 'm3': [5, 6]}     # indices into MODES
CNAMES = list(CLASSES)
NLAG = 1500     # lags of the normalised ACF that are stored; tau uses the full window (n // 2)


def lam(n, l):
    """Lattice-Laplacian eigenvalue of mode index n on a periodic coarse lattice of side l."""
    return 4 * (math.sin(math.pi * n[0] / l) ** 2 + math.sin(math.pi * n[1] / l) ** 2)


def basis(l):
    x = torch.arange(l, device=S.DEV, dtype=torch.float32)
    ph = [2 * math.pi * (nx * x[:, None] + ny * x[None, :]) / l for nx, ny in MODES]
    return torch.stack([torch.cos(p) for p in ph]) / l ** 2, torch.stack([torch.sin(p) for p in ph]) / l ** 2


def field_of(sim, state):
    """Coarse field in [-1, 1] on the L/2 lattice for either simulator."""
    if isinstance(sim, S.EmuSim):
        return (state.float() - 2) / 2
    return S.coarse(state)


@torch.no_grad()
def run_modes(sim, B, burn, nrec, stride, ckpt=None, save_every=900., group=None):
    """Like sim.run_chains but records the Fourier amplitudes of MODES: returns a[nrec, B, len(MODES), 2] (numpy float32).
    burn and stride are in simulator steps. Resumable through `ckpt` (state, generator state, progress, series)."""
    out = torch.empty(nrec, B, len(MODES), 2, device=S.DEV)
    done_burn, r = 0, 0
    if ckpt and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        state = sim.unpack(ck['state']); sim.gen.set_state(ck['gen']); done_burn, r = ck['burn'], ck['r']
        out[:r] = ck['out'].to(S.DEV)
    else:
        state = sim.init(B, group)
    l = field_of(sim, state).shape[-1]; cs, sn = basis(l); last = time.time()

    def save():
        if not ckpt:
            return
        tmp = ckpt + '.tmp'
        torch.save(dict(state=sim.pack(state), gen=sim.gen.get_state(), burn=done_burn, r=r, out=out[:r].cpu()), tmp)
        os.replace(tmp, ckpt)

    while done_burn < burn:
        state = sim.step(state); done_burn += 1
        if done_burn % 256 == 0 and time.time() - last > save_every:
            save(); last = time.time()
    while r < nrec:
        for _ in range(stride):
            state = sim.step(state)
        f = field_of(sim, state)
        out[r, :, :, 0] = torch.einsum('bxy,nxy->bn', f, cs); out[r, :, :, 1] = -torch.einsum('bxy,nxy->bn', f, sn); r += 1
        if r % 16 == 0 and time.time() - last > save_every:
            save(); last = time.time()
    res = out.cpu().numpy()
    if ckpt and os.path.exists(ckpt):
        os.remove(ckpt)
    return res


# ------------------------------------------------------------------------------------------------ statistics

def acf_sum(x):
    """Unnormalised autocovariance (zero-mean assumed by symmetry) of x[nrec, chains], summed over chains: returns [NLAG']."""
    n = x.shape[0]; f = np.fft.rfft(x, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), n=2 * n, axis=0)[:n].sum(1) / (n - np.arange(n))
    return ac[:n // 2]


def tau_from_rho(rho, c=6.0):
    tau = .5
    for w in range(1, len(rho)):
        tau += rho[w]
        if w >= c * max(tau, .5):
            return float(tau), True
    return float(tau), False


def class_summary(a, cname, nblock=6):
    """a[nrec, chains, nmodes, 2] for one temperature cell -> structure factor, normalised ACF, tau (records) with a
    chain-block jackknife standard error. Components with (numerically) zero variance (imaginary part of real modes) are skipped."""
    comps = []
    for mi in CLASSES[cname]:
        for part in (0, 1):
            x = a[:, :, mi, part].astype(np.float64)
            if x.var() > 1e-14:
                comps.append(x)
    nch = a.shape[1]; S2 = float(np.mean([np.sum([(a[:, :, mi, p].astype(np.float64) ** 2).mean() for p in (0, 1)]) for mi in CLASSES[cname]]))
    tot = sum(acf_sum(x) for x in comps); rho = tot / tot[0]; tau, closed = tau_from_rho(rho)
    blocks = []
    for b in range(nblock):
        idx = np.arange(b, nch, nblock)
        tb = sum(acf_sum(x[:, idx]) for x in comps); tb = tb / tb[0]
        blocks.append(tau_from_rho(tb)[0])
    return dict(S=S2, tau=tau, closed=bool(closed), tau_se=float(np.std(blocks, ddof=1) / math.sqrt(nblock)), rho=rho[:NLAG].astype(np.float32), ncomp=len(comps))


def summarize_cell(a, stride_sweeps, mixing):
    """All classes for one temperature cell. tau is returned in sweeps (of the simulator's nominal clock)."""
    out = {}
    for c in CNAMES:
        s = class_summary(a, c)
        out[c] = dict(S=s['S'], tau=s['tau'] * stride_sweeps, tau_records=s['tau'], closed=s['closed'], tau_se=s['tau_se'] * stride_sweeps, ncomp=s['ncomp'])
        out[c + '_rho'] = s['rho']
    m = a[:, :, 0, 0]; sm = S.summarize(m)
    out['msq'] = float(sm['m2c'].mean()); out['U4'] = float(S.U4_from(sm['m2c'], sm['m4c']))
    out['rhat_m2'] = float(sm['rhat_m2']); out['ess_m2'] = float(sm['ess_m2'])
    out['mixed'] = bool(out['rhat_m2'] < mixing['rhat_max'] and out['ess_m2'] >= mixing['ess_min'])
    return out


def split_save(out, name, cells, meta, raw=None):
    """cells: list of summarize_cell outputs. Scalars go to JSON, ACF curves to npz, raw series (float16) to raw_<name>.npz."""
    js = dict(meta); js['cells'] = [{k: v for k, v in c.items() if not k.endswith('_rho')} for c in cells]
    MJ.save_npz(out / f'{name}.npz', **{f'cell{i}_{k}': v for i, c in enumerate(cells) for k, v in c.items() if k.endswith('_rho')})
    if raw is not None:
        MJ.save_npz(out / f'raw_{name}.npz', a=raw.astype(np.float16))
    MJ.save_json(out / f'{name}.json', js)


def lens(cfg, d):
    f = cfg.get('scale', 1.0)
    return {k: (max(int(v * f), 16) if k in ('burn', 'nrec') else v) for k, v in d.items()}


def main_data(cfg):
    """`main_data` is absolute or relative to the data root."""
    return isingemu.data_path(cfg['main_data']).resolve()


def target_T(cfg, target, L):
    """Target temperatures Tref*(1+x) and their index in the main calibration grid. Tref comes from the main run."""
    tm = json.loads((main_data(cfg) / f'tsmall_{target}.json').read_text())
    xs = cfg['x_small'] if L <= cfg['L0'] else (cfg['x_large'] if L >= cfg['large_from'] else cfg['x_eval'])
    return tm['Tref'], [tm['Tref'] * (1 + x) for x in xs], xs


# ------------------------------------------------------------------------------------------------ jobs

def job_truth(cfg, out, target, L, name, small):
    """Truth and an independent replica (noise floor). For small sizes this is information the fits may use."""
    Tref, T, xs = target_T(cfg, target, L); J2 = cfg['targets'][target]
    ch = cfg['chains_small'] if small else cfg['chains'][str(L)]
    ln = lens(cfg, cfg['len_small'] if small else cfg['len'][str(L)])
    gen = S.make_gen(cfg['root_seed'], 'dyn_truth', target, L)
    sm = S.IsingSim(L, np.repeat(T, 2 * ch), J2, gen)
    a = run_modes(sm, len(T) * 2 * ch, ln['burn'], ln['nrec'], ln['stride'], str(out / f'{name}.ckpt'), group=ch)
    cells = []
    for i in range(len(T)):
        for half in (0, 1):
            cells.append(summarize_cell(a[:, i * 2 * ch + half * ch: i * 2 * ch + (half + 1) * ch], ln['stride'], cfg['mixing']))
    split_save(out, name, cells, dict(target=target, L=L, T=T, x=xs, Tref=Tref, order='per temperature: truth, replica', stride_sweeps=ln['stride'], chains=ch),
               raw=a if cfg.get('save_raw', True) else None)


def job_emu(cfg, out, sim_id, target, L, name, small):
    """Emulator rollout at the input temperatures fixed by the main experiment's cal_RG calibration (no refitting)."""
    cal = json.loads((main_data(cfg) / f'calib_{sim_id}_{target}.json').read_text())
    Tref, T, xs = target_T(cfg, target, L); v = cal['variants']['cal_RG']
    ix = [int(np.argmin(abs(np.array(cal['T']) - t))) for t in T]
    Tin = [v['T_in'][i] for i in ix]; amp = [v['amp'][i] for i in ix]
    if not np.all(np.isfinite(Tin)):
        raise RuntimeError('cal_RG input temperature is not finite for this cell')
    make, _ = MJ.sim_factory(cfg, main_data(cfg), sim_id, Tin, 'dyn')
    ch = cfg['chains_small'] if small else cfg['chains'][str(L)]
    ln = lens(cfg, cfg['len_small'] if small else cfg['len'][str(L)])
    gen = S.make_gen(cfg['root_seed'], 'dyn_emu', sim_id, target, L)
    sm = make(L, np.repeat(np.arange(len(Tin)), ch), gen); u = sm.unit_sweeps
    stride = max(ln['stride'] // u, 1)
    a = run_modes(sm, len(Tin) * ch, ln['burn'] // u, ln['nrec'], stride, str(out / f'{name}.ckpt'), group=ch)
    cells = [summarize_cell(a[:, i * ch:(i + 1) * ch], stride * u, cfg['mixing']) for i in range(len(Tin))]
    split_save(out, name, cells, dict(sim=sim_id, target=target, L=L, T=T, x=xs, T_in=Tin, amp=amp, main_time_factor=cal['time_factor'],
                                      stride_sweeps=stride * u, chains=ch), raw=a if cfg.get('save_raw', True) else None)


def job_fit(cfg, out, sim_id, target):
    """Clock models from SMALL sizes only (target truth at L <= L0 and the emulator's own small rollouts). Locked before any
    large-size truth is generated."""
    L0 = cfg['L0']; sizes = cfg['small_sizes']; rows = []
    for L in sizes:
        t = json.loads((out / f'dsmall_{target}_L{L}.json').read_text()); e = json.loads((out / f'dsmallemu_{sim_id}_{target}_L{L}.json').read_text())
        tc, ec = t['cells'][0], e['cells'][0]      # truth half at Tref; emulator at T_in(Tref)
        for c in CNAMES:
            ok = tc[c]['closed'] and ec[c]['closed'] and tc[c]['tau_records'] >= 2 and ec[c]['tau_records'] >= 2
            n = MODES[CLASSES[c][0]]
            rows.append(dict(L=L, cls=c, lam=lam(n, L // 2), tau_true=tc[c]['tau'], tau_emu=ec[c]['tau'], ok=bool(ok),
                             logr=math.log(tc[c]['tau'] / ec[c]['tau']) if ok else None,
                             se=math.hypot(tc[c]['tau_se'] / tc[c]['tau'], ec[c]['tau_se'] / ec[c]['tau']) if ok else None))
    at = {(r['L'], r['cls']): r for r in rows}
    need = lambda c: at[(L0, c)]['logr'] if at[(L0, c)]['ok'] else None
    # per-mode-index clock; a class that is not time-resolved at L0 borrows the ratio of the nearest lower resolved class
    per = {c: need(c) for c in CNAMES}; borrowed = {}
    for c, fb in (('m3', ('m2', 'm1')), ('m2', ('m1',))):
        if per[c] is None:
            for f in fb:
                if per[f] is not None:
                    per[c] = per[f]; borrowed[c] = f; break
    clocks = dict(none=dict(kind='const', log=0.0), scalar_k0=dict(kind='const', log=need('m0')), scalar_k1=dict(kind='const', log=need('m1')),
                  mode_index=dict(kind='per_class', log=per, borrowed=borrowed))
    pts = [r for r in rows if r['ok'] and r['cls'] != 'm0']
    if len(pts) >= 2 and len({round(r['lam'], 9) for r in pts}) >= 2:
        X = np.array([[1., r['lam']] for r in pts]); y = np.array([r['logr'] for r in pts]); w = 1 / np.maximum(np.array([r['se'] for r in pts]), .02)
        th, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        clocks['lambda_linear'] = dict(kind='lambda', theta=[float(th[0]), float(th[1])], n_points=len(pts))
    else:
        clocks['lambda_linear'] = dict(kind='lambda', theta=None, n_points=len(pts))
    MJ.save_json(out / f'dfit_{sim_id}_{target}.json', dict(sim=sim_id, target=target, rows=rows, clocks=clocks))


def clock_log(clock, cname, L):
    """log(clock factor) for class `cname` at size L, or None when the clock could not be fitted."""
    if clock['kind'] == 'const':
        return clock['log']
    if clock['kind'] == 'per_class':
        return clock['log'][cname]
    if clock['theta'] is None:
        return None
    if cname == 'm0':   # the lambda model is fitted on k != 0 modes; at k = 0 it is evaluated at lambda = 0
        return clock['theta'][0]
    return clock['theta'][0] + clock['theta'][1] * lam(MODES[CLASSES[cname][0]], L // 2)


# ------------------------------------------------------------------------------------------------ analysis

def analyse(cfg, out):
    sims = [f'emu{s}' for s in cfg['seeds']]; targets = list(cfg['targets']); Ls = cfg['sizes']; prim = cfg['primary_sizes']
    units = [(s, t) for s in sims for t in targets]; tol = cfg['tolerance']
    load = lambda n: json.loads((out / f'{n}.json').read_text()) if (out / f'{n}.json').exists() else None
    expected = [f'dtruth_{t}_L{L}' for t in targets for L in Ls] + [f'deval_{s}_{t}_L{L}' for s, t in units for L in Ls] + [f'dfit_{s}_{t}' for s, t in units]
    missing = [n for n in expected if not (out / f'{n}.json').exists()]
    rows = []   # one row per (unit, L, class) at Tref
    for s, t in units:
        fit = load(f'dfit_{s}_{t}')
        for L in Ls:
            tr = load(f'dtruth_{t}_L{L}'); ev = load(f'deval_{s}_{t}_L{L}')
            if tr is None or ev is None or fit is None:
                continue
            i0 = int(np.argmin(np.abs(np.array(tr['x']))))             # Tref
            tc, rc, ec = tr['cells'][2 * i0], tr['cells'][2 * i0 + 1], ev['cells'][i0]; amp = ev['amp'][i0]
            for c in CNAMES:
                ok = bool(tc[c]['closed'] and ec[c]['closed'] and tc['mixed'] and ec['mixed'] and tc[c]['tau_records'] >= 2 and ec[c]['tau_records'] >= 2)
                r = dict(sim=s, target=t, L=L, cls=c, ok=ok, tau_true=tc[c]['tau'], tau_emu=ec[c]['tau'], tau_replica=rc[c]['tau'],
                         tau_true_se=tc[c]['tau_se'], tau_emu_se=ec[c]['tau_se'],
                         logS=math.log(amp * ec[c]['S'] / tc[c]['S']), logS_replica=math.log(rc[c]['S'] / tc[c]['S']),
                         floor_tau=abs(math.log(rc[c]['tau'] / tc[c]['tau'])) if rc[c]['closed'] and tc[c]['closed'] else None)
                for k, ck in fit['clocks'].items():
                    lg = clock_log(ck, c, L)
                    r['e_' + k] = (lg + math.log(ec[c]['tau'] / tc[c]['tau'])) if (ok and lg is not None) else None
                rows.append(r)
    clocks = ['none', 'scalar_k0', 'scalar_k1', 'mode_index', 'lambda_linear']

    def unit_err(u, key, classes, sizes, signed=False):
        v = [r[key] for r in rows if (r['sim'], r['target']) == u and r['L'] in sizes and r['cls'] in classes]
        if len(v) != len(classes) * len(sizes) or any(x is None for x in v):
            return None
        return float(np.mean(v)) if signed else float(np.mean(np.abs(v)))
    dec = {}; allc = CNAMES; k_only = ['m1', 'm2', 'm3']
    # D1: static structure of the lowest modes after the (locked) amplitude factor
    d1 = [unit_err(u, 'logS', k_only, prim) for u in units]; a1 = [x for x in d1 if x is not None]
    dec['D1_static_structure'] = dict(n_planned=len(units), n_available=len(a1), mean_abs_log_ratio=float(np.mean(a1)) if a1 else None, tolerance=tol['logS'],
                                      passed=bool(len(a1) == len(units) and np.mean(a1) <= tol['logS']))
    # per-clock error over all classes and primary sizes
    E = {k: [unit_err(u, 'e_' + k, allc, prim) for u in units] for k in clocks}
    for k in clocks:
        av = [x for x in E[k] if x is not None]
        dec[f'E_{k}'] = dict(n_planned=len(units), n_available=len(av), mean_abs_log_tau_ratio=float(np.mean(av)) if av else None, passed=None)
    # D2: one scalar clock (the main experiment's k=0, L0 clock) suffices
    e0 = E['scalar_k0']; av = [x for x in e0 if x is not None]
    tr3 = [unit_err(u, 'e_scalar_k0', ['m3'], prim, signed=True) for u in units]; tr0 = [unit_err(u, 'e_scalar_k0', ['m0'], prim, signed=True) for u in units]
    trend = [a - b for a, b in zip(tr3, tr0) if a is not None and b is not None]
    dec['D2_scalar_clock'] = dict(n_planned=len(units), n_available=len(av), mean_abs_log_tau_ratio=float(np.mean(av)) if av else None, tolerance=tol['logtau'],
                                  mode_trend_m3_minus_m0=float(np.mean(trend)) if trend else None, trend_tolerance=tol['trend'],
                                  passed=bool(len(av) == len(units) and np.mean(av) <= tol['logtau'] and len(trend) == len(units) and abs(np.mean(trend)) <= tol['trend']))
    # D3: a mode-dependent clock fitted on small sizes beats the best scalar clock
    def mean_or_inf(k):
        v = E[k]; return float(np.mean(v)) if all(x is not None for x in v) and v else math.inf
    best_s = min(('scalar_k0', 'scalar_k1'), key=mean_or_inf); best_a = min(('mode_index', 'lambda_linear'), key=mean_or_inf)
    wins = sum(1 for a, b in zip(E[best_a], E[best_s]) if a is not None and b is not None and a < b)
    ms, ma = mean_or_inf(best_s), mean_or_inf(best_a)
    red = (1 - ma / ms) if math.isfinite(ms) and math.isfinite(ma) and ms > 0 else None
    dec['D3_mode_adapter'] = dict(best_scalar=best_s, best_adapter=best_a, mean_scalar=ms if math.isfinite(ms) else None, mean_adapter=ma if math.isfinite(ma) else None,
                                  relative_reduction=red, wins=wins, wins_needed=math.ceil(cfg['d3_win_fraction'] * len(units)), n_planned=len(units),
                                  passed=bool(red is not None and red >= cfg['d3_min_reduction'] and wins >= math.ceil(cfg['d3_win_fraction'] * len(units))))
    if missing:
        verdict = 'INCOMPLETE'
    elif dec['D2_scalar_clock']['n_available'] < len(units):
        verdict = 'UNDECIDED_UNRESOLVED_UNITS'
    elif dec['D2_scalar_clock']['passed']:
        verdict = 'SCALAR_CLOCK_SUFFICIENT'
    elif dec['D3_mode_adapter']['passed']:
        verdict = 'MODE_ADAPTER_HELPS'
    else:
        verdict = 'KINETICS_NOT_TRANSFERRED'
    res = dict(config=cfg['name'], verdict=verdict, missing=missing, decisions=dec, rows=rows, error_law=error_law(cfg))
    MJ.save_json(out.parent / 'results.json', res)
    return res


def error_law(cfg):
    """EXPLORATORY (not pre-registered in the main experiment): on the NN target, cal_RG and cal_RG_exactTc differ only by the
    estimate of the target's critical temperature, so the difference of their Binder cumulants at Tref isolates the
    amplification of a critical-point error with size. The scaling prediction is a factor 2^(1/nu) = 2 per size doubling."""
    d = main_data(cfg); rows = []
    try:
        mc = json.loads(isingemu.path('reference/diag_calibration/configs/main.json').read_text())
    except Exception:
        return dict(available=False)
    for s in mc['train_seeds']:
        r = dict(seed=s)
        for L in mc['eval_sizes']:
            f = d / f'eval_emu{s}_NN_L{L}.npz'; fj = d / f'eval_emu{s}_NN_L{L}.json'
            if not f.exists() or not fj.exists():
                continue
            z = np.load(f); vs = json.loads(fj.read_text())['variants']
            if 'cal_RG' not in vs or 'cal_RG_exactTc' not in vs:
                continue
            ic = len(z['T']) // 2; U = lambda k: 1 - z['m4c'][k][ic].mean() / (3 * z['m2c'][k][ic].mean() ** 2)
            r[f'dU_L{L}'] = float(U(vs.index('cal_RG')) - U(vs.index('cal_RG_exactTc')))
        rows.append(r)
    Ls = mc['eval_sizes']; ratios = []
    for a, b in zip(Ls[:-1], Ls[1:]):
        v = [r[f'dU_L{b}'] / r[f'dU_L{a}'] for r in rows if f'dU_L{a}' in r and f'dU_L{b}' in r and abs(r[f'dU_L{a}']) > 1e-4]
        ratios.append(dict(sizes=[a, b], n=len(v), median_ratio=float(np.median(v)) if v else None, predicted=2.0))
    return dict(available=True, rows=rows, ratios=ratios)


def dispatch(cfg, out, name):
    p = name.split('_')
    if p[0] == 'dsmall': return job_truth(cfg, out, p[1], int(p[2][1:]), name, True)
    if p[0] == 'dsmallemu': return job_emu(cfg, out, p[1], p[2], int(p[3][1:]), name, True)
    if p[0] == 'dfit': return job_fit(cfg, out, p[1], p[2])
    if p[0] == 'dtruth': return job_truth(cfg, out, p[1], int(p[2][1:]), name, False)
    if p[0] == 'deval': return job_emu(cfg, out, p[1], p[2], int(p[3][1:]), name, False)
    if p[0] == 'danalysis': return analyse(cfg, out)
    raise ValueError(name)


if __name__ == '__main__':
    cfg = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); name = sys.argv[3]
    t = time.time()
    try:
        dispatch(cfg, out, name)
    except Exception:
        import traceback
        traceback.print_exc(); sys.exit(1)
    print(f'JOB_OK {name} {time.time() - t:.1f}s', flush=True)
