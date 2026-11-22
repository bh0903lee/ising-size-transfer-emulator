"""The quench study job implementations. Every job writes <data>/<job>.json (+ .npz) atomically. See the preregistration for what each
job may use. Job names: rep_s<seed> | tsq_<target>_<task>_L<L> | tlq_<target>_<task>_L<L> | m3cur_s<seed> | cal_<sim> |
sroll_<sim>_<task>_L<L> | lroll_<sim>_<task>_L<L> | clock_<target> | m4_<target> | pred_<target> | pilot | lock | analysis.

Legend: tc = the Tc-precision study in reference/diag_tc_precision; main = the calibration study using lib/legacy_core.
Tasks: Q1 = quench to t_c (observable <m^2>(t)), Q2 = quench to 0.9 t_c (R(t) and the shell structure factor).
Methods (METHODS; simulator ids of calib_b1.parse_sim in brackets):
  M1    calibrated emulator [e<seed>a]: T_ce = Eold, fitted clock, fixed log amplitude as Q1 shift
  M1fs  M1 with a free Q1 log shift;  M1v2  emulator calibrated with T_ce = E256 [e<seed>v];  M1c1  M1 with clock 1
  M2    uncalibrated emulator [e<seed>u<target>]: T_in = T, clock 1, no shift
  M3    18-parameter local logistic kernel (kernels.LocalLogistic; kind 'm3') trained on the replayed data [m<seed>];  M3fs  free Q1 shift
  M4    classical dynamic-scaling fit to the small-size truth (fits.py);  M4w05, M4w2  Q1 with the two sensitivity values of
        omega;  M4n05  Q2 with the growth exponent fixed at 0.5
  M5    calibrated microscopic simulator [cl; kind 'micro'];  M5fs  free Q1 shift"""
import json, math, os, time
from pathlib import Path
import numpy as np
import torch
from . import common as K
from .common import S, MJ, C
from . import quench as Q, kernels as KR, fits as F, calib_b1 as CB

# ------------------------------------------------------------------------------------------------ helpers

_TSM = {}


def tsm(cfg, target):
    if target not in _TSM:
        _TSM[target] = dict(np.load(K.p3path(cfg['tc_data']) / f'tsm_{target}.npz'))
    return _TSM[target]


def tc_of(cfg, target):
    """Target critical temperature T1624 (computed from the tc fine grid; cross-checked against the locked tc value)."""
    tc = CB.target_tc(tsm(cfg, target), tuple(cfg['tc_sizes']))
    ref = K.load_json(K.p3path(cfg['tc_data']) / f"cal_emu{cfg['seeds'][0]}_{target}.json")['tc']['T1624']
    if abs(tc - ref) > 1e-9:
        raise RuntimeError(f'T1624 of {target}: recomputed {tc} != locked tc value {ref}')
    return tc


def task_cfg(cfg, task):
    return cfg['tasks'][task]


def ttimes(cfg, task):
    q = task_cfg(cfg, task)
    return Q.target_times(q['tmin'], q['tmax'], q['n_t'])


def unit_of(kind):
    return 1 if kind == 'micro' else S.TAU


def save_run(out, name, res, meta):
    K.save_npz(out / f'{name}.npz', **res)
    K.save_json(out / f'{name}.json', meta)


# ------------------------------------------------------------------------------------------------ source replay: M3 + patch histogram

def job_rep(cfg, out, seed):
    """Regenerates the emulator's source training data with the same generating code and the same named stream (main root
    seed, ('train_data', seed), same loop as legacy_core jobs.job_train) -- data of the same distribution, bit-identical
    only on the device type used for training -- trains M3
    on these batches with the emulator's optimiser and schedule, and counts the 3x3 input patches (training-distribution
    histogram for the OOD measurement). The first-batch loss comparison is recorded for information only."""
    mc = K.main_cfg(cfg); root = mc['root_seed']; rp = cfg['replay']
    torch.manual_seed(S.stream_seed(root, 'train_init', seed))
    emu0 = S.Emu().to(S.DEV)                                        # the emulator's initial weights (replay check)
    g = S.make_gen(root, 'train_data', seed)
    Tg = np.r_[np.linspace(1.6, 3.6, 21), S.TC_NN]; T = np.repeat(Tg, rp['chains'])
    sm = S.IsingSim(16, T, 0., g); Tt = torch.as_tensor(T, dtype=torch.float32, device=S.DEV)
    s = sm.init(len(T))
    for _ in range(rp['warmup']):
        s = sm.step(s)
    iters = rp['iters']; tr = KR.M3Trainer(iters); emu = MJ.load_net(K.p3path(cfg['main_data']), seed)
    hist = torch.zeros(KR.NPATCH, dtype=torch.int64, device=S.DEV); curve = []; tail = []; loss0 = None
    for it in range(iters):
        y = S.coarse(s)
        for _ in range(S.TAU):
            s = sm.step(s)
        tgt = (S.coarse(s) * 2 + 2).long()
        with torch.no_grad():
            if it == 0:
                loss0 = float(torch.nn.functional.cross_entropy(emu0(y, Tt), tgt))
            if it >= iters - rp['tail']:
                tail.append((float(torch.nn.functional.cross_entropy(emu(y, Tt), tgt)), float(torch.nn.functional.cross_entropy(tr.net(y, Tt), tgt))))
        loss = tr.step(y, Tt, tgt)
        hist += torch.bincount(KR.patch_index((y * 2 + 2).round().long()).reshape(-1), minlength=KR.NPATCH)
        for _ in range(3):
            s = sm.step(s)
        if it % 500 == 0 or it == iters - 1:
            curve.append([it, loss])
    K.add_cost(len(T), rp['warmup'] + iters * (S.TAU + 3), 16)
    ref = K.load_json(K.p3path(cfg['main_data']) / f'train_s{seed}.json')['curve'][0][1]
    ok = abs(loss0 - ref) < rp['check_tol']
    if rp['strict'] and not ok:
        raise RuntimeError(f'replay check failed: initial emulator loss {loss0} != recorded {ref} (source data not reproduced)')
    tmp = str(out / f'rep_s{seed}.pt.tmp'); torch.save(tr.net.state_dict(), tmp); os.replace(tmp, out / f'rep_s{seed}.pt')
    K.save_npz(out / f'hist_s{seed}.npz', hist=hist.cpu().numpy())
    tl = np.array(tail)
    K.save_json(out / f'rep_s{seed}.json', dict(seed=seed, iters=iters, chains_per_T=rp['chains'], warmup=rp['warmup'], params=tr.net.flat().tolist(),
                                              curve=curve, replay_loss0=loss0, recorded_loss0=ref, replay_verified=bool(ok), device=K.device_name(),
                                              tail_nll_emulator=float(tl[:, 0].mean()), tail_nll_m3=float(tl[:, 1].mean()), n_tail=len(tl),
                                              n_patches=int(hist.sum())))


def load_m3(out, seed):
    net = KR.LocalLogistic().to(S.DEV); net.load_state_dict(torch.load(out / f'rep_s{seed}.pt', map_location=S.DEV)); return net.eval()


# ------------------------------------------------------------------------------------------------ truth

def truth_run(cfg, out, name, target, task, L, B, stream_tag):
    q = task_cfg(cfg, task); T = tc_of(cfg, target) * q['T_factor']; J2 = cfg['targets'][target]; tt = ttimes(cfg, task)
    sm = Q.micro_sim(L, T, J2, B, K.gen(cfg, stream_tag, target, task, L))
    rec = np.r_[0, tt]
    res = Q.run_quench(sm, 'micro', B, L, rec, q['q2'], snap_steps=tt, n_snap=cfg['n_snap'], ckpt=str(out / f'{name}__q.ckpt'),
                       save_every=cfg.get('save_every_s', 240.))
    res.update(steps=rec, t=rec.astype(float), snap_steps=tt)
    save_run(out, name, res, dict(job=name, target=target, task=task, L=L, T=T, J2=J2, chains=B, unit_sweeps=1, times=tt.tolist()))


def job_tsq(cfg, out, target, task, L):
    """Small-size truth quench (L <= 24): information every method may use."""
    truth_run(cfg, out, f'tsq_{target}_{task}_L{L}', target, task, L, cfg['chains']['truth_small'], 'tsq')


def job_tlq(cfg, out, target, task, L):
    """Large-size held-out truth (evaluation only; readable only by the analysis job)."""
    truth_run(cfg, out, f'tlq_{target}_{task}_L{L}', target, task, L, cfg['chains']['truth_large'], 'tlq')


# ------------------------------------------------------------------------------------------------ M3 critical temperature

class _SaveEvery(float):
    def __lt__(self, other):
        return True if K.SaveFlag.flag else float.__lt__(self, other)


def run_group(cfg, sim, groups, chains, ln, ckpt, L):
    """As legacy_core jobs.run_group (same sim.run_chains call: cold+/cold-/hot thirds), with the SIGUSR1 save trigger."""
    u = sim.unit_sweeps; stride = max(ln['stride'] // u, 1)
    m = S.run_chains(sim, groups * chains, ln['burn'] // u, ln['nrec'], stride, ckpt, save_every=_SaveEvery(cfg.get('save_every_s', 240.)), group=chains)
    K.add_cost(groups * chains, ((ln['burn'] // u) + ln['nrec'] * stride) * u, L)
    return [S.summarize(m[:, g * chains:(g + 1) * chains]) for g in range(groups)]


def job_m3cur(cfg, out, seed):
    """M3's own Binder curves with the main-pipeline design (legacy_core jobs.job_curves): wide grid at L0/2 and L0,
    centre c0 where U4(L0) = 0.60, narrow grid c0 + offsets at the curve sizes, crossings, Tc_sim = Eold estimator."""
    mc = K.main_cfg(cfg); m3c = cfg['m3cur']; L0 = mc['L0']; net = load_m3(out, seed); A = {}; name = f'm3cur_s{seed}'

    def lens(d):
        f = m3c.get('scale', 1.0)
        return {k: (max(int(v * f), 8) if k in ('burn', 'nrec') else v) for k, v in d.items()}

    def cells(Ts, tag, L, chains, ln):
        tab = S.Table(net, Ts); sm = S.EmuSim(tab, L // 2, np.repeat(np.arange(len(Ts)), chains), K.gen(cfg, 'm3cur', seed, tag, L))
        r = MJ.stack(run_group(cfg, sm, len(Ts), chains, lens(ln), str(out / f'{name}__{tag}_L{L}.ckpt'), L)); del tab, sm
        if S.DEV == 'cuda':
            torch.cuda.empty_cache()
        return r
    Tw = np.round(np.arange(*m3c['wide']), 5)
    for L in (L0 // 2, L0):
        MJ.pack(cells(Tw, 'wide', L, m3c['ch_wide'], m3c['len_small']), f'wide_L{L}_', A)
    Uw = C.Curve(Tw, C.cell_U(A[f'wide_L{L0}_m2c'], A[f'wide_L{L0}_m4c'])); c0 = float(Uw.inv(.60)); c0_fallback = not np.isfinite(c0)
    if c0_fallback:                                # pre-registered fallback (flagged): grid point whose U4 is closest to 0.60
        c0 = float(Tw[int(np.nanargmin(np.abs(Uw.raw - .60)))])
    Tn = np.round(c0 + np.arange(*m3c['narrow_offsets']), 5); cs = m3c['curve_sizes']
    for L, ch in zip(cs, m3c['curve_chains']):
        MJ.pack(cells(Tn, 'narrow', L, ch, m3c['len_curves'][str(L)]), f'narrow_L{L}_', A)
    Un = {L: C.cell_U(A[f'narrow_L{L}_m2c'], A[f'narrow_L{L}_m4c']) for L in cs}
    cross = [float(C.crossing(Tn, Un[a], Un[b])) for a, b in zip(cs[:-1], cs[1:])]
    Tce = float(C.extrapolate_crossings(cross)); fallback = not np.isfinite(Tce)
    if fallback:
        Tce = c0                                   # pre-registered fallback (flagged): no crossing found on the narrow grid
    A['T_wide'] = Tw; A['T_narrow'] = Tn
    K.save_npz(out / f'{name}.npz', **A)
    K.save_json(out / f'{name}.json', dict(seed=seed, c0=c0, c0_fallback=bool(c0_fallback), crossings=cross, Tce=Tce, tce_fallback=bool(fallback), T_wide=Tw.tolist(), T_narrow=Tn.tolist()))


# ------------------------------------------------------------------------------------------------ calibration (CPU, locked)

def job_cal(cfg, out, sim):
    kind, seed, r, tg = CB.parse_sim(sim); tcs = {t: tc_of(cfg, t) for t in cfg['targets']}; L0 = 16
    res = dict(sim=sim, kind=kind, seed=seed, recipe=r, tc=tcs, T_in={}, amp={}, checks={})
    if r == 'u':
        for task in cfg['tasks']:
            res['T_in'][task] = tcs[tg] * task_cfg(cfg, task)['T_factor']
        res['amp'] = {t: 1.0 for t in cfg['targets']}; res['target_bound'] = tg
    else:
        md = K.p3path(cfg['main_data']); td = K.p3path(cfg['tc_data'])
        if kind == 'emu':
            Tce = K.load_json(td / f'ecal_emu{seed}.json')['Tce']['Eold' if r == 'a' else 'E256']; wide = np.load(md / f'curves_emu{seed}.npz')
        elif kind == 'micro':
            Tce = K.load_json(md / 'curves_classical.json')['Tc_sim']; wide = np.load(md / 'curves_classical.npz')
        else:
            mj = K.load_json(out / f'm3cur_s{seed}.json'); Tce = mj['Tce']; wide = np.load(out / f'm3cur_s{seed}.npz'); res['tce_fallback'] = mj['tce_fallback']
        res['Tce'] = Tce
        for task in cfg['tasks']:
            res['T_in'][task] = Tce * task_cfg(cfg, task)['T_factor']
        for t in cfg['targets']:
            res['amp'][t] = CB.amplitude(tsm(cfg, t), wide, tcs[t], Tce, L0)
            ref = None
            if kind == 'emu':
                v = K.load_json(td / f'cal_emu{seed}_{t}.json')['variants']['aT' if r == 'a' else 'v2']; ref = (v['amp'], v['Tce'])
            elif kind == 'micro' and (td / f'cal_classical_{t}.json').exists():
                v = K.load_json(td / f'cal_classical_{t}.json')['variants']['v2']; ref = (v['amp'], v['Tce'])
            if ref is not None:
                res['checks'][t] = dict(amp_tc=ref[0], Tce_tc=ref[1])
                if abs(res['amp'][t] / ref[0] - 1) > 1e-9 or abs(Tce - ref[1]) > 1e-12:
                    raise RuntimeError(f'{sim} {t}: calibration differs from the locked tc value {ref} vs ({res["amp"][t]}, {Tce})')
    K.save_json(out / f'cal_{sim}.json', res)


# ------------------------------------------------------------------------------------------------ simulator rollouts

def make_sim(cfg, out, sim, T_in, L, B, g):
    kind, seed, _, _ = CB.parse_sim(sim)
    if kind == 'micro':
        return Q.micro_sim(L, T_in, 0., B, g), 'micro'
    net = MJ.load_net(K.p3path(cfg['main_data']), seed) if kind == 'emu' else load_m3(out, seed)
    return Q.table_sim(net, T_in, L, B, g), 'emu'


def roll(cfg, out, name, sim, task, L, B, tag):
    q = task_cfg(cfg, task); cal = K.load_json(out / f'cal_{sim}.json'); T_in = cal['T_in'][task]
    sm, kind = make_sim(cfg, out, sim, T_in, L, B, K.gen(cfg, tag, sim, task, L)); u = unit_of(CB.parse_sim(sim)[0])
    max_steps = int(math.ceil(q['tmax'] * cfg['sim_span'] / u))
    snap = np.unique(np.maximum(np.round(ttimes(cfg, task) / u).astype(np.int64), 1))
    rec = Q.sim_steps(max_steps, cfg['sim_grid']['per_decade'], cfg['sim_grid']['dense_upto'], extra=snap)
    res = Q.run_quench(sm, kind, B, L, rec, q['q2'], snap_steps=snap, n_snap=cfg['n_snap'], ckpt=str(out / f'{name}__q.ckpt'),
                       save_every=cfg.get('save_every_s', 240.))
    res.update(steps=rec, t=rec.astype(float) * u, snap_steps=snap)
    save_run(out, name, res, dict(job=name, sim=sim, task=task, L=L, T_in=T_in, chains=B, unit_sweeps=u, max_steps=max_steps))


def job_sroll(cfg, out, sim, task, L):
    roll(cfg, out, f'sroll_{sim}_{task}_L{L}', sim, task, L, cfg['chains']['sim_small'], 'sroll')


def large_chains(cfg, sim):
    """Chains of a large rollout: the microscopic simulator (M5) uses sim_large_micro (for cost)."""
    return cfg['chains']['sim_large_micro'] if CB.parse_sim(sim)[0] == 'micro' else cfg['chains']['sim_large']


def job_lroll(cfg, out, sim, task, L):
    roll(cfg, out, f'lroll_{sim}_{task}_L{L}', sim, task, L, large_chains(cfg, sim), 'lroll')


# ------------------------------------------------------------------------------------------------ curves from per-chain records

def wmean(a, w):
    """Chain mean along axis 1 with bootstrap weights w (None = plain mean)."""
    a = np.asarray(a)
    return a.mean(1) if w is None else np.tensordot(a, w, axes=([1], [0]))


def curve_q1(run, w=None):
    """log <m^2> at the record times."""
    m = np.asarray(run['m'], np.float64)
    return np.log(wmean(m * m, w))


def curve_q2(run, w=None):
    """(log R [nrec], log S shells [nrec, J]) at the record times."""
    s0 = wmean(np.asarray(run['s0'], np.float64), w); s1 = wmean(np.asarray(run['s1'], np.float64), w)
    return np.log(2 * math.pi * s0 / s1), np.log(wmean(np.asarray(run['S'], np.float64), w))


def load_run(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ clocks (CPU, locked)

def q2_truth_window(cfg, lR_true, L):
    """Pre-saturation window of a small-size Q2 truth (indices into the target times)."""
    q = cfg['clock']
    return F.q2_window(np.exp(lR_true), L, q['q2_window_frac'], q['q2_min_points'])


def fit_clocks(cfg, target, tsq_runs, sroll_runs, cals, wq=None, ws=None):
    """All clock fits of one target (point estimate or one bootstrap replicate).
    tsq_runs {(task, L): run}, sroll_runs {(sim, task, L): run}, cals {sim: cal}; wq / ws: bootstrap weights per run.
    Per calibrated simulator:
      'Q1'   main: clock c with the FIXED tc log amplitude as shift (log amp of the simulator's own calibration);
      'Q1fs' secondary: c and one free log shift fitted together;
      'Q2'   c and one free log shift of S, on the pre-saturation window of each size only.
    Missing inputs give c = NaN (the prediction is then missing)."""
    sizes = cfg['clock_sizes']; wq = wq or {}; ws = ws or {}; res = {}
    sims = [s_ for s_ in CB.sim_ids(cfg) if CB.calibrated(s_)]
    trc = {}
    for task in cfg['tasks']:
        for L in sizes:
            r = tsq_runs.get((task, L))
            if r is None:
                continue
            w = wq.get((task, L)); t = r['t'][1:]
            if task == 'Q1':
                trc[(task, L)] = (t, curve_q1(r, w)[1:])
            else:
                lR, lS = curve_q2(r, w); win = q2_truth_window(cfg, lR[1:], L)
                trc[(task, L)] = (t[win], lS[1:][win])
    nanfit = dict(c=float('nan'), shift=float('nan'), loss=float('nan'), at_bound=True, missing=True)
    for sim in sims:
        cal = cals.get(sim); out_ = {}
        for task in cfg['tasks']:
            ok = cal is not None and all((sim, task, L) in sroll_runs and (task, L) in trc for L in sizes)
            if not ok:
                out_[task] = dict(nanfit)
                if task == 'Q1':
                    out_['Q1fs'] = dict(nanfit)
                continue
            sc = {L: (sroll_runs[(sim, task, L)]['t'], (curve_q1 if task == 'Q1' else (lambda r, w: curve_q2(r, w)[1]))(sroll_runs[(sim, task, L)], ws.get((sim, task, L))))
                  for L in sizes}
            if task == 'Q1':
                la = math.log(cal['amp'][target])
                pairs = [(trc[(task, L)][0], trc[(task, L)][1], sc[L][0], sc[L][1], la) for L in sizes]
                out_['Q1'] = F.fit_clock(pairs, cfg['clock']['bounds'], cfg['clock']['n_grid'])
                out_['Q1fs'] = F.fit_clock(pairs, cfg['clock']['bounds'], cfg['clock']['n_grid'], free_shift=True)
            else:
                pairs = [(trc[(task, L)][0], trc[(task, L)][1], sc[L][0], sc[L][1], 0.) for L in sizes]
                out_['Q2'] = F.fit_clock(pairs, cfg['clock']['bounds'], cfg['clock']['n_grid'], free_shift=True)
        res[sim] = out_
    return res


def small_inputs(cfg, out, target, sims):
    sizes = cfg['clock_sizes']
    tsq = {(task, L): load_run(out / f'tsq_{target}_{task}_L{L}.npz') for task in cfg['tasks'] for L in sizes if (out / f'tsq_{target}_{task}_L{L}.npz').exists()}
    sr = {(s_, task, L): load_run(out / f'sroll_{s_}_{task}_L{L}.npz') for s_ in sims for task in cfg['tasks'] for L in sizes
          if (out / f'sroll_{s_}_{task}_L{L}.npz').exists()}
    cals = {s_: K.load_json(out / f'cal_{s_}.json') for s_ in sims if (out / f'cal_{s_}.json').exists()}
    return tsq, sr, cals


def job_clock(cfg, out, target):
    sims = [s_ for s_ in CB.sim_ids(cfg) if CB.calibrated(s_)]
    tsq, sr, cals = small_inputs(cfg, out, target, sims)
    K.save_json(out / f'clock_{target}.json', dict(target=target, sizes=cfg['clock_sizes'], clocks=fit_clocks(cfg, target, tsq, sr, cals)))


# ------------------------------------------------------------------------------------------------ M4 (CPU, locked)

def m4_fit_all(cfg, runs_q1, runs_q2, w1=None, w2=None, warm=None):
    """runs_q1: {L: tsq run} at m4.q1_sizes; runs_q2: tsq run at m4.q2_size; w1 {L: bootstrap weights} / w2: weights.
    Returns the M4 fit (main + sensitivities). warm: a previous fit (single warm start, used inside the bootstrap)."""
    m4 = cfg['m4']; Ls = m4['q1_sizes']; t = runs_q1[Ls[0]]['t'][1:]; w1 = w1 or {}
    Y = np.array([curve_q1(runs_q1[L], w1.get(L))[1:] for L in Ls])
    se = []
    for L in Ls:
        m2 = np.asarray(runs_q1[L]['m'][1:], np.float64) ** 2
        se.append(m2.std(1) / np.sqrt(m2.shape[1]) / m2.mean(1))
    se = np.array(se); res = dict(q1={})
    for om in [m4['omega']] + m4['omega_sens']:
        st = None if warm is None else [warm['q1'][str(om)]['theta']]
        if warm is not None:
            from scipy.optimize import least_squares  # single warm start inside the bootstrap
            TT, LL = np.meshgrid(t, np.asarray(Ls, float)); lo, hi = F.m4q1_bounds(om, min(Ls))
            try:
                f = least_squares(lambda th: ((F.m4q1_logm2(th, TT, LL, om) - Y) / np.maximum(se, 5e-3)).ravel(),
                                  np.clip(st[0], lo + 1e-9, hi - 1e-9), bounds=(lo, hi), max_nfev=200)
                res['q1'][str(om)] = dict(theta=f.x.tolist(), omega=om)
            except ValueError:
                res['q1'][str(om)] = dict(theta=[float('nan')] * len(F.Q1_NAMES), omega=om)
        else:
            res['q1'][str(om)] = F.fit_m4q1(t, Ls, Y, se, om)
    L2 = m4['q2_size']; r2 = runs_q2; t2 = r2['t'][1:]; lR, lS = curve_q2(r2, w2); lR, lS = lR[1:], lS[1:]
    win = F.q2_window(np.exp(lR), L2, m4['q2_window_frac'], m4['q2_min_points'])
    J = lS.shape[1]; k = 2 * math.pi * np.arange(1, J + 1) / L2
    R = np.exp(lR[win])
    try:
        res['q2'] = dict(window=win.tolist(), size=L2,
                         fitR=F.fit_R(t2[win], R, free_exponent=True), fitR_half=F.fit_R(t2[win], R),
                         F=F.collapse_F((R[:, None] * k[None, :]), np.exp(lS[win]) / (R[:, None] ** 2), m4['bin_w']))
    except (ValueError, IndexError):
        res['q2'] = None                               # reported as a missing M4 prediction
    return res


def job_m4(cfg, out, target):
    m4 = cfg['m4']
    r1 = {L: load_run(out / f'tsq_{target}_Q1_L{L}.npz') for L in m4['q1_sizes']}
    r2 = load_run(out / f"tsq_{target}_Q2_L{m4['q2_size']}.npz")
    K.save_json(out / f'm4_{target}.json', dict(target=target, **m4_fit_all(cfg, r1, r2)))


# ------------------------------------------------------------------------------------------------ predictions (CPU, locked)

METHODS = ['M1', 'M1fs', 'M1v2', 'M1c1', 'M2', 'M3', 'M3fs', 'M4', 'M4w05', 'M4w2', 'M4n05', 'M5', 'M5fs']
FS_METHODS = ('M1fs', 'M3fs', 'M5fs')       # free Q1 shift: reported only, never in a verdict
PRIMARY = ['M1', 'M2', 'M3', 'M4', 'M5']
M4_VARIANTS = {'Q1': ('M4', 'M4w05', 'M4w2'), 'Q2': ('M4', 'M4n05')}


def method_sims(cfg, method, target):
    S_ = cfg['seeds']
    return dict(M1=[f'e{s}a' for s in S_], M1fs=[f'e{s}a' for s in S_], M1v2=[f'e{s}v' for s in S_], M1c1=[f'e{s}a' for s in S_], M2=[f'e{s}u{target}' for s in S_],
                M3=[f'm{s}' for s in S_], M3fs=[f'm{s}' for s in S_], M5=['cl'], M5fs=['cl']).get(method)


def sim_prediction(task, run, w, tt, c, shift):
    """Prediction of a simulator at target times tt: clock c (target sweeps per sim nominal sweep) and log shift (Q1: added
    to log<m^2>; Q2: added to log S; R is a ratio of S sums and is not shifted)."""
    if task == 'Q1':
        return dict(logm2=F.interp_time(tt / c, run['t'], curve_q1(run, w)) + shift)
    lR, lS = curve_q2(run, w)
    return dict(logR=F.interp_time(tt / c, run['t'], lR), logS=F.interp_time(tt / c, run['t'], lS) + shift)


def method_clock(method, task, sim, cal, clocks, target):
    """(c, log shift) of a simulator-based method."""
    ck = clocks.get(sim, {})
    if method == 'M2':
        return 1.0, 0.0
    if method == 'M1c1':
        return 1.0, (math.log(cal['amp'][target]) if task == 'Q1' else 0.0)
    if task == 'Q1':
        if method in FS_METHODS:
            d = ck.get('Q1fs', {}); return d.get('c', float('nan')), d.get('shift', float('nan'))
        return ck.get('Q1', {}).get('c', float('nan')), math.log(cal['amp'][target])
    d = ck.get('Q2', {})
    return d.get('c', float('nan')), d.get('shift', float('nan'))


def m4_prediction(cfg, m4fit, method, task, L, tt):
    """M4 prediction or None (fit missing / failed)."""
    m4 = cfg['m4']
    if m4fit is None:
        return None
    if task == 'Q1':
        om = {'M4': m4['omega'], 'M4w05': m4['omega_sens'][0], 'M4w2': m4['omega_sens'][1]}[method]
        th = m4fit['q1'][str(om)]['theta']
        if not np.all(np.isfinite(th)):
            return None
        return dict(logm2=F.m4q1_logm2(th, tt.astype(float), np.full(len(tt), float(L)), om))
    if m4fit.get('q2') is None:
        return None
    J = L // 4; k = 2 * math.pi * np.arange(1, J + 1) / L
    fr = m4fit['q2']['fitR_half' if method == 'M4n05' else 'fitR']
    R, lS = F.m4q2_predict(fr, m4fit['q2']['F'], tt.astype(float), k, m4['porod'])
    return dict(logR=np.log(R), logS=lS)


def predict_all(cfg, target, lruns, cals, clocks, m4fit, weights=None):
    """{(method, task, L): {'per_seed': [pred dict or None], 'sims': [...]} } for every method at the evaluation sizes.
    lruns: {(sim, task, L): run or None}; weights: {(sim, task, L): w} for the bootstrap."""
    out = {}
    for task in cfg['tasks']:
        tt = ttimes(cfg, task).astype(float)
        for L in task_cfg(cfg, task)['sizes']:
            for method in METHODS:
                if method.startswith('M4'):
                    if method in M4_VARIANTS[task]:
                        out[(method, task, L)] = dict(per_seed=[m4_prediction(cfg, m4fit, method, task, L, tt)], sims=['M4'])
                    continue
                preds = []
                for sim in method_sims(cfg, method, target):
                    run = lruns.get((sim, task, L)); cal = cals.get(sim)
                    if run is None or cal is None:
                        preds.append(None); continue
                    c, sh = method_clock(method, task, sim, cal, clocks, target)
                    if not (np.isfinite(c) and np.isfinite(sh)):
                        preds.append(None); continue
                    preds.append(sim_prediction(task, run, None if weights is None else weights.get((sim, task, L)), tt, c, sh))
                out[(method, task, L)] = dict(per_seed=preds, sims=method_sims(cfg, method, target))
    return out


def lroll_inputs(cfg, out, target):
    sims = sorted({s for m in METHODS if method_sims(cfg, m, target) for s in method_sims(cfg, m, target)})
    lr = {}
    for task in cfg['tasks']:
        for L in task_cfg(cfg, task)['sizes']:
            for sim in sims:
                p = out / f'lroll_{sim}_{task}_L{L}.npz'
                lr[(sim, task, L)] = load_run(p) if p.exists() else None
    cals = {s: K.load_json(out / f'cal_{s}.json') for s in sims if (out / f'cal_{s}.json').exists()}
    return sims, lr, cals


def jsonable(pred):
    return {f'{m}|{t}|{L}': dict(sims=v['sims'], per_seed=[None if p is None else {k: np.asarray(a).tolist() for k, a in p.items()} for p in v['per_seed']])
            for (m, t, L), v in pred.items()}


def job_pred(cfg, out, target):
    sims, lr, cals = lroll_inputs(cfg, out, target)
    clocks = K.load_json(out / f'clock_{target}.json')['clocks'] if (out / f'clock_{target}.json').exists() else {}
    m4fit = K.load_json(out / f'm4_{target}.json') if (out / f'm4_{target}.json').exists() else None
    pred = predict_all(cfg, target, lr, cals, clocks, m4fit)
    missing = sorted(f'{s}|{t}|{L}' for (s, t, L), r in lr.items() if r is None)
    K.save_json(out / f'pred_{target}.json', dict(target=target, times={t: ttimes(cfg, t).tolist() for t in cfg['tasks']}, missing_rollouts=missing,
                                                 missing_m4=m4fit is None, missing_clock=not (out / f'clock_{target}.json').exists(),
                                                 predictions=jsonable(pred)))


# ------------------------------------------------------------------------------------------------ lock (CPU)

LOCK_PREFIX = ('cal_', 'clock_', 'm4_', 'pred_', 'sroll_', 'lroll_', 'tsq_', 'rep_', 'hist_', 'm3cur_', 'pilot')


def lock_files(out):
    return sorted(p for p in Path(out).iterdir() if p.is_file() and p.name.startswith(LOCK_PREFIX) and p.suffix in ('.json', '.npz', '.pt')
                  and '.tmp' not in p.name and not p.name.endswith('.ckpt'))


def job_lock(cfg, out):
    """Hashes every prediction and every input of a prediction BEFORE the analysis may read any truth. The analysis refuses
    to start if a hash differs. Truth files are neither read nor hashed here."""
    files = {p.name: K.sha256(p) for p in lock_files(out)}
    code = {p.name: K.sha256(p) for p in sorted(K.HERE.glob('*.py'))}
    K.save_json(out / 'PRED_LOCK.json', dict(time_utc=time.strftime('%F %T', time.gmtime()), config_sha256=K.cfg_hash(cfg), files=files, code=code,
                                             n_files=len(files)))


def verify_lock(cfg, out):
    """Raise unless PRED_LOCK.json exists, was made with this config and every locked file is unchanged."""
    p = Path(out) / 'PRED_LOCK.json'
    if not p.exists():
        raise RuntimeError('no PRED_LOCK.json: predictions are not locked; the analysis may not read the truth')
    lk = K.load_json(p)
    if lk['config_sha256'] != K.cfg_hash(cfg):
        raise RuntimeError('PRED_LOCK.json was made with a different config')
    bad = [n for n, h in lk['files'].items() if not (Path(out) / n).exists() or K.sha256(Path(out) / n) != h]
    if bad:
        raise RuntimeError(f'locked files changed or missing: {bad[:5]}')
    return lk
