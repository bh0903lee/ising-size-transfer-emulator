"""Jobs of the held-out zoo (copy of zoo_primary/jobs.py; only job_train passes the new training options, see train.py).
Each job is idempotent and writes <data>/<job>.npz/.json atomically; long rollouts resume from
<data>/<job>__<tag>.ckpt through sim.run_chains. No job in this file may open large-size truth.

  s1data                    independent source (NN, L16) transition set for the held-out one-step NLL S1
  idata                     source (NN, L16) tune/heldout transitions for intervention strengths (interventions.collect)
  train_<m>                 natural variants (train.train_param = main jobs.job_train with width/iters and the held-out zoo options
                            chains-per-T, temperature preset, source lattice size, number of hidden 1x1 layers)
  itune                     interventions.tune on checkpoint 101: thermal/spatial/persistence at the target dNLLs
                            (the held-out zoo dose ladder 0.003, 0.005, 0.02; the thermal locks are produced but not used)
  nll_<m>                   S1 on s1data (+ held-out dNLL with paired SE for interventions on the idata heldout split)
  wide_<m>                  L16 scan + L16 wide Binder/<m^2> curve (main job_curves wide stage, grid centred per model)
  ecurve_<m>_L<L>           self Binder curves on a common crossing grid, L = 16, 32, 64 (tc job_ecurve mechanics)
  ecal0_<m>                 crossings on the initial grid; decides ONE truth-free re-run (grid shift by the sign of
                            U_32 - U_64) when the (32,64) crossing is unbracketed                           (CPU)
  ecurveR_<m>_L<L>          the re-run on the shifted grid (GPU); an instant 'skipped' record on CPU when not needed
  ecal_<m>                  E32, E64 per pair from its source grid, chain-bootstrap sd and replicates        (CPU)
  cal_<m>_<t>               tc v2 formula with (t_c, T_ce) = (T1624, E64): T_in(T), amplitude              (CPU)
  s2roll_<m>_<t>            calibrated rollout at L = 24 on the target's tsm fine grid (for S2)
  eval_<m>_<t>_L<L>         calibrated direct rollouts at the main truth cells, L = 64, 128 (no truth read)
  faketruth_<t>_L<L>        SMOKE ONLY: tiny classical 'truth' so that the analysis path can be exercised
Legend: tc = the Tc-precision study in reference/diag_tc_precision; main = the calibration study using lib/legacy_core.
"""
import argparse, json, math, os, shutil
from pathlib import Path
import numpy as np
import torch
from .common import (S, MJ, C, DATA_ROOT, gen, stream, lens, stack, pack, save_npz, save_json, run_group, load_json,
                     p3path, sha256, mixing_summary, cell_diagnostics, COST)
from . import models as Mo
from .train import train_param


def train_temps():
    """Temperatures of the S1 and itune source data: the primary zoo's (= main training) grid, frozen for the held-out zoo."""
    return np.r_[np.linspace(1.6, 3.6, 21), S.TC_NN]


TRAIN_OPTION_KEYS = ('chains', 'temps', 'L_src', 'n_hidden_1x1')


def train_options(m):
    """Training options of a natural model; absent keys = the primary zoo/main defaults (train.DEFAULTS)."""
    from .train import DEFAULTS
    return {k: m.get(k, DEFAULTS[k]) for k in TRAIN_OPTION_KEYS}


def eval_temps(cfg, Tref, L):
    xs = cfg['x_eval_large'] if L >= cfg['large_from'] else cfg['x_eval']
    return [Tref * (1 + x) for x in xs]


def tsm(cfg, t):
    d = p3path(cfg['tsm_dir'])
    return np.load(d / f'tsm_{t}.npz'), load_json(d / f'tsm_{t}.json')


def _fresh_tmp(out, name):
    tmp = Path(out) / f'{name}.tmp'
    if tmp.exists():
        shutil.rmtree(tmp)
    return tmp


# ------------------------------------------------------------------------------------------------ source data

def collect_transitions(sm, B, burn, records, gap, chains):
    """Same protocol as interventions.collect: burn, then (x, y = x after TAU sweeps), `gap` sweeps between records."""
    state = sm.init(B, group=chains)
    for _ in range(burn):
        state = sm.step(state)
    xs, ys = [], []
    for _ in range(records):
        xs.append(S.coarse(state).cpu().numpy())
        for _ in range(S.TAU):
            state = sm.step(state)
        ys.append(S.coarse(state).cpu().numpy())
        for _ in range(gap):
            state = sm.step(state)
    return np.concatenate(xs), np.concatenate(ys)


def job_s1data(cfg, out):
    d = cfg['s1data']; temps = train_temps(); B = len(temps) * d['chains']; T = np.repeat(temps, d['chains'])
    sm = S.IsingSim(16, T, 0., gen(cfg, 's1data'))
    x, y = collect_transitions(sm, B, d['burn'], d['records'], d['gap'], d['chains'])
    COST['chain_sweeps'] += B * (d['burn'] + d['records'] * (S.TAU + d['gap'])); COST['site_sweeps'] = COST['chain_sweeps'] * 256
    save_npz(out / 's1data.npz', x=x.astype(np.float32), y=y.astype(np.float32), T=np.tile(T, d['records']).astype(np.float32),
             chain=np.tile(np.arange(B), d['records']))
    save_json(out / 's1data.json', dict(L=16, temps=temps.tolist(), stream=stream(cfg, 's1data'), sha256=sha256(out / 's1data.npz'), **d))


def load_s1(out):
    with np.load(out / 's1data.npz') as z:
        return {k: z[k] for k in ('x', 'y', 'T', 'chain')}


def job_idata(cfg, out):
    from fsslib import interventions as IV
    d = cfg['idata']; final = out / 'idata'
    if (final / 'dataset.json').exists():
        IV.read_dataset(final); return
    tmp = _fresh_tmp(out, 'idata'); tmp.mkdir()
    args = argparse.Namespace(L=16, chains=d['chains'], records=d['records'], gap=d['gap'], burn=d['burn'],
                              temperatures=train_temps().tolist(), seed=stream(cfg, 'idata'))
    IV.collect(args, tmp, S)
    B = len(args.temperatures) * d['chains']; COST['chain_sweeps'] += 2 * B * (d['burn'] + d['records'] * (S.TAU + d['gap']))
    os.replace(tmp, final)


# ------------------------------------------------------------------------------------------------ models

def job_train(cfg, out, mid):
    m = Mo.model_by_id(cfg, mid)
    if m['kind'] != 'natural':
        raise ValueError(mid)
    tc = dict(root_seed=cfg['root_seed'], scale=cfg.get('scale', 1.0), ch={'train': cfg['train_chains']})
    train_param(tc, out, int(m['seed']), int(m['hidden']), int(m['iters']), mid, **train_options(m))


class _SimWidth:
    """sim module seen by interventions.tune, whose load_net builds S.Emu() (width 64): Emu gets the base model's width."""

    def __init__(self, hidden):
        self.hidden = hidden

    def Emu(self):
        return S.Emu(self.hidden)

    def __getattr__(self, k):
        return getattr(S, k)


def job_itune(cfg, out):
    from fsslib import interventions as IV
    d = cfg['itune']; final = out / 'itune'
    if final.exists() and all(Mo.lock_path(cfg, out, t).exists() for t in d['targets']):
        return
    tmp = _fresh_tmp(out, 'itune'); tmp.mkdir()
    base = Mo.model_by_id(cfg, d['base'])
    args = argparse.Namespace(data=out / 'idata', checkpoint=Mo.ckpt_path(cfg, out, base), targets=list(d['targets']), tolerance=d['tolerance'],
                              grid_points=d['grid_points'], max_refine=d['max_refine'], thermal_sign=d['thermal_sign'], spatial_sign=d['spatial_sign'])
    IV.tune(args, tmp, _SimWidth(int(base['hidden'])))
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)


def job_nll(cfg, out, mid):
    m = Mo.model_by_id(cfg, mid); data = load_s1(out)
    nll = Mo.site_nll(cfg, out, m, data)
    res = dict(model=mid, S1=float(nll.mean()), n_transitions=int(len(nll)), s1data_sha256=load_json(out / 's1data.json')['sha256'])
    if m['kind'] == 'intervention':
        _, v = Mo.intervention_strength(cfg, out, m)
        res['intervention'] = dict(direction=m['direction'], target=m['target'], strength=v['strength'], tune_delta_nll=v['delta_nll'],
                                   tune_status=v['status'], heldout_delta_nll=v['heldout_delta_nll'], heldout_paired_se=v['heldout_paired_se'],
                                   heldout_status=v['heldout_status'])
    if m['kind'] == 'wholelattice':
        from fsslib import interventions as IV
        hd = IV.read_dataset(out / 'idata')['heldout']; base = Mo.model_by_id(cfg, m['base'])
        nb = Mo.site_nll(cfg, out, base, hd); nw = Mo.site_nll(cfg, out, m, hd); h = IV.paired_delta(nw, nb, hd)
        res['intervention'] = dict(direction='wholelattice', clock_factor=m['clock_factor'], stay=Mo.stay_prob(m['clock_factor']),
                                   heldout_delta_nll=h['delta'], heldout_paired_se=h['paired_se'])
    save_npz(out / f'nll_{mid}.npz', nll=nll.astype(np.float64))
    save_json(out / f'nll_{mid}.json', res)


# ------------------------------------------------------------------------------------------------ own curves

def _centre(Tg, U, level):
    """Temperature where the L16 Binder curve passes `level` (monotone PAVA inverse, as job_curves); fallback: nearest grid
    point (flagged) so that the model stays in the pipeline instead of being dropped."""
    c = float(C.Curve(Tg, U).inv(level))
    if np.isfinite(c):
        return c, False
    return float(Tg[int(np.argmin(abs(np.asarray(U) - level)))]), True


def job_wide(cfg, out, mid):
    m = Mo.model_by_id(cfg, mid); w = cfg['wide']; A = {}; meta = dict(model=mid)
    Tscan = np.round(np.arange(*w['scan_range']), 5)
    make = Mo.make_factory(cfg, out, m, Tscan)
    sm = make(16, np.repeat(np.arange(len(Tscan)), w['scan_chains']), gen(cfg, 'wide', mid, 'scan'))
    summ, _ = run_group(cfg, sm, len(Tscan), w['scan_chains'], lens(cfg, w['len_scan']), str(out / f'wide_{mid}__scan.ckpt'), 16)
    sc = stack(summ); pack(sc, 'scan_L16_', A)
    cs, fb1 = _centre(Tscan, C.cell_U(sc['m2c'], sc['m4c']), w['u_level'])
    del make; torch.cuda.empty_cache()
    Tw = np.round(cs + np.arange(*w['offsets']), 5)
    if Tw.min() <= 0.05:
        raise ValueError(f'wide grid reaches non-positive temperature for {mid}: centre {cs}')
    make = Mo.make_factory(cfg, out, m, Tw)
    sm = make(16, np.repeat(np.arange(len(Tw)), w['chains']), gen(cfg, 'wide', mid, 'wide'))
    summ, mm = run_group(cfg, sm, len(Tw), w['chains'], lens(cfg, w['len']), str(out / f'wide_{mid}__wide.ckpt'), 16)
    ww = stack(summ); pack(ww, 'wide_L16_', A)
    c0, fb2 = _centre(Tw, C.cell_U(ww['m2c'], ww['m4c']), w['u_level'])
    A['T_scan'] = Tscan; A['T_wide'] = Tw
    meta.update(scan_centre=cs, c0=c0, centre_fallback=dict(scan=fb1, wide=fb2), T_wide=Tw.tolist(),
                mixing=dict(scan=mixing_summary(A, 'scan_L16_', cfg), wide=mixing_summary(A, 'wide_L16_', cfg)))
    save_npz(out / f'wide_{mid}.npz', **A); save_json(out / f'wide_{mid}.json', meta)


def crossing_grid(cfg, out, mid, shift=0.):
    c0 = load_json(out / f'wide_{mid}.json')['c0']
    return np.round(c0 + shift + np.arange(*cfg['ecurve_offsets']), 6), c0


def _ecurve_run(cfg, out, mid, L, shift, tag):
    m = Mo.model_by_id(cfg, mid); T, c0 = crossing_grid(cfg, out, mid, shift); ch = cfg['ecurve_chains'][str(L)]
    make = Mo.make_factory(cfg, out, m, T)
    labels = ('ecurve', mid, L) if tag == 'ecurve' else ('ecurveR', mid, L, float(shift))
    sm = make(L, np.repeat(np.arange(len(T)), ch), gen(cfg, *labels))
    summ, mm = run_group(cfg, sm, len(T), ch, lens(cfg, cfg['len_curve'][str(L)]), str(out / f'{tag}_{mid}_L{L}__c.ckpt'), L)
    A = stack(summ); A['T'] = T
    A['rank_rhat_m2'], A['bulk_ess_m2'] = cell_diagnostics(mm, ch)
    save_npz(out / f'{tag}_{mid}_L{L}.npz', **A)
    save_json(out / f'{tag}_{mid}_L{L}.json', dict(model=mid, L=L, centre=c0, shift=shift, T=T.tolist(), chains=ch, mixing=mixing_summary(A, '', cfg),
                                                   max_rank_rhat=float(np.nanmax(A['rank_rhat_m2'])), min_bulk_ess=float(np.nanmin(A['bulk_ess_m2']))))


def job_ecurve(cfg, out, mid, L):
    _ecurve_run(cfg, out, mid, L, 0., 'ecurve')


def rerun_shift(T, Ua, Ub, step):
    """Truth-free re-run rule for a pair whose Binder crossing is not bracketed on the grid (calib.crossing = nan).
    d = U_small - U_large is < 0 below and > 0 above the crossing. All finite d > 0: the crossing lies below the grid ->
    shift by -step; all d < 0: above -> +step; otherwise (mixed signs without an upward sign change, or no finite d): 0."""
    d = np.asarray(Ua, float) - np.asarray(Ub, float); d = d[np.isfinite(d)]
    if not len(d):
        return 0.
    if (d > 0).all():
        return -float(step)
    if (d < 0).all():
        return float(step)
    return 0.


def decide_rerun(cfg, D, sizes):
    """Shift of the single permitted re-run (0 = none) and the reason. Only the pair that gives E64 (the last pair,
    (32,64)) can trigger a re-run, because E64 drives the calibration; an unbracketed (16,32) pair alone does not."""
    T = D[sizes[0]]['T']; a, b = sizes[-2], sizes[-1]
    Ua = C.cell_U(D[a]['m2c'], D[a]['m4c']); Ub = C.cell_U(D[b]['m2c'], D[b]['m4c'])
    if np.isfinite(C.crossing(T, Ua, Ub)):
        return 0., f'({a},{b}) crossing bracketed: no re-run'
    sh = rerun_shift(T, Ua, Ub, cfg['ecurve_rerun_shift'])
    if sh == 0.:
        return 0., f'({a},{b}) unbracketed without a single sign of U_{a} - U_{b}: no re-run, unresolved'
    return sh, f'({a},{b}) unbracketed: one re-run with the grid shifted by {sh:+.3f}'


def job_ecal0(cfg, out, mid):
    """First pass on the initial grid: decides the (single) re-run. CPU."""
    sizes = cfg['curve_sizes']; D = {L: dict(np.load(out / f'ecurve_{mid}_L{L}.npz')) for L in sizes}
    shift, why = decide_rerun(cfg, D, sizes)
    save_json(out / f'ecal0_{mid}.json', dict(model=mid, crossings_initial=crossings_from(D, sizes, lambda a, k: a), rerun=bool(shift != 0.),
                                             shift=shift, reason=why))


def job_ecurveR(cfg, out, mid, L):
    d = load_json(out / f'ecal0_{mid}.json')
    if not d['rerun']:
        save_json(out / f'ecurveR_{mid}_L{L}.json', dict(model=mid, L=L, skipped=True, reason=d['reason'])); return
    _ecurve_run(cfg, out, mid, L, d['shift'], 'ecurveR')


def boot_pick(rng):
    """The tc study boot_pick: independent stratified chain resample per temperature row, same indices per (key, shape)."""
    cache = {}

    def pick(a, key):
        a = np.asarray(a); k = (key, a.shape)
        if k not in cache:
            cache[k] = np.stack([C.boot_idx(a.shape[-1], 1, rng)[0] for _ in range(a.shape[0])])
        return np.take_along_axis(a, cache[k], axis=-1)
    return pick


def crossings_from(D, sizes, pick):
    """Crossings of consecutive sizes on the common grid (tc ecal: per-size resample shared by both pairs)."""
    U = {}
    for L in sizes:
        U[L] = C.cell_U(pick(D[L]['m2c'], L), pick(D[L]['m4c'], L))
    T = D[sizes[0]]['T']
    for L in sizes:
        if not np.allclose(D[L]['T'], T):
            raise ValueError('crossing grids differ between sizes')
    return [float(C.crossing(T, U[a], U[b])) for a, b in zip(sizes[:-1], sizes[1:])]


def pair_sources(initial, rerun):
    """Per pair: 'initial' if its initial crossing was bracketed, else 'rerun' when a re-run exists, else 'initial'
    (still unbracketed -> unresolved). A bracketed initial crossing is never replaced."""
    return ['initial' if np.isfinite(c) or not rerun else 'rerun' for c in initial]


def pair_crossings(D0, DR, sizes, src, pick):
    """Crossings per pair, each from its own source grid (D0 initial, DR re-run). The bootstrap resample is shared by
    pairs taken from the same source (as tc ecal) and independent between sources."""
    c0 = crossings_from(D0, sizes, pick) if 'initial' in src else None
    cR = crossings_from(DR, sizes, pick) if 'rerun' in src else None
    return [(c0 if s == 'initial' else cR)[i] for i, s in enumerate(src)]


def job_ecal(cfg, out, mid):
    """Final crossings E32, E64 (per pair: bracketed initial value kept, re-run value only for pairs unbracketed on the
    initial grid), S3, bootstrap sd and the E64 bootstrap replicates (calibration noise of the gate 3 paired SE)."""
    sizes = cfg['curve_sizes']; e0 = load_json(out / f'ecal0_{mid}.json')
    D0 = {L: dict(np.load(out / f'ecurve_{mid}_L{L}.npz')) for L in sizes}
    DR = {L: dict(np.load(out / f'ecurveR_{mid}_L{L}.npz')) for L in sizes} if e0['rerun'] else None
    src = pair_sources(e0['crossings_initial'], e0['rerun'])
    rng = np.random.default_rng(stream(cfg, 'ecal_boot', mid))
    pt = pair_crossings(D0, DR, sizes, src, lambda a, k: a)
    boots = np.array([pair_crossings(D0, DR, sizes, src, boot_pick(rng)) for _ in range(cfg['bootstrap'])])
    E32, E64 = pt[0], pt[1]
    s3b = np.abs(boots[:, 1] - boots[:, 0])
    save_json(out / f'ecal_{mid}.json', dict(model=mid, sizes=sizes, pair_source=src, rerun=e0['rerun'], rerun_shift=e0['shift'], rerun_reason=e0['reason'],
                                            crossings_initial=e0['crossings_initial'], crossings=pt, E32=E32, E64=E64,
                                            S3=abs(E64 - E32) if np.isfinite(E64 - E32) else None,
                                            boot_sd=dict(E32=float(np.nanstd(boots[:, 0])), E64=float(np.nanstd(boots[:, 1])), S3=float(np.nanstd(s3b))),
                                            E64_boot=[float(x) for x in boots[:, 1]],
                                            boot_nan_frac=np.mean(~np.isfinite(boots), 0).tolist(), n_boot=cfg['bootstrap'],
                                            mixing={str(L): mixing_summary(D0[L], '', cfg) for L in sizes},
                                            mixing_rerun={str(L): mixing_summary(DR[L], '', cfg) for L in sizes} if DR else None))


# ------------------------------------------------------------------------------------------------ calibration (tc v2 formula)

def tc_calibrate(Tw, w_m2c, w_m4c, Tf, f16_m2c, f16_m4c, tcv, tce, T):
    """Point estimate of tc.job_cal: T_in = wU^-1(wU(T_ce) + tU16(T) - tU16(t_c)),
    amp = exp(tM16(t_c) - wM(T_ce)) (multiplies <m^2>). wU/wM: simulator L16 wide curves; tU16/tM16: target L16 fine curves."""
    wU = C.Curve(Tw, C.cell_U(w_m2c, w_m4c)); wM = C.Curve(Tw, np.log(np.asarray(w_m2c).mean(-1)))
    tU16 = C.Curve(Tf, C.cell_U(f16_m2c, f16_m4c)); tM16 = C.Curve(Tf, np.log(np.asarray(f16_m2c).mean(-1)))
    T = np.asarray(T, float)
    tin = wU.inv(wU(tce) + tU16(T) - tU16(tcv))
    amp = float(np.exp(tM16(tcv) - wM(tce)))
    return np.asarray(tin, float), amp


def target_T1624(ts):
    Tf = ts['T_fine']
    U = {L: C.cell_U(ts[f'fine_L{L}_m2c'], ts[f'fine_L{L}_m4c']) for L in (16, 24)}
    return float(C.crossing(Tf, U[16], U[24]))


def job_cal(cfg, out, mid, t):
    ts, tm = tsm(cfg, t); Tf = ts['T_fine']
    tcv = target_T1624(ts)
    ref = load_json(p3path(cfg['tc_cal_ref'].format(target=t)))['tc']['T1624']
    if abs(ref - tcv) > 1e-9:
        raise ValueError(f'T1624 recomputed {tcv} differs from the tc study value {ref}')
    ec = load_json(out / f'ecal_{mid}.json'); tce = ec['E64']; wd = np.load(out / f'wide_{mid}.npz')
    res = dict(model=mid, target=t, Tref=tm['Tref'], tc=tcv, tc_key='T1624', Tce=tce, Tce_key='E64', E32=ec['E32'], eval={}, fine={})
    if tce is None or not np.isfinite(tce):
        res['status'] = 'NO_EMULATOR_CRITICAL_POINT'; amp = float('nan')
        for L in cfg['eval_sizes']:
            res['eval'][str(L)] = dict(T=eval_temps(cfg, tm['Tref'], L), T_in=[None] * len(eval_temps(cfg, tm['Tref'], L)))
        res['fine'] = dict(T=Tf.tolist(), T_in=[None] * len(Tf))
    else:
        res['status'] = 'OK'
        for L in cfg['eval_sizes']:
            T = eval_temps(cfg, tm['Tref'], L)
            tin, amp = tc_calibrate(wd['T_wide'], wd['wide_L16_m2c'], wd['wide_L16_m4c'], Tf, ts['fine_L16_m2c'], ts['fine_L16_m4c'], tcv, tce, T)
            res['eval'][str(L)] = dict(T=list(map(float, T)), T_in=[float(x) if np.isfinite(x) else None for x in tin])
        tin, amp = tc_calibrate(wd['T_wide'], wd['wide_L16_m2c'], wd['wide_L16_m4c'], Tf, ts['fine_L16_m2c'], ts['fine_L16_m4c'], tcv, tce, Tf)
        res['fine'] = dict(T=Tf.tolist(), T_in=[float(x) if np.isfinite(x) else None for x in tin])
    res['amp'] = amp if np.isfinite(amp) else None
    save_json(out / f'cal_{mid}_{t}.json', res)


# ------------------------------------------------------------------------------------------------ calibrated rollouts

def _rollout_cells(cfg, out, mid, T_in, L, ch, ln, labels, ckpt):
    """Rollout at the finite entries of T_in (others are left as NaN rows). Returns (A, raw m, valid mask)."""
    m = Mo.model_by_id(cfg, mid); T_in = np.array([np.nan if v is None else v for v in T_in], float); ok = np.isfinite(T_in)
    nT = len(T_in); A = dict(T_in=T_in, valid=ok)
    if not ok.any():      # nothing to roll out: keep the file layout (all-NaN moments), the model stays in the tables
        for k in ('m2c', 'm4c'):
            A[k] = np.full((nT, ch), np.nan)
        A['rank_rhat_m2'] = np.full(nT, np.nan); A['bulk_ess_m2'] = np.full(nT, np.nan)
        return A, None, ok
    make = Mo.make_factory(cfg, out, m, T_in[ok])
    sm = make(L, np.repeat(np.arange(int(ok.sum())), ch), gen(cfg, *labels))
    summ, mm = run_group(cfg, sm, int(ok.sum()), ch, ln, ckpt, L)
    st = stack(summ); rh, es = cell_diagnostics(mm, ch); st['rank_rhat_m2'] = rh; st['bulk_ess_m2'] = es
    for k, v in st.items():
        v = np.asarray(v); full = np.full((nT,) + v.shape[1:], np.nan, dtype=np.float64 if v.dtype.kind in 'fc' else np.float64)
        full[ok] = v; A[k] = full
    return A, mm, ok


def job_s2roll(cfg, out, mid, t):
    cal = load_json(out / f'cal_{mid}_{t}.json'); idx = np.arange(0, len(cal['fine']['T']), cfg.get('s2_temp_stride', 1))
    Tin = [cal['fine']['T_in'][i] for i in idx]; L = cfg['s2_size']
    A, mm, ok = _rollout_cells(cfg, out, mid, Tin, L, cfg['s2_chains'], lens(cfg, cfg['len_s2']), ('s2roll', mid, t, L), str(out / f's2roll_{mid}_{t}__c.ckpt'))
    A['T'] = np.asarray(cal['fine']['T'])[idx]; A['idx'] = idx
    save_npz(out / f's2roll_{mid}_{t}.npz', **A)
    save_json(out / f's2roll_{mid}_{t}.json', dict(model=mid, target=t, L=L, n_cells=len(idx), n_valid=int(ok.sum()), chains=cfg['s2_chains']))


def check_len_vs_tc(cfg, L):
    tcl = load_json(p3path(cfg['tc_config']))['len_pred'][str(L)]; ln = cfg['len_eval'][str(L)]
    if ln['burn'] < tcl['burn'] or ln['nrec'] * ln['stride'] < tcl['nrec'] * tcl['stride']:
        raise ValueError(f'len_eval[{L}] shorter than the tc study len_pred[{L}] = {tcl}')


def job_eval(cfg, out, mid, t, L):
    check_len_vs_tc(cfg, L)
    cal = load_json(out / f'cal_{mid}_{t}.json'); e = cal['eval'][str(L)]; ch = cfg['eval_chains'][str(L)]
    A, mm, ok = _rollout_cells(cfg, out, mid, e['T_in'], L, ch, lens(cfg, cfg['len_eval'][str(L)]), ('eval', mid, t, L), str(out / f'eval_{mid}_{t}_L{L}__c.ckpt'))
    A['T'] = np.asarray(e['T']); A['amp'] = np.float64(np.nan if cal['amp'] is None else cal['amp']); A['chains'] = ch
    ln = lens(cfg, cfg['len_eval'][str(L)]); A['stride_sweeps'] = max(ln['stride'] // S.TAU, 1) * S.TAU
    if mm is not None:
        save_npz(out / f'raw_eval_{mid}_{t}_L{L}.npz', m=mm.astype(np.float16), valid=ok)
    save_npz(out / f'eval_{mid}_{t}_L{L}.npz', **A)
    save_json(out / f'eval_{mid}_{t}_L{L}.json', dict(model=mid, target=t, L=L, n_cells=len(ok), n_valid=int(ok.sum()), chains=ch,
                                                     max_rank_rhat=float(np.nanmax(A['rank_rhat_m2'])) if ok.any() else None,
                                                     min_bulk_ess=float(np.nanmin(A['bulk_ess_m2'])) if ok.any() else None))


# ------------------------------------------------------------------------------------------------ smoke only

def truth_dir(cfg):
    return p3path(cfg['truth_dir'])


def job_faketruth(cfg, out, t, L):
    if not cfg.get('fake_truth'):
        raise ValueError('faketruth jobs exist only in the smoke configuration')
    d = truth_dir(cfg)
    if not str(d.resolve()).startswith(str(DATA_ROOT.resolve())):
        raise ValueError('fake truth must live inside the data root')
    d.mkdir(parents=True, exist_ok=True)
    _, tm = tsm(cfg, t)
    save_json(d / f'tsmall_{t}.json', dict(target=t, Tref=tm['Tref'], source='smoke fake truth'))
    fc = dict(root_seed=stream(cfg, 'faketruth'), targets=cfg['targets'], eval_chains=cfg['fake_truth_chains'], len_eval=cfg.get('fake_truth_len', cfg['len_eval']),
              scale=cfg['scale'], x_eval=cfg['x_eval'], x_eval_large=cfg['x_eval_large'], large_from=cfg['large_from'])
    MJ.job_tlarge(fc, d, t, L)
