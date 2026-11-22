"""Jobs of the natural-variation recalibration (copy of zoo_recal/jobs.py; differences: models() = natural variants of the
held-out zoo, stream 'a3p'): calibration B of the 16 natural held-out zoo models from scratch on the independent seed
stream 'a3p', and the S2 rollout on it. The procedure is the primary zoo procedure (zoo_primary/jobs.py, frozen) with
two differences only:
  * every RNG stream is (root_seed, cfg['stream'] = 'a3p', ...) instead of (root_seed, 'a3', ...);
  * model weights are read from the zoo's own output dir (the held-out zoo output, read only); the study's own files are
    read from and written to <out> (the natural-variation output).
With cfg['stream'] = 'a3' every function below produces the same arrays as its primary-zoo counterpart.

  wide_<m>               L16 scan + L16 wide Binder/<m^2> curve -> c0                                      (GPU)
  ecurve_<m>_L<L>        Binder curves on the crossing grid c0 + [-0.02, 0.08] step 0.002, L = 16, 32, 64       (GPU)
  ecal0_<m>              crossings on the initial grid; truth-free re-run rule                          (CPU)
  ecurveR_<m>_L<L>       the single re-run (GPU) or an instant 'skipped' record (CPU)
  ecal_<m>               E32, E64 (+ bootstrap sd, replicates)                                               (CPU)
  cal_<m>_<t>            tc v2 formula with (t_c, T_ce) = (T1624, E64): T_in(T), amplitude                   (CPU)
  s2roll_<m>_<t>         calibrated rollout at L = 24 on the target's tsm fine grid (for S2_B)               (GPU)
  eval_<m>_<t>_L<L>      calibrated direct rollout at the main truth cells, L in cfg['eval_sizes_B'] = [128] (for the
                         descriptive E128_B; rollout only, the truth comparison happens in the analysis job)   (GPU)
No job in this file opens large-size truth or any calibration/result file of the zoos.
Legend: tc = the Tc-precision study in reference/diag_tc_precision; main = the calibration study using lib/legacy_core;
zoo keys / stream labels: 'a3' = primary zoo, 'a3b' = held-out zoo, 'a3p' = this study."""
import hashlib, json
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from .common import (S, C, gen, stream, lens, stack, pack, save_npz, save_json, run_group, load_json, p3path, sha256, cfg_hash,
                     mixing_summary, cell_diagnostics)
# pure helpers of the primary-zoo code (no file access, no RNG of their own)
from zoo_primary.jobs import (_centre, decide_rerun, boot_pick, crossings_from, pair_sources, pair_crossings, tc_calibrate, target_T1624,
                     tsm, eval_temps, check_len_vs_tc)
from .common import S as _S

# configuration keys that must equal the primary zoo config (calibration B = primary-zoo procedure); checked at run time unless smoke
FROZEN_KEYS = ('root_seed', 'wide', 'curve_sizes', 'ecurve_offsets', 'ecurve_chains', 'len_curve', 'bootstrap', 's2_size',
               's2_chains', 's2_temp_stride', 'len_s2', 'ecurve_rerun_shift', 'tsm_dir', 'tc_cal_ref', 'mixing', 'scale',
               'decision_size', 'save_every_s', 'eval_sizes', 'x_eval', 'x_eval_large', 'large_from', 'eval_chains', 'len_eval',
               'tc_config')
FROZEN_SCORE_KEYS = ('su', 'sm', 'min_valid_frac')


# ------------------------------------------------------------------------------------------------ zoo

@lru_cache(maxsize=None)
def _zoo_cfg_cached(path, digest):
    zc = json.loads(Path(path).read_text())
    if cfg_hash(zc) != digest:
        raise ValueError(f'zoo config {path} differs from the digest pinned in the recalibration config')
    return json.dumps(zc)


def zoo_cfg(cfg, zoo):
    z = cfg['zoos'][zoo]
    return json.loads(_zoo_cfg_cached(str(p3path(z['config'])), z['config_digest']))


def zoo_pkg(cfg, zoo):
    import importlib
    return importlib.import_module(f"{cfg['zoos'][zoo]['package']}.models")


def active_zoos(cfg):
    """The zoos listed in cfg['zoo_list'] (['a3b'] = held-out zoo); cfg['zoos'] keeps 'a3' (primary zoo) only as the frozen
    calibration reference."""
    return list(cfg['zoo_list'])


def models(cfg):
    """[(model id, zoo)] in zoo order then zoo config order; optionally restricted by cfg['model_subset'] (smoke only)."""
    res = []
    for z in active_zoos(cfg):
        for m in zoo_cfg(cfg, z)['models']:
            if m['kind'] in cfg['model_kinds']:               # natural variants only (fixed before the run)
                res.append((m['id'], z))
    sub = cfg.get('model_subset')
    if sub:
        res = [r for r in res if r[0] in sub]
    return res


def ids_of(cfg, zoo=None):
    return [m for m, z in models(cfg) if zoo is None or z == zoo]


def zoo_of(cfg, mid):
    for m, z in models(cfg):
        if m == mid:
            return z
    raise KeyError(mid)


def zoo_model(cfg, mid):
    """(model dict, zoo config, zoo model dir (read only), zoo models module)."""
    z = zoo_of(cfg, mid); zc = zoo_cfg(cfg, z); Mo = zoo_pkg(cfg, z)
    return Mo.model_by_id(zc, mid), zc, p3path(cfg['zoos'][z]['model_dir']), Mo


def check_frozen(cfg):
    """Calibration-B settings must equal the primary zoo settings (the smoke configuration may shrink them)."""
    if cfg.get('smoke'):
        return
    a3 = zoo_cfg(cfg, 'a3'); bad = [k for k in FROZEN_KEYS if cfg.get(k) != a3.get(k)]
    bad += [f'scores.{k}' for k in FROZEN_SCORE_KEYS if cfg['scores'].get(k) != a3['scores'].get(k)]
    if bad:
        raise ValueError(f'recalibration config differs from the primary zoo config in {bad}')


def model_provenance(cfg, mid):
    """sha256 of every weight / lock file the model is built from (read only)."""
    m, zc, mdir, Mo = zoo_model(cfg, mid); res = {}
    if m['kind'] in ('natural', 'existing'):
        f = Mo.ckpt_path(zc, mdir, m); res[str(f)] = sha256(f)
    else:
        b = Mo.model_by_id(zc, m['base']); f = Mo.ckpt_path(zc, mdir, b); res[str(f)] = sha256(f)
        if m['kind'] == 'intervention':
            f = Mo.lock_path(zc, mdir, m['target']); res[str(f)] = sha256(f)
    return res


def factory(cfg, mid, T):
    m, zc, mdir, Mo = zoo_model(cfg, mid)
    return Mo.make_factory(zc, mdir, m, T)


# ------------------------------------------------------------------------------------------------ own curves (copies of zoo_recal/jobs.py)

def job_wide(cfg, out, mid):
    check_frozen(cfg)
    w = cfg['wide']; A = {}; meta = dict(model=mid, zoo=zoo_of(cfg, mid), stream=cfg.get('stream', 'a3p'), weights_sha256=model_provenance(cfg, mid))
    Tscan = np.round(np.arange(*w['scan_range']), 5)
    make = factory(cfg, mid, Tscan)
    sm = make(16, np.repeat(np.arange(len(Tscan)), w['scan_chains']), gen(cfg, 'wide', mid, 'scan'))
    summ, _ = run_group(cfg, sm, len(Tscan), w['scan_chains'], lens(cfg, w['len_scan']), str(out / f'wide_{mid}__scan.ckpt'), 16)
    sc = stack(summ); pack(sc, 'scan_L16_', A)
    cs, fb1 = _centre(Tscan, C.cell_U(sc['m2c'], sc['m4c']), w['u_level'])
    del make; torch.cuda.empty_cache()
    Tw = np.round(cs + np.arange(*w['offsets']), 5)
    if Tw.min() <= 0.05:
        raise ValueError(f'wide grid reaches non-positive temperature for {mid}: centre {cs}')
    make = factory(cfg, mid, Tw)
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
    T, c0 = crossing_grid(cfg, out, mid, shift); ch = cfg['ecurve_chains'][str(L)]
    make = factory(cfg, mid, T)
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


def job_ecal0(cfg, out, mid):
    sizes = cfg['curve_sizes']; D = {L: dict(np.load(out / f'ecurve_{mid}_L{L}.npz')) for L in sizes}
    shift, why = decide_rerun(cfg, D, sizes)
    save_json(out / f'ecal0_{mid}.json', dict(model=mid, crossings_initial=crossings_from(D, sizes, lambda a, k: a), rerun=bool(shift != 0.),
                                             shift=shift, reason=why))


def job_ecurveR(cfg, out, mid, L):
    d = load_json(out / f'ecal0_{mid}.json')
    if not d['rerun']:
        save_json(out / f'ecurveR_{mid}_L{L}.json', dict(model=mid, L=L, skipped=True, reason=d['reason'])); return
    _ecurve_run(cfg, out, mid, L, d['shift'], 'ecurveR')


def job_ecal(cfg, out, mid):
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


def job_cal(cfg, out, mid, t):
    """Copy of zoo_primary/jobs.py::job_cal: T_in at the evaluation cells (L64, L128) and on the S2 fine grid, amplitude."""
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


# ------------------------------------------------------------------------------------------------ calibrated rollout (S2)

def _rollout_cells(cfg, out, mid, T_in, L, ch, ln, labels, ckpt):
    """Copy of zoo_primary/jobs.py::_rollout_cells (model built from the zoo, stream from cfg)."""
    T_in = np.array([np.nan if v is None else v for v in T_in], float); ok = np.isfinite(T_in)
    nT = len(T_in); A = dict(T_in=T_in, valid=ok)
    if not ok.any():
        for k in ('m2c', 'm4c'):
            A[k] = np.full((nT, ch), np.nan)
        A['rank_rhat_m2'] = np.full(nT, np.nan); A['bulk_ess_m2'] = np.full(nT, np.nan)
        return A, None, ok
    make = factory(cfg, mid, T_in[ok])
    sm = make(L, np.repeat(np.arange(int(ok.sum())), ch), gen(cfg, *labels))
    summ, mm = run_group(cfg, sm, int(ok.sum()), ch, ln, ckpt, L)
    st = stack(summ); rh, es = cell_diagnostics(mm, ch); st['rank_rhat_m2'] = rh; st['bulk_ess_m2'] = es
    for k, v in st.items():
        v = np.asarray(v); full = np.full((nT,) + v.shape[1:], np.nan, dtype=np.float64)
        full[ok] = v; A[k] = full
    return A, mm, ok


def job_s2roll(cfg, out, mid, t):
    cal = load_json(out / f'cal_{mid}_{t}.json'); idx = np.arange(0, len(cal['fine']['T']), cfg.get('s2_temp_stride', 1))
    Tin = [cal['fine']['T_in'][i] for i in idx]; L = cfg['s2_size']
    A, mm, ok = _rollout_cells(cfg, out, mid, Tin, L, cfg['s2_chains'], lens(cfg, cfg['len_s2']), ('s2roll', mid, t, L), str(out / f's2roll_{mid}_{t}__c.ckpt'))
    A['T'] = np.asarray(cal['fine']['T'])[idx]; A['idx'] = idx
    save_npz(out / f's2roll_{mid}_{t}.npz', **A)
    save_json(out / f's2roll_{mid}_{t}.json', dict(model=mid, target=t, L=L, n_cells=len(idx), n_valid=int(ok.sum()), chains=cfg['s2_chains']))


def job_eval(cfg, out, mid, t, L):
    """Copy of zoo_primary/jobs.py::job_eval (stream from cfg). Saves the rollout only; no truth is opened here."""
    check_len_vs_tc(cfg, L)
    cal = load_json(out / f'cal_{mid}_{t}.json'); e = cal['eval'][str(L)]; ch = cfg['eval_chains'][str(L)]
    A, mm, ok = _rollout_cells(cfg, out, mid, e['T_in'], L, ch, lens(cfg, cfg['len_eval'][str(L)]), ('eval', mid, t, L), str(out / f'eval_{mid}_{t}_L{L}__c.ckpt'))
    A['T'] = np.asarray(e['T']); A['amp'] = np.float64(np.nan if cal['amp'] is None else cal['amp']); A['chains'] = ch
    ln = lens(cfg, cfg['len_eval'][str(L)]); A['stride_sweeps'] = max(ln['stride'] // _S.TAU, 1) * _S.TAU
    if mm is not None:
        save_npz(out / f'raw_eval_{mid}_{t}_L{L}.npz', m=mm.astype(np.float16), valid=ok)
    save_npz(out / f'eval_{mid}_{t}_L{L}.npz', **A)
    save_json(out / f'eval_{mid}_{t}_L{L}.json', dict(model=mid, target=t, L=L, n_cells=len(ok), n_valid=int(ok.sum()), chains=ch,
                                                     max_rank_rhat=float(np.nanmax(A['rank_rhat_m2'])) if ok.any() else None,
                                                     min_bulk_ess=float(np.nanmin(A['bulk_ess_m2'])) if ok.any() else None))


# ------------------------------------------------------------------------------------------------ seed enumeration (tests)

def all_stream_labels(cfg):
    """Every RNG label tuple a natural-variation recalibration run can use (re-run shifts: both signs)."""
    t = cfg['target']; sh = float(cfg['ecurve_rerun_shift']); out = []
    for mid, _ in models(cfg):
        out += [('wide', mid, 'scan'), ('wide', mid, 'wide'), ('ecal_boot', mid), ('s2roll', mid, t, cfg['s2_size'])]
        out += [('eval', mid, t, L) for L in cfg['eval_sizes_B']]
        for L in cfg['curve_sizes']:
            out += [('ecurve', mid, L), ('ecurveR', mid, L, sh), ('ecurveR', mid, L, -sh)]
    out += [('analysis', t), ('analysis', t, 'models'), ('analysis', t, 'EA'), ('analysis', t, 'EB'), ('analysis', t, 'S2B'), ('analysis', t, 'shared_truth')]
    return out
