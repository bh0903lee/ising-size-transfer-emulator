"""Interpolated prediction curve vs direct emulator rollout at the locked T_in (supplement to the tc precision diagnostic).

The tc precision diagnostic evaluated every calibration variant by linear interpolation (np.interp over the input-temperature grid) of the
per-(seed, L) prediction curve epred_emu<seed>_L<L> (U4 = 1 - <m4>/(3<m2>^2) and log<m2>, chain moments). This module runs the SAME
emulator rollout (tc.emu_make -> sim.Table/EmuSim, tc len_pred, start-state thirds per cell, sim.summarize) directly at the
locked T_in of each (target, variant, x) and compares it with the interpolated value. Emulator vs emulator: no truth is read.

Subcommands
  plan                                     list the GPU jobs and the cases (T_in per variant), check locks
  run --seed S --size L --device cuda:N|cpu   one job = all 12 T_in of (seed, L); resumable (sim.run_chains checkpoint)
  analyse                                   CPU; bootstrap CIs, per-point and overall classification -> results.json
A process-wide audit hook forbids opening held-out truth (tlarge_*), tc's results.json/RESULTS.md and any evaluation*.json.
Names: tc = reference/diag_tc_precision/tc.py (the tc precision diagnostic); E1B_* = verdict labels of this check.
"""
import argparse, datetime, hashlib, json, math, os, re, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
import isingemu
isingemu.use('diag_single')
DEFAULT_CFG = isingemu.path('reference/diag_single/configs/interpolation_check.json')
TC_DATA_ROOT = isingemu.data_path('diag_tc_precision')
QUANTS = ('U4', 'logm2')

# ------------------------------------------------------------------------------------------------ access guard

_STATE = {'role': None, 'installed': False}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


class AccessDenied(PermissionError):
    pass


def _under(p, root):
    try:
        Path(p).relative_to(root); return True
    except ValueError:
        return False


def _truth_like1(p):
    base = os.path.basename(p)
    if 'tlarge_' in base:
        return True
    if _under(p, TC_DATA_ROOT) and base in ('results.json', 'RESULTS.md'):
        return True
    if base.startswith('evaluation') and base.endswith('.json'):
        return True
    return False


def truth_like(p):
    a = os.path.abspath(p); r = os.path.realpath(p)
    return _truth_like1(a) or (r != a and _truth_like1(r))


def check_open(path, mode=None, flags=0):
    try:
        p = os.path.abspath(os.fsdecode(path))
    except TypeError:
        return
    writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool((flags or 0) & _WRITE_FLAGS)
    if truth_like(p):
        raise AccessDenied(f'never opens held-out truth or truth-derived results: {p}')


def _hook(event, args):
    if event == 'open' and args and args[0] is not None and not isinstance(args[0], int):
        check_open(args[0], args[1] if len(args) > 1 else None, args[2] if len(args) > 2 and isinstance(args[2], int) else 0)


def install_guard(role):
    _STATE['role'] = role
    if not _STATE['installed']:
        sys.addaudithook(_hook); _STATE['installed'] = True


# ------------------------------------------------------------------------------------------------ config, io

def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse_exclude(text):
    """gpu_exclude.txt -> set of excluded indices; None (= every GPU excluded) if missing, empty or any non-integer token."""
    if text is None:
        return None
    tok = text.split()
    if not tok or not all(re.fullmatch(r'\d+', t) for t in tok):
        return None
    return {int(t) for t in tok}


def cfg_path(v):
    """Config path values: 'reference/...' is a file of the package, anything else lives below the data root."""
    return isingemu.path(v) if str(v).startswith('reference/') else isingemu.data_path(v)


def load_cfg(path=DEFAULT_CFG):
    cfg = json.loads(Path(path).read_text()); root = isingemu.data_root()
    cfg['_path'] = str(Path(path).resolve()); cfg['_root'] = root
    cfg['_tc_cfg_path'] = cfg_path(cfg['tc_config']); cfg['_tc_cfg'] = json.loads(cfg['_tc_cfg_path'].read_text())
    cfg['_tc_data'] = root / cfg['tc_data']; cfg['_tc_state'] = root / cfg['tc_state']
    cfg['_out'] = Path(cfg['out_dir']) if os.path.isabs(cfg['out_dir']) else isingemu.work_path(cfg['out_dir'])
    for L in cfg['sizes']:
        lens_of(cfg, L)          # length rule checked at load time
        chains_of(cfg, L)
    return cfg


def import_tc(cfg):
    """tc (and sim/jobs/calib of lib/legacy_core as tc.S/tc.MJ/tc.C). Imports torch: set CUDA env first."""
    import tc  # noqa: E402
    return tc


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(p, obj):
    p = Path(p); tmp = str(p) + '.tmp'
    Path(tmp).write_text(json.dumps(obj, indent=1, default=_js)); os.replace(tmp, p)


def scaled(d, f):
    """jobs.lens of lib/legacy_core (copied so that the rule can be checked without importing torch)."""
    return {k: (max(int(v * f), 8) if k in ('burn', 'nrec') else v) for k, v in d.items()}


def lens_of(cfg, L):
    """Rollout lengths (sweeps) = tc len_pred[L] scaled by cfg['scale']; production (smoke false) must be >= len_pred."""
    ref = cfg['_tc_cfg']['len_pred'][str(L)]; ln = scaled(ref, cfg.get('scale', 1.0))
    if not cfg.get('smoke', False):
        short = [k for k in ('burn', 'nrec') if ln[k] < ref[k]] + (['stride'] if ln['stride'] != ref['stride'] else [])
        if short:
            raise ValueError(f'production lengths must be >= tc len_pred (L={L}): {short}')
    return ln


def chains_of(cfg, L):
    """Direct chains per T_in point: chains_override[L] (smoke) or chains_factor x tc epred_chains[L]; multiple of 3, >= 6."""
    ov = cfg.get('chains_override') or {}
    ch = int(ov[str(L)]) if str(L) in ov else int(cfg['chains_factor'] * cfg['_tc_cfg']['epred_chains'][str(L)])
    if ch < 6 or ch % 3:
        raise ValueError(f'chains per point must be a multiple of 3 and >= 6 (got {ch} at L={L})')
    if not cfg.get('smoke', False) and ch < cfg['_tc_cfg']['epred_chains'][str(L)]:
        raise ValueError('production direct chains must be >= tc epred_chains')
    return ch


def job_name(seed, L):
    return f'e1b_emu{int(seed)}_L{int(L)}'


def job_list(cfg):
    """Sequential order: smallest lattices first (early check of wiring and cost)."""
    out = cfg['_out']
    return [dict(job=job_name(s, L), seed=s, L=L, done=(out / 'state' / f'{job_name(s, L)}.done').exists())
            for L in sorted(cfg['sizes']) for s in cfg['seeds']]


# ------------------------------------------------------------------------------------------------ cases (locked T_in)

def check_lock(cfg, name):
    """tc calibration file must be locked (state/<name>.done lock_sha256) and unchanged."""
    f = cfg['_tc_data'] / f'{name}.json'; lk = cfg['_tc_state'] / f'{name}.done'
    if not lk.exists():
        raise ValueError(f'{name}: no lock marker {lk}')
    want = json.loads(lk.read_text()).get('lock_sha256'); got = sha256(f)
    if want != got:
        raise ValueError(f'{name}: locked digest {want} != current {got}')
    return got


def build_cases(cfg, seed):
    """12 cases of one seed: targets x variants x x. T = Tref (1 + x) must be a calibration temperature (|dT| <= 1e-8);
    T_in = cal['variants'][v]['T_in'] at that temperature (identical for every L; tc.analyse reads the same entry)."""
    cases = []
    for t in cfg['targets']:
        name = f'cal_emu{int(seed)}_{t}'; digest = check_lock(cfg, name)
        cal = json.loads((cfg['_tc_data'] / f'{name}.json').read_text()); Tc = np.asarray(cal['T'], float)
        for v in cfg['variants']:
            d = cal['variants'][v]
            for x in cfg['x']:
                T = float(cal['Tref']) * (1 + x); k = int(np.argmin(abs(Tc - T)))
                if abs(Tc[k] - T) > 1e-8:
                    raise ValueError(f'{name}: x={x} not a calibration temperature')
                cases.append(dict(seed=int(seed), target=t, variant=v, x=float(x), T=float(Tc[k]), T_in=float(d['T_in'][k]), amp=float(d['amp']),
                                  tc_key=d['tc_key'], Tce_key=d['Tce_key'], tc=float(d['tc']), Tce=float(d['Tce']), cal_sha256=digest))
    return cases


def provenance(cfg, seed, L):
    """sha256 of every input that determines the run or the comparison."""
    tcfg = cfg['_tc_cfg']; d = cfg['_tc_data']; main_src = isingemu.path('lib/legacy_core')
    old = int(seed) in tcfg['seeds_old']; wdir = isingemu.data_path(tcfg['main_data']) if old else d
    files = {'e1b_direct.py': Path(__file__).resolve(), 'config_e1b': Path(cfg['_path']), 'tc_config': cfg['_tc_cfg_path'],
             'tc.py': isingemu.path('reference/diag_tc_precision/tc.py'), 'sim.py': main_src / 'sim.py', 'jobs.py': main_src / 'jobs.py',
             'calib.py': main_src / 'calib.py', f'train_s{seed}.pt': wdir / f'train_s{seed}.pt',
             f'epred_emu{seed}_L{L}.npz': d / f'epred_emu{seed}_L{L}.npz', f'epred_emu{seed}_L{L}.json': d / f'epred_emu{seed}_L{L}.json'}
    for t in cfg['targets']:
        files[f'cal_emu{seed}_{t}.json'] = d / f'cal_emu{seed}_{t}.json'
    return {k: dict(path=str(p), sha256=sha256(p) if p.exists() else None) for k, p in files.items()}


# ------------------------------------------------------------------------------------------------ GPU job

def run_job(cfg, seed, L, device, out=None):
    out = Path(out or cfg['_out']); (out / 'data').mkdir(parents=True, exist_ok=True); (out / 'state').mkdir(parents=True, exist_ok=True)
    tc = import_tc(cfg); S, MJ = tc.S, tc.MJ; import torch
    torch.set_num_threads(1)
    if device == 'cpu':
        assert S.DEV == 'cpu', 'device cpu requested but CUDA is visible'
        dev_info = 'cpu'
    else:
        assert S.DEV == 'cuda' and torch.cuda.device_count() == 1, 'expected exactly one visible GPU'
        dev_info = f'{device} ({torch.cuda.get_device_name(0)})'
    seed, L = int(seed), int(L); name = job_name(seed, L); t0 = time.time()
    cases = build_cases(cfg, seed); prov = provenance(cfg, seed, L)
    Tin = np.array([c['T_in'] for c in cases]); ch = chains_of(cfg, L); ln = lens_of(cfg, L)
    make = tc.emu_make(cfg['_tc_cfg'], cfg['_tc_data'], seed, Tin)            # same LUT/rollout as tc.job_epred
    gen = S.make_gen(cfg['root_seed'], 'e1b_direct', seed, L)                  # new named stream (tc used 'epred')
    sm = make(L, np.repeat(np.arange(len(Tin)), ch), gen)
    summ, _ = MJ.run_group(sm, len(Tin), ch, ln, cfg, str(out / 'data' / f'{name}.ckpt'))
    A = MJ.stack(summ); A['T_in'] = Tin
    MJ.save_npz(out / 'data' / f'{name}.npz', **A)
    meta = dict(job=name, seed=seed, L=L, cases=cases, chains_per_point=ch, len=ln, len_pred_tc=cfg['_tc_cfg']['len_pred'][str(L)],
                epred_chains_tc=cfg['_tc_cfg']['epred_chains'][str(L)], scale=cfg.get('scale', 1.0), smoke=bool(cfg.get('smoke', False)),
                stream=[cfg['root_seed'], 'e1b_direct', seed, L], device=dev_info, mixing=tc.mixing_summary(A, '', cfg['_tc_cfg']),
                provenance=prov, wall_s=time.time() - t0, utc=datetime.datetime.utcnow().isoformat() + 'Z', torch=torch.__version__)
    write_json(out / 'data' / f'{name}.json', meta)
    (out / 'state' / f'{name}.done').write_text(meta['utc'] + '\n')
    return meta


# ------------------------------------------------------------------------------------------------ analysis

def binder(m2c, m4c):
    return 1 - m4c.mean(-1) / (3 * m2c.mean(-1) ** 2)


def boot_idx(n, rng):
    """calib.boot_idx with B = 1: stratified (cold+, cold-, hot thirds) whole-chain resample."""
    k = n // 3
    return np.concatenate([rng.choice(np.arange(a, b), b - a) for a, b in ((0, k), (k, 2 * k), (2 * k, n))])


def resample_rows(a, rng):
    """Independent stratified chain resample per temperature row (tc.boot_pick semantics)."""
    ix = np.stack([boot_idx(a.shape[-1], rng) for _ in range(a.shape[0])])
    return ix


def curve_stats(m2c, m4c):
    return binder(m2c, m4c), np.log(m2c.mean(-1))


def interp_tc(Tg, U, M, tin):
    """Exactly tc.analyse: np.interp of the per-cell U4 and log<m2> curves at T_in (amp not applied; it cancels)."""
    return float(np.interp(tin, Tg, U)), float(np.interp(tin, Tg, M))


def bracket(Tg, tin):
    j = int(np.searchsorted(Tg, tin)); return max(j - 1, 0), min(j, len(Tg) - 1)


def compare_job(cfg, seed, L, direct, pc, mixing, B, rng):
    """direct: dict(m2c, m4c, rhat_m2, ess_m2, T_in) with one row per case; pc: tc epred npz arrays. Returns rows and the
    bootstrap draws of the differences [B, ncase, 2] (joint over cases: each curve row and each direct row resampled once per draw)."""
    # moments are kept in their stored dtype (float32), exactly as tc.analyse/calib.cell_U use them, so that interp_* is bit-identical
    # to tc's interpolated value (an upcast to float64 changes it at the 1e-7 level)
    Tg = np.asarray(pc['T'], float); pm2 = np.asarray(pc['m2c']); pm4 = np.asarray(pc['m4c'])
    dm2 = np.asarray(direct['m2c']); dm4 = np.asarray(direct['m4c']); Tin = np.asarray(direct['T_in'], float)
    ok_curve = (np.asarray(pc['rhat_m2']) < mixing['rhat_max']) & (np.asarray(pc['ess_m2']) >= mixing['ess_min'])
    ok_direct = (np.asarray(direct['rhat_m2']) < mixing['rhat_max']) & (np.asarray(direct['ess_m2']) >= mixing['ess_min'])
    U, M = curve_stats(pm2, pm4); dU, dM = curve_stats(dm2, dm4)
    rows = []
    for i, tin in enumerate(Tin):
        inside = bool(np.isfinite(tin) and Tg[0] <= tin <= Tg[-1])
        r = dict(i=i, T_in=float(tin), inside_grid=inside, direct_U4=float(dU[i]), direct_logm2=float(dM[i]), direct_ok=bool(ok_direct[i]),
                 direct_rhat_m2=float(direct['rhat_m2'][i]), direct_ess_m2=float(direct['ess_m2'][i]), direct_chains=int(dm2.shape[1]))
        if inside:
            a, b = bracket(Tg, tin); iU, iM = interp_tc(Tg, U, M, tin)
            r.update(bracket=[a, b], bracket_T=[float(Tg[a]), float(Tg[b])], curve_ok=bool(ok_curve[a] and ok_curve[b]), interp_U4=iU, interp_logm2=iM,
                     diff_U4=float(dU[i] - iU), diff_logm2=float(dM[i] - iM), rel_m2=float(math.exp(dM[i] - iM) - 1))
        else:
            r.update(curve_ok=False, interp_U4=None, interp_logm2=None, diff_U4=None, diff_logm2=None, rel_m2=None)
        rows.append(r)
    draws = np.full((B, len(Tin), 2), np.nan); dI = np.full((B, len(Tin), 2), np.nan)
    for b in range(B):
        ic = resample_rows(pm2, rng); jd = resample_rows(dm2, rng)
        U_b, M_b = curve_stats(np.take_along_axis(pm2, ic, -1), np.take_along_axis(pm4, ic, -1))
        dU_b, dM_b = curve_stats(np.take_along_axis(dm2, jd, -1), np.take_along_axis(dm4, jd, -1))
        for i, r in enumerate(rows):
            if r['inside_grid']:
                iU, iM = interp_tc(Tg, U_b, M_b, r['T_in']); draws[b, i] = (dU_b[i] - iU, dM_b[i] - iM); dI[b, i] = (iU, iM)
    lv = cfg['ci_level']; q = [(1 - lv) / 2, 1 - (1 - lv) / 2]
    for i, r in enumerate(rows):
        for k, key in enumerate(QUANTS):
            col = draws[:, i, k]
            r[f'ci_{key}'] = [float(v) for v in np.quantile(col, q)] if r['inside_grid'] else None
            r[f'sd_{key}'] = float(np.std(col, ddof=1)) if r['inside_grid'] else None
            r[f'sd_interp_{key}'] = float(np.std(dI[:, i, k], ddof=1)) if r['inside_grid'] else None    # curve noise alone (not reducible here)
            r[f'sd_direct_{key}'] = float(np.sqrt(max(np.var(col, ddof=1) - np.var(dI[:, i, k], ddof=1), 0.))) if r['inside_grid'] else None
    return rows, draws


def classify_point(r, margins):
    """PASS: resolved and both 95% CIs inside the bands. NONEQUIVALENT: resolved and a CI lies entirely outside a band.
    WIDE: otherwise (CI crosses a band edge). UNRESOLVED: T_in outside the curve grid, or direct / bracketing curve cells unmixed."""
    if not r['inside_grid'] or not r['curve_ok'] or not r['direct_ok']:
        return 'UNRESOLVED'
    inside = all(-margins[k] <= r[f'ci_{k}'][0] and r[f'ci_{k}'][1] <= margins[k] for k in QUANTS)
    outside = any(r[f'ci_{k}'][0] > margins[k] or r[f'ci_{k}'][1] < -margins[k] for k in QUANTS)
    return 'PASS' if inside else ('NONEQUIVALENT' if outside else 'WIDE')


def pooled_ok(groups, group_keys, margins):
    """Pooled criterion (fixed before launch): every listed (L x variant) group exists and its 95% CI of the mean signed
    difference lies inside the band for both quantities."""
    if not group_keys:
        return False
    for g in (groups.get(k) for k in group_keys):
        if not g or not all(-margins[k] <= g[f'ci_mean_{k}'][0] and g[f'ci_mean_{k}'][1] <= margins[k] for k in QUANTS):
            return False
    return True


def overall(points, n_expected, rule, margins, groups=None, group_keys=()):
    """Preregistered aggregation over the n_expected (= 108) points. E1B_PASS_POOLED is reached only from the otherwise
    inconclusive branch: every non-PASS point is WIDE and curve-noise-limited, and pooled_ok holds."""
    n = len(points); cls = [p['class'] for p in points]; cnt = {c: cls.count(c) for c in ('PASS', 'WIDE', 'NONEQUIVALENT', 'UNRESOLVED')}
    res = [p for p in points if p['class'] != 'UNRESOLVED']
    mx = {k: (max(abs(p[f'diff_{k}']) for p in res) if res else None) for k in QUANTS}
    pt_out = sum(1 for p in res if any(abs(p[f'diff_{k}']) > margins[k] for k in QUANTS))
    cnl = sum(1 for p in points if p['class'] == 'WIDE' and p.get('curve_noise_limited'))
    out = dict(n_expected=n_expected, n_points=n, counts=cnt, n_wide_curve_noise_limited=cnl, pass_frac=cnt['PASS'] / n_expected if n_expected else None,
               unresolved_frac=cnt['UNRESOLVED'] / n_expected if n_expected else None, max_abs_diff=mx, n_point_estimate_outside_band=pt_out)
    if n < n_expected:
        v = 'INCOMPLETE'
    elif cnt['UNRESOLVED'] / n_expected > rule['max_unresolved_frac']:
        v = 'UNRESOLVED'
    elif cnt['NONEQUIVALENT'] > 0 or cnt['PASS'] / n_expected < rule['fail_pass_frac_below']:
        v = 'E1B_FAIL'
    elif cnt['PASS'] / n_expected >= rule['pass_frac_min'] and pt_out == 0:
        v = 'E1B_PASS'
    else:
        nonpass = [p for p in res if p['class'] != 'PASS']
        cnl_only = all(p['class'] == 'WIDE' and p.get('curve_noise_limited') for p in nonpass)
        pok = pooled_ok(groups or {}, group_keys, margins)
        out['v1_1_pooled'] = dict(nonpass_all_curve_noise_limited=bool(cnl_only), groups_inside_band=bool(pok), group_keys=list(group_keys))
        v = 'E1B_PASS_POOLED' if (cnl_only and pok) else 'E1B_INCONCLUSIVE'
    out['verdict'] = v
    return out


def pooled(draws_by_job, rows_by_job, select, lv):
    """Mean signed difference over the selected resolved points, CI from the joint bootstrap draws (jobs independent)."""
    pts, cols = [], []
    for j, rows in rows_by_job.items():
        idx = [i for i, r in enumerate(rows) if r['class'] != 'UNRESOLVED' and select(r)]
        if idx:
            pts += [rows[i] for i in idx]; cols.append((draws_by_job[j][:, idx, :], len(idx)))
    if not pts:
        return None
    Bmin = min(c.shape[0] for c, _ in cols); tot = sum(n for _, n in cols)
    mean_b = sum(c[:Bmin].sum(1) for c, _ in cols) / tot
    q = [(1 - lv) / 2, 1 - (1 - lv) / 2]; out = dict(n=len(pts))
    for k, key in enumerate(QUANTS):
        out[f'mean_{key}'] = float(np.mean([p[f'diff_{key}'] for p in pts]))
        out[f'ci_mean_{key}'] = [float(v) for v in np.quantile(mean_b[:, k], q)]
        out[f'mean_abs_{key}'] = float(np.mean([abs(p[f'diff_{key}']) for p in pts]))
    out['mean_abs_rel_m2'] = float(np.mean([abs(p['rel_m2']) for p in pts]))
    return out


def analyse(cfg, out=None):
    out = Path(out or cfg['_out']); out.mkdir(parents=True, exist_ok=True); data = out / 'data'; mixing = cfg['_tc_cfg']['mixing']; margins = cfg['margins']; lv = cfg['ci_level']
    n_expected = len(cfg['seeds']) * len(cfg['targets']) * len(cfg['sizes']) * len(cfg['variants']) * len(cfg['x'])
    points, rows_by_job, draws_by_job, jobs, prov_changes = [], {}, {}, {}, []
    for jb in job_list(cfg):
        name, seed, L = jb['job'], jb['seed'], jb['L']
        if not (data / f'{name}.npz').exists():
            jobs[name] = 'missing'; continue
        meta = json.loads((data / f'{name}.json').read_text()); z = np.load(data / f'{name}.npz')
        cases = build_cases(cfg, seed)
        if [c['T_in'] for c in cases] != [c['T_in'] for c in meta['cases']] or not np.array_equal(z['T_in'], [c['T_in'] for c in cases]):
            raise ValueError(f'{name}: stored T_in differ from the locked calibration')
        now = provenance(cfg, seed, L)
        prov_changes += [f'{name}:{k}' for k, v in meta['provenance'].items() if k != 'e1b_direct.py' and now.get(k, {}).get('sha256') != v['sha256']]
        pc = np.load(cfg['_tc_data'] / f'epred_emu{seed}_L{L}.npz')
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(repr((cfg['root_seed'], 'e1b_boot', seed, L)).encode()).digest()[:8], 'little'))
        rows, draws = compare_job(cfg, seed, L, z, pc, mixing, cfg['bootstrap'], rng)
        for r, c in zip(rows, cases):
            r.update({k: c[k] for k in ('seed', 'target', 'variant', 'x', 'T', 'amp')}, L=L, job=name)
            r['class'] = classify_point(r, margins)
            z95 = 1.959964
            r['curve_noise_limited'] = bool(r['inside_grid'] and any(z95 * r[f'sd_interp_{k}'] >= 0.5 * margins[k] for k in QUANTS))
        rows_by_job[name] = rows; draws_by_job[name] = draws; points += rows
        jobs[name] = dict(status='done', chains_per_point=meta['chains_per_point'], len=meta['len'], wall_s=meta['wall_s'], device=meta['device'], mixing=meta['mixing'])
    groups = {}
    for L in cfg['sizes']:
        for v in cfg['variants']:
            groups[f'L{L}_{v}'] = pooled(draws_by_job, rows_by_job, lambda r, L=L, v=v: r['L'] == L and r['variant'] == v, lv)
        groups[f'L{L}'] = pooled(draws_by_job, rows_by_job, lambda r, L=L: r['L'] == L, lv)
    groups['all'] = pooled(draws_by_job, rows_by_job, lambda r: True, lv)
    ov = overall(points, n_expected, cfg['overall'], margins, groups, [f'L{L}_{v}' for L in cfg['sizes'] for v in cfg['variants']])
    # differential bias v2 - v1 (what could move tc's v2/v1 ratio), per L, from the same joint draws
    diff_v = {}
    for L in cfg['sizes']:
        a, b = groups.get(f'L{L}_v2'), groups.get(f'L{L}_v1')
        if a and b:
            diff_v[f'L{L}'] = {f'mean_{k}': a[f'mean_{k}'] - b[f'mean_{k}'] for k in QUANTS}
    res = dict(name=cfg['name'], smoke=bool(cfg.get('smoke', False)), verdict=ov['verdict'], overall=ov, margins=margins, ci_level=lv,
               ci_method=f"percentile, {cfg['bootstrap']} joint stratified whole-chain bootstrap draws (direct cells and curve rows independent)",
               jobs=jobs, groups=groups, v2_minus_v1=diff_v, provenance_changes=prov_changes, points=points,
               note='Supplementary check; not a verdict and does not change the tc decision.',
               utc=datetime.datetime.utcnow().isoformat() + 'Z', code_sha256=sha256(__file__))
    write_json(out / 'results.json', res)
    return res


# ------------------------------------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('plan', 'run', 'analyse'):
        p = sub.add_parser(name); p.add_argument('--config', default=str(DEFAULT_CFG))
        if name == 'run':
            p.add_argument('--seed', type=int, required=True); p.add_argument('--size', type=int, required=True); p.add_argument('--device', required=True)
    a = ap.parse_args(argv)
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(k, '1')
    cfg0 = json.loads(Path(a.config).read_text())
    if a.cmd == 'run' and a.device != 'cpu':
        m = re.fullmatch(r'cuda:(\d+)', a.device)
        if not m:
            raise SystemExit('--device must be cpu or cuda:N')
        g = int(m.group(1))
        if g in cfg0['gpu']['never']:
            raise SystemExit(f'GPU {g} is excluded by the configuration')
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'; os.environ['CUDA_VISIBLE_DEVICES'] = str(g)
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    install_guard(a.cmd)
    cfg = load_cfg(a.config)
    if a.cmd == 'plan':
        for j in job_list(cfg):
            print(f"{j['job']:18s} done={j['done']} chains/point={chains_of(cfg, j['L'])} len={lens_of(cfg, j['L'])}")
        for s in cfg['seeds']:
            for c in build_cases(cfg, s):
                print(f"  emu{s} {c['target']:5s} {c['variant']} x={c['x']:+.2f} T={c['T']:.6f} T_in={c['T_in']:.6f} ({c['tc_key']}, {c['Tce_key']})")
    elif a.cmd == 'run':
        if (a.seed not in cfg['seeds']) or (a.size not in cfg['sizes']):
            raise SystemExit('seed/size not in the design')
        if a.device != 'cpu':
            ex = cfg['_out'] / 'state' / 'gpu_exclude.txt'
            excl = parse_exclude(ex.read_text() if ex.exists() else None)
            if excl is None or int(a.device.split(':')[1]) in excl:
                raise SystemExit(f'{a.device} is excluded by {ex} (missing/empty/unparsable file = all excluded)')
        r = run_job(cfg, a.seed, a.size, a.device)
        print(f"interpolation check {r['job']}: {r['wall_s']:.0f} s on {r['device']}; mixing {r['mixing']}")
    else:
        r = analyse(cfg)
        print(f"interpolation check analyse: {r['verdict']}; counts {r['overall']['counts']}; max|diff| {r['overall']['max_abs_diff']}")


if __name__ == '__main__':
    main()
