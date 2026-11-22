"""Two-size calibration (L = 16 and L = 24) of the input-temperature map of the tc precision diagnostic.

tc's calibration variant v2 matches Binder curves at L = 16 only:  T_in,16(T) = wU16^-1( wU16(T_ce) + tU16(T) - tU16(t_c) ),
t_c = T1624 (target), T_ce = E256 (emulator), amp from log m2 at L = 16. This module repeats the same matching at L = 24 with a NEW
emulator L = 24 curve, takes the local slopes s_L = dT_in,L/dT at t_c, delta = log(s24/s16)/log(1.5), and maps for size L
    T_in^A4(T; L) = T_ce + (T_in,16(T) - T_ce) (L/16)^delta
Fixed before any GPU run or truth: the PRIMARY delta takes s16 AND s24 from the new emulator fine curves (same grid,
chains, length, pipeline), so pipeline differences cancel in the ratio; T_in,16 itself is tc's v2 map (delta = 0 => v2).
The 'mixed' delta (s16 from tc's wide L16 curve, s24 from the fine L24 curve) is sensitivity only (method A4a_mixed).
A4a keeps tc's amp (L = 16); A4b extrapolates log amp linearly in log L from tc's amp16 with the fine-vs-fine growth
amp24_f/amp16_f (amp_f from the new fine curves).
Predictions are read off tc's epred curves exactly as tc.analyse does; T_in outside the curve grid -> ABSTAIN (counted).

Subcommands
  plan                                    list the GPU jobs (emulator L = 24 (+ L = 16 sensitivity) fine curves)
  run-curve --seed S --device cuda:N|cpu  one GPU job, resumable (sim.run_chains checkpoints), done marker in <out>/state
  predict --out DIR                       no truth; DIR must not exist
  evaluate --evaluate --predictions P --out DIR   reads held-out truth; DIR must not exist
Every subcommand installs a process-wide audit hook: held-out truth (any tlarge_* file), tc's results.json/RESULTS.md,
the GP-FSS evaluation runs (e2_*) and any evaluation*.json can be opened only inside `evaluate`.
Names: tc = reference/diag_tc_precision/tc.py (the tc precision diagnostic); A4 = this two-size map, with method keys
A4a, A4b, A4a_mixed; v1, v2 = tc's calibration variants; gate1, gate2 = the error and the error-growth criteria.
"""
import argparse, datetime, hashlib, json, math, os, re, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
import isingemu
isingemu.use('diag_single')
DEFAULT_CFG = isingemu.path('reference/diag_single/configs/two_size.json')
TC_DATA_ROOT = isingemu.data_path('diag_tc_precision')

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


def truth_like(p):
    """True if opening p would expose held-out truth or results derived from it (checked on the path and on its symlink target)."""
    a = os.path.abspath(p); r = os.path.realpath(p)
    return _truth_like1(a) or (r != a and _truth_like1(r))


def _truth_like1(p):
    base = os.path.basename(p)
    if 'tlarge_' in base:
        return True
    if _under(p, TC_DATA_ROOT) and base in ('results.json', 'RESULTS.md'):
        return True
    if _under(p, TC_DATA_ROOT / 'runs') and re.search(r'/e2_[^/]*_eval', p):
        return True
    if base.startswith('evaluation') and base.endswith('.json'):
        return True
    return False


def check_open(path, mode=None, flags=0, role=None):
    role = _STATE['role'] if role is None else role
    try:
        p = os.path.abspath(os.fsdecode(path))
    except TypeError:
        return
    writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool((flags or 0) & _WRITE_FLAGS)
    if truth_like(p) and role != 'evaluate':
        raise AccessDenied(f'role {role!r} may not open held-out truth or truth-derived results: {p}')


def _hook(event, args):
    if event == 'open' and args and args[0] is not None and not isinstance(args[0], int):
        check_open(args[0], args[1] if len(args) > 1 else None, args[2] if len(args) > 2 and isinstance(args[2], int) else 0)


def install_guard(role):
    _STATE['role'] = role
    if not _STATE['installed']:
        sys.addaudithook(_hook); _STATE['installed'] = True


# ------------------------------------------------------------------------------------------------ config, imports

def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse_exclude(text):
    """gpu_exclude.txt -> set of excluded indices, or None (= every GPU excluded) if the text is None, empty or has any
    token that is not a non-negative integer (fail safe)."""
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
    assert 16 in cfg['curve']['sizes'] and 24 in cfg['curve']['sizes'], 'v1.1: primary delta needs emulator fine L16 and L24 curves'
    cfg['_path'] = str(path); cfg['_root'] = root; cfg['_tc_data'] = root / cfg['tc_data']
    cfg['_tc_cfg'] = json.loads(cfg_path(cfg['tc_config']).read_text())
    cfg['_out'] = isingemu.work_path(cfg['out_dir']) if not os.path.isabs(cfg['out_dir']) else Path(cfg['out_dir'])
    return cfg


def import_tc(cfg):
    """tc (and with it sim/jobs/calib of lib/legacy_core as tc.S/tc.MJ/tc.C). Imports torch: set CUDA env first."""
    import tc  # noqa: E402
    return tc


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def write_json(p, obj):
    p = Path(p); tmp = str(p) + '.tmp'
    Path(tmp).write_text(json.dumps(obj, indent=1, default=_js)); os.replace(tmp, p)


# ------------------------------------------------------------------------------------------------ pure numerics

def match_map(wU, tU, tcv, tce, T):
    """tc.job_cal line: T_in = wU^-1( wU(T_ce) + tU(T) - tU(t_c) )   (calib.Curve objects; nan outside)."""
    return np.asarray(wU.inv(wU(tce) + tU(np.asarray(T, float)) - tU(tcv)), float)


def amp_of(wM, tM, tcv, tce):
    """tc.job_cal line: amp = exp( tM(t_c) - wM(T_ce) )."""
    return float(np.exp(tM(tcv) - wM(tce)))


def slope_at_tc(wU, tU, tcv, tce, h):
    """s_L = dT_in,L/dT at T = t_c, central difference with step h."""
    a, b = match_map(wU, tU, tcv, tce, [tcv - h, tcv + h])
    return float((b - a) / (2 * h))


def delta_of(s16, s24, ratio=1.5):
    if not (s16 is not None and s24 is not None and math.isfinite(s16) and math.isfinite(s24)) or s16 <= 0 or s24 <= 0:
        return math.nan
    return math.log(s24 / s16) / math.log(ratio)


def a4_tin(tin16, tce, L, delta, L0=16):
    """T_in^A4(T; L) = T_ce + (T_in,16(T) - T_ce) (L/L0)^delta."""
    return tce + (np.asarray(tin16, float) - tce) * (L / L0) ** delta


def a4b_amp(amp16, amp24, L, L0=16, L1=24):
    """log amp(L) = log amp16 + (log amp24 - log amp16) log(L/L0)/log(L1/L0)."""
    if not (amp16 > 0 and amp24 > 0):
        return math.nan
    return math.exp(math.log(amp16) + (math.log(amp24) - math.log(amp16)) * math.log(L / L0) / math.log(L1 / L0))


def read_curve(pc, tin, amp):
    """tc.analyse: outside the grid -> ABSTAIN; neighbouring grid cells unmixed -> prediction_unmixed;
    else np.interp of U and log m2 at T_in, log m2 shifted by log(amp)."""
    Tg = pc['T']
    if tin is None or not math.isfinite(tin) or tin < Tg[0] or tin > Tg[-1] or not (amp is not None and math.isfinite(amp) and amp > 0):
        return math.nan, math.nan, 'ABSTAIN'
    j = int(np.searchsorted(Tg, tin)); j0, j1 = max(j - 1, 0), min(j, len(Tg) - 1)
    U = float(np.interp(tin, Tg, pc['U'])); M = float(np.interp(tin, Tg, pc['M'])) + math.log(amp)
    return U, M, ('ok' if (pc['ok'][j0] and pc['ok'][j1]) else 'prediction_unmixed')


# ------------------------------------------------------------------------------------------------ GPU job: emulator fine curves

def curve_grid(cfg, Tce):
    return np.round(Tce * (1 + np.arange(*cfg['curve']['offsets'])), 6)


def curve_name(seed):
    return f'a4curve_emu{seed}'


def job_list(cfg):
    out = cfg['_out']
    return [dict(job=curve_name(s), seed=s, done=(out / 'state' / f'{curve_name(s)}.done').exists(),
                 cmd=f"run-curve --seed {s} --device cuda:N --config {cfg['_path']}") for s in cfg['seeds']]


def run_curve(cfg, seed, device, out=None):
    out = Path(out or cfg['_out']); (out / 'data').mkdir(parents=True, exist_ok=True); (out / 'state').mkdir(parents=True, exist_ok=True)
    tc = import_tc(cfg); S, MJ = tc.S, tc.MJ; import torch
    torch.set_num_threads(1)
    if device == 'cpu':
        assert S.DEV == 'cpu', 'device cpu requested but CUDA is visible'
        dev_info = 'cpu'
    else:
        assert S.DEV == 'cuda' and torch.cuda.device_count() == 1, 'expected exactly one visible GPU'
        dev_info = f'{device} ({torch.cuda.get_device_name(0)})'
    seed = int(seed); tcfg = cfg['_tc_cfg']; d = cfg['_tc_data']; t0 = time.time()
    Tce = float(json.loads((d / f'ecal_emu{seed}.json').read_text())['Tce'][cfg['anchors']['Tce_key']])
    T = curve_grid(cfg, Tce); ch = int(cfg['curve']['chains']); A = {}; parts = {}
    make = tc.emu_make(tcfg, d, seed, T)
    for L in cfg['curve']['sizes']:
        part = out / 'data' / f'{curve_name(seed)}_L{L}.part.npz'
        if part.exists():
            z = np.load(part); parts[L] = 'reused part'
            for k in z.files:
                A[k] = z[k]
            continue
        gen = S.make_gen(cfg['root_seed'], 'a4_curve', seed, int(L))
        sm = make(int(L), np.repeat(np.arange(len(T)), ch), gen)
        summ, _ = MJ.run_group(sm, len(T), ch, MJ.lens(cfg, cfg['curve']['len'][str(L)]), cfg, str(out / 'data' / f'{curve_name(seed)}_L{L}.ckpt'))
        B = {}; MJ.pack(MJ.stack(summ), f'fine_L{L}_', B); MJ.save_npz(part, **B); A.update(B); parts[L] = 'computed'
    A['T'] = T
    MJ.save_npz(out / 'data' / f'{curve_name(seed)}.npz', **A)
    meta = dict(seed=seed, Tce_key=cfg['anchors']['Tce_key'], Tce=Tce, T=T.tolist(), sizes=cfg['curve']['sizes'], chains=ch,
                len={str(L): MJ.lens(cfg, cfg['curve']['len'][str(L)]) for L in cfg['curve']['sizes']}, scale=cfg.get('scale', 1.0),
                stream=['root_seed', 'a4_curve', seed, 'L'], root_seed=cfg['root_seed'], device=dev_info, parts=parts,
                mixing={str(L): tc.mixing_summary(A, f'fine_L{L}_', tcfg) for L in cfg['curve']['sizes']},
                wall_s=time.time() - t0, utc=datetime.datetime.utcnow().isoformat() + 'Z', code_sha256=sha256(__file__))
    write_json(out / 'data' / f'{curve_name(seed)}.json', meta)
    for L in cfg['curve']['sizes']:
        p = out / 'data' / f'{curve_name(seed)}_L{L}.part.npz'
        if p.exists():
            p.unlink()
    (out / 'state' / f'{curve_name(seed)}.done').write_text(meta['utc'] + '\n')
    return meta


# ------------------------------------------------------------------------------------------------ predict

def load_pred_curve(tc, cfg, path):
    """As tc.analyse.curve_of."""
    C = tc.C; z = np.load(path); mx = cfg['_tc_cfg']['mixing']
    return dict(T=z['T'], U=C.cell_U(z['m2c'], z['m4c']), M=np.log(z['m2c'].mean(-1)),
                ok=(np.asarray(z['rhat_m2']) < mx['rhat_max']) & (np.asarray(z['ess_m2']) >= mx['ess_min']))


class Unit:
    """All calibration ingredients of one (emulator seed, target)."""

    def __init__(self, tc, cfg, seed, target, curve_dir):
        C, MJ = tc.C, tc.MJ; tcfg = cfg['_tc_cfg']; d = cfg['_tc_data']; L0 = tcfg['L0']
        ts = np.load(d / f'tsm_{target}.npz'); tm = json.loads((d / f'tsm_{target}.json').read_text()); Tf = ts['T_fine']
        cv = np.load(Path(tc.emu_dir(tcfg, d, seed)) / f'curves_emu{seed}.npz'); Tw = cv['T_wide']
        self.cal = json.loads((d / f'cal_emu{seed}_{target}.json').read_text())
        self.wU16 = C.Curve(Tw, C.cell_U(cv[f'wide_L{L0}_m2c'], cv[f'wide_L{L0}_m4c'])); self.wM16 = C.Curve(Tw, np.log(cv[f'wide_L{L0}_m2c'].mean(-1)))
        self.ts, self.Tf, self.cv = ts, Tf, cv
        self.tU = {L: C.Curve(Tf, C.cell_U(ts[f'fine_L{L}_m2c'], ts[f'fine_L{L}_m4c'])) for L in (16, 24)}
        self.tM = {L: C.Curve(Tf, np.log(ts[f'fine_L{L}_m2c'].mean(-1))) for L in (16, 24)}
        self.h = cfg['slope_step_cells'] * float(Tf[1] - Tf[0])
        self.Tref = tm['Tref']; self.Tall = np.array(self.cal['T'], float)
        self.eval_T = {L: MJ.eval_temps(tcfg, self.Tref, L) for L in tcfg['eval_sizes']}
        v2 = self.cal['variants'][cfg['anchors']['variant']]
        assert v2['tc_key'] == cfg['anchors']['tc_key'] and v2['Tce_key'] == cfg['anchors']['Tce_key']
        self.tcv, self.tce = float(v2['tc']), float(v2['Tce'])
        p = Path(curve_dir) / f'{curve_name(seed)}.npz'
        self.ecurve = np.load(p) if p.exists() else None
        if self.ecurve is not None:
            e = self.ecurve; Te = e['T']
            self.eU = {L: C.Curve(Te, C.cell_U(e[f'fine_L{L}_m2c'], e[f'fine_L{L}_m4c'])) for L in cfg['curve']['sizes']}
            self.eM = {L: C.Curve(Te, np.log(e[f'fine_L{L}_m2c'].mean(-1))) for L in cfg['curve']['sizes']}

    def cell_index(self, L):
        return [int(np.argmin(abs(self.Tall - tt))) for tt in self.eval_T[L]]

    def delta_parts(self, wU16, wM16, tU, tM, eU24, eM24, eU16f, eM16f):
        """Primary delta = fine L16 vs fine L24 (same emulator pipeline); delta_mixed = tc wide L16 vs fine L24 (sensitivity).
        amp16 = tc's v2 amp (wide L16); A4b growth from the fine curves only: amp24 = amp16 * amp24_f / amp16_f."""
        a, b = self.tcv, self.tce
        s16w = slope_at_tc(wU16, tU[16], a, b, self.h); s16f = slope_at_tc(eU16f, tU[16], a, b, self.h); s24 = slope_at_tc(eU24, tU[24], a, b, self.h)
        amp16 = amp_of(wM16, tM[16], a, b); amp16f = amp_of(eM16f, tM[16], a, b); amp24f = amp_of(eM24, tM[24], a, b)
        amp24 = amp16 * amp24f / amp16f if (amp16f > 0 and math.isfinite(amp16f) and math.isfinite(amp24f)) else math.nan
        return dict(s16=s16f, s24=s24, delta=delta_of(s16f, s24), s16_wide=s16w, delta_mixed=delta_of(s16w, s24),
                    amp16=amp16, amp16_fine=amp16f, amp24_fine=amp24f, amp24=amp24, amp24_mixed=amp_of(eM24, tM[24], a, b))


def delta_bootstrap(tc, cfg, u, seed, target):
    """Chain bootstrap of delta (target fine L16/L24, emulator wide L16, emulator fine L24/L16): descriptive SD only.
    Columns: primary delta (fine-fine), delta_mixed (wide-fine), log(amp24/amp16) used by A4b (= log(amp24_f/amp16_f))."""
    C, S = tc.C, tc.S; B = cfg['delta_bootstrap']
    rng = np.random.default_rng(S.stream_seed(cfg['root_seed'], 'a4_delta_boot', int(seed), target))
    Tf, Tw, Te = u.Tf, u.cv['T_wide'], u.ecurve['T']; out = []
    for _ in range(B):
        pick = tc.boot_pick(rng)
        tU = {L: C.Curve(Tf, C.cell_U(pick(u.ts[f'fine_L{L}_m2c'], ('t', L)), pick(u.ts[f'fine_L{L}_m4c'], ('t', L)))) for L in (16, 24)}
        tM = {L: C.Curve(Tf, np.log(pick(u.ts[f'fine_L{L}_m2c'], ('t', L)).mean(-1))) for L in (16, 24)}
        w2, w4 = pick(u.cv['wide_L16_m2c'], 'w'), pick(u.cv['wide_L16_m4c'], 'w')
        e2, e4 = pick(u.ecurve['fine_L24_m2c'], 'e24'), pick(u.ecurve['fine_L24_m4c'], 'e24')
        f2, f4 = pick(u.ecurve['fine_L16_m2c'], 'e16'), pick(u.ecurve['fine_L16_m4c'], 'e16')
        r = u.delta_parts(C.Curve(Tw, C.cell_U(w2, w4)), C.Curve(Tw, np.log(w2.mean(-1))), tU, tM,
                          C.Curve(Te, C.cell_U(e2, e4)), C.Curve(Te, np.log(e2.mean(-1))), C.Curve(Te, C.cell_U(f2, f4)), C.Curve(Te, np.log(f2.mean(-1))))
        out.append([r['delta'], r['delta_mixed'], math.log(r['amp24'] / r['amp16']) if r['amp24'] > 0 and r['amp16'] > 0 else math.nan])
    a = np.array(out, float)
    q = lambda c: [float(x) for x in np.nanpercentile(a[:, c], [2.5, 97.5])] if np.isfinite(a[:, c]).any() else None
    return dict(B=B, sd_delta=float(np.nanstd(a[:, 0])), ci95_delta=q(0), sd_delta_mixed=float(np.nanstd(a[:, 1])), ci95_delta_mixed=q(1),
                sd_log_amp_ratio=float(np.nanstd(a[:, 2])), n_nan=int(np.sum(~np.isfinite(a[:, 0]))))


def gpfss_cells(cfg, target):
    p = cfg['_root'] / cfg['e2_fit'].format(target=target)
    if not p.exists():
        return None
    return json.loads(p.read_text())['predictions']


METHODS = ['A4a', 'A4b', 'v2', 'v1', 'A4a_mixed', 'gpfss']


def predict_unit(tc, cfg, seed, target, curves, curve_dir):
    """curves: {L: loaded epred curve or None}."""
    d = cfg['_tc_data']; miss = [n for n in (f'cal_emu{seed}_{target}.json', f'tsm_{target}.npz') if not (d / n).exists()]
    if miss:
        return dict(status='PENDING', missing=miss)
    u = Unit(tc, cfg, seed, target, curve_dir); tcfg = cfg['_tc_cfg']; cal = u.cal
    tin16 = match_map(u.wU16, u.tU[16], u.tcv, u.tce, u.Tall)
    amp16 = amp_of(u.wM16, u.tM[16], u.tcv, u.tce); v2 = cal['variants'][cfg['anchors']['variant']]
    check = dict(max_abs_dTin_vs_tc_v2=float(np.nanmax(np.abs(tin16 - np.asarray(v2['T_in'], float)))), abs_damp_vs_tc_v2=abs(amp16 - v2['amp']),
                 nan_pattern_equal=bool(np.array_equal(np.isnan(tin16), np.isnan(np.asarray(v2['T_in'], float)))))
    if not (check['max_abs_dTin_vs_tc_v2'] < 1e-9 and check['abs_damp_vs_tc_v2'] < 1e-9 and check['nan_pattern_equal']):
        raise RuntimeError(f'emu{seed}_{target}: recomputed L16 map differs from tc cal v2: {check}')
    res = dict(status='OK', seed=seed, target=target, Tref=u.Tref, tc=u.tcv, Tce=u.tce, h=u.h, recompute_check=check, methods={})
    if u.ecurve is None:
        dp = dict(status='PENDING', reason=f'{curve_name(seed)} not finished')
    else:
        dp = dict(status='OK', **u.delta_parts(u.wU16, u.wM16, u.tU, u.tM, u.eU[24], u.eM[24], u.eU[16], u.eM[16]))
        dp['bootstrap'] = delta_bootstrap(tc, cfg, u, seed, target)
    res['delta'] = dp
    gp = gpfss_cells(cfg, target)
    for m in METHODS:
        res['methods'][m] = {}
        for L in cfg['sizes']:
            pc = curves.get(L); xs = tcfg['x_eval_large'] if L >= tcfg['large_from'] else tcfg['x_eval']; ix = u.cell_index(L)
            if m == 'gpfss':
                if gp is None:
                    res['methods'][m][str(L)] = dict(status='PENDING', reason='e2 fit missing'); continue
                cl = []
                for x, T in zip(xs, u.eval_T[L]):
                    hit = [p for p in gp if int(p['L']) == L and abs(p['T'] - T) < 1e-6 * T]
                    ok = len(hit) == 1 and hit[0]['status'] == 'ok' and all(math.isfinite(hit[0][k]) for k in ('U4', 'logm2'))
                    cl.append(dict(x=x, T=float(T), T_in=None, amp=None, Y_U=hit[0]['U4'] if ok else math.nan, Y_logm2=hit[0]['logm2'] if ok else math.nan,
                                   status='ok' if ok else 'ABSTAIN'))
                res['methods'][m][str(L)] = dict(status='OK', cells=cl); continue
            if pc is None:
                res['methods'][m][str(L)] = dict(status='PENDING', reason=f'epred_emu{seed}_L{L} not finished'); continue
            if m.startswith('A4') and dp['status'] != 'OK':
                res['methods'][m][str(L)] = dict(status='PENDING', reason=dp['reason']); continue
            if m in ('v1', 'v2'):
                vv = cal['variants'][m]; tins = [float(vv['T_in'][i]) for i in ix]; amps = [vv['amp']] * len(ix)
            else:
                dl = dp['delta_mixed'] if m == 'A4a_mixed' else dp['delta']
                tins = [float(t) for t in a4_tin(tin16[ix], u.tce, L, dl if dl is not None else math.nan)]
                amps = [a4b_amp(dp['amp16'], dp['amp24'], L) if m == 'A4b' else amp16] * len(ix)
            cl = []
            for x, T, tin, a in zip(xs, u.eval_T[L], tins, amps):
                Y_U, Y_M, st = read_curve(pc, tin, a)
                cl.append(dict(x=x, T=float(T), T_in=tin, amp=a, Y_U=Y_U, Y_logm2=Y_M, status=st))
            res['methods'][m][str(L)] = dict(status='OK', cells=cl)
    return res


def run_predict(cfg, out_dir, curve_dir=None):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f'output dir exists: {out_dir}')
    curve_dir = Path(curve_dir or cfg['_out'] / 'data')
    tc = import_tc(cfg); d = cfg['_tc_data']; curves = {}
    for s in cfg['seeds']:
        for L in cfg['sizes']:
            p = d / f'epred_emu{s}_L{L}.npz'
            curves[(s, L)] = load_pred_curve(tc, cfg, p) if (p.exists() and (d / f'epred_emu{s}_L{L}.json').exists()) else None
    units = {f'emu{s}_{t}': predict_unit(tc, cfg, s, t, {L: curves[(s, L)] for L in cfg['sizes']}, curve_dir) for s in cfg['seeds'] for t in cfg['targets']}
    count = {}
    for uk, u in units.items():
        for m, by in u.get('methods', {}).items():
            for L, r in by.items():
                c = count.setdefault(f'{m}_L{L}', dict(ok=0, ABSTAIN=0, prediction_unmixed=0, pending_units=0))
                if r['status'] != 'OK':
                    c['pending_units'] += 1
                else:
                    for cc in r['cells']:
                        c[cc['status']] += 1
    res = dict(config=cfg['name'], mode='predict', utc=datetime.datetime.utcnow().isoformat() + 'Z', curve_dir=str(curve_dir),
               sha256=dict(a4_twosize=sha256(__file__), config=sha256(cfg['_path'])),
               epred_available=sorted(f'emu{s}_L{L}' for (s, L), c in curves.items() if c is not None),
               a4curves_available=sorted(p.stem for p in curve_dir.glob('a4curve_emu*.npz') if not p.stem.endswith('.part')) if curve_dir.exists() else [],
               cell_status_counts=count, units=units)
    out_dir.mkdir(parents=True)
    write_json(out_dir / 'predictions.json', res)
    return res


# ------------------------------------------------------------------------------------------------ evaluation metrics (pure)

def cell_errors(cells, truth, L):
    """Per cell: resolved iff prediction status ok and truth mixed and same T; dm = exp(Yp - Yt) - 1 (tc.analyse)."""
    out = []
    for k, c in enumerate(cells):
        tr_ok = truth is not None and bool(truth['ok'][k]) and abs(float(truth['T'][k]) - c['T']) < 1e-6 * c['T']
        res = c['status'] == 'ok' and tr_ok and math.isfinite(c['Y_logm2'])
        out.append(dict(x=c['x'], status=c['status'], truth_ok=tr_ok, resolved=res,
                        dU=c['Y_U'] - float(truth['U'][k]) if res else None, dm=math.exp(c['Y_logm2'] - float(truth['M'][k])) - 1 if res else None))
    return out


def replica_floor(truth, xs_all, xs):
    """Mean |m2 replica/m2 truth - 1| over cells x in xs; None if any unmixed (same floor as fsslib.reanalysis.size_growth)."""
    v = []
    for k, x in enumerate(xs_all):
        if any(abs(x - y) < 1e-12 for y in xs):
            if not (truth['ok'][k] and truth['okr'][k]):
                return None
            v.append(abs(math.exp(truth['Mr'][k] - truth['M'][k]) - 1))
    return float(sum(v) / len(v)) if len(v) == len(xs) else None


def gate1(err, methods_vs, ref, targets, ratio_max, min_targets, max_abstain_frac):
    """err[(unit, target, method)] = list of cell dicts at the decision size. Common cells = resolved for both method and ref.
    Pooled: mean over units (with >=1 common cell) of the unit-mean |dm|; per target likewise over its units.
    ABSTAIN rate = method ABSTAIN cells / cells where ref resolved (truth mixed). Returns per method."""
    out = {}
    units = sorted({(u, t) for (u, t, m) in err})
    for m in methods_vs:
        per_unit = {}; n_abs = 0; n_ref = 0
        for u, t in units:
            a, b = err.get((u, t, m)), err.get((u, t, ref))
            if a is None or b is None:
                continue
            com = [(ca, cb) for ca, cb in zip(a, b) if ca['resolved'] and cb['resolved']]
            n_ref += sum(cb['resolved'] for cb in b); n_abs += sum(cb['resolved'] and ca['status'] == 'ABSTAIN' for ca, cb in zip(a, b))
            if com:
                per_unit[(u, t)] = (sum(abs(ca['dm']) for ca, _ in com) / len(com), sum(abs(cb['dm']) for _, cb in com) / len(com), len(com))
        mean = lambda xs: sum(xs) / len(xs) if xs else None
        pooled_m, pooled_r = mean([v[0] for v in per_unit.values()]), mean([v[1] for v in per_unit.values()])
        by_t = {}
        for t in targets:
            vs = [v for (u, tt), v in per_unit.items() if tt == t]
            mm, rr = mean([v[0] for v in vs]), mean([v[1] for v in vs])
            by_t[t] = dict(n_units=len(vs), method=mm, ref=rr, ratio=(mm / rr if mm is not None and rr else None))
        n_t_pass = sum(1 for v in by_t.values() if v['ratio'] is not None and v['ratio'] <= ratio_max)
        abstain_frac = n_abs / n_ref if n_ref else None
        ratio = pooled_m / pooled_r if pooled_m is not None and pooled_r else None
        passed = bool(ratio is not None and ratio <= ratio_max and n_t_pass >= min_targets and abstain_frac is not None and abstain_frac <= max_abstain_frac)
        out[m] = dict(n_units=len(per_unit), n_common_cells=sum(v[2] for v in per_unit.values()), pooled_method=pooled_m, pooled_ref=pooled_r,
                      pooled_ratio=ratio, by_target=by_t, n_targets_ratio_le=n_t_pass, abstain_frac=abstain_frac, n_abstain=n_abs, n_ref_resolved=n_ref,
                      passed=passed)
    return out


def growth_ratio(cells_a, cells_b, xs, floor_a, noise_k):
    """E(L) = mean |dm| over common x (all must be resolved); ratio E_b/E_a; noise_limited if E_a < noise_k * floor_a."""
    def E(cells):
        sel = [c for c in cells if any(abs(c['x'] - y) < 1e-12 for y in xs)]
        if len(sel) != len(xs) or not all(c['resolved'] for c in sel):
            return None
        return sum(abs(c['dm']) for c in sel) / len(sel)
    ea, eb = E(cells_a), E(cells_b)
    if ea is None or eb is None:
        return dict(E_a=ea, E_b=eb, ratio=None, noise_limited=None, usable=False)
    nl = None if floor_a is None else bool(ea < noise_k * floor_a)
    return dict(E_a=ea, E_b=eb, ratio=eb / ea if ea > 0 else None, noise_limited=nl, floor_a=floor_a, usable=bool(nl is False and ea > 0))


def gate2(gr, methods_vs, ref, targets, min_units, min_targets):
    """gr[(unit, target, method)] = growth_ratio dict. Per target: median of usable ratios; pass if both medians exist
    (>= min_units usable units each) and method median < ref median."""
    import statistics
    out = {}
    for m in methods_vs:
        by_t = {}
        for t in targets:
            def med(mm):
                v = [r['ratio'] for (u, tt, q), r in gr.items() if tt == t and q == mm and r['usable']]
                return (statistics.median(v) if len(v) >= min_units else None), len(v)
            (mm, nm), (rr, nr) = med(m), med(ref)
            by_t[t] = dict(method_median=mm, ref_median=rr, n_method=nm, n_ref=nr, smaller=bool(mm is not None and rr is not None and mm < rr))
        n = sum(v['smaller'] for v in by_t.values())
        out[m] = dict(by_target=by_t, n_targets_smaller=n, passed=n >= min_targets)
    return out


# ------------------------------------------------------------------------------------------------ evaluate (reads truth)

def truth_path(cfg, t, L):
    tcfg = cfg['_tc_cfg']
    return (cfg['_tc_data'] if t in tcfg['new_targets'] else isingemu.data_path(tcfg['main_data'])) / f'tlarge_{t}_L{L}.npz'


def load_truth(tc, cfg, t, L):
    p = truth_path(cfg, t, L)
    if not p.exists():
        return None
    z = np.load(p); C = tc.C; mx = cfg['_tc_cfg']['mixing']
    mixed = lambda r, e: (np.asarray(r) < mx['rhat_max']) & (np.asarray(e) >= mx['ess_min'])
    return dict(T=z['T'], U=C.cell_U(z['truth_m2c'], z['truth_m4c']), M=np.log(z['truth_m2c'].mean(-1)), ok=mixed(z['truth_rhat_m2'], z['truth_ess_m2']),
                Mr=np.log(z['replica_m2c'].mean(-1)), okr=mixed(z['replica_rhat_m2'], z['replica_ess_m2']))


def run_evaluate(cfg, pred_path, out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f'evaluate refuses an existing output dir: {out_dir}')
    install_guard('evaluate')
    return evaluate_body(cfg, json.loads(Path(pred_path).read_text()), out_dir, lambda t, L: load_truth(import_tc(cfg), cfg, t, L), str(pred_path))


def evaluate_body(cfg, P, out_dir, truth_fn, pred_name='(in memory)'):
    tcfg = cfg['_tc_cfg']; sizes = cfg['sizes']; G = cfg['gates']; Ld = G['decision_size']; La = G['growth_from']
    truth = {(t, L): truth_fn(t, L) for t in cfg['targets'] for L in sizes}
    err = {}; rows = []
    for uk, u in P['units'].items():
        if u['status'] != 'OK':
            continue
        t = u['target']
        for m, by in u['methods'].items():
            for L in sizes:
                r = by[str(L)]
                if r['status'] != 'OK' or truth[(t, L)] is None:
                    continue
                ce = cell_errors(r['cells'], truth[(t, L)], L); err[(uk, t, m, L)] = ce
                res = [c for c in ce if c['resolved']]
                rows.append(dict(unit=uk, target=t, method=m, L=L, n_cells=len(ce), n_resolved=len(res), n_abstain=sum(c['status'] == 'ABSTAIN' for c in ce),
                                 E_m=sum(abs(c['dm']) for c in res) / len(res) if res else None, E_U=sum(abs(c['dU']) for c in res) / len(res) if res else None, cells=ce))
    vs = [m for m in METHODS if m != G['reference']]
    g1 = gate1({(u, t, m): v for (u, t, m, L), v in err.items() if L == Ld}, vs, G['reference'], cfg['targets'], G['g1_ratio_max'], G['g1_min_targets'], G['g1_max_abstain_frac'])
    floors = {(t, L): (replica_floor(truth[(t, L)], tcfg['x_eval_large'] if L >= tcfg['large_from'] else tcfg['x_eval'], G['common_x']) if truth[(t, L)] is not None else None)
              for t in cfg['targets'] for L in sizes}
    gr = {}
    for (u, t, m, L), ce in err.items():
        if L == La and (u, t, m, Ld) in err:
            gr[(u, t, m)] = growth_ratio(ce, err[(u, t, m, Ld)], G['common_x'], floors[(t, La)], G['noise_k'])
    g2 = gate2(gr, vs, G['reference'], cfg['targets'], G['g2_min_units'], G['g2_min_targets'])
    prim = G['primary']
    pending_units = sorted(uk for uk, u in P['units'].items() if u['status'] != 'OK'
                           or any(u['methods'][m][str(L)]['status'] != 'OK' for m in (prim, G['reference']) for L in (La, Ld)))
    missing_truth = sorted(f'{t}_L{L}' for (t, L), v in truth.items() if v is None)
    verdict = dict(label='exploratory', primary=prim,
                   G_A4_1=('PENDING' if missing_truth or pending_units else ('PASS' if g1[prim]['passed'] else 'FAIL')),
                   G_A4_2=('PENDING' if missing_truth or pending_units else ('PASS' if g2[prim]['passed'] else 'FAIL')))
    res = dict(config=cfg['name'], mode='evaluate', utc=datetime.datetime.utcnow().isoformat() + 'Z', predictions=pred_name,
               predictions_sha256=P.get('sha256'), evaluate_code_sha256=sha256(__file__), missing_truth=missing_truth, pending_units=pending_units, verdict=verdict,
               gate1=g1, gate2=g2, growth_units={f'{u}|{m}': r for (u, t, m), r in gr.items()},
               floors={f'{t}_L{L}': v for (t, L), v in floors.items()}, rows=rows)
    out_dir.mkdir(parents=True)
    write_json(out_dir / 'evaluation.json', res)
    lines = [f'# Two-size evaluation ({res["utc"]})', '', f'verdict (exploratory): G-A4-1 {verdict["G_A4_1"]}, G-A4-2 {verdict["G_A4_2"]} (primary {prim}); missing truth: {missing_truth}', '',
             f'| method | L{Ld} pooled E_m | v2 (same cells) | ratio | targets ratio<=thr | abstain frac | G1 | targets growth smaller | G2 |', '|---|---|---|---|---|---|---|---|---|']
    f = lambda x: '-' if x is None else f'{x:.4g}'
    for m in vs:
        a, b = g1[m], g2[m]
        lines.append(f"| {m} | {f(a['pooled_method'])} | {f(a['pooled_ref'])} | {f(a['pooled_ratio'])} | {a['n_targets_ratio_le']} | {f(a['abstain_frac'])} | {a['passed']} | {b['n_targets_smaller']} | {b['passed']} |")
    (out_dir / 'EVALUATION.md').write_text('\n'.join(lines) + '\n')
    return res


# ------------------------------------------------------------------------------------------------ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('plan', 'run-curve', 'predict', 'evaluate'):
        p = sub.add_parser(name); p.add_argument('--config', default=str(DEFAULT_CFG))
        if name == 'run-curve':
            p.add_argument('--seed', type=int, required=True); p.add_argument('--device', required=True); p.add_argument('--out')
        if name == 'predict':
            p.add_argument('--out', required=True); p.add_argument('--curve-dir')
        if name == 'evaluate':
            p.add_argument('--evaluate', action='store_true'); p.add_argument('--predictions', required=True); p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(k, '1')
    if a.cmd == 'run-curve' and a.device != 'cpu':
        m = re.fullmatch(r'cuda:(\d+)', a.device)
        if not m:
            raise SystemExit('--device must be cpu or cuda:N')
        g = int(m.group(1)); cfg0 = json.loads(Path(a.config).read_text())
        if g in cfg0['gpu']['never']:
            raise SystemExit(f'GPU {g} is excluded by the configuration')
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'; os.environ['CUDA_VISIBLE_DEVICES'] = str(g)
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    install_guard('evaluate_pending' if a.cmd == 'evaluate' else a.cmd)
    cfg = load_cfg(a.config)
    if a.cmd == 'plan':
        for j in job_list(cfg):
            print(f"{j['job']:18s} done={j['done']}   {sys.executable} -B {__file__} {j['cmd']}")
    elif a.cmd == 'run-curve':
        if a.device != 'cpu':
            ex = (Path(a.out or cfg['_out']) / 'state' / 'gpu_exclude.txt')
            excl = parse_exclude(ex.read_text() if ex.exists() else None)
            if excl is None or int(a.device.split(':')[1]) in excl:
                raise SystemExit(f'{a.device} is excluded by {ex} (missing/empty/unparsable file = all excluded)')
        r = run_curve(cfg, a.seed, a.device, a.out)
        print(f"two-size curve emu{a.seed}: {r['wall_s']:.0f} s on {r['device']}; mixing {r['mixing']}")
    elif a.cmd == 'predict':
        r = run_predict(cfg, a.out, a.curve_dir)
        print(f"two-size predict: epred {r['epred_available']}; a4 curves {r['a4curves_available']}")
        for k, v in sorted(r['cell_status_counts'].items()):
            print(f'  {k:14s} {v}')
    else:
        if not a.evaluate:
            raise SystemExit('evaluate requires the explicit --evaluate flag')
        r = run_evaluate(cfg, a.predictions, a.out)
        print(f"two-size evaluate: verdict {r['verdict']}; missing truth {r['missing_truth']}")


if __name__ == '__main__':
    main()
