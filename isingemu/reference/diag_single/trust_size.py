"""Preregistered, constant-free "trust size" predictor for the calibration variants of the tc precision diagnostic.

For every unit (emulator seed, target), variant and size L it predicts an error bound per evaluation cell from
  (i)  the finite-size bias of the crossing estimates (Binder form, omega = 1 primary; 0.5 and 2 sensitivity only),
  (ii) their statistical SD (+-2 sigma, four corner combos),
  (iii) the prediction-curve noise (2 x chain-bootstrap SD of the curve at T_in),
all propagated by recomputing tc's calibration (T_in, amp) and reading the prediction curve exactly as tc's analysis does.
Then L_safe(tol) = largest L in {32,64,128} with every cell at every L' <= L inside tol.

Modes:  predict  (never reads held-out truth of the new targets; guarded)  |  evaluate (--evaluate, new out dir; reads truth).
Run:  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -B isingemu/reference/diag_single/trust_size.py predict --out DIR
      CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -B isingemu/reference/diag_single/trust_size.py evaluate --evaluate --predictions DIR/predictions.json --out NEWDIR
Names: tc = reference/diag_tc_precision/tc.py (the tc precision diagnostic); main = the calibration experiment
(reference/diag_calibration); b1..b4 = baseline predictors (statistical-only bound, constant, majority label, small-L amplification).
"""
import argparse, datetime, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np

import isingemu
isingemu.use('diag_single')
DEFAULT_CFG = isingemu.path('reference/diag_single/configs/trust_size.json')
FORBIDDEN = re.compile(r'^(raw_)?tlarge_J0(25|75)')
_STATE = {'evaluate': False}
LABEL_ORDER = {'below_32': 0, 32: 1, 64: 2, 128: 3}


# ------------------------------------------------------------------------------------------------ guarded I/O

class ForbiddenRead(PermissionError):
    pass


def guard(p):
    p = Path(p)
    if FORBIDDEN.match(p.name) and not _STATE['evaluate']:
        raise ForbiddenRead(f'predict mode refuses to read held-out truth: {p.name}')
    return p


def read_json(p):
    return json.loads(guard(p).read_text())


def load_npz(p):
    return np.load(guard(p))


def exists(p):
    return guard(p).exists()


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cfg_path(v):
    """Config path values: 'reference/...' is a file of the package, anything else lives below the data root."""
    return isingemu.path(v) if str(v).startswith('reference/') else isingemu.data_path(v)


def load_cfg(path=DEFAULT_CFG):
    cfg = json.loads(Path(path).read_text()); root = isingemu.data_root()
    cfg['_root'] = root; cfg['_tc_data'] = root / cfg['tc_data']; cfg['_tc_cfg'] = json.loads(cfg_path(cfg['tc_config']).read_text())
    return cfg


def import_tc(cfg):
    import tc  # noqa: E402  (also brings tc.C = calib, tc.MJ = jobs, tc.S = sim of lib/legacy_core)
    # the guard must cover tc's own readers too: tc reads files through Path/np.load, which we do not monkeypatch;
    # this module calls only tc helpers that read emulator curves (emu_dir/main_data paths), never truth_path.
    return tc


# ------------------------------------------------------------------------------------------------ Binder finite-size bias

def g_binder(L1, b, inv_nu, omega):
    """T*(L1, b L1) - Tc_inf = C * g:   g = L1^-(1/nu+omega) (1 - b^-omega) / (b^(1/nu) - 1)."""
    return L1 ** (-(inv_nu + omega)) * (1 - b ** (-omega)) / (b ** inv_nu - 1)


def solve_target_bias(tc_vals, pairs, inv_nu, omega):
    """Two crossings, two unknowns (Tc_inf, C): exact solve. Returns signed bias = C g per crossing."""
    (k1, (a1, b1)), (k2, (a2, b2)) = list(pairs.items())
    g1, g2 = g_binder(a1, b1 / a1, inv_nu, omega), g_binder(a2, b2 / a2, inv_nu, omega)
    C = (tc_vals[k1] - tc_vals[k2]) / (g1 - g2); Tinf = tc_vals[k1] - C * g1
    return dict(Tinf=float(Tinf), C=float(C), bias={k1: float(C * g1), k2: float(C * g2)}, g={k1: float(g1), k2: float(g2)})


def fit_emulator_bias(crossings_new, pairs, Tce, pair_of, inv_nu, omega):
    """Least squares (Tc_inf, C) on the crossings_new; bias of E128/E256 = C g(pair); Eext/Eold: value - Tc_inf."""
    g = np.array([g_binder(a, b / a, inv_nu, omega) for a, b in pairs]); A = np.stack([np.ones_like(g), g], 1)
    (Tinf, C), *_ = np.linalg.lstsq(A, np.asarray(crossings_new, float), rcond=None)
    bias = {k: float(C * g_binder(a, b / a, inv_nu, omega)) for k, (a, b) in pair_of.items()}
    for k in ('Eext', 'Eold'):
        if k in Tce:
            bias[k] = float(Tce[k] - Tinf)
    resid = (np.asarray(crossings_new) - A @ np.array([Tinf, C])).tolist()
    return dict(Tinf=float(Tinf), C=float(C), bias=bias, residuals=resid)


# ------------------------------------------------------------------------------------------------ calibration recomputation

class CalContext:
    """The ingredients of tc.job_cal for one (sim, target): emulator wide L0 curves and target fine L0 curves.
    tc.job_cal computes T_in/amp inline (no importable function), so `calib` reproduces its two lines with the same
    calib.Curve objects; equality with tc.job_cal is a unit test and is re-checked on the real cal files at predict time."""

    def __init__(self, tc, tcfg, data_dir, seed, target):
        C, MJ = tc.C, tc.MJ; L0 = tcfg['L0']; self.tc = tc
        ts = load_npz(Path(data_dir) / f'tsm_{target}.npz'); tm = read_json(Path(data_dir) / f'tsm_{target}.json'); Tf = ts['T_fine']
        cv = load_npz(Path(tc.emu_dir(tcfg, Path(data_dir), seed)) / f'curves_emu{seed}.npz'); Tw = cv['T_wide']
        self.wU = C.Curve(Tw, C.cell_U(cv[f'wide_L{L0}_m2c'], cv[f'wide_L{L0}_m4c'])); self.wM = C.Curve(Tw, np.log(cv[f'wide_L{L0}_m2c'].mean(-1)))
        self.tU = C.Curve(Tf, C.cell_U(ts[f'fine_L{L0}_m2c'], ts[f'fine_L{L0}_m4c'])); self.tM = C.Curve(Tf, np.log(ts[f'fine_L{L0}_m2c'].mean(-1)))
        self.Tref = tm['Tref']
        self.Tall = sorted(set(sum([MJ.eval_temps(tcfg, tm['Tref'], L) for L in tcfg['eval_sizes']], [])))
        self.eval_T = {L: MJ.eval_temps(tcfg, tm['Tref'], L) for L in tcfg['eval_sizes']}

    def calib(self, tcv, tce):
        T = np.array(self.Tall)
        tin = self.wU.inv(self.wU(tce) + self.tU(T) - self.tU(tcv))
        amp = float(np.exp(self.tM(tcv) - self.wM(tce)))
        return np.asarray(tin, float), amp

    def cell_index(self, L):
        return [int(np.argmin(abs(np.array(self.Tall) - tt))) for tt in self.eval_T[L]]


# ------------------------------------------------------------------------------------------------ prediction curve (as tc.analyse)

def load_pred_curve(tc, cfg, path, seed, L):
    C, S = tc.C, tc.S; z = load_npz(path); mx = cfg['_tc_cfg']['mixing']
    T = z['T']; m2, m4 = z['m2c'], z['m4c']
    U = C.cell_U(m2, m4); M = np.log(m2.mean(-1)); ok = (np.asarray(z['rhat_m2']) < mx['rhat_max']) & (np.asarray(z['ess_m2']) >= mx['ess_min'])
    rng = np.random.default_rng(S.stream_seed(cfg['_tc_cfg']['root_seed'], 'a1_curve_boot', int(seed), int(L)))
    bU, bM = [], []
    for _ in range(cfg['curve_bootstrap']):
        idx = np.stack([C.boot_idx(m2.shape[-1], 1, rng)[0] for _ in range(m2.shape[0])])
        a2, a4 = np.take_along_axis(m2, idx, -1), np.take_along_axis(m4, idx, -1)
        bU.append(C.cell_U(a2, a4)); bM.append(np.log(a2.mean(-1)))
    return dict(T=T, U=U, M=M, ok=ok, sdU=np.std(bU, 0), sdM=np.std(bM, 0), sd_source='chain bootstrap of the epred file (computed here)')


def read_curve(pc, tin, amp):
    """tc.analyse: np.interp at T_in, outside the grid -> unresolved; log m2 shifted by log(amp)."""
    Tg = pc['T']
    if not np.isfinite(tin) or tin < Tg[0] or tin > Tg[-1]:
        return math.nan, math.nan, 'outside_grid'
    j = int(np.searchsorted(Tg, tin)); j0, j1 = max(j - 1, 0), min(j, len(Tg) - 1)
    flag = None if (pc['ok'][j0] and pc['ok'][j1]) else 'prediction_unmixed'
    return float(np.interp(tin, Tg, pc['U'])), float(np.interp(tin, Tg, pc['M'])) + math.log(amp), flag


# ------------------------------------------------------------------------------------------------ bounds and L_safe

def cell_bound(Ynom, Ybias, Ycombos, noise):
    """e_hat = |Y_bias - Y_nom| + max_combo |Y_combo - Y_nom| + noise; nan anywhere -> inf (cannot be trusted)."""
    vals = [Ynom, Ybias] + list(Ycombos)
    if not all(np.isfinite(v) for v in vals):
        return math.inf, math.inf, math.inf
    b = abs(Ybias - Ynom); s = max(abs(y - Ynom) for y in Ycombos)
    return b + s + noise, b, s


def l_safe(bounds_by_L, tol, sizes):
    """bounds_by_L: {L: list of per-cell bounds or None (pending)}. Prefix rule: largest L with all cells at all L' <= L
    within tol; 'below_32' if the smallest fails; 'PENDING' if undetermined because a needed size is missing."""
    last = 'below_32'
    for L in sorted(sizes):
        b = bounds_by_L.get(L)
        if b is None:
            return 'PENDING'
        if not len(b) or not all(np.isfinite(x) and x <= tol for x in b):
            return last
        last = L
    return last


def m2_rel(e_log):
    return math.exp(e_log) - 1 if np.isfinite(e_log) else math.inf


# ------------------------------------------------------------------------------------------------ baselines

def baseline_constant(cfg):
    return cfg['constant_baseline_L']


def baseline_majority(labels):
    """b3: most frequent label of a (dev) label list; ties -> the smaller L (conservative). Pending/unresolved ignored."""
    lab = [l for l in labels if l in LABEL_ORDER]
    if not lab:
        return None
    cnt = {}
    for l in lab:
        cnt[l] = cnt.get(l, 0) + 1
    best = max(cnt.values())
    return min((l for l, c in cnt.items() if c == best), key=lambda l: LABEL_ORDER[l])


def baseline_small_L_amplification(e24, L, inv_nu, L24=24):
    """b4: e(L) = e24 (L/24)^(1/nu).  Requires emulator L = 24 rollouts (not available: curves_emu* hold L = 8, 16 wide)."""
    return e24 * (L / L24) ** inv_nu


NOTES = [
    'v1.1 (supersedes v1 before any new-target truth existed): bias shift applied toward Tc_inf, (t_c - bias_t, T_ce - bias_e) with bias = T* - Tc_inf; '
    'the v1 direction (+bias) is reported per cell as descriptive_bias_plus_v1_direction and is not scored; infinite bounds never count as covered; '
    'interval score averages finite bounds (n_infinite_bound reported); exploratory majority baseline is leave-one-target-out',
    '1/nu: target GP-FSS selected model (1/model.parameters.nu) used for both target and emulator sides',
    'sigma_e(Eold) proxy = e1a Eext sd_joint',
    'curve noise term: the epred files carry per-chain moments but no stored bootstrap SD; the SD is computed here by a stratified chain '
    'bootstrap (calib.boot_idx, B = curve_bootstrap, seed stream a1_curve_boot) and interpolated linearly at the nominal T_in',
    'tc.job_cal has no importable T_in/amp function (computed inline and written to file); CalContext.calib repeats its two lines with the '
    'same calib.Curve objects; equality with tc.job_cal is unit-tested and recompute_check records the max |dT_in|, |d amp| vs the real cal files',
    'cells whose T_in (nominal, bias-shifted or any +-2 sigma combo) falls outside the prediction grid get e_hat = inf (never trusted); '
    'prediction_unmixed cells are flagged but still bounded',
]

B4_STATUS = 'requires emulator L24 rollouts (curves_emu*.npz have wide L8/L16 and narrow L16-128 only; none generated)'


# ------------------------------------------------------------------------------------------------ predict

def unit_inputs(cfg, seed, target):
    root = cfg['_root']; d = cfg['_tc_data']
    cal_p = d / f'cal_emu{seed}_{target}.json'; ecal_p = d / f'ecal_emu{seed}.json'
    e1a_p = root / cfg['e1a_results'].format(seed=seed); e2_p = root / cfg['e2_fit'].format(target=target)
    miss = [str(p.name) for p in (cal_p, ecal_p, e1a_p, e2_p) if not exists(p)]
    if miss:
        return None, miss
    e2 = read_json(e2_p)
    return dict(cal=read_json(cal_p), ecal=read_json(ecal_p), e1a=read_json(e1a_p)['comparison'],
                inv_nu=1.0 / float(e2['model']['parameters']['nu']), e2_status=e2.get('status'), e2_selected=e2.get('selected_candidate')), []


def biases(cfg, inp, omega):
    cal, ecal = inp['cal'], inp['ecal']
    tb = solve_target_bias(cal['tc'], cfg['target_pairs'], inp['inv_nu'], omega)
    eb = fit_emulator_bias(ecal['crossings_new'], cfg['emulator_pairs'], ecal['Tce'], cfg['emulator_pair_of'], inp['inv_nu'], omega)
    return tb, eb


def sigmas(cfg, inp):
    st = dict(inp['cal']['tc_boot_sd']); e = inp['e1a']
    se = {k: float(e[k]['sd_joint']) for k in ('E128', 'E256', 'Eext')}; se['Eold'] = se['Eext']
    return st, se, dict(sigma_t='cal tc_boot_sd', sigma_e='e1a sd_joint', Eold='proxy: e1a Eext sd_joint')


def predict_unit(tc, cfg, seed, target, curves):
    """curves: {L: loaded prediction curve or None}."""
    inp, miss = unit_inputs(cfg, seed, target)
    if inp is None:
        return dict(status='PENDING', missing=miss)
    tcfg = cfg['_tc_cfg']; ctx = CalContext(tc, tcfg, cfg['_tc_data'], seed, target); cal = inp['cal']
    k = cfg['sigma_multiplier']; kn = cfg['noise_multiplier']; sizes = cfg['sizes']
    st, se, sig_note = sigmas(cfg, inp)
    omegas = [cfg['omega_primary']] + list(cfg['omega_sensitivity'])
    bias_by_omega = {str(w): biases(cfg, inp, w) for w in omegas}
    variants = [cfg['variants_scored']['primary'], cfg['variants_scored']['secondary']] + cfg['variants_descriptive']
    out = dict(status='OK', seed=seed, target=target, inv_nu=inp['inv_nu'], inv_nu_note=cfg['inv_nu_source'],
               e2_status=inp['e2_status'], e2_selected=inp['e2_selected'], sigma_t=st, sigma_e=se, sigma_note=sig_note,
               bias={w: dict(target=tb, emulator=eb) for w, (tb, eb) in bias_by_omega.items()}, Tref=ctx.Tref, variants={})
    for v in variants:
        d = cal['variants'][v]; tk, ek = d['tc_key'], d['Tce_key']; tcv, tce = cal['tc'][tk], cal['Tce'][ek]
        tin0, amp0 = ctx.calib(tcv, tce)
        check = dict(max_abs_dTin=float(np.nanmax(np.abs(tin0 - np.asarray(d['T_in'], float)))) if np.isfinite(tin0).any() else None,
                     abs_damp=abs(amp0 - d['amp']), Tall_equal=bool(np.allclose(ctx.Tall, cal['T'])))
        combos = [(sa, sb) for sa in (+1, -1) for sb in (+1, -1)]
        cal_combo = [ctx.calib(tcv + sa * k * st[tk], tce + sb * k * se[ek]) for sa, sb in combos]
        cal_bias = {w: ctx.calib(tcv - tb['bias'][tk], tce - eb['bias'][ek]) for w, (tb, eb) in bias_by_omega.items()}  # bias shift toward Tc_inf
        w0 = str(cfg['omega_primary']); tb0, eb0 = bias_by_omega[w0]
        cal_bias_minus = ctx.calib(tcv + tb0['bias'][tk], tce + eb0['bias'][ek])  # descriptive only: opposite direction (+bias), not scored
        vres = dict(tc_key=tk, Tce_key=ek, tc=tcv, Tce=tce, amp=amp0, recompute_check=check, sizes={})
        for L in sizes:
            pc = curves.get(L)
            if pc is None:
                vres['sizes'][str(L)] = dict(status='PENDING', reason=f'epred_emu{seed}_L{L} not finished'); continue
            ix = ctx.cell_index(L); xs = tcfg['x_eval_large'] if L >= tcfg['large_from'] else tcfg['x_eval']; cells = []
            for kk, (x, T) in enumerate(zip(xs, ctx.eval_T[L])):
                i = ix[kk]; t0 = float(tin0[i]); U0, M0, f0 = read_curve(pc, t0, amp0)
                Yc = [read_curve(pc, float(tn[i]), a) for tn, a in cal_combo]
                Yb = {w: read_curve(pc, float(tn[i]), a) for w, (tn, a) in cal_bias.items()}
                Ybm = read_curve(pc, float(cal_bias_minus[0][i]), cal_bias_minus[1])
                if np.isfinite(t0) and pc['T'][0] <= t0 <= pc['T'][-1]:
                    nU = kn * float(np.interp(t0, pc['T'], pc['sdU'])); nM = kn * float(np.interp(t0, pc['T'], pc['sdM']))
                else:
                    nU = nM = math.nan
                c = dict(x=x, T=float(T), T_in=t0, Y_U=U0, Y_logm2=M0, flag=f0, noise_U=nU, noise_logm2=nM, omega={})
                for w in Yb:
                    eU, bU, sU = cell_bound(U0, Yb[w][0], [y[0] for y in Yc], nU)
                    eM, bM, sM = cell_bound(M0, Yb[w][1], [y[1] for y in Yc], nM)
                    c['omega'][w] = dict(ehat_U=eU, ehat_logm2=eM, ehat_m2rel=m2_rel(eM), bias_U=bU, bias_logm2=bM)
                c['stat_U'] = c['omega'][w0]['ehat_U'] - c['omega'][w0]['bias_U'] if np.isfinite(c['omega'][w0]['ehat_U']) else math.inf
                c['stat_logm2'] = c['omega'][w0]['ehat_logm2'] - c['omega'][w0]['bias_logm2'] if np.isfinite(c['omega'][w0]['ehat_logm2']) else math.inf
                eU1, _, _ = cell_bound(U0, U0, [y[0] for y in Yc], nU); eM1, _, _ = cell_bound(M0, M0, [y[1] for y in Yc], nM)
                c['b1_stat_only'] = dict(ehat_U=eU1, ehat_logm2=eM1, ehat_m2rel=m2_rel(eM1))
                c['descriptive_bias_plus_v1_direction'] = dict(bias_U=abs(Ybm[0] - U0) if np.isfinite(Ybm[0]) else math.inf,
                                                   bias_logm2=abs(Ybm[1] - M0) if np.isfinite(Ybm[1]) else math.inf)
                cells.append(c)
            vres['sizes'][str(L)] = dict(status='OK', cells=cells)
        # L_safe for the predictor (each omega) and baseline b1
        def bl(getter):
            return {L: (None if vres['sizes'][str(L)]['status'] != 'OK' else [getter(c) for c in vres['sizes'][str(L)]['cells']]) for L in sizes}
        ls = {}
        for w in bias_by_omega:
            ls[w] = {**{f'm2_rel_{t}': l_safe(bl(lambda c: c['omega'][w]['ehat_m2rel']), t, sizes) for t in cfg['tolerances']['m2_rel']},
                     **{f'U4_{t}': l_safe(bl(lambda c: c['omega'][w]['ehat_U']), t, sizes) for t in cfg['tolerances']['U4']}}
        vres['L_safe'] = ls[w0]; vres['L_safe_sensitivity'] = {w: ls[w] for w in ls if w != w0}
        vres['L_safe_b1_stat_only'] = {**{f'm2_rel_{t}': l_safe(bl(lambda c: c['b1_stat_only']['ehat_m2rel']), t, sizes) for t in cfg['tolerances']['m2_rel']},
                                        **{f'U4_{t}': l_safe(bl(lambda c: c['b1_stat_only']['ehat_U']), t, sizes) for t in cfg['tolerances']['U4']}}
        vres['L_safe_b2_constant'] = baseline_constant(cfg)
        out['variants'][v] = vres
    return out


def run_predict(cfg, out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f'output dir exists: {out_dir}')
    tc = import_tc(cfg); d = cfg['_tc_data']; curves = {}; pending = []
    for s in cfg['seeds']:
        for L in cfg['sizes']:
            p = d / f'epred_emu{s}_L{L}.npz'
            curves[(s, L)] = load_pred_curve(tc, cfg, p, s, L) if (exists(p) and exists(d / f'epred_emu{s}_L{L}.json')) else None
    units = {}
    for s in cfg['seeds']:
        for t in cfg['targets']:
            r = predict_unit(tc, cfg, s, t, {L: curves[(s, L)] for L in cfg['sizes']})
            units[f'emu{s}_{t}'] = r
            if r['status'] != 'OK':
                pending.append(dict(unit=f'emu{s}_{t}', why=r['missing']))
            else:
                for v, vr in r['variants'].items():
                    for L, sr in vr['sizes'].items():
                        if sr['status'] != 'OK':
                            pending.append(dict(unit=f'emu{s}_{t}', variant=v, L=int(L), why=sr['reason']))
    res = dict(config=cfg['name'], mode='predict', utc=datetime.datetime.utcnow().isoformat() + 'Z',
               sha256=dict(a1_trust=sha256(__file__), config=sha256(cfg.get('_path', DEFAULT_CFG))),
               curves_available=sorted(f'emu{s}_L{L}' for (s, L), c in curves.items() if c is not None),
               b4=B4_STATUS, pending=pending, notes=NOTES, units=units)
    out_dir.mkdir(parents=True)
    (out_dir / 'predictions.json').write_text(json.dumps(res, indent=1, default=_js))
    return res


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------------------------------------ evaluation metrics (pure)

def cell_scores(bounds, errors, alpha):
    """bounds e_hat, actual |errors| (same quantity). Returns median log(e_hat/e), coverage (e <= e_hat), mean interval score
    of the interval Y +- e_hat (Gneiting-Raftery, level 1 - alpha): 2 e_hat + (2/alpha) max(0, e - e_hat)."""
    b = np.asarray(bounds, float); e = np.asarray(errors, float); m = np.isfinite(e)
    b, e = b[m], e[m]
    if not len(e):
        return dict(n=0)
    fin = np.isfinite(b) & (e > 0)
    lr = np.log(b[fin] / e[fin]) if fin.any() else np.array([])
    isc = 2 * b + (2 / alpha) * np.maximum(0, e - b)
    return dict(n=int(len(e)), median_log_ratio=float(np.median(lr)) if len(lr) else None, n_log_ratio=int(len(lr)),
                coverage=float(np.mean((e <= b) & np.isfinite(b))), interval_score=float(np.mean(isc[np.isfinite(isc)])) if np.isfinite(isc).any() else math.inf,
                n_infinite_bound=int(np.sum(~np.isfinite(b))))


def lsafe_scores(pred, actual):
    """pred/actual: label lists (aligned). Pairs with a non-ordinal label are dropped (reported)."""
    pr = [(p, a) for p, a in zip(pred, actual) if p in LABEL_ORDER and a in LABEL_ORDER]
    if not pr:
        return dict(n=0, dropped=len(pred))
    return dict(n=len(pr), dropped=len(pred) - len(pr), exact_match=float(np.mean([p == a for p, a in pr])),
                overconfident=float(np.mean([LABEL_ORDER[p] > LABEL_ORDER[a] for p, a in pr])),
                underconfident=float(np.mean([LABEL_ORDER[p] < LABEL_ORDER[a] for p, a in pr])))


def actual_l_safe(errs_by_L, tol, sizes):
    """Actual label by the same prefix rule; 'UNRESOLVED' if a cell that decides the label (sizes <= label and the first
    size above it) has no resolved actual error (nan)."""
    lab = l_safe({L: (None if v is None else [x if np.isfinite(x) else math.inf for x in v]) for L, v in errs_by_L.items()}, tol, sizes)
    if lab == 'PENDING':
        return lab
    k = 0 if lab == 'below_32' else sorted(sizes).index(lab) + 1
    deciding = sorted(sizes)[:k + 1]
    if any(errs_by_L.get(L) is not None and any(not np.isfinite(x) for x in errs_by_L[L]) for L in deciding):
        return 'UNRESOLVED'
    return lab


# ------------------------------------------------------------------------------------------------ evaluate (reads truth)

def truth_path(cfg, target, L):
    tcfg = cfg['_tc_cfg']
    base = cfg['_tc_data'] if target in tcfg['new_targets'] else isingemu.data_path(tcfg['main_data'])
    return base / f'tlarge_{target}_L{L}.npz'


def run_evaluate(cfg, pred_path, out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f'evaluate refuses an existing output dir: {out_dir}')
    _STATE['evaluate'] = True
    try:
        return _run_evaluate_body(cfg, pred_path, out_dir)
    finally:
        _STATE['evaluate'] = False


def _run_evaluate_body(cfg, pred_path, out_dir):
    out_dir = Path(out_dir)
    tc = import_tc(cfg); C = tc.C; P = json.loads(Path(pred_path).read_text()); mx = cfg['_tc_cfg']['mixing']; sizes = cfg['sizes']
    alpha = cfg['interval_score_alpha']; w0 = str(cfg['omega_primary']); truth = {}
    for t in cfg['targets']:
        for L in sizes:
            p = truth_path(cfg, t, L)
            if exists(p):
                z = load_npz(p)
                truth[(t, L)] = dict(T=z['T'], U=C.cell_U(z['truth_m2c'], z['truth_m4c']), M=np.log(z['truth_m2c'].mean(-1)),
                                     ok=(np.asarray(z['truth_rhat_m2']) < mx['rhat_max']) & (np.asarray(z['truth_ess_m2']) >= mx['ess_min']))
    rows = []   # per unit/variant: cells with predicted bounds and actual errors, labels
    for uk, u in P['units'].items():
        if u['status'] != 'OK':
            continue
        for v, vr in u['variants'].items():
            cells = []; act = {}
            for L in sizes:
                sr = vr['sizes'][str(L)]; tr = truth.get((u['target'], L))
                if sr['status'] != 'OK' or tr is None:
                    act[L] = None; continue
                errs = []
                for kk, c in enumerate(sr['cells']):
                    good = tr['ok'][kk] and c['flag'] is None and np.isfinite(c['Y_U']) and abs(float(tr['T'][kk]) - c['T']) < 1e-6
                    eU = abs(c['Y_U'] - float(tr['U'][kk])) if good else math.nan
                    eM = abs(c['Y_logm2'] - float(tr['M'][kk])) if good else math.nan
                    em = abs(math.exp(c['Y_logm2'] - float(tr['M'][kk])) - 1) if good else math.nan
                    cells.append(dict(L=L, x=c['x'], e_U=eU, e_logm2=eM, e_m2rel=em, ehat_U=c['omega'][w0]['ehat_U'], ehat_logm2=c['omega'][w0]['ehat_logm2'],
                                      b1_U=c['b1_stat_only']['ehat_U'], b1_logm2=c['b1_stat_only']['ehat_logm2']))
                    errs.append((eU, em))
                act[L] = errs
            def actual_label(idx, tol):
                return actual_l_safe({L: (None if act.get(L) is None else [e[idx] for e in act[L]]) for L in sizes}, tol, sizes)
            alab = {**{f'm2_rel_{t}': actual_label(1, t) for t in cfg['tolerances']['m2_rel']}, **{f'U4_{t}': actual_label(0, t) for t in cfg['tolerances']['U4']}}
            rows.append(dict(unit=uk, seed=u['seed'], target=u['target'], variant=v, cells=cells, actual_L_safe=alab,
                             pred_L_safe=vr['L_safe'], b1_L_safe=vr['L_safe_b1_stat_only'], b2_L_safe=vr['L_safe_b2_constant']))
    sets = dict(primary=cfg['primary_targets'], exploratory=cfg['exploratory_targets']); tols = list(rows[0]['actual_L_safe']) if rows else []
    dev_labels = {tk: [r['actual_L_safe'][tk] for r in rows if r['target'] in sets['exploratory'] and r['variant'] == cfg['variants_scored']['primary']] for tk in tols}
    scores = {}
    for sname, tg in sets.items():
        for role, v in cfg['variants_scored'].items():
            rr = [r for r in rows if r['target'] in tg and r['variant'] == v]; cs = [c for r in rr for c in r['cells']]
            sc = dict(variant=v, role=role, n_units=len(rr),
                      cells_U=cell_scores([c['ehat_U'] for c in cs], [c['e_U'] for c in cs], alpha),
                      cells_logm2=cell_scores([c['ehat_logm2'] for c in cs], [c['e_logm2'] for c in cs], alpha),
                      cells_b1_U=cell_scores([c['b1_U'] for c in cs], [c['e_U'] for c in cs], alpha),
                      cells_b1_logm2=cell_scores([c['b1_logm2'] for c in cs], [c['e_logm2'] for c in cs], alpha),
                      coverage_by_target={t: dict(U=cell_scores([c['ehat_U'] for r in rr if r['target'] == t for c in r['cells']], [c['e_U'] for r in rr if r['target'] == t for c in r['cells']], alpha).get('coverage'),
                                                  logm2=cell_scores([c['ehat_logm2'] for r in rr if r['target'] == t for c in r['cells']], [c['e_logm2'] for r in rr if r['target'] == t for c in r['cells']], alpha).get('coverage')) for t in tg},
                      L_safe={})
            for tk in tols:
                act = [r['actual_L_safe'][tk] for r in rr]
                if sname == 'exploratory':   # leave-one-target-out majority (out of sample)
                    majs = [baseline_majority([q['actual_L_safe'][tk] for q in rows if q['target'] in sets['exploratory'] and q['target'] != r['target'] and q['variant'] == cfg['variants_scored']['primary']]) for r in rr]
                    maj_sc = dict(label='leave-one-target-out', dev='exploratory set, other targets (v2)', **lsafe_scores(majs, act))
                else:
                    maj = baseline_majority(dev_labels[tk]); maj_sc = dict(label=maj, dev='exploratory set actual labels (v2)', **lsafe_scores([maj] * len(rr), act))
                sc['L_safe'][tk] = dict(A1=lsafe_scores([r['pred_L_safe'][tk] for r in rr], act), b1_stat_only=lsafe_scores([r['b1_L_safe'][tk] for r in rr], act),
                                        b2_constant=lsafe_scores([r['b2_L_safe'] for r in rr], act), b3_majority=maj_sc,
                                        b4=B4_STATUS)
            scores[f'{sname}_{v}'] = sc
    _STATE['evaluate'] = False
    res = dict(config=cfg['name'], mode='evaluate', utc=datetime.datetime.utcnow().isoformat() + 'Z', predictions=str(pred_path),
               predictions_code_sha256=P.get('sha256'), evaluate_code_sha256=sha256(__file__), truth_available=sorted(f'{t}_L{L}' for t, L in truth),
               scores=scores, rows=rows)
    out_dir.mkdir(parents=True)
    (out_dir / 'evaluation.json').write_text(json.dumps(res, indent=1, default=_js))
    return res


# ------------------------------------------------------------------------------------------------ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('predict'); p.add_argument('--out', required=True); p.add_argument('--config', default=str(DEFAULT_CFG))
    e = sub.add_parser('evaluate'); e.add_argument('--evaluate', action='store_true'); e.add_argument('--predictions', required=True)
    e.add_argument('--out', required=True); e.add_argument('--config', default=str(DEFAULT_CFG))
    a = ap.parse_args(argv); cfg = load_cfg(a.config); cfg['_path'] = a.config
    if a.cmd == 'predict':
        r = run_predict(cfg, a.out)
        print(f"trust size predict: {sum(u['status'] == 'OK' for u in r['units'].values())} units with inputs, curves {r['curves_available']}, pending items {len(r['pending'])}")
    else:
        if not a.evaluate:
            raise SystemExit('evaluate requires the explicit --evaluate flag')
        r = run_evaluate(cfg, a.predictions, a.out)
        print(f"trust size evaluate: truth {r['truth_available']}")


if __name__ == '__main__':
    main()
