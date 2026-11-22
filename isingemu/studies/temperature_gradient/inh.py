"""Temperature-gradient study: a large system with a spatial temperature gradient across Tc, predicted by kernels trained
only on homogeneous small systems (the matched-comparison contract).

Usage:  python inh.py <stage> --cfg cfg.json --out OUTDIR      stages: kernels | classical | lock | truth | score | all
(The first call writes OUTDIR/cfg_effective.json; later stages must use the identical config; the lock hashes it.)
Names: h2h / h2hlib = head-to-head (the matched-comparison script and its library); lea = local-equilibrium approximation.

GEOMETRY. Coarse lattice l x l (micro L = 2l), periodic in both directions. The temperature depends only on the coarse
column X (axis 2) and is piecewise constant per coarse column; the two micro columns 2X, 2X+1 share T(X), so the kernel's
per-coarse-site field and the micro per-site field describe the same system exactly.
  profile 'triangle': u = (X + 1/2)/l, T(X) = T_lo + (T_hi - T_lo)(1 - |2u - 1|). Periodic; cold strip around X = 0 / l-1,
                      hot strip around X = l/2, two mirror-symmetric interfaces. Unclamped profiles are folded over the
                      mirror pairs (X, l-1-X) -> half profile of l/2 columns, cold -> hot.
  optional clamp: coarse column 0 (micro columns 0, 1) held at +1. The clamp breaks the mirror symmetry, so clamped
                  profiles are NOT folded: the scored half profile is the wall side, columns 1 .. l/2 (wall
                  column excluded), cold (next to the wall) -> hot. Kernels apply the same clamp on the coarse lattice.
TRUTH DEFINITION - an explicit config choice cfg['truth_primary'] in {'site', 'bond'}; every mode listed in
cfg['truth_modes'] is simulated and every method is scored against each (sensitivity report).
  site: every spin attached to its own bath at T(x), P(s_i=+1) = sigmoid(2 beta_i h_i): a non-equilibrium steady state
        with heat flow - the standard local-bath model of a thermal gradient. RECOMMENDED primary: the task is a
        temperature gradient, and a homogeneous-trained kernel queried with the local temperature is a claim about the
        local dynamics, which is what site mode prescribes.
  bond: equilibrium Gibbs state with K_ij = J (beta_i + beta_j)/2 (an inhomogeneous coupling at fixed temperature). The
        natural home of local-equilibrium reasoning (LEA), hence reported as the sensitivity case. The exact 4x4
        stationary laws differ by ~9% in <m2>, comparable to the emulator errors, so
        conclusions must be shown to hold under both.

OBSERVABLES (per chain, time-averaged over nrec blocks after burn; all from the coarse field, identical estimator):
  a(X) = < sgn(M) m_col(X) >   aligned column magnetisation (M = whole-lattice magnetisation, sgn(0) := +1);
                               with a clamp the +1 wall breaks Z2 explicitly and a(X) = < m_col(X) > (no alignment)
  q(X) = < m_col(X)^2 >        column second moment
METRICS on the half profile h (cold -> hot), PRIMARY = model-free:
  E_a = RMS(h_pred - h_true), E_q likewise (kernels only)
  midpoint X50: first crossing of lo + 0.5 (hi - lo), with hi = h[0], lo = h[-1] of the SAME profile (linear interp.)
  width W1090 = X(10%) - X(90%) at levels lo + 0.1 / 0.9 (hi - lo);   dX50 = |X50_p - X50_t|, dW_rel = |W_p/W_t - 1|
  secondary: tanh fit h = A/2 (1 - tanh((x - X0)/W)) + c -> dX0_tanh, dW_tanh_rel (unstable for flat profiles; reported only)
  noise floors: metric between two disjoint stratified halves of the truth chains (half_split) and the
  converted floors for a rollout method (half/sqrt2) and a point prediction (half/2).
METHODS AND WHAT THEY SEE
  kernels    emu (the emulator, FieldEmu C4r5), m3 / m3c4 (parametric kernels): trained on the homogeneous contract only (or loaded from a matched-comparison
             run's saved nets). They receive the per-site temperature map and the clamp.
  lea_fair   local-equilibrium approximation a(X) = a_L(T(X)) from h2hlib.eqcurve.EqCurve: GP-FSS (fitted on the same
             contract, fss relative window cfg['gpfss_relative_window'], default .25 here) inside its support for size L,
             continuous ratio-matched continuation from the largest contract size outside. Fallback fraction
             reported.
  lea_xi     (an added classical baseline - not claimed to be stronger) lea_fair smoothed
             along X with a Gaussian of width xi(X), the
             gradient-limited correlation length: xi = min(xi0 |t|^-nu, xi0^(1/(1+nu)) |dt/dx|^(-nu/(1+nu))), t = T/Tc - 1,
             x in micro sites, Tc and nu from GP-FSS, xi0 fitted on the contract's disordered cells (second-moment
             correlation length of the coarse frames, xi < l/6). Same amplitude xi0 used on both sides of Tc (a stated
             simplification). Sigma is capped at l/4 coarse columns (6.0 at L48). Sees only the contract.
  lea_selected  (tier B: MORE information than the contract) the one of {lea_fair, lea_xi} with lower E_a on a SMALL
             inhomogeneous validation system (same T profile on L = max contract size, microscopic site-mode run with an
             independent RNG label), selected in the classical stage before the lock; selection recorded.
  lea_envelope  POST-HOC ORACLE envelope: per metric min(error of lea_fair, error of lea_xi) chosen with the target truth.
             Only a conservative 'beats both' comparison, never a classical method.
  oracle_lea_abs / oracle_lea_rms   (ORACLE LEA): same rule with MICROSCOPIC homogeneous truth of the
             same size L at every column temperature (<|m|> or sqrt(<m2>)). Generated in the truth stage, after the lock.
  truth      microscopic simulation of the inhomogeneous system, RNG label includes the LOCK.json digest.
LEA predicts only a(X) (no q(X)), and no clamp effect.
EMULATOR TEMPERATURE-CHANNEL PRIOR. Training data only contain spatially uniform temperatures, so the
first-layer temperature kernel is identified only through its sum (kernels.temperature_variant). Prespecified
variants: emu = 'centred' (first-layer pointwise temperature input; the network's overall temperature receptive field
is then Chebyshev radius 1, from the second 3x3 layer - each site does NOT see only its own temperature; PRIMARY), plus sensitivity entries with t_variant 'original',
'uniform' and seeded 'null' perturbations of fixed relative norm. All give identical homogeneous predictions/NLL. Claims
are limited to "transfer under a first-layer-pointwise temperature-input prior" (the nullspace is confined to the first
layer: deeper layers see only the hidden features, whose spatial response is identified by homogeneous data).
STATIONARITY: per-chain first/second-half profiles and initial-condition groups are stored;
stationarity.profile_diagnostics classifies truth and every method; truth 'nonstationary' -> geometry not comparable
(listed, extension required); method 'nonstationary' -> flagged.
UNCERTAINTY: paired deltas (classical - emu) with point-centred 95% intervals (point +- 1.96
bootstrap SD; the percentile interval is kept as ci95_percentile) for every metric; rank stability = share
of bootstrap replicates in which each method has the lowest E_a; the PRIMARY comparison is prespecified in cfg['primary'].
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import curve_fit

import isingemu  # noqa: E402

HERE = Path(__file__).resolve().parent
isingemu.use('temperature_gradient')
from h2hlib import fssw, lock  # noqa: E402
from h2hlib.contract import Contract  # noqa: E402
from h2hlib.eqcurve import EqCurve  # noqa: E402
from h2hlib.rollout import eq_curve, kernel_init_eq, kernel_run, micro_run  # noqa: E402
from h2hlib.kernels import temperature_variant  # noqa: E402
from h2hlib.score import paired_ci, strat_halves, strat_resample  # noqa: E402
from h2hlib.stationarity import profile_diagnostics  # noqa: E402
from h2hlib.sim import DEV, Micro, coarse, gen  # noqa: E402
import h2h  # noqa: E402  (build_kernel / load_trained / effective_cfg / gpfss_input / shared_code)



# ------------------------------------------------------------------------------------------------ geometry

def column_T(geo):
    l = geo['L'] // 2; u = (np.arange(l) + .5) / l
    if geo.get('profile', 'triangle') != 'triangle':
        raise ValueError('only the triangle profile is implemented')
    return geo['T_lo'] + (geo['T_hi'] - geo['T_lo']) * (1 - np.abs(2 * u - 1))


def fields(geo, B):
    """(coarse field [B, l, l] on DEV, micro map [L, L] numpy, coarse clamp, micro clamp)."""
    Tc_ = column_T(geo); l = len(Tc_); L = 2 * l
    tc = torch.as_tensor(np.broadcast_to(Tc_[None, None, :], (B, l, l)).copy(), dtype=torch.float32, device=DEV)
    tm = np.broadcast_to(np.repeat(Tc_, 2)[None, :], (L, L)).astype(np.float32).copy()
    cc = cm = None
    if geo.get('clamp'):
        mc = torch.zeros(l, l, dtype=torch.bool, device=DEV); mc[:, 0] = True; cc = (mc, 1.)
        mm = np.zeros((L, L), bool); mm[:, :2] = True; cm = (mm, 1.)
    return tc, tm, cc, cm


def fold(p):
    """Average a profile over the mirror pair (X, l-1-X); returns the half profile X = 0..l/2-1 (cold -> hot)."""
    p = np.asarray(p); return .5 * (p[..., :p.shape[-1] // 2] + p[..., ::-1][..., :p.shape[-1] // 2])


def half(p, geo):
    """Scored half profile: folded (unclamped) or the wall side columns 1..l/2 (clamped; no folding)."""
    p = np.asarray(p)
    if geo.get('clamp'):
        return p[..., 1:p.shape[-1] // 2 + 1]
    return fold(p)


class ProfAcc:
    """Per-chain time averages of a, q, m2 and the same for the first and second half of the record."""

    def __init__(s, B, l, burn, align=True, nrec=None):
        s.align = align; z = lambda: torch.zeros(B, l, device=DEV)
        s.a, s.q, s.a1, s.q1 = z(), z(), z(), z(); s.m2 = torch.zeros(B, device=DEV)
        s.burn, s.n, s.n1, s.nrec = burn, 0, 0, nrec

    def __call__(s, k, y):
        if k < s.burn:
            return
        col = y.mean(1); M = y.mean((1, 2)); sg = torch.where(M >= 0, 1., -1.) if s.align else torch.ones_like(M)
        a = sg[:, None] * col; q = col ** 2
        s.a += a; s.q += q; s.m2 += M ** 2; s.n += 1
        if s.nrec is not None and k < s.burn + s.nrec // 2:
            s.a1 += a; s.q1 += q; s.n1 += 1

    def out(s):
        f = lambda x: (x / s.n).cpu().numpy(); o = dict(a=f(s.a), q=f(s.q), m2=f(s.m2))
        if s.n1 and s.n > s.n1:
            o.update(a_h1=(s.a1 / s.n1).cpu().numpy(), q_h1=(s.q1 / s.n1).cpu().numpy(),
                     a_h2=((s.a - s.a1) / (s.n - s.n1)).cpu().numpy(), q_h2=((s.q - s.q1) / (s.n - s.n1)).cpu().numpy())
        return o


@torch.no_grad()
def profile_run(kind, kernel, geo, chains, burn, nrec, tag, mode='site', J2=0.):
    l = geo['L'] // 2; tc, tm, cc, cm = fields(geo, chains); g = gen('inhomog', tag, geo['name'], mode)
    acc = ProfAcc(chains, l, burn, align=not geo.get('clamp'), nrec=nrec)
    if kind == 'truth':
        sm = Micro(geo['L'], tm, g, J2=J2, mode=mode, clamp=cm); x = sm.init(chains)
        micro_run(sm, x, burn + nrec, None, lambda k, x: acc(k, coarse(x)))
    else:
        y = kernel_init_eq(chains, l, g)
        if cc is not None:
            y = torch.where(cc[0][None], torch.ones_like(y), y)
        kernel_run(kernel, y, burn + nrec, lambda k: tc, g, acc, clamp=cc)
    return acc.out()


# ------------------------------------------------------------------------------------------------ interface metrics

def _first_cross(h, level):
    """First x (linear interpolation) where the cold->hot profile h falls through `level`; NaN if never."""
    h = np.asarray(h, float)
    for i in range(len(h) - 1):
        if h[i] >= level > h[i + 1]:
            return i + (h[i] - level) / (h[i] - h[i + 1])
    return np.nan


def interface_free(h):
    """Model-free midpoint X50 and 10-90% width (in coarse columns) of a cold->hot half profile (levels from its ends)."""
    hi, lo = float(h[0]), float(h[-1]); d = hi - lo
    if not d > 0:
        return dict(X50=np.nan, W1090=np.nan)
    x90, x50, x10 = (_first_cross(h, lo + f * d) for f in (.9, .5, .1))
    return dict(X50=x50, W1090=x10 - x90)


def tanh_prof(x, A, x0, w, c):
    return A / 2 * (1 - np.tanh((x - x0) / w)) + c


def fit_interface(a_half):
    """SECONDARY: tanh fit of the half profile (cold side first). dict(X0, W, A, c) or NaNs if the fit fails."""
    x = np.arange(len(a_half), dtype=float); a = np.asarray(a_half, float)
    try:
        p, _ = curve_fit(tanh_prof, x, a, p0=[max(a[0] - a[-1], .1), len(a) / 2, 2., a[-1]],
                         bounds=([0, -len(a), .05, -1], [2, 2 * len(a), 10 * len(a), 1]), maxfev=5000)
        return dict(A=float(p[0]), X0=float(p[1]), W=float(p[2]), c=float(p[3]))
    except (RuntimeError, ValueError):
        return dict(A=np.nan, X0=np.nan, W=np.nan, c=np.nan)


def prof_errors(hp, ht, qp=None, qt=None):
    """All metrics between a predicted and a true half profile (already folded / wall side)."""
    e = dict(E_a=float(np.sqrt(np.mean((hp - ht) ** 2))))
    if qp is not None:
        e['E_q'] = float(np.sqrt(np.mean((qp - qt) ** 2)))
    fp, ft = interface_free(hp), interface_free(ht)
    e.update(dX50=abs(fp['X50'] - ft['X50']), dW1090_rel=abs(fp['W1090'] / ft['W1090'] - 1), X50=fp['X50'], W1090=fp['W1090'])
    tp, tt = fit_interface(hp), fit_interface(ht)
    e.update(dX0_tanh=abs(tp['X0'] - tt['X0']), dW_tanh_rel=abs(tp['W'] / tt['W'] - 1))
    return e


# ------------------------------------------------------------------------------------------------ classical baselines

def lea_fair(eqc, geo):
    """a_LEA(X) = eqc.a(T(X)); fallback mask = columns outside the GP-FSS support."""
    TX = column_T(geo)
    return np.array([eqc.a(t) for t in TX]), np.array([eqc.fallback(t) for t in TX])


def xi_second_moment(frames, chains, grid, every=5):
    """Second-moment correlation length (micro units) per temperature from coarse frames [nf, B, l, l] (int8 2y+2):
    xi = sqrt(S(0)/S(k1) - 1) / (2 sin(k1/2)) on the coarse lattice (k1 = 2 pi / l), times 2 (coarse spacing)."""
    y = ((frames[::every].float() - 2) / 2).numpy(); l = y.shape[-1]; k1 = 2 * math.pi / l; out = []
    F = np.fft.fft2(y, axes=(-2, -1)); S = (np.abs(F) ** 2) / (l * l)
    for i in range(len(grid)):
        s = S[:, i * chains:(i + 1) * chains]; s0 = s[..., 0, 0].mean(); s1 = .5 * (s[..., 0, 1].mean() + s[..., 1, 0].mean())
        out.append(2 * math.sqrt(max(s0 / s1 - 1, 0)) / (2 * math.sin(k1 / 2)))
    return np.array(out)


def fit_xi0(C, Tc, nu):
    """xi0 from xi = xi0 t^-nu on disordered contract cells (T > 1.05 Tc, xi_coarse < l/6) of the largest size."""
    L = max(C.sizes); rows = []
    for tag in ('wide', 'fine'):
        d = C.load(f'eq_{tag}_L{L}'); xi = xi_second_moment(d['frames'], d['chains'], d['grid'])
        for T, x in zip(d['grid'], xi):
            if T > 1.05 * Tc and 0 < x < L / 2 / 6 * 2:
                rows.append((T, x))
    if len(rows) < 3:
        raise RuntimeError(f'too few disordered cells to fit xi0: {rows}')
    R = np.array(rows); t = R[:, 0] / Tc - 1
    lx0 = float(np.mean(np.log(R[:, 1]) + nu * np.log(t)))
    return math.exp(lx0), dict(cells=R.tolist(), L=L)


def lea_xi(a_lea, geo, Tc, nu, xi0):
    """Gaussian smoothing of a_lea along X (periodic) with the gradient-limited correlation length (module docstring)."""
    TX = column_T(geo); l = len(TX); t = TX / Tc - 1
    dtdx = np.abs(np.gradient(TX)) / Tc / 2                     # per micro site (2 micro sites per coarse column)
    with np.errstate(divide='ignore'):
        xi_b = xi0 * np.abs(t) ** (-nu)
        xi_g = xi0 ** (1 / (1 + nu)) * np.maximum(dtdx, 1e-12) ** (-nu / (1 + nu))
    sig = np.minimum(np.minimum(xi_b, xi_g), l / 4 * 2) / 2      # coarse columns, capped at l/4
    X = np.arange(l); out = np.empty(l)
    for i in range(l):
        d = (X - i + l / 2) % l - l / 2; w = np.exp(-.5 * (d / max(sig[i], 1e-6)) ** 2); out[i] = np.sum(w * a_lea) / w.sum()
    return out, sig


def oracle_lea(hom, TX):
    """hom: eq_curve truth dict on the distinct column temperatures Th (sorted). Returns (a_abs, a_rms) per column."""
    Th = np.asarray(hom['Ts']); ia = np.array([int(np.argmin(np.abs(Th - t))) for t in TX])
    return hom['mabs'].mean(1)[ia], np.sqrt(hom['m2'].mean(1)[ia])


# ------------------------------------------------------------------------------------------------ stages

def load_kernels_cfg(kcfg, C, pred, base):
    """Kernels for the gradient and protocol studies: an entry with 'net' loads a state dict saved by a matched-comparison
    run (h2h.py kernels stage; give the same type/variant/ar as that run's method cfg); otherwise the kernel is trained here
    on the contract with h2h.build_kernel (net saved in pred). Relative paths are relative to `base`; '${DATA}' is the
    data root."""
    lock.check_method_names(kcfg); out = {}
    for name, mc in kcfg.items():
        if 'net' in mc:   # provenance verified against THIS contract; mismatch raises
            k, prov = h2h.load_trained(mc, resolve_from(base, mc['net']), C); info = dict(type=mc['type'], **prov)
        else:
            k, info = h2h.build_kernel(name, mc, C, pred)
        if mc.get('t_variant'):
            if mc['type'] != 'p2':
                raise ValueError('t_variant applies to p2 emulators only')
            k = temperature_variant(k, mc['t_variant'], mc.get('variant_seed', 0), mc.get('variant_eps', .5))
            info['t_variant'] = k.t_variant
        out[name] = (k, info)
    return out


def task_lock(cfg, out, cfg_path, task_file, contract_dir, base, ledger, expected=()):
    """Task lock: shared code (h2hlib, h2h.py, fss.py, fits.py, coarse_emulator.py), the task script, contract.json and
    every loaded external net are locked as code."""
    code = h2h.shared_code() + [str(task_file), str(Path(__file__).resolve()), str(Path(contract_dir) / 'contract.json')]
    for mc in cfg['kernels'].values():
        if 'net' in mc:
            p = resolve_from(base, mc['net']); code.append(str(p))
            m = p.with_name(p.stem + '.manifest.json')
            if m.exists():
                code.append(str(m))
    d, rec = lock.create(out / 'LOCK.json', out, ['pred/**'], sorted(set(code)), cfg_path, ['truth/**'],
                         note=cfg.get('lock_note', ''), task_ledger=ledger, artifact_dirs=[contract_dir], required=expected)
    print('LOCKED', rec['created_utc'], d, len(rec['predictions']), 'files', flush=True)


def truth_tag_checked(out, lock_digest=None):
    """Truth tag + preflight (all lock items incl. contract artifact changes must be clean BEFORE truth starts).
    With lock_digest (hex) the preflight is skipped and the given digest is used in the RNG label and lock_sha, so a
    truth stream can be reproduced from the released LOCK.json digest without the original artifacts."""
    if lock_digest:
        return f'truth|{lock_digest[:16]}', lock_digest
    tag, d = h2h.truth_tag(out); lock.preflight(out / 'LOCK.json', out)
    return tag, d


def expected_predictions(cfg):
    r = ['pred/classical_info.json', 'pred/gpfss.json', 'pred/lea_selection.json']
    for g in cfg['geometries']:
        r += [f"pred/lea_fair_{g['name']}.npz", f"pred/lea_xi_{g['name']}.npz", f"pred/lea_selected_{g['name']}.npz"]
        r += [f"pred/{n}_{g['name']}.npz" for n in cfg['kernels']]
    r += [f'pred/{n}_info.json' for n in cfg['kernels']]
    return r


def expected_truth(cfg):
    r = []
    for g in cfg['geometries']:
        r += [f"truth/truth_{m}_{g['name']}.npz" for m in cfg['truth_modes']] + [f"truth/hom_{g['name']}.npz"]
    return r


def stage_kernels(cfg, out, only=None):
    C = Contract(resolve(cfg['contract'])); pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True); ev = cfg['eval']
    kc = {n: m for n, m in cfg['kernels'].items() if not only or n in only}
    for name, (k, info) in load_kernels_cfg(kc, C, pred, HERE).items():
        for geo in cfg['geometries']:
            t0 = time.time(); r = profile_run('emu', k, geo, ev['chains'], ev['burn'], ev['nrec'], name)
            np.savez(pred / f"{name}_{geo['name']}.npz", **r); info[f"roll_s_{geo['name']}"] = time.time() - t0
        (pred / f'{name}_info.json').write_text(json.dumps(info, indent=1)); print(name, info, flush=True)


def stage_classical(cfg, out):
    """GP-FSS on the contract (dense scan over the geometries' temperature range, target sizes and the small validation
    size), EqCurve LEA, xi-LEA, and the tier-B small-system selection between them."""
    C = Contract(resolve(cfg['contract'])); pred = out / 'pred'; pred.mkdir(parents=True, exist_ok=True); t0 = time.time()
    win = cfg.get('gpfss_relative_window', .25); Lv = max(C.sizes)
    tsm, gate = h2h.gpfss_input(C, pred / 'gpfss_input' / 'tsm_inhomog.npz', win)
    sizes = sorted({g['L'] for g in cfg['geometries']} | {Lv})
    lo = min(g['T_lo'] for g in cfg['geometries']) - .02; hi = max(g['T_hi'] for g in cfg['geometries']) + .02
    Ls, Ts, _ = fssw.scan_pairs(sizes, lo, hi, cfg.get('gpfss_scan_points', 161))
    res = fssw.run_gpfss(tsm, Ls, Ts, pred / 'gpfss.json', method=cfg.get('gpfss_method', 'all'), max_size=max(sizes), relative_window=win)
    tab = fssw.table(res); par = res['model']['parameters']
    xi0, xinfo = fit_xi0(C, par['Tc'], par['nu']); info = dict(gpfss_parameters=par, relative_window=win, **gate, xi0=xi0, xi_fit=xinfo)
    sel = dict(rule='tier B: lower E_a of {lea_fair, lea_xi} on the same T profile at L = max contract size, microscopic '
                    f"{cfg['truth_primary']}-mode run with RNG label 'lea_validation'", geometries={})
    J2 = C.cfg['J2']; vb = cfg.get('validation', dict(chains=36, burn=1000, nrec=2000))
    for geo in cfg['geometries']:
        eqc = EqCurve(C, tab, geo['L']); a, fb = lea_fair(eqc, geo)
        ax, sig = lea_xi(a, geo, par['Tc'], par['nu'], xi0)
        np.savez(pred / f"lea_fair_{geo['name']}.npz", a=a, fallback=fb)
        np.savez(pred / f"lea_xi_{geo['name']}.npz", a=ax, sigma_coarse=sig)
        info[f"support_{geo['name']}"] = [eqc.T_lo, eqc.T_hi]; info[f"fallback_fraction_{geo['name']}"] = float(fb.mean())
        info[f"sigma_range_{geo['name']}"] = [float(sig.min()), float(sig.max()), (geo['L'] / 2) / 4]
        gv = dict(geo, L=Lv, name=geo['name'] + '_val'); ev_ = EqCurve(C, tab, Lv); av, _ = lea_fair(ev_, gv)
        axv, _ = lea_xi(av, gv, par['Tc'], par['nu'], xi0)
        tv = profile_run('truth', None, gv, vb['chains'], vb['burn'], vb['nrec'], 'lea_validation', mode=cfg['truth_primary'], J2=J2)
        ht = half(tv['a'].mean(0), gv); ef, ex = float(np.sqrt(np.mean((half(av, gv) - ht) ** 2))), float(np.sqrt(np.mean((half(axv, gv) - ht) ** 2)))
        choice = 'lea_fair' if ef <= ex else 'lea_xi'
        sel['geometries'][geo['name']] = dict(L_validation=Lv, E_a_lea_fair=ef, E_a_lea_xi=ex, chosen=choice)
        np.savez(pred / f"lea_selected_{geo['name']}.npz", a=a if choice == 'lea_fair' else ax)
    (pred / 'lea_selection.json').write_text(json.dumps(sel, indent=1))
    info['seconds'] = time.time() - t0
    (pred / 'classical_info.json').write_text(json.dumps(info, indent=1)); print('classical ok', json.dumps(info)[:600], flush=True)


def stage_truth(cfg, out, lock_digest=None):
    tag, d = truth_tag_checked(out, lock_digest)
    tr = out / 'truth'; tr.mkdir(exist_ok=True); ev = cfg['eval']; tm = {}
    J2 = Contract(resolve(cfg['contract']), verify=False).cfg['J2']   # the target system is the contract's system
    modes = cfg['truth_modes']
    if cfg['truth_primary'] not in modes:
        raise ValueError('truth_primary must be one of truth_modes')
    for geo in cfg['geometries']:
        for mode in modes:
            t0 = time.time(); r = profile_run('truth', None, geo, ev['chains'], ev['burn'], ev['nrec'], tag, mode=mode, J2=J2)
            np.savez(tr / f"truth_{mode}_{geo['name']}.npz", lock_sha=d, **r); tm[f"{mode}_{geo['name']}"] = time.time() - t0
        Th = sorted(set(np.round(column_T(geo), 7)))
        t0 = time.time(); h = eq_curve('truth', None, geo['L'], Th, ev['hom_chains'], ev['burn'], ev['nrec'], 'hom|' + tag + geo['name'], J2=J2)
        np.savez(tr / f"hom_{geo['name']}.npz", Ts=np.asarray(Th), lock_sha=d, **h); tm[f"hom_{geo['name']}"] = time.time() - t0
    (out / 'truth_timing.json').write_text(json.dumps(tm, indent=1))
    ms = lock.write_truth_manifest(out, expected_truth(cfg), d, digest_source='override' if lock_digest else 'lock'); print('truth ok', tag, 'manifest', ms[:16], tm, flush=True)


METRICS = ('E_a', 'E_q', 'dX50', 'dW1090_rel', 'dX0_tanh', 'dW_tanh_rel')
CLASSICAL = ('lea_fair', 'lea_xi', 'lea_selected')


def score_geometry(geo, truth, kern, pts, hom, nb, rs, ref='emu'):
    """Errors of every method vs one truth mode; stratified bootstrap; paired deltas (method - ref) with CIs; rank
    stability; post-hoc envelope; per-method noise floors."""
    TX = column_T(geo); H = lambda p: half(p, geo); C_ = truth['a'].shape[0]

    def errs(ti, ki, hi):
        ht, qt = H(truth['a'][ti].mean(0)), H(truth['q'][ti].mean(0))
        r = {n: prof_errors(H(k['a'][ki[n]].mean(0)), ht, H(k['q'][ki[n]].mean(0)), qt) for n, k in kern.items()}
        r.update({n: prof_errors(H(a), ht) for n, a in pts.items()})
        oa, orr = oracle_lea(dict(Ts=hom['Ts'], mabs=hom['mabs'][:, hi], m2=hom['m2'][:, hi]), TX)
        r['oracle_lea_abs'] = prof_errors(H(oa), ht); r['oracle_lea_rms'] = prof_errors(H(orr), ht)
        r['lea_envelope'] = {k: np.nanmin([r['lea_fair'][k], r['lea_xi'][k]]) for k in METRICS if k in r['lea_fair']}   # POST-HOC ORACLE
        return r
    ar = lambda n: np.arange(n)
    point = errs(ar(C_), {n: ar(k['a'].shape[0]) for n, k in kern.items()}, ar(hom['m2'].shape[1]))
    boots = [errs(strat_resample(rs, C_), {n: strat_resample(rs, k['a'].shape[0]) for n, k in kern.items()},
                  strat_resample(rs, hom['m2'].shape[1])) for _ in range(nb)]
    summ = {}
    for m, r in point.items():
        summ[m] = {}
        for k in METRICS:
            if k not in r:
                continue
            bs = np.array([b[m][k] for b in boots], float); fin = np.isfinite(bs)
            summ[m][k] = dict(point=_f(r[k]), se=_f(bs[fin].std(ddof=1)) if fin.sum() > 1 else None,
                              ci95=[_f(x) for x in np.percentile(bs[fin], [2.5, 97.5])] if fin.sum() > 1 else None, nan_rate=float(1 - fin.mean()))
    deltas = {}
    if ref in point:
        for m in point:
            if m == ref:
                continue
            deltas[m] = {}
            for k in METRICS:
                if k not in point[m] or k not in point[ref]:
                    continue
                d = np.array([b[m][k] - b[ref][k] for b in boots], float); fin = np.isfinite(d)
                pt_ = point[m][k] - point[ref][k]; lo, hi, sd = paired_ci(pt_, d)      # point-centred
                deltas[m][k] = dict(delta=_f(pt_), ci95=[lo, hi] if lo is not None else None, sd=sd,
                                    ci95_percentile=[_f(x) for x in np.percentile(d[fin], [2.5, 97.5])] if fin.sum() > 1 else None,
                                    share_method_better=float(np.mean(d[fin] < 0)) if fin.any() else None)
    paired_vs_classical = {}   # classical - method, PAIRED on the same truth resample, for every (classical, method)
    for c_ in CLASSICAL:
        if c_ not in point:
            continue
        paired_vs_classical[c_] = {}
        for m in kern:
            d = np.array([b[c_]['E_a'] - b[m]['E_a'] for b in boots], float); pt_ = point[c_]['E_a'] - point[m]['E_a']
            lo, hi, sd = paired_ci(pt_, d); paired_vs_classical[c_][m] = dict(delta=_f(pt_), ci95=[lo, hi] if lo is not None else None, sd=sd)
    names = [m for m in point if m != 'lea_envelope']
    first = [min(names, key=lambda m: b[m]['E_a'] if np.isfinite(b[m]['E_a']) else np.inf) for b in boots]
    rank_stability = {m: first.count(m) / len(first) for m in names}
    fl = []
    for _ in range(100):
        a, b = strat_halves(rs, C_)
        e = prof_errors(H(truth['a'][a].mean(0)), H(truth['a'][b].mean(0)), H(truth['q'][a].mean(0)), H(truth['q'][b].mean(0)))
        fl.append([e[k] for k in ('E_a', 'E_q', 'dX50', 'dW1090_rel')])
    fl = np.nanmean(np.array(fl, float), 0)
    floor = {k: dict(half_split=_f(v), rollout=_f(v / math.sqrt(2)), point=_f(v / 2)) for k, v in zip(('E_a', 'E_q', 'dX50', 'dW1090_rel'), fl)}
    return summ, floor, deltas, rank_stability, paired_vs_classical


def stage_score(cfg, out, nb=None, check_code=True):
    v = lock.verify(out / 'LOCK.json', out, check_code=check_code); tmf = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tmf['ok']:
        raise RuntimeError(f'integrity failed: lock {json.dumps(v)[:800]} truth manifest {tmf}')
    P = lock.Locked(out / 'LOCK.json', out); tr = out / 'truth'; nb = nb or cfg.get('nboot', 200); ref = cfg.get('score_ref', 'emu')
    rs = np.random.RandomState(20261016); stc = cfg.get('stationarity')
    infos = {n: P.json(f'pred/{n}_info.json') for n in cfg['kernels']}
    res = dict(lock=v, truth_manifest=tmf, truth_primary=cfg['truth_primary'], primary=cfg.get('primary'), ref=ref, geometries={},
               lea_selection=P.json('pred/lea_selection.json'),
               provenance={n: dict(headline=i.get('headline'), sees=i.get('sees'), train_on_quench=i.get('train_on_quench'),
                                   quench_fraction=i.get('quench_fraction'), t_variant=i.get('t_variant'), source=i.get('source')) for n, i in infos.items()},
               binding=dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tmf['manifest_sha256'], scorer_sha256=lock.sha256(Path(__file__))))
    for geo in cfg['geometries']:
        g = geo['name']; TX = column_T(geo)
        kern = {n: P.npz(f'pred/{n}_{g}.npz') for n in cfg['kernels']}
        lf = P.npz(f'pred/lea_fair_{g}.npz')
        pts = {n: P.npz(f'pred/{n}_{g}.npz')['a'] for n in CLASSICAL}; hom = dict(np.load(tr / f'hom_{g}.npz'))
        stat = {n: profile_diagnostics(k, stc)['status'] for n, k in kern.items()}
        by_mode = {}
        for mode in cfg['truth_modes']:
            t = dict(np.load(tr / f'truth_{mode}_{g}.npz')); tdiag = profile_diagnostics(t, stc)
            summ, floor, deltas, rstab, pvc = score_geometry(geo, t, kern, pts, hom, nb, rs, ref)
            rank = sorted([m for m in summ if m != 'lea_envelope'], key=lambda m: summ[m]['E_a']['point'] if summ[m]['E_a']['point'] is not None else np.inf)
            by_mode[mode] = dict(summary=summ, noise_floor=floor, deltas_vs_ref=deltas, rank_stability_E_a=rstab, ranking_by_E_a=rank, paired_vs_classical=pvc,
                                 truth_stationarity=tdiag['status'], comparable=tdiag['status'] != 'nonstationary',
                                 truth_interface=interface_free(half(t['a'].mean(0), geo)), truth_tanh=fit_interface(half(t['a'].mean(0), geo)))
        sens = {}
        modes = cfg['truth_modes']
        for m in modes[1:]:
            ta, tb = dict(np.load(tr / f'truth_{modes[0]}_{g}.npz')), dict(np.load(tr / f'truth_{m}_{g}.npz'))
            sens[f'truth_{m}_vs_{modes[0]}'] = prof_errors(half(tb['a'].mean(0), geo), half(ta['a'].mean(0), geo),
                                                           half(tb['q'].mean(0), geo), half(ta['q'].mean(0), geo))
            sens[f'ranking_same_{m}_vs_{modes[0]}'] = by_mode[m]['ranking_by_E_a'] == by_mode[modes[0]]['ranking_by_E_a']
            sens[f'first_same_{m}_vs_{modes[0]}'] = by_mode[m]['ranking_by_E_a'][0] == by_mode[modes[0]]['ranking_by_E_a'][0]
        t0 = dict(np.load(tr / f"truth_{cfg['truth_primary']}_{g}.npz"))
        res['geometries'][g] = dict(geometry=geo, primary=by_mode[cfg['truth_primary']], by_truth_mode=by_mode, truth_mode_sensitivity=sens,
                                    method_stationarity=stat, lea_fair_fallback_fraction=float(lf['fallback'].mean()),
                                    profiles=dict(T=half(TX, geo).tolist(), truth_a=half(t0['a'].mean(0), geo).tolist(),
                                                  **{f'{n}_a': half(k['a'].mean(0), geo).tolist() for n, k in kern.items()},
                                                  **{f'{n}_a': half(a, geo).tolist() for n, a in pts.items()}))
    pc = cfg.get('primary')
    if pc:
        gm = res['geometries'][pc['geometry']]['by_truth_mode'][pc['truth']]
        res['primary_result'] = dict(spec=pc, delta=gm['deltas_vs_ref'].get(pc['pair'][1], {}).get(pc['metric']),
                                     comparable=gm['comparable'], ref_stationarity=res['geometries'][pc['geometry']]['method_stationarity'].get(pc['pair'][0]))
        # The primary contrast as a distribution over checkpoint x model-seed variants of the learned side
        # (cfg 'replication_methods'); PAIRED differences (classical - variant) on the same truth resample.
        rm = cfg.get('replication_methods') or [pc['pair'][0]]; k = pc['metric']; pv = gm['paired_vs_classical'].get(pc['pair'][1], {})
        if k != 'E_a':
            raise ValueError('distribution_over_variants is implemented for the E_a metric (paired path)')
        units = [dict(method=m, delta=pv[m]['delta'], ci95=pv[m]['ci95']) for m in rm if pv.get(m, {}).get('delta') is not None]
        d = np.array([u['delta'] for u in units], float)
        res['primary_result']['distribution_over_variants'] = dict(n_units=int(len(d)), mean=_f(d.mean()) if len(d) else None,
                                                                   sd=_f(d.std(ddof=1)) if len(d) > 1 else None, min=_f(d.min()) if len(d) else None,
                                                                   max=_f(d.max()) if len(d) else None, units=units,
                                                                   note='classical - variant, PAIRED on the same truth resample; CI containing 0 is NOT evidence of equivalence (CIs are conservative: 0-3% exclusion under the null)')
    (out / 'score.json').write_text(json.dumps(res, indent=1, default=_f))
    (out / 'score.md').write_text(report(res, cfg)); print(report(res, cfg), flush=True)


def report(res, cfg):
    cell = lambda s, k: '—' if k not in s or s[k]['point'] is None else f"{s[k]['point']:.4f} ± {s[k]['se']:.2g}" if s[k]['se'] is not None else f"{s[k]['point']:.4f}"
    v = res['lock']
    lines = [f"# Temperature-gradient score (primary truth = {cfg['truth_primary']}; ± = stratified chain-bootstrap SE; LEA conditional on the contract)",
             f"lock ok {v['ok']} {v['created_utc']} sha {v['lock_sha256'][:16]}; truth manifest ok {res['truth_manifest']['ok']}", '',
             f"PRIMARY comparison (prespecified): {json.dumps(res.get('primary_result'), default=_f)}", '',
             f"tier-B LEA selection: {json.dumps(res['lea_selection']['geometries'])}", '',
             '## training provenance (from locked info files)', '', '| method | headline | sees | train_on_quench | quench_fraction | t_variant |', '|---|---|---|---|---|---|']
    for n, p in res['provenance'].items():
        lines.append(f"| {n} | {p['headline']} | {p['sees']} | {p['train_on_quench']} | {p['quench_fraction']} | {p['t_variant']} |")
    lines.append('')
    for g, r in res['geometries'].items():
        for mode, bm in r['by_truth_mode'].items():
            ti = bm['truth_interface']
            lines += [f"## {g} vs truth[{mode}]{' (PRIMARY)' if mode == cfg['truth_primary'] else ''}: {r['geometry']}",
                      f"truth stationarity {bm['truth_stationarity']} (comparable {bm['comparable']}); method stationarity {r['method_stationarity']}",
                      f"truth X50 {ti['X50']:.3f}, W1090 {ti['W1090']:.3f} (coarse columns); LEA-fair fallback fraction {r['lea_fair_fallback_fraction']:.2f}",
                      f"ranking by E_a: {bm['ranking_by_E_a']}; rank stability (share first): {json.dumps({k: round(x, 3) for k, x in bm['rank_stability_E_a'].items()})}",
                      f"noise floors: {json.dumps(bm['noise_floor'])}", '',
                      '| method | ' + ' | '.join(METRICS) + ' |', '|' + '---|' * (len(METRICS) + 1)]
            for m, s in bm['summary'].items():
                lines.append(f'| {m}{" (post-hoc oracle)" if m == "lea_envelope" else ""} | ' + ' | '.join(cell(s, k) for k in METRICS) + ' |')
            lines += ['', f"paired Δ vs {res['ref']} (method − ref) [95% CI]:"]
            for m, d in bm['deltas_vs_ref'].items():
                x = d.get('E_a'); y = d.get('dX50')
                if x and x['ci95']:
                    lines.append(f"- {m}: E_a Δ {x['delta']:.4f} [{x['ci95'][0]:.4f}, {x['ci95'][1]:.4f}]" + (f"; dX50 Δ {y['delta']:.3f} [{y['ci95'][0]:.3f}, {y['ci95'][1]:.3f}]" if y and y['ci95'] else ''))
            lines.append('')
        lines += [f"truth-mode sensitivity {g}: {json.dumps(r['truth_mode_sensitivity'], default=_f)}", '']
    return '\n'.join(lines)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def resolve_from(base, p):
    p = str(p)
    if p.startswith('${DATA}'):
        p = str(isingemu.data_root()) + p[len('${DATA}'):]
    p = Path(p); return p if p.is_absolute() else Path(base) / p


def resolve(p):
    return resolve_from(HERE, p)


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
        elif st == 'lock': task_lock(cfg, out, cfg_path, Path(__file__).resolve(), resolve(cfg['contract']), HERE, None,
                                     expected_predictions(cfg))
        elif st == 'truth': stage_truth(cfg, out, a.lock_digest)
        elif st == 'score': stage_score(cfg, out, check_code=not a.no_code_hash)
        tp = out / 'timing.json'; tj = json.loads(tp.read_text()) if tp.exists() else {}; tj[st] = time.time() - t0
        tp.write_text(json.dumps(tj, indent=1))


if __name__ == '__main__':
    main()
