"""N14 why_spatial: spatial structure of the driven response (PLAN.md r2b).

Usage:
  python wsp.py run --out-dirs driven_xi/OUT driven_xi_long/OUT [...] [--dest SPAT_OUT] [--jobs 8] [--nboot 400]
                    [--match REGEX] [--no-profiles] [--allow-missing-stationarity]
  (OUT paths relative to the cwd if they exist there, else to studies/; every OUT needs cfg_effective.json, truth/,
  pred/ and - unless --allow-missing-stationarity - score.json for the periodic-stationarity link.)

Read-only on the inputs; writes only <dest>/why_spatial.json and <dest>/profiles.npz. CPU / numpy only.
Estimator definitions: PLAN.md (fixed before any result on real data). Record definitions: driven_xi/dxi.py
(SkMeter, run_driven): y = 2x2 block mean, l = L/2, P_k = |FFT y|^2 / l^2, Sk = chain-mean P_k (rfft half), SkA = mean
over chains with (chain // 3) % 2 == 0.

INFERENCE (r2, Audit F09). The records hold per-chain m, ec, s0, s1 (and five mode powers) but the 2D spectrum only as
the chain mean (Sk) and the mean over ONE fixed half (SkA). Therefore:
  per-chain quantities (L^2<m^2>, <m^2>, R_B1, nn disagreement): stratified chain bootstrap, model and reference
    resampled independently (they share no chains, so there is no pairing), the same resampled chains for every
    aggregate and phase bin (dependence between bins kept). Intervals: percentile; phase bins: simultaneous band.
  spectral quantities (I(R), I_conn(R), lengths): each run gives ONE half-split difference (1 df). The interval is
    estimate +- c x se_pair. r2b (internal audit N14-1): c = T_BOUND = 5.42 under the ASSUMPTION that the ratio of the
    model and reference sampling SDs of the log estimate lies in [1/3, 3] (bounded-ratio Behrens-Fisher critical value
    with 1 df on each side; coverage >= 95% on the whole range, minimum at the ends). The assumption is CHECKED on
    every comparison and aggregate from the bootstrap relative spreads (SD of the log) of the per-chain linear spectral
    functionals m^2, s0, S10, S11 of the same records (var_ratio_check); if any proxy ratio lies outside [1/3, 3] the
    comparison/aggregate falls back to c = T_CONS = t_{1,0.975} = 12.71 (coverage >= 95% for every variance ratio) and
    the output says so ('interval' and var_ratio). se_pair, floor_ref and |lr| / se_pair are descriptive spread.
  per-chain mode powers (r2b): S10, S20, S30, S40 (k = 2 pi n / L along the axes, wavelength L/n) and S11 (diagonal,
    wavelength L/sqrt2) are recorded per chain, so their model/reference ratios have chain-bootstrap intervals with
    no df restriction: the long-wavelength end of the spatial question is answered without the half split.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
TAU = 2                                   # h2hlib.sim.TAU (sweeps per block)
R_LIST = (4, 8, 12, 16, 24, 32, 64)       # micro units
# R = 12 is the largest minimum-image distance ALONG AN AXIS of the L = 24 training torus (L/2), i.e. the radius at which
# the disk first touches its own periodic image. It is NOT the largest minimum-image distance: that is L/sqrt2 = 16.97
# (diagonal); 33 of the 144 coarse displacements of the L = 24 torus lie beyond R = 12 (Audit F11).
MARK_R = {12: 'axis-direction maximum minimum-image distance on the L=24 training torus (L/2; the disk touches the periodic boundary; '
              'the largest minimum-image distance is L/sqrt2 = 16.97)', 24: 'training size L=24'}
NBIN = 20
HEAT_BINS = tuple(range(0, 5)) + tuple(range(15, 20))
COOL_BINS = tuple(range(5, 15))
BIN_AGGS = tuple(f'b{b:02d}' for b in range(NBIN))
AGGS = ('window', 'heat', 'cool') + BIN_AGGS
MAIN_AGGS = ('window', 'heat', 'cool')
FNAME = re.compile(r'^(?P<role>[A-Za-z]+(?:_s(?P<seed>\d+))?)_P(?P<P>\d+)_L(?P<L>\d+)\.npz$')
REF_ROLES = ('truth', 'small')
TOL_REL_M2 = 1e-4
TOL_ABS, TOL_REL = 1e-4, 1e-3
T_CONS = 12.706205    # t_{1, 0.975}: one half-split difference (1 df) per run, variances of model and reference unknown and
#                       unequal -> Behrens-Fisher bound with min(df) = 1; coverage >= 95% for every variance ratio (tests)
IV_CONS = 'half-split, conservative t1 (coverage >= 95% for any variance ratio)'
VR_BOUND = 3.0        # assumed bound on the SD ratio model/reference of a spectral log estimate (checked per comparison)
T_BOUND = 5.42222     # 95% critical value of the 1+1 df Behrens-Fisher statistic, minimum coverage over SD ratio in [1/3, 3]
#                       (exact quadrature; coverage 0.95 at ratio 3 and 1/3, 0.968 at ratio 1; tests)
IV_BOUND = 'half-split, bounded SD ratio [1/3, 3] (c = 5.42; assumption checked on per-chain proxies)'
IV_FALLBACK = 'half-split, conservative t1 (c = 12.71): SD-ratio check failed for this comparison/aggregate'
VR_PROXIES = ('m2', 's0', 'S10', 'S11')   # per-chain linear functionals of the same spectrum (k = 0, all k != 0, longest modes)
MODES = ('S10', 'S20', 'S30', 'S40', 'S11')
HW_MAX = 0.1          # 'inconclusive' when the interval contains 0 and its half-width in log exceeds this
ALPHA_BIN = 0.05      # level per bin (spectral: conservative t1 per bin) / family level of the simultaneous band (per-chain)
SPEC_LOG = tuple(f'I_R{R}' for R in R_LIST) + ('I_all', 'R_half', 'R_conn_half', 'R_zero')
SPEC_DIF = tuple(f'Ic_R{R}' for R in R_LIST)
SPEC_OUT = SPEC_LOG + SPEC_DIF + tuple(f'Fbg_R{R}' for R in R_LIST) + ('m2C', 'C0', 'nn_disagree', 'nn_disagree_norm')
PERCHAIN_BASE = ('I_Lm', 'm2', 'R_B1', 'nn_disagree', 'nn_disagree_norm')
PERCHAIN = PERCHAIN_BASE + MODES          # r2b: + per-chain mode powers (present in every dxi record with l >= 2n)
SCRIPTS = ('wsp.py', 'wsp_table.py', 'wsp_plot.py', 'tests_wsp.py', 'PLAN.md')


def mode_wavelength(q, L):
    """Wavelength (micro units) of a recorded mode power: S_n0 -> L / n, S11 -> L / sqrt2."""
    return L / math.sqrt(2) if q == 'S11' else L / int(q[1])
BASE_KEYS = ('fss_t', 'sa', 'two', 'cross')


def _f(x, d=6):
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else float(f'{x:.{d}g}')


def _fl(a, d=6):
    return [_f(x, d) for x in np.asarray(a, float).ravel()]


def seed_of(*lab):
    return int.from_bytes(hashlib.sha256(repr(lab).encode()).digest()[:4], 'little')


# ------------------------------------------------------------------------------------------------ design

def proto_of(cfg, P):
    r = next(x for x in cfg['periods'] if x['P'] == P)
    return dict(P=P, n=r['n'], window_start=r['window_start'], rec_every=r['rec_every'])


def window(p):
    """= dxi.window."""
    return list(range(p['window_start'], p['n']))


def cycle_of(t, P):
    """= proto.cycle_of: records in (c P, (c+1) P] belong to cycle c."""
    return ((np.asarray(t) - 1) // P).astype(int)


def phase_of(t, P):
    """Phase of the temperature applied in the recorded block (block midpoint t - TAU/2 = t - 1)."""
    return ((np.asarray(t) - 1) % P) / P


def bin_of(t, P):
    return np.minimum((phase_of(t, P) * NBIN).astype(int), NBIN - 1)


def agg_weights(t, p):
    """[n_agg, n_win] row-normalised weights over the window records, the window record indices, record counts and the
    mean phase of the records of every aggregate (bins: plotting position)."""
    t = np.asarray(t); W = window(p); idx = np.where(np.isin(cycle_of(t, p['P']), W))[0]
    b = bin_of(t[idx], p['P'])
    sel = dict(window=np.ones(len(idx), bool), heat=np.isin(b, HEAT_BINS), cool=np.isin(b, COOL_BINS))
    sel.update({f'b{k:02d}': b == k for k in range(NBIN)})
    M = np.array([sel[a] for a in AGGS], float); n = M.sum(1)
    if (n == 0).any():
        raise ValueError(f'empty aggregate(s) {[a for a, k in zip(AGGS, n) if k == 0]} for P={p["P"]}')
    M = M / n[:, None]
    return M, idx, n.astype(int), M @ phase_of(t[idx], p['P'])


# ------------------------------------------------------------------------------------------------ geometry

class Geo:
    """Coarse-lattice geometry for l = L/2: minimal-image displacements, shells round(|d|) <= l/2, disks 2|d| <= R,
    Hermitian weights and |k| (micro units) on the rfft half."""

    def __init__(s, L):
        if L % 4:
            raise ValueError('L must be a multiple of 4 (even coarse lattice)')
        s.L = L; s.l = l = L // 2; s.J = l // 2; s.lh = l // 2 + 1
        f = np.fft.fftfreq(l) * l; dx, dy = np.meshgrid(f, f, indexing='ij'); s.rho = np.hypot(dx, dy).ravel()
        j = np.rint(s.rho).astype(int); j[j > s.J] = -1; s.shell = j
        s.cnt = np.bincount(j[j >= 0], minlength=s.J + 1).astype(float)
        s.rad = 2 * np.bincount(j[j >= 0], s.rho[j >= 0], s.J + 1) / s.cnt        # micro units
        s.disk = {R: 2 * s.rho <= R + 1e-9 for R in R_LIST}; s.N = {R: int(m.sum()) for R, m in s.disk.items()}
        s.complete = {R: bool(R >= L / math.sqrt(2) - 1e-9) for R in R_LIST}
        s.torus_cut = {R: bool(L / 2 < R < L / math.sqrt(2) - 1e-9) for R in R_LIST}
        fy = np.fft.rfftfreq(l) * l; nx, ny = np.meshgrid(f, fy, indexing='ij')
        w = np.full(ny.shape, 2.); w[:, 0] = 1; w[:, -1] = 1; s.w = w             # l even: last rfft column = Nyquist
        s.kmag = 2 * math.pi * np.hypot(nx, ny) / L
        s.cos1 = np.cos(2 * math.pi * nx / l) + np.cos(2 * math.pi * ny / l)       # -> C(1,0) + C(0,1)


def first_cross(prof, rad, level):
    """Radius (same units as rad) where prof first falls below level (linear interpolation); NaN if never or if
    prof[0] <= level."""
    out = np.full(len(prof), np.nan)
    for i, (pr, lv) in enumerate(zip(prof, np.broadcast_to(level, (len(prof),)))):
        if not np.isfinite(pr[0]) or pr[0] <= lv:
            continue
        b = np.where(pr < lv)[0]
        if len(b):
            b = b[0]; out[i] = rad[b - 1] + (pr[b - 1] - lv) / (pr[b - 1] - pr[b]) * (rad[b] - rad[b - 1])
    return out


def spec_quants(S, g):
    """S: chain-mean spectra [n, l, l//2+1] -> dict of [n] spectral estimators and the radial profile [n, J+1]."""
    S = np.asarray(S, np.float64); n = len(S); l = g.l
    C = np.fft.irfft2(S, s=(l, l)).reshape(n, -1)
    m2C = C.sum(1) / l ** 2
    prof = np.stack([np.bincount(g.shell[g.shell >= 0], c[g.shell >= 0], g.J + 1) for c in C]) / g.cnt
    rad = g.rad.copy(); rad[0] = 0.
    q = dict(I_all=4 * C.sum(1), m2C=m2C, C0=C[:, 0])
    c1 = C[:, l] + C[:, 1]                                          # C(1,0) + C(0,1) (row-major index of (1,0) is l)
    q['nn_disagree'] = 0.5 - c1 / 4; q['nn_disagree_norm'] = 0.5 * (1 - c1 / (2 * C[:, 0]))
    for R in R_LIST:
        q[f'I_R{R}'] = 4 * C[:, g.disk[R]].sum(1); q[f'Ic_R{R}'] = q[f'I_R{R}'] - 4 * g.N[R] * m2C
        with np.errstate(all='ignore'):
            q[f'Fbg_R{R}'] = 4 * g.N[R] * m2C / q[f'I_R{R}']         # = 1 - Ic_R / I_R
    q['R_half'] = first_cross(prof, rad, prof[:, 0] / 2)          # = dxi.r_half (micro units)
    cc = prof - m2C[:, None]
    q['R_conn_half'] = first_cross(cc, rad, cc[:, 0] / 2); q['R_zero'] = first_cross(cc, rad, 0.)
    return q, prof


# ------------------------------------------------------------------------------------------------ one run

def parse_name(f):
    mt = FNAME.match(Path(f).name)
    if not mt:
        return None
    role = mt['role']; fam = role.split('_s')[0] if mt['seed'] else role
    return dict(role=role, family=fam, seed=int(mt['seed']) if mt['seed'] else None, P=int(mt['P']), L=int(mt['L']))


def strat_resample(rs, n):
    """= h2hlib.score.strat_resample (chain % 3 strata when n % 3 == 0)."""
    if n % 3:
        return rs.randint(0, n, n)
    idx = np.empty(n, int)
    for k in range(3):
        s = np.arange(k, n, 3); idx[k::3] = s[rs.randint(0, len(s), len(s))]
    return idx


def boot_weights(B, nboot, key):
    rs = np.random.RandomState(seed_of('why_spatial_boot', *key))
    return np.stack([np.bincount(strat_resample(rs, B), minlength=B) for _ in range(nboot)]) / B


def identities(d, idx, g, halfA):
    """Exact record-level identities on the window records (PLAN item 2, checks a-e)."""
    l = g.l; Sk = d['Sk'][idx].astype(np.float64); SkA = d['SkA'][idx].astype(np.float64)
    m = d['m'][idx].astype(np.float64); m2 = (m ** 2).mean(1); m2A = (m[:, halfA] ** 2).mean(1)
    tot = (Sk * g.w).sum((1, 2)); o = {}
    rel = lambda a, b: np.abs(a - b) / np.maximum(np.abs(b), 1e-30)
    o['a_P0_vs_l2m2'] = float(rel(Sk[:, 0, 0], l * l * m2).max())
    o['b_P0A_vs_l2m2A'] = float(rel(SkA[:, 0, 0], l * l * m2A).max())
    exc = lambda a, b: float((np.abs(a - b) - (TOL_ABS + TOL_REL * np.abs(b))).max())
    ec_pred = -(Sk * g.w * g.cos1).sum((1, 2)) / l ** 2
    for nm, a, b in (('c_ec', d['ec'][idx].astype(np.float64).mean(1), ec_pred),
                     ('d_s0', d['s0'][idx].astype(np.float64).mean(1), tot - Sk[:, 0, 0]),
                     ('e_s1', d['s1'][idx].astype(np.float64).mean(1), (Sk * g.w * g.kmag).sum((1, 2)))):
        o[f'{nm}_excess'] = exc(a, b); o[f'{nm}_maxrel'] = float(rel(a, b).max())
    # (f, r2b) chain-mean mode powers = the same modes of the chain-mean spectrum: S_n0 = (Sk[n,0] + Sk[0,n]) / 2,
    # S11 = (Sk[1,1] + Sk[l-1,1]) / 2 (P[1, l-1] = P[l-1, 1] for a real field)
    fm = 0.; keys = d.files if hasattr(d, 'files') else d.keys()
    for q in MODES:
        if q in keys and np.isfinite(d[q][idx]).all():
            a = d[q][idx].astype(np.float64).mean(1)
            b = (Sk[:, 1, 1] + Sk[:, l - 1, 1]) / 2 if q == 'S11' else (Sk[:, int(q[1]), 0] + Sk[:, 0, int(q[1])]) / 2
            fm = max(fm, float(rel(a, b).max()))
    o['f_modes_maxrel'] = fm
    o['passed'] = bool(o['a_P0_vs_l2m2'] <= TOL_REL_M2 and o['b_P0A_vs_l2m2A'] <= TOL_REL_M2
                       and max(o['c_ec_excess'], o['d_s0_excess'], o['e_s1_excess']) <= 0 and fm <= TOL_REL_M2)
    return o


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def summarize(job):
    """One record file -> run summary (in-memory arrays; JSON view by run_json). r2b: + 'sha256' of the input file,
    per-chain mode powers in pc_point / pc_boot (when recorded and finite), and 'lin_point' / 'lin_boot' of the
    variance-ratio proxies VR_PROXIES (same bootstrap weights)."""
    path, cfg, study, nboot = job['path'], job['cfg'], job['study'], job['nboot']
    t0 = time.time(); nm = parse_name(path); P, L = nm['P'], nm['L']; p = proto_of(cfg, P)
    d = np.load(path, allow_pickle=False)
    Mw, idx, nrec, ph = agg_weights(d['t'], p)
    out = dict(study=study, file=str(path), sha256=file_sha256(path), **nm, n_window=int(len(idx)), n_agg=nrec.tolist(), phase_mean=ph,
               spatial='Sk' in d.files, stationary=job.get('stationary'), stationarity=job.get('stationarity'))
    if nm['family'] == 'base':
        for k in BASE_KEYS:
            if k in d.files:
                out.setdefault('base', {})[k] = (L * L * (Mw @ np.asarray(d[k], np.float64)[idx])).tolist()
        out['secs'] = time.time() - t0
        return out
    g = Geo(L); l = g.l; m = d['m'][idx].astype(np.float64); B = m.shape[1]; halfA = (np.arange(B) // 3) % 2 == 0; nA = int(halfA.sum())
    out.update(B=B, nA=nA, l=l)
    # per-chain estimators with stratified bootstrap; C0_i = spatial mean of y^2 = s0_i / l^2 + m_i^2 (Parseval)
    s0 = d['s0'][idx].astype(np.float64)
    X = dict(m2=Mw @ m ** 2, s0=Mw @ s0, s1=Mw @ d['s1'][idx].astype(np.float64), ec=Mw @ d['ec'][idx].astype(np.float64),
             C0=Mw @ (s0 / l ** 2 + m ** 2))                                                    # [n_agg, B]
    Wb = boot_weights(B, nboot, (study, nm['role'], P, L))
    pt = {k: v.mean(1) for k, v in X.items()}; bt = {k: v @ Wb.T for k, v in X.items()}
    der = lambda D: dict(I_Lm=L * L * D['m2'], m2=D['m2'], R_B1=2 * math.pi * D['s0'] / D['s1'],
                         nn_disagree=0.5 + D['ec'] / 4, nn_disagree_norm=0.5 * (1 + D['ec'] / (2 * D['C0'])))
    out['pc_point'] = der(pt); out['pc_boot'] = der(bt)                                  # [n_agg], [n_agg, nboot]
    for q in MODES:                                                                       # r2b: per-chain mode powers
        if q in d.files:
            v = d[q][idx].astype(np.float64)
            if np.isfinite(v).all():
                Xq = Mw @ v; out['pc_point'][q] = Xq.mean(1); out['pc_boot'][q] = Xq @ Wb.T
    out['lin_point'] = {q: (pt[q] if q in pt else out['pc_point'][q]) for q in VR_PROXIES if q in pt or q in out['pc_point']}
    out['lin_boot'] = {q: (bt[q] if q in bt else out['pc_boot'][q]) for q in out['lin_point']}
    if out['spatial']:
        out['identities'] = identities(d, idx, g, halfA)
        Sk = np.einsum('ar,rij->aij', Mw, d['Sk'][idx].astype(np.float64))
        SkA = np.einsum('ar,rij->aij', Mw, d['SkA'][idx].astype(np.float64))
        SkB = (B * Sk - nA * SkA) / max(B - nA, 1)
        sq = {}
        for v, S in (('full', Sk), ('A', SkA), ('B', SkB)):
            sq[v], prof = spec_quants(S, g)
            if v == 'full':
                out['profile'] = prof; out['rad'] = np.r_[0., g.rad[1:]]
        out['spec'] = sq
        out['geo'] = dict(N={str(R): g.N[R] for R in R_LIST}, complete={str(R): g.complete[R] for R in R_LIST},
                          torus_cut={str(R): g.torus_cut[R] for R in R_LIST})
        w = AGGS.index('window'); seb = float(np.std(out['pc_boot']['I_Lm'][w], ddof=1))
        seh = float(abs(sq['A']['I_all'][w] - sq['B']['I_all'][w]) * hs_scale(out))
        out['calib_IL'] = dict(se_half=seh, se_boot=seb, ratio=seh / seb if seb > 0 else None)
    out['secs'] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------ JSON views

def ci_of(point, boot):
    b = np.asarray(boot, float); ok = np.isfinite(b)
    if ok.mean() < 0.95 or not np.isfinite(point):
        return dict(point=_f(point), lo=None, hi=None, se=None)
    lo, hi = np.percentile(b[ok], [2.5, 97.5])
    return dict(point=_f(point), lo=_f(lo), hi=_f(hi), se=_f(np.std(b[ok], ddof=1)))


def run_json(s):
    o = {k: s[k] for k in ('study', 'file', 'sha256', 'role', 'family', 'seed', 'P', 'L', 'n_window', 'n_agg', 'spatial', 'stationary',
                           'stationarity', 'secs') if k in s}
    o['phase_mean'] = dict(zip(AGGS, _fl(s['phase_mean'])))
    if 'base' in s:
        o['base_I_L'] = {k: dict(zip(AGGS, _fl(v))) for k, v in s['base'].items()}
        return o
    o.update(B=s['B'], nA=s['nA'])
    o['perchain'] = {q: {a: ci_of(s['pc_point'][q][i], s['pc_boot'][q][i]) for i, a in enumerate(AGGS)} for q in PERCHAIN if q in s['pc_point']}
    if s['spatial']:
        o['identities'] = s['identities']; o['geo'] = s['geo']; o['calib_IL'] = {k: _f(v) for k, v in s['calib_IL'].items()}
        o['spectral'] = {q: {v: dict(zip(AGGS, _fl(s['spec'][v][q]))) for v in ('full', 'A', 'B')} for q in SPEC_OUT}
    return o


# ------------------------------------------------------------------------------------------------ comparisons

def _log(x):
    x = np.asarray(x, float)
    with np.errstate(all='ignore'):
        return np.where(x > 0, np.log(np.where(x > 0, x, 1.)), np.nan)


def label_iv(lo, hi):
    """Descriptive label of an interval of a log ratio (PLAN r2): excludes 0 -> deficit / excess; contains 0 ->
    consistent if its half-width <= HW_MAX, else inconclusive. The interval is the percentile bootstrap interval
    (per-chain quantities) or the conservative half-split interval +- T_CONS se_pair (spectral quantities), so a
    deficit / excess label has level <= 5% in both cases."""
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    if lo > 0:
        return 'excess'
    if hi < 0:
        return 'deficit'
    return 'consistent' if (hi - lo) / 2 <= HW_MAX else 'inconclusive'


def _entry(lr, hw, **kw):
    lo, hi = (lr - hw, lr + hw) if np.isfinite(lr) and np.isfinite(hw) else (None, None)
    return dict(ratio=_f(np.exp(lr)) if np.isfinite(lr) else None, log_ratio=_f(lr), lo=_f(lo), hi=_f(hi), half_width=_f(hw),
                label=label_iv(lo, hi), **kw)


def hs_scale(run):
    """sd of the full-sample estimate / |A - B| for the fixed split into nA and B - nA chains: sqrt(nA nB) / B (= 1/2
    for equal halves): Var(A - B) = s^2 (1/nA + 1/nB), Var(full) = s^2 / B."""
    B, nA = run['B'], run['nA']
    return math.sqrt(nA * (B - nA)) / B


def var_ratio(mo, rf, bound=VR_BOUND):
    """SD-ratio check of the bounded-ratio rule (r2b, N14-1). For every proxy in VR_PROXIES present in both runs and
    every aggregate: ratio = SD over bootstrap replicates of log Q (model) / the same for the reference (relative
    spreads of per-chain linear functionals of the same spectrum). ok[agg] iff every available proxy ratio lies in
    [1/bound, bound]; crit[agg] = T_BOUND if ok else T_CONS. No proxy -> fallback."""
    ps = [q for q in VR_PROXIES if q in mo.get('lin_boot', {}) and q in rf.get('lin_boot', {})]; n = len(AGGS)
    rat = {}
    for q in ps:
        with np.errstate(all='ignore'):
            a, b = _log(mo['lin_boot'][q]), _log(rf['lin_boot'][q])
            rat[q] = np.nanstd(a, 1, ddof=1) / np.nanstd(b, 1, ddof=1)
    if not ps:
        ok = np.zeros(n, bool); worst = np.full(n, np.nan)
    else:
        R = np.stack([rat[q] for q in ps]); fin = np.isfinite(R).all(0)
        with np.errstate(all='ignore'):
            worst = np.nanmax(np.maximum(R, 1 / R), 0)
        ok = fin & (worst <= bound)
    crit = np.where(ok, T_BOUND, T_CONS)
    return dict(proxies=ps, ratio={q: _fl(v, 4) for q, v in rat.items()}, worst=_fl(worst, 4), ok=[bool(x) for x in ok], crit=crit,
                bound=bound, n_fallback=int((~ok).sum()))


def bin_flags(lr, se, crit=T_CONS):
    """Spectral phase bins: bin flagged when its own conservative interval lr +- T_CONS se excludes 0. Each bin has
    level <= ALPHA_BIN for any variance ratio, so the EXPECTED number of flagged bins under the null is <=
    ALPHA_BIN x n_valid whatever the correlation between bins (linearity of expectation). Nothing is claimed about
    the distribution of the count: with fully correlated bins it is 0 or n_valid. No pooling over neighbouring bins
    (that would need independent bins; r1's 3-bin 't6' rule had level 0.134 for fully correlated bins)."""
    lr, se = np.asarray(lr, float), np.asarray(se, float); ok = np.isfinite(lr) & np.isfinite(se)
    crit = np.broadcast_to(np.asarray(crit, float), lr.shape)    # r2b: per-bin critical value (T_BOUND or fallback T_CONS)
    with np.errstate(invalid='ignore'):
        flag = (np.abs(lr) > crit * se) & ok
    return dict(log_ratio=_fl(lr), se=_fl(se), flag=[bool(x) if k else None for x, k in zip(flag, ok)], n_flagged=int(flag.sum()),
                n_valid=int(ok.sum()), expected_null_max=_f(ALPHA_BIN * ok.sum()))


def sim_band(lp, lb, alpha=ALPHA_BIN):
    """Per-chain quantities over the phase bins: simultaneous band from the joint bootstrap. lp [n_bin] point log
    ratios, lb [n_bin, nboot] replicates in which every replicate resamples whole chains (all bins of a replicate use
    the same chains, so the dependence between bins is kept; model and reference are resampled independently).
    crit = (1 - alpha) quantile over replicates of max_bins |lb - mean| / sd; a bin is flagged when |lp| / sd > crit.
    P(one or more flagged bins | no difference in any bin) ~ alpha for any correlation between bins and any variance
    ratio (tests). 'pointwise' = bins whose own 95% percentile interval excludes 0 (expected alpha x n_valid under the null)."""
    lp, lb = np.asarray(lp, float), np.asarray(lb, float); n = len(lp); ok = np.isfinite(lp) & np.isfinite(lb).all(1)
    sd = np.full(n, np.nan); sd[ok] = lb[ok].std(1, ddof=1); ok &= sd > 0
    if ok.sum() == 0 or lb.shape[1] < 40:
        return dict(log_ratio=_fl(lp), se=_fl(sd), crit=None, flag=[None] * n, n_flagged=0, n_valid=0, any_flagged=None, n_pointwise=0)
    crit = float(np.quantile((np.abs(lb[ok] - lb[ok].mean(1, keepdims=True)) / sd[ok][:, None]).max(0), 1 - alpha))
    with np.errstate(invalid='ignore'):
        flag = (np.abs(lp) / sd > crit) & ok
    lo, hi = np.percentile(lb[ok], [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=1)
    return dict(log_ratio=_fl(lp), se=_fl(sd), crit=_f(crit), flag=[bool(x) if k else None for x, k in zip(flag, ok)], n_flagged=int(flag.sum()),
                n_valid=int(ok.sum()), any_flagged=bool(flag.any()), n_pointwise=int(((lo > 0) | (hi < 0)).sum()),
                expected_null_pointwise=_f(alpha * ok.sum()))


def label_conn(d, hw, Qr, near0, IL):
    """Label of an I_conn(R) difference (r2b, internal audit N14-2): deficit / excess when the interval d +- hw
    excludes 0 (scale free); 'consistent' only when the interval contains 0 AND its half-width is <= HW_MAX x |I_conn,ref(R)|
    (resolved to 10% of the reference's own connected integral at that R, the analogue of the 0.1 log half-width used
    for I(R)); otherwise 'inconclusive', always so when the reference is not distinguished from 0 (near0). r2 measured
    the half-width against I_ref,L, which made small R (|I_conn(R)| << I_L) 'consistent' almost automatically."""
    if not (np.isfinite(d) and np.isfinite(hw) and IL > 0):
        return None
    if d - hw > 0:
        return 'excess'
    if d + hw < 0:
        return 'deficit'
    return 'consistent' if (not near0 and hw <= HW_MAX * abs(Qr)) else 'inconclusive'


def conn_entry(Qm, QmA, QmB, Qr, QrA, QrB, hm, hr, IL, complete=False, crit=T_CONS):
    """Connected-correlation integral I_conn(R), model vs reference (PLAN item 4; Audit F10). I_conn changes sign, so
    the comparison is the signed difference: diff = Q_model - Q_ref, se = sqrt(se_model^2 + se_ref^2) from the two
    half-split differences, conservative interval diff +- T_CONS se, also as a fraction of the reference I_L (label by
    label_iv on that fraction: deficit / excess when the interval excludes 0). ratio = Q_model / Q_ref only when
    |Q_ref| > 2 |Q_ref,A - Q_ref,B| (otherwise the reference is not distinguished from 0: ref_near_zero, ratio None).
    sign_change: model and reference have opposite signs. R >= L/sqrt2 (complete): I_conn = 0 identically, no comparison."""
    if complete:
        return dict(complete=True, model=_f(Qm), ref=_f(Qr), diff=None, se=None, lo=None, hi=None, label=None, ratio=None,
                    sign_change=None, ref_near_zero=None, diff_frac_of_IL=None, frac_lo=None, frac_hi=None)
    d = Qm - Qr; sr = abs(QrA - QrB) * hr; se = math.hypot(abs(QmA - QmB) * hm, sr); hw = float(crit) * se
    near0 = not (abs(Qr) > 2 * abs(QrA - QrB)); fin = np.isfinite(d) and np.isfinite(hw) and IL > 0
    return dict(complete=False, model=_f(Qm), ref=_f(Qr), diff=_f(d), se=_f(se), se_ref=_f(sr), se_ref_frac=_f(sr / IL) if fin else None,
                lo=_f(d - hw), hi=_f(d + hw), half_width=_f(hw), half_width_over_ref=_f(hw / abs(Qr)) if Qr else None,
                diff_frac_of_IL=_f(d / IL) if fin else None, frac_lo=_f((d - hw) / IL) if fin else None, frac_hi=_f((d + hw) / IL) if fin else None,
                label=label_conn(d, hw, Qr, near0, IL), sign_change=bool(Qm * Qr < 0), ref_near_zero=bool(near0),
                ratio=None if near0 else _f(Qm / Qr), crit=_f(crit), interval=IV_CONS if float(crit) == T_CONS else IV_BOUND)


def pooled_iv(x, se_ref, df_ref=None):
    """Seed-pooled comparison of n >= 2 seeds sharing one reference: mean +- t_df sqrt(sd^2 / n + se_ref^2). sd^2 has
    n - 1 df; se_ref^2 has df_ref df (1 for a half-split se_ref, None = many for a bootstrap se_ref). df = min(n - 1,
    df_ref): the Behrens-Fisher bound, coverage >= 95% for any ratio of the two variance components (tests)."""
    x = np.asarray(x, float); n = len(x); sd = float(np.std(x, ddof=1)); sp = math.sqrt(sd ** 2 / n + se_ref ** 2)
    df = n - 1 if df_ref is None else min(n - 1, int(df_ref)); hw = float(stats.t.ppf(0.975, df)) * sp; m_ = float(x.mean())
    return dict(se=_f(sp), lo=_f(m_ - hw), hi=_f(m_ + hw), half_width=_f(hw), label=label_iv(m_ - hw, m_ + hw), df=df)


def first_R(entries):
    """entries: {R: label} -> (smallest R with label != consistent, smallest R with label deficit/excess)."""
    a = [R for R in R_LIST if entries.get(R) not in ('consistent', None)]
    b = [R for R in R_LIST if entries.get(R) in ('deficit', 'excess')]
    return (a[0] if a else None), (b[0] if b else None)


def compare(mo, rf):
    """Model run vs reference run (same study, P, L). PLAN item 4 (r2)."""
    sm, sr = mo.get('stationary'), rf.get('stationary'); both = (sm is True and sr is True)
    o = dict(study=mo['study'], role=mo['role'], family=mo['family'], seed=mo['seed'], P=mo['P'], L=mo['L'],
             stationary_model=sm, stationary_ref=sr, stationary_both=both, label_flag=None if both else 'nonstationary',
             spectral={}, connected={}, perchain={}, increments={}, bins={}, bins_perchain={}, first_R={},
             mode_wavelength={q: _f(mode_wavelength(q, mo['L'])) for q in MODES if q in mo.get('pc_point', {}) and q in rf.get('pc_point', {})})
    bi = np.array([AGGS.index(a) for a in BIN_AGGS])
    # per-chain quantities: independent stratified bootstraps of model and reference
    pcl = {}
    for q in PERCHAIN:
        if q not in mo['pc_point'] or q not in rf['pc_point']:
            continue
        lp = _log(mo['pc_point'][q]) - _log(rf['pc_point'][q]); lb = _log(mo['pc_boot'][q]) - _log(rf['pc_boot'][q])
        lref = _log(rf['pc_boot'][q]); pcl[q] = (lp, lb)
        e = {}
        for i, a in enumerate(AGGS):
            c = ci_of(lp[i], lb[i]); okr = np.isfinite(lref[i])
            e[a] = dict(c, ratio=_f(np.exp(lp[i])) if np.isfinite(lp[i]) else None, label=label_iv(c['lo'], c['hi']),
                        se_ref=_f(np.std(lref[i][okr], ddof=1)) if okr.sum() > 1 else None)
        o['perchain'][q] = e
        o['bins_perchain'][q] = sim_band(lp[bi], lb[bi])
    if not (mo['spatial'] and rf['spatial']):
        return o
    Iref = rf['spec']['full']['I_all']; hm, hr = hs_scale(mo), hs_scale(rf)
    vr = var_ratio(mo, rf); crit = vr['crit']; o['var_ratio'] = {k: v for k, v in vr.items() if k != 'crit'}
    o['var_ratio']['crit'] = _fl(crit)
    ivn = lambda i: IV_BOUND if crit[i] == T_BOUND else IV_FALLBACK
    for q in SPEC_LOG:
        Qm, Qr = (r['spec']['full'][q] for r in (mo, rf))
        lr = _log(Qm) - _log(Qr)
        Dm = _log(mo['spec']['A'][q]) - _log(mo['spec']['B'][q]); Dr = _log(rf['spec']['A'][q]) - _log(rf['spec']['B'][q])
        se_ref = np.abs(Dr) * hr; se = np.sqrt((Dm * hm) ** 2 + se_ref ** 2); fl = se_ref * math.sqrt(2)
        e = {}
        for i, a in enumerate(MAIN_AGGS):
            if q == 'I_all':   # I_L: per-chain bootstrap (exact per chain) instead of the single split
                c = o['perchain']['I_Lm'][a]
                hw = (c['hi'] - c['lo']) / 2 if c['lo'] is not None else np.nan
                e[a] = dict(_entry(lr[i], np.nan), lo=c['lo'], hi=c['hi'], half_width=_f(hw), label=c['label'], se=c['se'],
                            se_ref=c['se_ref'], se_ref_df=None, interval='bootstrap', se_pair_halfsplit=_f(se[i]), floor_ref=_f(fl[i]))
            else:
                with np.errstate(all='ignore'):
                    z = abs(lr[i]) / se[i] if se[i] > 0 else np.nan
                e[a] = _entry(lr[i], crit[i] * se[i], se=_f(se[i]), se_ref=_f(se_ref[i]), se_ref_df=1, floor_ref=_f(fl[i]), interval=ivn(i),
                              crit=_f(crit[i]), lo_t1=_f(lr[i] - T_CONS * se[i]), hi_t1=_f(lr[i] + T_CONS * se[i]),
                              label_t1=label_iv(lr[i] - T_CONS * se[i], lr[i] + T_CONS * se[i]) if np.isfinite(lr[i] * se[i]) else None,
                              abs_lr_over_se=_f(z))          # descriptive (1 df per run): no nominal level attached
            if q.startswith('I_R'):
                R = int(q[3:]); dA = lambda r, h: (r['spec']['A'][q][i] - r['spec']['B'][q][i]) * h
                df_, dse = (Qm[i] - Qr[i]) / Iref[i], math.hypot(dA(mo, hm), dA(rf, hr)) / Iref[i]
                e[a]['delta_frac_of_IL'] = _f(df_); e[a]['delta_frac_se'] = _f(dse)
                e[a]['delta_frac_lo'] = _f(df_ - crit[i] * dse); e[a]['delta_frac_hi'] = _f(df_ + crit[i] * dse)
        o['spectral'][q] = dict(aggs=e, floor_ref_bins_rms=_f(math.sqrt(2 * np.nanmean((Dr[bi] * hr) ** 2))) if np.isfinite(Dr[bi]).any() else None)
        # phase bins: every bin with its own conservative interval; counts only (single bins are not described)
        o['bins'][q] = dict(bin_flags(lr[bi], se[bi], crit[bi]), crit=_fl(crit[bi]), n_fallback=int((crit[bi] == T_CONS).sum()))
    # connected-correlation integral: signed difference, conservative interval, conditional ratio (Audit F10)
    for q in SPEC_DIF:
        R = int(q[4:]); cpl = bool(mo['geo']['complete'][str(R)])
        o['connected'][q] = {a: conn_entry(*(r['spec'][v][q][i] for r in (mo, rf) for v in ('full', 'A', 'B')), hm, hr, Iref[i], complete=cpl,
                                           crit=crit[i]) for i, a in enumerate(MAIN_AGGS)}
    # shell increments dI_k = I(R_k) - I(R_{k-1}) (R_0: empty), difference as a fraction of the reference I_L
    for i, a in enumerate(MAIN_AGGS):
        e = {}; prev = None
        for R in R_LIST:
            q = f'I_R{R}'
            cur = {v: (mo['spec'][v][q][i], rf['spec'][v][q][i]) for v in ('full', 'A', 'B')}
            inc = {v: (cur[v][0] - (prev[v][0] if prev else 0.), cur[v][1] - (prev[v][1] if prev else 0.)) for v in cur}
            dm, dr = inc['full']; im = (inc['A'][0] - inc['B'][0]) * hm; ir = (inc['A'][1] - inc['B'][1]) * hr
            dv, dse = (dm - dr) / Iref[i], math.hypot(im, ir) / Iref[i]
            e[str(R)] = dict(diff_frac_of_IL=_f(dv), se_frac=_f(dse), lo=_f(dv - crit[i] * dse), hi=_f(dv + crit[i] * dse),
                             label=label_iv(dv - crit[i] * dse, dv + crit[i] * dse), ratio=_f(dm / dr) if dr > 0 and dm > 0 else None)
            prev = cur
        o['increments'][a] = e
    for a in MAIN_AGGS:
        fa, fb = first_R({R: o['spectral'][f'I_R{R}']['aggs'][a]['label'] for R in R_LIST})
        o['first_R'][a] = dict(first_nonconsistent=fa, first_resolved=fb)
    o['first_R']['heat_cool_agree'] = (o['first_R']['heat']['first_nonconsistent'] == o['first_R']['cool']['first_nonconsistent'])
    return o


def seed_spread(comps):
    """Across model seeds of one (study, P, L, family): log-ratio spread and the seed-pooled comparison
    mean +- t_df sqrt(sd^2/n + se_ref^2) (the reference is shared by the seeds, so its noise does not average);
    df = min(n - 1, df of se_ref): 1 for spectral quantities (half-split se_ref), n - 1 for bootstrap se_ref (pooled_iv).
    first_R: the first-R summary of compare() applied to the pooled labels of I(R)."""
    G = {}
    for c in comps:
        G.setdefault((c['study'], c['P'], c['L'], c['family']), []).append(c)
    out = []
    for (st, P, L, fam), cs in sorted(G.items()):
        e = dict(study=st, P=P, L=L, family=fam, seeds=sorted(c['seed'] for c in cs),
                 n_stationary=sum(c['stationary_both'] is True for c in cs), q={}, connected={}, first_R={})
        for q in SPEC_LOG + PERCHAIN:
            e['q'][q] = {}
            for a in MAIN_AGGS:
                v = (c['spectral'].get(q, {}).get('aggs', {}).get(a) if q in SPEC_LOG else c['perchain'].get(q, {}).get(a) for c in cs)
                v = [x or {} for x in v]
                g_ = lambda key: np.array([np.nan if x.get(key) is None else x[key] for x in v], float)
                x = g_('log_ratio' if q in SPEC_LOG else 'point'); se = g_('se'); ser = g_('se_ref'); dfr = g_('se_ref_df')
                ok = np.isfinite(x)
                if not ok.any():
                    e['q'][q][a] = None; continue
                n = int(ok.sum()); sd = float(np.std(x[ok], ddof=1)) if n > 1 else None
                mse = float(np.nanmedian(se)) if np.isfinite(se).any() else None
                r = dict(n=n, mean=_f(x[ok].mean()), sd=_f(sd), min=_f(x[ok].min()), max=_f(x[ok].max()),
                         sd_over_median_se=_f(sd / mse) if (sd is not None and mse) else None)
                if n > 1 and np.isfinite(ser).any():
                    r['pooled'] = pooled_iv(x[ok], float(np.nanmedian(ser)), 1 if np.isfinite(dfr).any() else None)
                e['q'][q][a] = r
        for q in SPEC_DIF:   # r2b: seed-pooled I_conn difference (fraction of I_ref,L), shared reference noise included (df 1)
            e['connected'][q] = {}
            for a in MAIN_AGGS:
                v = [c.get('connected', {}).get(q, {}).get(a) or {} for c in cs]
                x = np.array([np.nan if y.get('diff_frac_of_IL') is None else y['diff_frac_of_IL'] for y in v], float)
                sr = np.array([np.nan if y.get('se_ref_frac') is None else y['se_ref_frac'] for y in v], float); ok = np.isfinite(x)
                e['connected'][q][a] = (dict(n=int(ok.sum()), mean=_f(x[ok].mean()), pooled=pooled_iv(x[ok], float(np.nanmedian(sr)), 1))
                                        if ok.sum() > 1 and np.isfinite(sr).any() else None)
        for a in MAIN_AGGS:
            lab = {R: ((e['q'][f'I_R{R}'][a] or {}).get('pooled') or {}).get('label') for R in R_LIST}
            fa, fb = first_R(lab); e['first_R'][a] = dict(first_nonconsistent=fa, first_resolved=fb) if any(lab.values()) else None
        out.append(e)
    return out


def size_dependence(S):
    """Per (study, P): reference I_L = L^2 <m^2> vs L (small + truth), local slopes, model and baseline points, with
    stationarity flags (a slope is flagged when either endpoint is not established as stationary). Only slope -> 0
    (saturation, self-averaging) is interpreted (PLAN r1)."""
    G = {}
    for s in S.values():
        G.setdefault((s['study'], s['P']), []).append(s)
    out = []
    flag = lambda s: None if s.get('stationary') is True else 'nonstationary'
    for (st, P), ss in sorted(G.items()):
        ref = sorted([s for s in ss if s['role'] in REF_ROLES], key=lambda s: s['L'])
        e = dict(study=st, P=P, reference=[], slopes=[], models=[], baselines=[])
        for s in ref:
            e['reference'].append(dict(role=s['role'], L=s['L'], stationary=s.get('stationary'), flag=flag(s),
                                       I_L={a: ci_of(s['pc_point']['I_Lm'][i], s['pc_boot']['I_Lm'][i]) for i, a in enumerate(AGGS) if a in MAIN_AGGS}))
        for a_, b_ in zip(ref, ref[1:]):
            k = math.log(b_['L'] / a_['L'])
            e['slopes'].append(dict(L1=a_['L'], L2=b_['L'], flag=None if (flag(a_) is None and flag(b_) is None) else 'nonstationary',
                                    **{a: ci_of((_log(b_['pc_point']['I_Lm'][i]) - _log(a_['pc_point']['I_Lm'][i])) / k,
                                                (_log(b_['pc_boot']['I_Lm'][i]) - _log(a_['pc_boot']['I_Lm'][i])) / k)
                                       for i, a in enumerate(AGGS) if a in MAIN_AGGS}))
        for s in sorted([s for s in ss if s['role'] not in REF_ROLES and s['family'] != 'base'], key=lambda s: (s['family'], s['L'], s['seed'] or 0)):
            e['models'].append(dict(role=s['role'], family=s['family'], seed=s['seed'], L=s['L'], stationary=s.get('stationary'), flag=flag(s),
                                    I_L={a: ci_of(s['pc_point']['I_Lm'][i], s['pc_boot']['I_Lm'][i]) for i, a in enumerate(AGGS) if a in MAIN_AGGS}))
        for s in sorted([s for s in ss if s['family'] == 'base'], key=lambda s: s['L']):
            e['baselines'].append(dict(L=s['L'], I_L={k: {a: _f(v[i]) for i, a in enumerate(AGGS) if a in MAIN_AGGS} for k, v in s['base'].items()}))
        out.append(e)
    return out


def calibration(S):
    """Pooled RMS of se_half / se_boot for the window I_L over runs (expected 1), with the chi-square interval:
    r_i^2 ~ kappa^2 chi2_1 -> kappa^2 in [sum r^2 / chi2_{n,0.975}, sum r^2 / chi2_{n,0.025}]."""
    r = np.array([s['calib_IL']['ratio'] for s in S.values() if s.get('calib_IL') and s['calib_IL']['ratio'] is not None], float)
    r = r[np.isfinite(r)]; n = len(r)
    if not n:
        return dict(n=0)
    ss = float((r ** 2).sum())
    return dict(n=n, rms=_f(math.sqrt(ss / n)), lo=_f(math.sqrt(ss / stats.chi2.ppf(0.975, n))), hi=_f(math.sqrt(ss / stats.chi2.ppf(0.025, n))))


# ------------------------------------------------------------------------------------------------ driver

def study_of(od):
    cfg = json.loads((od / 'cfg_effective.json').read_text())
    try:
        key = str(od.resolve().relative_to(NEXT.resolve()))
    except ValueError:
        key = str(od.resolve())
    return key, cfg['name'].split()[0], cfg


def stationarity_of(score, nm):
    """Periodic-stationarity record of one run from the study's score.json (None: not available -> unknown)."""
    if score is None or nm['family'] == 'base':
        return None
    blk = score.get('P', {}).get(str(nm['P']), {})
    if nm['role'] == 'truth':
        r = blk.get('truth', {}).get(str(nm['L']), {})
    elif nm['role'] == 'small':
        r = blk.get('small', {}).get(str(nm['L']), {})
    else:
        r = blk.get('models', {}).get(f"{nm['role']}_L{nm['L']}", {})
    return r.get('stationarity')


def collect(out_dirs, match=None, allow_missing_stationarity=False):
    jobs, studies, bad = [], {}, []
    for od in out_dirs:
        od = Path(od); od = od.resolve() if (od.is_absolute() or od.exists()) else NEXT / od   # relative: cwd first, then studies/
        key, label, cfg = study_of(od); sf = od / 'score.json'
        if sf.exists():
            score = json.loads(sf.read_text()); ssha = hashlib.sha256(sf.read_bytes()).hexdigest()
        elif allow_missing_stationarity:
            score, ssha = None, None
        else:
            raise SystemExit(f'{sf} missing: periodic stationarity cannot be linked (use --allow-missing-stationarity to run with stationarity unknown)')
        studies[key] = dict(label=label, name=cfg['name'], out=str(od), score_sha256=ssha)
        for sub in ('truth', 'pred'):
            for f in sorted((od / sub).glob('*.npz')):
                nm = parse_name(f)
                if nm is None:
                    bad.append(f'{key}/{sub}/{f.name}'); continue
                if (match and not re.search(match, f'{key}/{sub}/{f.name}')) or nm['P'] not in [r['P'] for r in cfg['periods']]:
                    continue
                st = stationarity_of(score, nm)
                jobs.append(dict(path=str(f), cfg=cfg, study=key, stationarity=st,
                                 stationary=None if not st or st.get('passed') is None else bool(st['passed'])))
    labs = [v['label'] for v in studies.values()]
    for k, v in studies.items():   # e.g. N12 contracts 0-2 share the cfg label: append the OUT directory name
        if labs.count(v['label']) > 1:
            v['label'] += '/' + Path(k).name
    if bad:
        print(f'WARNING: {len(bad)} npz file(s) with unparsable names skipped: {bad[:5]}', flush=True)
    return jobs, studies, bad


def analyse(jobs, nboot=400, n_proc=1):
    for j in jobs:
        j['nboot'] = nboot
    if n_proc > 1:
        with Pool(n_proc) as pool:
            res = pool.map(summarize, jobs, chunksize=1)
    else:
        res = [summarize(j) for j in jobs]
    S = {f"{s['study']}|{s['role']}|P{s['P']}|L{s['L']}": s for s in res}
    comps = []
    for k, s in sorted(S.items()):
        if s['role'] in REF_ROLES or s['family'] == 'base':
            continue
        rk = f"{s['study']}|truth|P{s['P']}|L{s['L']}"
        if rk in S:
            comps.append(compare(s, S[rk]))
    return S, comps


def build(S, comps, studies, nboot, skipped=()):
    ids = {k: s['identities'] for k, s in S.items() if s.get('identities')}
    return dict(meta=dict(plan_sha256=file_sha256(HERE / 'PLAN.md') if (HERE / 'PLAN.md').exists() else None,
                          code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), nboot=nboot, R_list=list(R_LIST),
                          scripts_sha256={n: file_sha256(HERE / n) for n in SCRIPTS if (HERE / n).exists()},
                          inputs_sha256={k: s.get('sha256') for k, s in S.items()},
                          t_bound=T_BOUND, vr_bound=VR_BOUND, vr_proxies=list(VR_PROXIES), modes=list(MODES),
                          mode_wavelength='S_n0: L/n (axis modes k = 2 pi n / L), S11: L/sqrt2 (diagonal)',
                          n_fallback_comparisons=sum(bool(c.get('var_ratio', {}).get('n_fallback')) for c in comps),
                          mark_R={str(k): v for k, v in MARK_R.items()}, aggs=list(AGGS), heat_bins=list(HEAT_BINS), cool_bins=list(COOL_BINS),
                          studies=studies, skipped_unparsable=list(skipped), t_cons=T_CONS, alpha_bin=ALPHA_BIN, hw_max=HW_MAX,
                          inference=dict(spectral=IV_BOUND + '; fallback per comparison/aggregate: ' + IV_FALLBACK + '; se = half-split spread, 1 df per run (descriptive); '
                                                  'the t1 interval (lo_t1, hi_t1, label_t1) is reported alongside',
                                         modes='per-chain mode powers S10-S40, S11: stratified chain bootstrap like the other per-chain quantities',
                                         connected='consistent only if half-width <= hw_max x |I_conn,ref(R)| and the reference is resolved from 0',
                                         perchain='stratified chain bootstrap, model and reference independent, 95% percentile interval',
                                         bins_spectral='per-bin flag with the comparison/bin critical value (5.42 or fallback 12.71); expected flagged <= alpha_bin x n_valid under the null for any bin correlation; no claim on the count distribution',
                                         bins_perchain='simultaneous bootstrap band (max |z| over bins), family level alpha_bin',
                                         seed_pooled='mean +- t_df sqrt(sd^2/n + se_ref^2), df = min(n - 1, df of se_ref) (spectral: df 1, no bounded-ratio rule)'),
                          units='micro lattice units; I in units of micro-spin^2 (I_L = L^2 <m^2>)'),
                checks=dict(identities_all_passed=all(v['passed'] for v in ids.values()),
                            failed=[k for k, v in ids.items() if not v['passed']],
                            max=dict(**{q: _f(max(v[q] for v in ids.values())) for q in next(iter(ids.values())) if q != 'passed'}) if ids else {},
                            calibration_IL=calibration(S),
                            stationarity=dict(runs_unknown=sum(s.get('stationary') is None for s in S.values() if s['family'] != 'base'),
                                              runs_failed=sum(s.get('stationary') is False for s in S.values()),
                                              comparisons_flagged=sum(c['label_flag'] is not None for c in comps))),
                runs={k: run_json(s) for k, s in S.items()}, comparisons=comps, seed_spread=seed_spread(comps),
                size_dependence=size_dependence(S))


def save_profiles(S, path):
    arr = {}
    for k, s in S.items():
        if s.get('profile') is not None:
            kk = k.replace('/', '~')
            arr[f'{kk}::C_rad'] = s['profile'].astype(np.float32); arr[f'{kk}::rad'] = s['rad']
    arr['aggs'] = np.array(AGGS)
    np.savez(path, **arr)


def main(argv=None):
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run'); r.add_argument('--out-dirs', nargs='+', required=True); r.add_argument('--dest', default=str(HERE / 'SPAT_OUT'))
    r.add_argument('--jobs', type=int, default=1); r.add_argument('--nboot', type=int, default=400); r.add_argument('--match', default=None)
    r.add_argument('--no-profiles', action='store_true'); r.add_argument('--allow-missing-stationarity', action='store_true')
    a = ap.parse_args(argv)
    t0 = time.time(); jobs, studies, bad = collect(a.out_dirs, a.match, a.allow_missing_stationarity)
    print(f'{len(jobs)} record files', flush=True)
    S, comps = analyse(jobs, a.nboot, a.jobs)
    res = build(S, comps, studies, a.nboot, bad)
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    (dest / 'why_spatial.json').write_text(json.dumps(res, indent=1))
    if not a.no_profiles:
        save_profiles(S, dest / 'profiles.npz')
    print(f"done: {len(S)} runs, {len(comps)} comparisons, identities_all_passed={res['checks']['identities_all_passed']}, "
          f"stationarity {res['checks']['stationarity']}, {time.time() - t0:.1f} s (sum of per-run {sum(s['secs'] for s in S.values()):.1f} s)", flush=True)


if __name__ == '__main__':
    sys.exit(main())
