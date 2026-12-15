"""N14b group-level estimator (PLAN.md section 5). CPU only; reads a finished OUT of sgr.py; writes only under --dest.

  python -B sgr_post.py run  --out OUT [--dest SGR] [--nboot 2000]   -> SGR/sgr.json, SGR/sgr.md
  python -B sgr_post.py plot --dest SGR                              -> SGR/fig_sgr.pdf / .png

INPUT. Every npz of OUT (truth and models, target L) carries SkG [n_agg, G, l, l//2+1]: the aggregate-mean spectrum of
each of G disjoint, equally sized, stratum-balanced chain groups (sgr.py). The per-group quantities are N14's, computed
by wsp.spec_quants (imported, unchanged) on the G group spectra of one aggregate: I(R) = 4 sum_{2|d| <= R} C(d),
I_conn(R) = I(R) - 4 N_R <m^2>_C, I_L = I(inf), <m^2>_C; plus S(k) shells: the Hermitian-weighted mean of <P_k> over
|n| in [j - 1/2, j + 1/2) (k = 2 pi j / L, micro units), j = 1 .. l/2. All are LINEAR in the spectrum, so the group mean
is the full-sample value (checked against wsp.summarize on the same file).

INTERVALS (model run M with G_M groups vs reference run R with G_R groups; the runs share no chains).
  positive Q (I(R), I_L, S(k)):  lr = log mean_g Q_M,g - log mean_g Q_R,g; delta method per run
      se_X^2 = s_X^2 / (G_X mean_X^2) (s = sd over groups); se^2 = se_M^2 + se_R^2; Welch-Satterthwaite
      nu = se^4 / (se_M^4/(G_M-1) + se_R^4/(G_R-1)); interval lr +- t_{nu,0.975} se. Unequal variances are handled by
      Welch; the groups are iid within a run, so the t reference is valid up to the delta-method / normality
      approximation (coverage checked by simulation, tests_sgr.py).
  signed Q (I_conn(R)) and fractions of the reference I_L (delta_frac(R) = (I_M(R) - I_R(R)) / I_R,L, shell increments):
      f = (mean Q_M - mean Q_R) / mean I_R,L; linearised per group: u_M,g = Q_M,g / I_bar, u_R,g = -(Q_R,g + f I_R,L,g) / I_bar;
      se^2 = var(u_M)/G_M + var(u_R)/G_R; Welch df. Labels (internal audit M3): I_conn(R) by wsp.label_conn semantics
      ('consistent' only if half-width <= 0.1 |I_conn,ref(R)|; 'inconclusive' when the reference is not distinguished
      from 0); delta_frac and increments only deficit / excess / unresolved.
  phase bins (20, correlated): per-bin Welch intervals (pointwise count, expected <= 0.05 n under the null) AND a
      simultaneous band from the joint group bootstrap (groups resampled independently in M and R, the same resampled
      groups for every bin, so the bin correlation is kept) fed to wsp.sim_band (studentised max over bins; family-wise
      level ~ 0.05).
  seeds: per-seed log ratios pooled with wsp.pooled_iv (mean +- t_df sqrt(sd^2/n + se_R^2), df = min(n - 1, G_R - 1)).
  labels: wsp.label_iv (deficit / excess / consistent / inconclusive), first_R by wsp.first_R.
For comparison every entry also carries N14 r2b's half-split interval half-width on the same file (wsp.summarize, then
c x se_pair with N14's own c = wsp.var_ratio(...)['crit']: T_BOUND = 5.42, or T_CONS = 12.71 as fallback) and the
ratio of the two widths.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
_wspec = importlib.util.spec_from_file_location('sgr_wsp', NEXT / 'why_spatial' / 'wsp.py')
if 'sgr_wsp' in sys.modules:
    wsp = sys.modules['sgr_wsp']
else:
    wsp = importlib.util.module_from_spec(_wspec); sys.modules['sgr_wsp'] = wsp; _wspec.loader.exec_module(wsp)
R_LIST = wsp.R_LIST
LIN_POS = tuple(f'I_R{R}' for R in R_LIST) + ('I_all',)
LIN_SIGNED = tuple(f'Ic_R{R}' for R in R_LIST)
SK_SHOW = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# ------------------------------------------------------------------------------------------------ per-group quantities

def sk_shells(S, g):
    """S [n, l, l//2+1] -> [n, J] Hermitian-weighted shell means of S over round(|n|) = j, j = 1..J = l/2."""
    n = np.rint(g.kmag * g.L / (2 * math.pi)).astype(int); out = np.zeros((len(S), g.J))
    for j in range(1, g.J + 1):
        m = n == j; w = g.w * m; out[:, j - 1] = (np.asarray(S, np.float64) * w).sum((1, 2)) / w.sum()
    return out


def group_quants(SkG, L):
    """SkG [n_agg, G, l, lh] -> {q: [n_agg, G]} for the linear quantities and Sk shells [n_agg, G, J]."""
    g = wsp.Geo(L); out = {q: [] for q in LIN_POS + LIN_SIGNED + ('m2C',)}; sk = []
    for a in range(SkG.shape[0]):
        q, _ = wsp.spec_quants(SkG[a], g)
        for k in out:
            out[k].append(q[k])
        sk.append(sk_shells(SkG[a], g))
    return {k: np.array(v) for k, v in out.items()}, np.array(sk)


# ------------------------------------------------------------------------------------------------ estimators

def welch_lr(xm, xr, level=0.95):
    """Log ratio of the group means of a positive quantity with the delta-method Welch interval (module docstring)."""
    xm, xr = np.asarray(xm, float), np.asarray(xr, float); Gm, Gr = len(xm), len(xr); mm, mr = xm.mean(), xr.mean()
    if not (mm > 0 and mr > 0):
        return dict(log_ratio=None, se=None, df=None, lo=None, hi=None, label=None)
    sm2 = xm.var(ddof=1) / (Gm * mm ** 2); sr2 = xr.var(ddof=1) / (Gr * mr ** 2); se = math.sqrt(sm2 + sr2)
    df = se ** 4 / (sm2 ** 2 / (Gm - 1) + sr2 ** 2 / (Gr - 1)) if se > 0 else float('inf')
    lr = math.log(mm / mr); hw = float(stats.t.ppf(0.5 + level / 2, df)) * se
    return dict(log_ratio=lr, se=se, se_ref=math.sqrt(sr2), df=df, lo=lr - hw, hi=lr + hw, half_width=hw, label=wsp.label_iv(lr - hw, lr + hw))


def welch_loglin(tm, tr, level=0.95):
    """Linear combination of logs of group means, model minus reference: est = sum_k c_k log mean(X_M,k) -
    sum_k c_k log mean(X_R,k); tm / tr = [(c_k, values [G])]. Delta method per run with the per-group linearisation
    u_g = sum_k c_k X_k,g / mean(X_k) (terms of one run share its groups, so their covariance is kept); Welch df.
    Used for heating - cooling differences and for ratios such as g(d) = A(d) / B (colour_resample)."""
    def run(t):
        mu = [float(np.mean(x)) for _, x in t]
        if any(not m > 0 for m in mu):
            return None
        G = len(t[0][1]); u = sum(c * np.asarray(x, float) / m for (c, x), m in zip(t, mu))
        return sum(c * math.log(m) for (c, _), m in zip(t, mu)), float(np.var(u, ddof=1)) / G, G
    a, b = run(tm), run(tr)
    if a is None or b is None:
        return dict(log_ratio=None, se=None, df=None, lo=None, hi=None, label=None)
    est = a[0] - b[0]; se = math.sqrt(a[1] + b[1])
    df = se ** 4 / (a[1] ** 2 / (a[2] - 1) + b[1] ** 2 / (b[2] - 1)) if se > 0 else float('inf'); hw = float(stats.t.ppf(0.5 + level / 2, df)) * se
    return dict(log_ratio=est, se=se, se_ref=math.sqrt(b[1]), df=df, lo=est - hw, hi=est + hw, half_width=hw, label=wsp.label_iv(est - hw, est + hw))


def label_resolved(lo, hi):
    """deficit / excess when the interval excludes 0, else 'unresolved' (no 'consistent' label: audit M3 - a fraction of
    I_L has no natural 'small' scale for increments and delta_frac)."""
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return 'excess' if lo > 0 else 'deficit' if hi < 0 else 'unresolved'


def welch_frac(qm, qr, Ir, level=0.95, conn=False):
    """f = (mean qm - mean qr) / mean Ir (Ir: the reference's per-group I_L) with the linearised Welch interval.
    Label: conn=True (I_conn(R)) -> wsp.label_conn semantics (N14 r2b, internal audit N14-2): 'consistent' only when
    the interval of the difference contains 0 and its half-width is <= 0.1 |I_conn,ref(R)|, 'inconclusive' always when
    the reference is not distinguished from 0 (its own Welch t interval contains 0); otherwise (delta_frac, shell
    increments) label_resolved: deficit / excess / unresolved (audit M3)."""
    qm, qr, Ir = (np.asarray(x, float) for x in (qm, qr, Ir)); Gm, Gr = len(qm), len(qr); Ib = Ir.mean()
    f = (qm.mean() - qr.mean()) / Ib; um = qm / Ib; ur = -(qr + f * Ir) / Ib
    sm2 = um.var(ddof=1) / Gm; sr2 = ur.var(ddof=1) / Gr; se = math.sqrt(sm2 + sr2)
    df = se ** 4 / (sm2 ** 2 / (Gm - 1) + sr2 ** 2 / (Gr - 1)) if se > 0 else float('inf'); hw = float(stats.t.ppf(0.5 + level / 2, df)) * se
    o = dict(frac=f, se=se, df=df, lo=f - hw, hi=f + hw, half_width=hw)
    if conn:
        Qr = float(qr.mean()); near0 = bool(abs(Qr) <= float(stats.t.ppf(0.5 + level / 2, Gr - 1)) * qr.std(ddof=1) / math.sqrt(Gr))
        o.update(ref=Qr, ref_near_zero=near0, label=wsp.label_conn(f * Ib, hw * Ib, Qr, near0, Ib))
    else:
        o['label'] = label_resolved(f - hw, f + hw)
    return o


def boot_lr_bins(xm, xr, nboot, rs):
    """xm [n_bin, G_M], xr [n_bin, G_R] -> (point lr [n_bin], replicates [n_bin, nboot]) of the log ratio of group means;
    groups resampled independently in the two runs, the same resampled groups for every bin."""
    xm, xr = np.asarray(xm, float), np.asarray(xr, float); Gm, Gr = xm.shape[1], xr.shape[1]
    im = rs.randint(0, Gm, (nboot, Gm)); ir = rs.randint(0, Gr, (nboot, Gr))
    with np.errstate(all='ignore'):
        lp = np.log(xm.mean(1)) - np.log(xr.mean(1))
        lb = np.log(xm[:, im].mean(2)) - np.log(xr[:, ir].mean(2))
    return lp, lb


def seed_of(*lab):
    import hashlib
    return int.from_bytes(hashlib.sha256(repr(lab).encode()).digest()[:4], 'little')


# ------------------------------------------------------------------------------------------------ runs and comparisons

def load_run(path, cfg, study, nboot_hs=200):
    """Group quantities of one file, the N14 r2 half-split view of the same file (wsp.summarize), and the identity check
    mean over groups == full-sample spectral quantity (max |difference| / I_L over quantities and aggregates; the full
    spectrum Sk is stored as float32, SkG as float64)."""
    d = np.load(path, allow_pickle=False); nm = wsp.parse_name(path)
    if 'SkG' not in d.files:
        raise RuntimeError(f'{path}: no group record (SkG)')
    if list(d['SkG_aggs']) != list(wsp.AGGS):
        raise RuntimeError(f'{path}: aggregate list differs from wsp.AGGS')
    Q, SK = group_quants(d['SkG'], nm['L'])
    hs = wsp.summarize(dict(path=str(path), cfg=cfg, study=study, nboot=nboot_hs))
    full = hs['spec']['full']; dev = 0.; IL = np.abs(np.asarray(full['I_all'], float))
    for q in LIN_POS + LIN_SIGNED:   # deviation relative to the aggregate's I_L (I_conn is a difference of large terms; Sk is stored as float32)
        a, b = Q[q].mean(1), np.asarray(full[q], float)
        dev = max(dev, float(np.nanmax(np.abs(a - b) / IL)))
    return dict(nm=nm, Q=Q, SK=SK, G=int(d['SkG'].shape[1]), hs=hs, identity_maxrel=dev)


def compare(M, Rf, nboot, key):
    """One model run vs the reference run (same study, P, L)."""
    ia = {a: i for i, a in enumerate(wsp.AGGS)}; o = dict(G_model=M['G'], G_ref=Rf['G'], spectral={}, connected={}, delta_frac={}, increments={}, sk={}, bins={}, first_R={})
    hm, hr = wsp.hs_scale(M['hs']), wsp.hs_scale(Rf['hs'])
    crit = wsp.var_ratio(M['hs'], Rf['hs'])['crit']   # N14 r2b's own critical value per aggregate (T_BOUND, or T_CONS as fallback)
    for q in LIN_POS:
        o['spectral'][q] = {}
        for a in wsp.MAIN_AGGS:
            e = welch_lr(M['Q'][q][ia[a]], Rf['Q'][q][ia[a]])
            if q != 'I_all':   # N14 r2's interval on the same files, for the width comparison
                D = lambda r, h: (math.log(r['hs']['spec']['A'][q][ia[a]]) - math.log(r['hs']['spec']['B'][q][ia[a]])) * h
                try:
                    hw_hs = float(crit[ia[a]]) * math.hypot(D(M, hm), D(Rf, hr)); e.update(halfsplit_half_width=hw_hs, width_ratio=_f(e['half_width'] / hw_hs) if e['half_width'] and hw_hs else None)
                except ValueError:
                    pass
            o['spectral'][q][a] = e
    IL = lambda r, a: r['Q']['I_all'][ia[a]]
    for a in wsp.MAIN_AGGS:
        o['connected'][a] = {q: welch_frac(M['Q'][q][ia[a]], Rf['Q'][q][ia[a]], IL(Rf, a), conn=True) for q in LIN_SIGNED}
        o['delta_frac'][a] = {str(R): welch_frac(M['Q'][f'I_R{R}'][ia[a]], Rf['Q'][f'I_R{R}'][ia[a]], IL(Rf, a)) for R in R_LIST}
        prev_m = prev_r = 0.; inc = {}
        for R in R_LIST:
            qm, qr = M['Q'][f'I_R{R}'][ia[a]], Rf['Q'][f'I_R{R}'][ia[a]]
            inc[str(R)] = welch_frac(qm - prev_m, qr - prev_r, IL(Rf, a)); prev_m, prev_r = qm, qr
        o['increments'][a] = inc
        o['sk'][a] = {str(j): welch_lr(M['SK'][ia[a]][:, j - 1], Rf['SK'][ia[a]][:, j - 1]) for j in range(1, M['SK'].shape[2] + 1)}
        fa, fb = wsp.first_R({R: o['spectral'][f'I_R{R}'][a]['label'] for R in R_LIST}); o['first_R'][a] = dict(first_nonconsistent=fa, first_resolved=fb)
    o['heat_minus_cool'] = {q: welch_loglin([(1, M['Q'][q][ia['heat']]), (-1, M['Q'][q][ia['cool']])], [(1, Rf['Q'][q][ia['heat']]), (-1, Rf['Q'][q][ia['cool']])])
                            for q in ('I_all', 'I_R8', 'I_R24')}
    bi = [ia[b] for b in wsp.BIN_AGGS]; rs = np.random.RandomState(seed_of('sgr_bins', *key))
    for q in ('I_all', 'I_R8', 'I_R24'):
        lp, lb = boot_lr_bins(M['Q'][q][bi], Rf['Q'][q][bi], nboot, rs); band = wsp.sim_band(lp, lb)
        pw = [welch_lr(M['Q'][q][i], Rf['Q'][q][i]) for i in bi]
        o['bins'][q] = dict(simultaneous=band, pointwise_welch=dict(log_ratio=[_f(e['log_ratio']) for e in pw], lo=[_f(e['lo']) for e in pw], hi=[_f(e['hi']) for e in pw],
                                                                   n_flagged=int(sum(e['label'] in ('deficit', 'excess') for e in pw)), expected_null_max=0.05 * len(pw)))
    return o


def pool(comps, getter):
    """Seed-pooled log ratio (wsp.pooled_iv with df_ref = G_R - 1); getter(c) -> welch_lr entry."""
    es = [getter(c) for c in comps]; x = np.array([np.nan if e['log_ratio'] is None else e['log_ratio'] for e in es]); ok = np.isfinite(x)
    if ok.sum() < 2:
        return dict(n=int(ok.sum()), mean=_f(x[ok].mean()) if ok.any() else None)
    ser = float(np.nanmedian([e['se_ref'] for e in es if e.get('se_ref') is not None])); r = wsp.pooled_iv(x[ok], ser, comps[0]['G_ref'] - 1)
    return dict(n=int(ok.sum()), mean=_f(x[ok].mean()), sd=_f(x[ok].std(ddof=1)), **r)


def reference_null(Rf, nboot, key, nsplit=50):
    """Real-data null calibration (audit MINOR 3): the reference run's G groups split at random into two halves (same
    run, same law); the half-vs-half comparison has no true difference. Per split: I(R) Welch labels (window; a
    resolved deficit/excess is a false positive), pointwise Welch flags over the 20 phase bins of I_L, and whether the
    simultaneous band (joint group bootstrap + wsp.sim_band) flags any bin. Reports the rates over nsplit splits
    (splits overlap, so the rates are descriptive with an MC error of order sqrt(p (1 - p) / nsplit) or larger)."""
    ia = {a: i for i, a in enumerate(wsp.AGGS)}; G = Rf['G']; rs = np.random.RandomState(seed_of('sgr_null', *key)); bi = [ia[b] for b in wsp.BIN_AGGS]
    fp_R = {R: 0 for R in R_LIST}; any_band = 0; pw = 0; n_pw = 0
    for _ in range(nsplit):
        p = rs.permutation(G); A, B = p[:G // 2], p[G // 2:2 * (G // 2)]
        for R in R_LIST:
            x = Rf['Q'][f'I_R{R}'][ia['window']]; e = welch_lr(x[A], x[B]); fp_R[R] += e['label'] in ('deficit', 'excess')
        q = Rf['Q']['I_all'][bi]; lp, lb = boot_lr_bins(q[:, A], q[:, B], nboot, rs); any_band += bool(wsp.sim_band(lp, lb).get('any_flagged'))
        for i in range(len(bi)):
            e = welch_lr(q[i, A], q[i, B]); pw += e['label'] in ('deficit', 'excess'); n_pw += 1
    return dict(n_splits=nsplit, groups_per_half=G // 2, I_R_false_positive_rate={str(R): fp_R[R] / nsplit for R in R_LIST},
                band_familywise_rate=any_band / nsplit, pointwise_bin_rate=pw / max(n_pw, 1), nominal=0.05)


def family_of(cfg, e):
    """Family name of a role: role_map 'family' (spatial_groups, failed_spatial) or the arm's view (colour_resample)."""
    return e.get('family') or cfg['arms'][e['arm']]['view']


IDENTITY_TOL = 1e-5


class IdentityFailure(RuntimeError):
    pass


def check_identity(x, what):
    """Each run's group-mean vs full-spectrum deviation is checked AS SOON AS it is computed (Audit r2-B N14b-M01): a
    non-finite or >= IDENTITY_TOL value stops the analysis (a NaN can no longer hide inside max())."""
    x = float(x)
    if not math.isfinite(x) or x >= IDENTITY_TOL:
        raise IdentityFailure(f'group/full spectrum identity failed for {what}: max |dev| / I_L = {x}')
    return x


def reject_bad_identity(res):
    """Gate before a normal report is written (Audit r2-B N14b-M01; repair_candidates.reject_bad_identity)."""
    x = float(res.get('identity_maxrel', float('nan')))
    if res.get('identity_ok') is not True or not math.isfinite(x) or x >= IDENTITY_TOL:
        raise IdentityFailure(f'group/full spectrum identity failed: maxrel={x}')


def verify_lock(out):
    """Before any truth file is read (audit MINOR 4): LOCK.json verifies and the truth manifest belongs to it."""
    if str(NEXT / 'headtohead') not in sys.path:
        sys.path.insert(0, str(NEXT / 'headtohead'))
    from h2hlib import lock
    v = lock.verify(out / 'LOCK.json', out); tmf = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tmf['ok']:
        raise RuntimeError(f'integrity failed: lock {json.dumps(v)[:400]} truth manifest {tmf}')
    return dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tmf.get('manifest_sha256'))


def analyse(out, nboot=2000, verify=True):
    out = Path(out); integrity = verify_lock(out) if verify else None
    cfg = json.loads((out / 'cfg_effective.json').read_text()); L = cfg['target_L']
    rm = {r: dict(e, family=family_of(cfg, e)) for r, e in cfg['role_map'].items()}
    res = dict(meta=dict(out=str(out), L=L, G=cfg['groups']['G'], nboot=nboot, R_list=list(R_LIST), wsp_sha256=__import__('hashlib').sha256((NEXT / 'why_spatial' / 'wsp.py').read_bytes()).hexdigest(),
                         aggs=list(wsp.MAIN_AGGS), definitions=__doc__, integrity=integrity), P={}, identity_maxrel=0.)
    sc = json.loads((out / 'score.json').read_text()) if (out / 'score.json').exists() else None
    for r in cfg['periods']:
        P = r['P']; Rf = load_run(out / 'truth' / f'truth_P{P}_L{L}.npz', cfg, 'sgr'); res['identity_maxrel'] = max(res['identity_maxrel'], check_identity(Rf['identity_maxrel'], f'truth P{P}'))
        st = lambda k: None if sc is None else ((sc['P'][str(P)]['models'].get(k) or sc['P'][str(P)]['truth'].get(k) or {}).get('stationarity') or {}).get('passed')
        blk = dict(reference=dict(G=Rf['G'], stationary=st(str(L)), null_halves=reference_null(Rf, min(nboot, 400), ('ref', P, L))), units={}, families={})
        for role, e in sorted(rm.items()):
            f = out / 'pred' / f'{role}_P{P}_L{L}.npz'
            M = load_run(f, cfg, 'sgr'); res['identity_maxrel'] = max(res['identity_maxrel'], check_identity(M['identity_maxrel'], f'{role} P{P}'))
            c = compare(M, Rf, nboot, (role, P, L)); c.update(role=role, family=e['family'], seed=e['seed'], stationary=st(f'{role}_L{L}'))
            blk['units'][role] = c
        for fam in sorted({e['family'] for e in rm.values()}):
            cs = [c for c in blk['units'].values() if c['family'] == fam]; F = dict(seeds=sorted(c['seed'] for c in cs), n_stationary=sum(c['stationary'] is True for c in cs), spectral={}, sk={})
            for a in wsp.MAIN_AGGS:
                F['spectral'][a] = {q: pool(cs, lambda c: c['spectral'][q][a]) for q in LIN_POS}
                F['sk'][a] = {j: pool(cs, lambda c: c['sk'][a][j]) for j in map(str, SK_SHOW) if j in cs[0]['sk'][a]}
                lab = {R: F['spectral'][a][f'I_R{R}'].get('label') for R in R_LIST}; fa, fb = wsp.first_R(lab)
                F.setdefault('first_R', {})[a] = dict(first_nonconsistent=fa, first_resolved=fb)
            blk['families'][fam] = F
        res['P'][str(P)] = blk
    res['identity_ok'] = bool(res['identity_maxrel'] < 1e-5)
    return res


def _iv(e, d=3, key='log_ratio'):
    if not e or e.get(key) is None:
        return '-'
    s = f"{e[key]:+.{d}f}"
    if e.get('lo') is not None:
        s += f" [{e['lo']:+.{d}f}, {e['hi']:+.{d}f}]"
    return s + {'deficit': ' D', 'excess': ' E', 'inconclusive': ' ?', 'consistent': '', 'unresolved': ''}.get(e.get('label'), '')


def report(res):
    o = ['# N14b: group-level spatial comparison (log ratio model / reference; window aggregate)', '',
         f"G = {res['meta']['G']} chain groups per run. Unit intervals: delta-method Welch t; family rows: seed-pooled (wsp.pooled_iv, df = min(n - 1, G - 1)). "
         f"D = deficit, E = excess, ? = inconclusive. Identity check (group mean vs full spectrum): max |dev| / I_L {res['identity_maxrel']:.2e}.", '']
    for P, b in sorted(res['P'].items(), key=lambda x: int(x[0])):
        o += [f"## P = {P} (reference stationary: {b['reference']['stationary']})", '', '### I(R)', '',
              '| model | seeds (n_st) | ' + ' | '.join(f'R <= {R}' for R in R_LIST) + ' | I_L | first R |', '|---|---|' + '---|' * (len(R_LIST) + 2)]
        for fam, F in b['families'].items():
            w = F['spectral']['window']
            o.append(f"| {fam} (pooled) | {len(F['seeds'])} ({F['n_stationary']}) | " + ' | '.join(_iv(w[f'I_R{R}'], key='mean') for R in R_LIST) + f" | {_iv(w['I_all'], key='mean')} | {F['first_R']['window']['first_nonconsistent']} |")
        for role, c in b['units'].items():
            w = c['spectral']; o.append(f"| {c['family']} s{c['seed']} | 1 ({int(c['stationary'] is True)}) | " + ' | '.join(_iv(w[f'I_R{R}']['window']) for R in R_LIST)
                                         + f" | {_iv(w['I_all']['window'])} | {c['first_R']['window']['first_nonconsistent']} |")
        o += ['', '### Width of the unit interval relative to N14 r2 half-split (window, median over seeds)', '', '| R | ' + ' | '.join(str(R) for R in R_LIST) + ' |', '|---|' + '---|' * len(R_LIST)]
        wr = [np.nanmedian([np.nan if c['spectral'][f'I_R{R}']['window'].get('width_ratio') is None else c['spectral'][f'I_R{R}']['window']['width_ratio'] for c in b['units'].values()]) for R in R_LIST]
        o.append('| group / half-split | ' + ' | '.join('-' if not np.isfinite(x) else f'{x:.2f}' for x in wr) + ' |')
        o += ['', '### Shell increments of (I_model - I_ref) / I_ref,L (window, per seed)', '', '| model | ' + ' | '.join(f'<= {R}' for R in R_LIST) + ' |', '|---|' + '---|' * len(R_LIST)]
        for role, c in b['units'].items():
            o.append(f"| {c['family']} s{c['seed']} | " + ' | '.join(_iv(c['increments']['window'][str(R)], key='frac').replace(' unresolved', '') for R in R_LIST) + ' |')
        o += ['', '### S(k) shells (window, pooled); k = 2 pi j / L', '', '| model | ' + ' | '.join(f'j = {j}' for j in SK_SHOW) + ' |', '|---|' + '---|' * len(SK_SHOW)]
        for fam, F in b['families'].items():
            o.append(f"| {fam} | " + ' | '.join(_iv(F['sk']['window'].get(str(j)), key='mean') for j in SK_SHOW) + ' |')
        nh = b['reference']['null_halves']
        o += ['', f"### Real-data null (reference groups split in halves, {nh['n_splits']} splits, {nh['groups_per_half']} groups each; nominal 0.05)", '',
              'false-positive rate of I(R) labels: ' + ', '.join(f"R <= {R}: {v:.2f}" for R, v in nh['I_R_false_positive_rate'].items())
              + f"; simultaneous band family-wise: {nh['band_familywise_rate']:.2f}; pointwise bins: {nh['pointwise_bin_rate']:.3f}"]
        o += ['', '### Phase bins (I_L): simultaneous band flags / pointwise Welch flags (null mean at most)', '']
        for role, c in b['units'].items():
            s = c['bins']['I_all']; o.append(f"- {c['family']} s{c['seed']}: simultaneous {s['simultaneous']['n_flagged']} of {s['simultaneous']['n_valid']}; pointwise {s['pointwise_welch']['n_flagged']} (<= {s['pointwise_welch']['expected_null_max']:.1f})")
        o.append('')
    return '\n'.join(o) + '\n'


def stage_plot(dest):
    """One column per period: pooled I_model(R) / I_ref(R) with its interval per family (fixed categorical order), and
    the per-seed unit values as light points. Dotted R = 12 (axial half-width of the L = 24 training torus; its largest
    radial separation is 12 sqrt2 = 16.97), dashed R = 24 (training side length)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    res = json.loads((Path(dest) / 'sgr.json').read_text()); Ps = sorted(res['P'], key=int); R = np.array(R_LIST, float)
    PAL = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948'); INK, MUTED, GRID = '#0b0b0b', '#52514e', '#d9d8d2'
    fams = sorted({f for b in res['P'].values() for f in b['families']}); col = dict(zip(fams, PAL))
    fig, ax = plt.subplots(1, len(Ps), figsize=(max(3.8 * len(Ps), 5), 3.8), squeeze=False, facecolor='#fcfcfb')
    for j, P in enumerate(Ps):
        a = ax[0, j]; b = res['P'][P]
        for i, (fam, F) in enumerate(b['families'].items()):
            w = F['spectral']['window']; nan = lambda v: np.nan if v is None else v; x = R * (1 + 0.03 * (i - (len(fams) - 1) / 2))
            m = np.array([nan(w[f'I_R{r}'].get('mean')) for r in R_LIST]); lo = np.array([nan(w[f'I_R{r}'].get('lo')) for r in R_LIST]); hi = np.array([nan(w[f'I_R{r}'].get('hi')) for r in R_LIST])
            for c in b['units'].values():
                if c['family'] == fam:
                    a.plot(x, np.exp([nan(c['spectral'][f'I_R{r}']['window']['log_ratio']) for r in R_LIST]), color=col[fam], alpha=0.25, lw=1)
            a.errorbar(x, np.exp(m), yerr=[np.exp(m) - np.exp(lo), np.exp(hi) - np.exp(m)], color=col[fam], marker='o', ms=4, lw=2, elinewidth=1, label=fam)
        a.axhline(1, color=MUTED, lw=0.8); a.axvline(12, color=MUTED, lw=0.8, ls=':'); a.axvline(24, color=MUTED, lw=0.8, ls='--'); a.set_xscale('log')
        a.set_xticks(R_LIST); a.set_xticklabels([str(r) for r in R_LIST], fontsize=8); a.minorticks_off(); a.set_title(f'P = {P}', fontsize=10, color=INK); a.set_xlabel('R (micro lattice units)', color=INK)
        for s_ in ('top', 'right'):
            a.spines[s_].set_visible(False)
        a.grid(True, axis='y', color=GRID, lw=0.5); a.set_axisbelow(True); a.tick_params(colors=MUTED, labelcolor=INK)
    ax[0, 0].set_ylabel('I_model(R) / I_ref(R), window', color=INK); h, lb = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc='lower center', ncol=max(len(fams), 1), frameon=False, fontsize=8); fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(Path(dest) / 'fig_sgr.pdf'); fig.savefig(Path(dest) / 'fig_sgr.png', dpi=110); print(Path(dest) / 'fig_sgr.pdf')


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['run', 'plot']); ap.add_argument('--out'); ap.add_argument('--dest', default=str(HERE / 'SGR'))
    ap.add_argument('--nboot', type=int, default=2000); a = ap.parse_args(argv); dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'run':
        try:
            res = analyse(a.out, a.nboot); reject_bad_identity(res)
        except IdentityFailure as e:   # no normal report; a failure record instead; stale reports are not plotted
            _atomic(dest / 'identity_failure.json', json.dumps(dict(error=str(e), out=str(a.out)), indent=1))
            for f in ('sgr.json', 'sgr.md'):
                if (dest / f).exists():
                    os.replace(dest / f, dest / f'{f}.superseded')
            print('REFUSED:', e, flush=True); return 2
        (dest / 'identity_failure.json').unlink(missing_ok=True)
        _atomic(dest / 'sgr.json', json.dumps(res, indent=1, default=_f)); md = report(res); _atomic(dest / 'sgr.md', md); print(md)
    else:
        if (dest / 'identity_failure.json').exists() or not (dest / 'sgr.json').exists():
            print('REFUSED: no valid sgr.json (identity failure or missing)', flush=True); return 2
        reject_bad_identity(json.loads((dest / 'sgr.json').read_text())); stage_plot(dest)
    return 0


def _atomic(path, text):
    tmp = Path(str(path) + f'.{os.getpid()}.tmp'); tmp.write_text(text); os.replace(tmp, path)


if __name__ == '__main__':
    sys.exit(main())
