"""Selection and confirmatory analysis (F06/M7, F08). Pure numpy/scipy; no GPU; tested on synthetic factorials.

Estimand (stated in PREREGISTRATION_DRAFT.md): effects on THIS fixed grid of structures, conditional on the one training data
set, the one reference pool and the one truth set; replicate unit = training seed. Round 2 (N2): a seed is a BLOCK shared by
all structures (same pre / fine minibatch order and calibration frames for every structure of one seed), so seed effects can
be common to all cells. All tests therefore treat seed as a random block:
  C1, C2, C4: per-seed mean over the fixed structures of the paired difference, one-sample t with df = n_seeds - 1;
  C3: F = MS(ar:rf) / MS(seed x ar:rf) (randomised-block error term), df = ((A-1)(R-1), (A-1)(R-1)(S-1));
  C5: per-seed mean slope over the prespecified structures, t with df = n_seeds - 1.
These are exact under block-normal errors whatever the seed-block variance (tests/test_analysis.py reproduces the round-2
verifier's simulation: type-I stays at 0.05 for rho_b up to 0.5). Evaluation rollouts use common random numbers only across
ARMS of one structure (run.eval_label), so cross-structure correlation from shared rollout streams is removed at the source.
The fixed-effects (structure x seed residual) statistics are still reported as 'fe_*' for comparison but are not used.
The common-truth / common-reference uncertainty is reported separately by a shared chain bootstrap (common_truth_bootstrap).

Primary metrics (fixed practical scales, no log ratios at 0):
  P1 = D_L(U4)   RMS over the 9 evaluation temperatures of U4_emu - U4_truth (absolute U4 units)
  P2 = |E_L(Tc)| = 100 * |<m2>_emu / <m2>_truth - 1| at Tc (percentage points)
Families (Holm over the five p-values, alpha 0.05):
  C1  R1 contrast, P1 at stage-B size: d = P1(r1 arm) - P1(control arm), paired by structure x seed; H1: mean d < 0
  C2  same for P2
  C3  ar x rf interaction at stage-A size L64 on y = log(P1 + floor0) (floor0 = equal-sample floor of the truth, fixed before
      results), balanced fixed-effects ANOVA over rf x ar x hist cells with seed replicates; F test of the ar:rf term
  C4  memory equivalence (TOST) in ar=4, rf>=5 cells at L64: d = mean_{hist>1} P1 - P1(hist=1), margin +-delta_hist
  C5  size stability (non-inferiority) of the PRESPECIFIED stage-B structures x r1 arm (A07): per seed, the mean over those
      structures of the OLS slope of (P1_L - floor_L) on log2 L (L = 16, 32, 64, 128); H1: mean slope < delta_slope. The
      L24-selected cell's slope is descriptive only (analyze(...)['selected_slope'], outside Holm).
A family is evaluated only if every required model is present and finite; otherwise it is reported 'incomplete' with the list
of missing models (no survivor-only result). Failed / non-finite models count as failing the cell-pass rule.
"""
import math
import numpy as np
from scipy import stats


# ------------------------------------------------------------------ helpers
FAMILY = ('C1', 'C2', 'C3', 'C4', 'C5')


def holm(pvals, family=FAMILY, alpha=0.05):
    """Holm over a FIXED prespecified family (A04): every member must have a finite p ('ok'); otherwise holm_status is
    'incomplete', no hypothesis is rejected and adjusted p-values are None. The family size never shrinks."""
    complete = all(pvals.get(k) is not None and np.isfinite(pvals.get(k)) for k in family)
    out = {k: dict(p=pvals.get(k), p_holm=None, reject=None) for k in family}
    if not complete:
        return dict(holm_status='incomplete', m=len(family), missing=[k for k in family if out[k]['p'] is None], **out)
    items = sorted(family, key=lambda k: pvals[k])
    m, prev, stop = len(family), 0., False
    for i, k in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * pvals[k]))
        prev = adj
        rej = (adj < alpha) and not stop
        stop = stop or not rej
        out[k] = dict(p=pvals[k], p_holm=adj, reject=bool(rej))
    return dict(holm_status='complete', m=m, **out)


def zero_se(status_dict, effect, note):
    """A04 zero-SE policy: identical values across seeds (deterministic / degenerate contrast) give no test. Status
    'degenerate', effect reported, no p-value, never 'ok'."""
    d = dict(status_dict)
    d.update(status='degenerate', effect=effect, p=None, note=note)
    return d


def fixed_effects_mean(d):
    """d: dict cell -> list of seed values (all finite). Model d_ks = mu + a_k + e (sum a_k = 0, balanced or not).
    mu = mean of cell means; SE from the pooled within-cell variance. Returns mu, se, df."""
    cells = list(d)
    K = len(cells)
    means = np.array([np.mean(d[c]) for c in cells])
    n = np.array([len(d[c]) for c in cells])
    ss = sum(((np.asarray(d[c]) - np.mean(d[c])) ** 2).sum() for c in cells)
    df = int(n.sum() - K)
    if df <= 0:
        return float(means.mean()), float('nan'), df
    s2 = ss / df
    se = math.sqrt(s2 * np.sum(1.0 / n) / K ** 2)
    return float(means.mean()), se, df


# ------------------------------------------------------------------ selector (L <= 24 information only)
def select(rows, scfg):
    """rows: val.json dicts (struct, arm, seed, val{R_L24, R_unbiased_se_L24}, val_nll, val_nll_Tc).
    scfg: candidate_arms, required_seeds, size (24), tie_k, nll_control (arm -> its NLL control arm), delta_nll.
    Rule: cell score = mean over seeds of R_unbiased(L24); cell SE = sqrt(var_seeds/n + mean(se_mc^2)/n). Cells with a missing
    seed or a non-finite value are ineligible. R1 cells whose seed-mean held-out NLL at Tc exceeds that of their NLL control
    cell (same structure) by more than delta_nll are inadmissible. Best = min score; cells within tie_k * sqrt(SE_best^2 +
    SE_cell^2) of the best form a tie set, resolved by lower held-out NLL at Tc, then by name."""
    L = int(scfg.get('size', 24))
    req = set(scfg['required_seeds'])
    cand = set(scfg['candidate_arms'])
    cells = {}
    for r in rows:
        if r['arm'] not in cand:
            continue
        cells.setdefault((r['struct'], r['arm']), {})[r['seed']] = r
    table, inel = {}, {}
    for (sn, an), by in cells.items():
        key = f'{sn}|{an}'
        if set(by) != req:
            inel[key] = f'seeds {sorted(by)} != {sorted(req)}'
            continue
        R = np.array([by[s]['val'][f'R_L{L}'] for s in sorted(req)], float)
        se = np.array([by[s]['val'].get(f'R_unbiased_se_L{L}', np.nan) for s in sorted(req)], float)
        nll = np.array([by[s].get('val_nll_Tc', np.nan) for s in sorted(req)], float)
        if not (np.isfinite(R).all() and np.isfinite(nll).all()):
            inel[key] = 'non-finite'
            continue
        n = len(R)
        mc = float(np.nanmean(se ** 2)) if np.isfinite(se).any() else 0.0
        vs = float(R.var(ddof=1)) if n > 1 else 0.0          # one seed: only Monte-Carlo SE
        table[key] = dict(struct=sn, arm=an, score=float(R.mean()), se=float(math.sqrt(vs / n + mc / n)),
                          nll_Tc=float(nll.mean()), R_seeds=R.tolist())
    ctrl = scfg.get('nll_control', {})
    dn = float(scfg.get('delta_nll', np.inf))
    for key, c in table.items():
        if c['arm'] in ctrl:
            k2 = f'{c["struct"]}|{ctrl[c["arm"]]}'
            if k2 not in table:        # A03: an R1 cell is admissible only if its NLL control cell is complete and finite
                c['inadmissible'] = f'control missing ({k2}: {inel.get(k2, "no val rows")})'
            elif c['nll_Tc'] - table[k2]['nll_Tc'] > dn:
                c['inadmissible'] = f'NLL degradation {c["nll_Tc"] - table[k2]["nll_Tc"]:.4f} > {dn}'
    ok = {k: v for k, v in table.items() if 'inadmissible' not in v}
    if not ok:
        return dict(chosen=None, table=table, ineligible=inel, rule=scfg)
    best = min(ok, key=lambda k: ok[k]['score'])
    tk = float(scfg.get('tie_k', 1.0))
    ties = [best] + [k for k, v in ok.items() if k != best and
                     v['score'] <= ok[best]['score'] + tk * math.sqrt(ok[best]['se'] ** 2 + v['se'] ** 2)]
    chosen = sorted(ties, key=lambda k: (ok[k]['nll_Tc'], k))[0]
    return dict(chosen=dict(struct=ok[chosen]['struct'], arm=ok[chosen]['arm'], score=ok[chosen]['score'], key=chosen),
                tie_set=sorted(ties), table=table, ineligible=inel, rule=scfg)


# ------------------------------------------------------------------ confirmatory families
def _get(tab, sn, an, seed, L, key):
    v = tab.get((sn, an, seed, L), {}).get(key)
    return None if v is None or not np.isfinite(v) else float(v)


def seed_block_t(d, seeds):
    """d: dict cell -> list of per-seed values (aligned with seeds). Per-seed mean over cells, one-sample t (df = S - 1)."""
    m = np.array([np.mean([d[c][q] for c in d]) for q in range(len(seeds))])
    S = len(m)
    if S < 2:
        return float(m.mean()) if S else float('nan'), float('nan'), 0
    return float(m.mean()), float(m.std(ddof=1) / math.sqrt(S)), S - 1


def c_contrast(tab, structs, arm, ctrl, seeds, L, key):
    """C1/C2: one-sided test of mean(P(arm) - P(ctrl)) < 0 over fixed structures, seed as random block."""
    d, missing = {}, []
    for sn in structs:
        vals = []
        for s in seeds:
            a, b = _get(tab, sn, arm, s, L, key), _get(tab, sn, ctrl, s, L, key)
            if a is None or b is None:
                missing.append((sn, s))
            else:
                vals.append(a - b)
        d[sn] = vals
    if missing:
        return dict(status='incomplete', missing=missing)
    fe = fixed_effects_mean(d)
    mu, se, df = seed_block_t(d, seeds)
    if df <= 0:
        return dict(status='insufficient_df', effect=mu, df=df)
    if not (se > 0):
        return zero_se(dict(se=se, df=df), mu, 'all per-seed means identical: no seed variability, no test')
    t = mu / se
    return dict(status='ok', effect=mu, se=se, df=df, t=t, p=float(stats.t.cdf(t, df)),
                ci90=[mu - stats.t.ppf(0.95, df) * se, mu + stats.t.ppf(0.95, df) * se], fe_se=fe[1], fe_df=fe[2])


def c3_interaction(tab, design, arm, seeds, L, floor0, key='P1'):
    """y = log(P1 + floor0), balanced rf x ar x hist x seed. ar:rf interaction tested against the seed x ar:rf interaction
    (seed = random block; y averaged over hist inside each seed). The fixed-effects F (residual over seeds) is kept as fe_*."""
    rfs, ars, hs = design['rf'], design['ar'], design['hist']
    Y = np.full((len(rfs), len(ars), len(hs), len(seeds)), np.nan)
    missing = []
    for i, rf in enumerate(rfs):
        for j, ar in enumerate(ars):
            for k, hh in enumerate(hs):
                for q, s in enumerate(seeds):
                    v = _get(tab, f'rf{rf}_ar{ar}_h{hh}', arm, s, L, key)
                    if v is None:
                        missing.append((rf, ar, hh, s))
                    else:
                        Y[i, j, k, q] = math.log(v + floor0)
    if missing:
        return dict(status='incomplete', missing=missing)
    n = len(seeds)
    cell = Y.mean(3)
    g = cell.mean()
    m_ij = cell.mean(2)
    m_i, m_j = cell.mean((1, 2)), cell.mean((0, 2))
    inter = m_ij - m_i[:, None] - m_j[None, :] + g
    ss_int = n * len(hs) * (inter ** 2).sum()
    df_int = (len(rfs) - 1) * (len(ars) - 1)
    ss_res = ((Y - cell[..., None]) ** 2).sum()
    df_res = Y.size - cell.size
    # randomised-block error: seed x (rf, ar) interaction of the hist-averaged values
    Z = Y.mean(2)                                                  # [rf, ar, seed]
    zr, za, zs, zra = Z.mean((1, 2)), Z.mean((0, 2)), Z.mean((0, 1)), Z.mean(2)
    zrs, zas = Z.mean(1), Z.mean(0)
    resid = Z - zra[..., None] - zrs[:, None, :] - zas[None] + zr[:, None, None] + za[None, :, None] + zs[None, None, :] - Z.mean()
    ss_err = len(hs) * (resid ** 2).sum()
    df_err = df_int * (n - 1)
    if df_err <= 0:
        return dict(status='insufficient_df', df=(df_int, df_err))
    F = (ss_int / df_int) / (ss_err / df_err)
    fe = (ss_int / df_int) / (ss_res / df_res) if df_res > 0 else float('nan')
    return dict(status='ok', F=float(F), df=(df_int, df_err), p=float(stats.f.sf(F, df_int, df_err)),
                fe_F=float(fe), fe_df=(df_int, df_res), interaction_table=inter.tolist(), cell_means=cell.tolist())


def c4_tost(tab, rfs, arm, seeds, L, delta, key='P1', hists=(1, 2, 3, 4), ar=4):
    d, missing = {}, []
    for rf in rfs:
        vals = []
        for s in seeds:
            v = [_get(tab, f'rf{rf}_ar{ar}_h{hh}', arm, s, L, key) for hh in hists]
            if any(x is None for x in v):
                missing.append((rf, s))
            else:
                vals.append(np.mean(v[1:]) - v[0])
        d[rf] = vals
    if missing:
        return dict(status='incomplete', missing=missing)
    if not np.isfinite(delta):
        return dict(status='incomplete', missing=['delta (floor not available)'])
    mu, se, df = seed_block_t(d, seeds)
    if df <= 0:
        return dict(status='insufficient_df', effect=mu, df=df)
    if not (se > 0):
        return zero_se(dict(se=se, df=df, delta=delta), mu, 'all per-seed differences identical: no test')
    p_lo = stats.t.sf((mu + delta) / se, df)          # H0: mu <= -delta
    p_hi = stats.t.cdf((mu - delta) / se, df)         # H0: mu >= +delta
    return dict(status='ok', effect=mu, se=se, df=df, delta=delta, p=float(max(p_lo, p_hi)),
                ci90=[mu - stats.t.ppf(0.95, df) * se, mu + stats.t.ppf(0.95, df) * se])


def slope_of(pts):
    """OLS slope of (P1 - floor) on log2 L for pts = [(L, P1, floor), ...]."""
    x = np.log2([p[0] for p in pts])
    y = np.array([p[1] - p[2] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


def c5_slope(series, seeds, delta):
    """series: dict seed -> list of (L, P1_L, floor_L) [one cell] OR dict seed -> dict struct -> list (several
    PRESPECIFIED structures; the per-seed statistic is the mean slope over structures, A07). One-sided t,
    H0: mean slope >= delta (non-inferiority: growth per doubling below delta), seed as block (df = seeds - 1)."""
    sl, missing = [], []
    for s in seeds:
        pts = series.get(s)
        if isinstance(pts, dict):
            vals = []
            for sn, pp in pts.items():
                if not pp or any(v is None or not np.isfinite(v) for _, v, _ in pp):
                    missing.append((s, sn))
                else:
                    vals.append(slope_of(pp))
            if not vals:
                missing.append(s)
            elif not any(m == s or (isinstance(m, tuple) and m[0] == s) for m in missing):
                sl.append(float(np.mean(vals)))
            continue
        if not pts or any(v is None or not np.isfinite(v) for _, v, _ in pts):
            missing.append(s)
            continue
        sl.append(slope_of(pts))
    if missing:
        return dict(status='incomplete', missing=missing)
    sl = np.array(sl)
    if len(sl) < 2:
        return dict(status='insufficient_df', slope=float(sl.mean()), df=0)
    if not np.isfinite(delta):
        return dict(status='incomplete', missing=['delta (floor not available)'])
    mu, se, df = sl.mean(), sl.std(ddof=1) / math.sqrt(len(sl)), len(sl) - 1
    if not (se > 0):
        return zero_se(dict(se=float(se), df=df, delta=delta, per_seed=sl.tolist()), float(mu),
                       'identical slopes across seeds: no test (upper bound = slope itself)')
    t = (mu - delta) / se
    return dict(status='ok', slope=float(mu), effect=float(mu), se=float(se), df=df, delta=delta, p=float(stats.t.cdf(t, df)),
                upper95=float(mu + stats.t.ppf(0.95, df) * se), per_seed=sl.tolist())


def build_slope_series(tab, structs, arm, seeds, sizes):
    """Build the C5 input from the result table: seed -> struct -> [(L, P1, floor)] for the prespecified structures."""
    out = {}
    for s in seeds:
        out[s] = {}
        for sn in structs:
            pts = []
            for L in sizes:
                r = tab.get((sn, arm, s, L))
                pts.append((L, None if r is None else r.get('P1'), None if r is None else r.get('floor')))
            out[s][sn] = pts
    return out


def cell_pass(tab, sn, an, seeds, L, thr_u4=0.03, thr_tc=5.0):
    res = []
    for s in seeds:
        r = tab.get((sn, an, s, L))
        if r is None or r.get('failed') or r.get('P1') is None or not np.isfinite(r['P1']) or r.get('nonstationary'):
            res.append(False)
        else:
            res.append(bool(r['P1'] < thr_u4 and r['P2'] < thr_tc))
    return dict(passed=all(res), per_seed=res)


def margin(spec, floors):
    """N6: a margin is either a number or {'mult': k, 'L': L, 'per': n}: k * (equal-sample floor of the truth at L) / n.
    Floors come from the truth only (fixed before any emulator result)."""
    if isinstance(spec, dict):
        f = floors.get(int(spec['L'])) if floors else None
        return float('nan') if f is None else float(spec['mult']) * f / float(spec.get('per', 1))
    return float(spec)


def analyze(tab, acfg, selected=None, slope_series=None, floors=None, slope_series_fn=None):
    """tab: dict (struct, arm, seed, L) -> dict(P1, P2, floor, nonstationary, failed). acfg: analysis config.
    floors: dict L -> equal-sample truth floor of D(U4) (for floor-relative margins)."""
    seeds = acfg['seeds']
    out = {}
    slope_series_fn = slope_series_fn or build_slope_series
    acfg = dict(acfg)
    for k in ('delta_hist', 'delta_slope', 'delta_ni'):
        if k in acfg:
            acfg[k] = margin(acfg[k], floors)
    out['margins'] = {k: acfg.get(k) for k in ('delta_hist', 'delta_slope', 'delta_ni')}
    nofloor = dict(status='incomplete', missing=['floor (truth equal-sample floor not available)'])
    floor0_ok = acfg.get('floor0') is not None and np.isfinite(acfg['floor0'])
    B = acfg['stageB']
    out['C1'] = c_contrast(tab, B['structs'], acfg['r1_arm'], acfg['control_arm'], seeds, B['L'], 'P1')
    out['C2'] = c_contrast(tab, B['structs'], acfg['r1_arm'], acfg['control_arm'], seeds, B['L'], 'P2')
    out['C3'] = c3_interaction(tab, acfg['design'], acfg['c3_arm'], seeds, acfg['stageA_L'], acfg['floor0']) if floor0_ok else dict(nofloor)
    out['C4'] = (c4_tost(tab, acfg['c4_rfs'], acfg['c3_arm'], seeds, acfg['stageA_L'], acfg['delta_hist'],
                         hists=tuple(acfg.get('c4_hists', (1, 2, 3, 4)))) if np.isfinite(acfg['delta_hist']) else dict(nofloor))
    # C5 (A07): confirmatory slope non-inferiority on the PRESPECIFIED stage-B structures x r1 arm (same cells as C1/C2,
    # fixed before any result). The L24-selected cell's slope is descriptive only (out['selected_slope'], not in Holm).
    c5s = acfg.get('c5_structs', B['structs'])
    c5arm = acfg.get('c5_arm', acfg['r1_arm'])
    sizes5 = acfg.get('c5_sizes', [16, 32, 64, B['L']])
    out['C5'] = (c5_slope(slope_series_fn(tab, c5s, c5arm, seeds, sizes5), seeds, acfg['delta_slope'])
                 if np.isfinite(acfg['delta_slope']) else dict(nofloor))
    out['C5']['structs'] = list(c5s)
    out['C5']['arm'] = c5arm
    if selected is not None and slope_series is not None:
        out['selected_slope'] = dict(c5_slope(slope_series, seeds, acfg['delta_slope']), exploratory=True,
                                     note='L24-selected cell: selection and test share the training seeds (A07); descriptive only')
    good = acfg.get('good_structs')
    if good:   # H3 (secondary, not in Holm): non-inferiority of R1 in structurally good cells, one-sided 95% upper bound < delta_ni
        h3 = c_contrast(tab, good, acfg['r1_arm'], acfg['control_arm'], seeds, B['L'], 'P1') if np.isfinite(acfg['delta_ni']) else dict(nofloor)
        if h3.get('status') == 'ok':
            h3['noninferior'] = bool(h3['ci90'][1] < acfg['delta_ni'])
        out['H3_NI'] = h3
    out['holm'] = holm({k: (out[k].get('p') if out[k].get('status') == 'ok' else None) for k in FAMILY})
    out['complete'] = out['holm']['holm_status'] == 'complete'
    return out


# ------------------------------------------------------------------ common-truth bootstrap (supplementary uncertainty)
def common_truth_bootstrap(pairs, truth, Ts, nboot=1000, seed=0):
    """pairs: list of (curve_arm, curve_ctrl) evaluated with common random numbers (same chain layout); truth: curve.
    Each draw resamples the TRUTH chains once for all pairs and the emulator chains with the SAME indices for both arms of a
    pair (paired). Returns the distribution summary of mean_k [D_U4(arm_k) - D_U4(ctrl_k)]."""
    import evaluate
    rs = np.random.RandomState(seed)
    iTc = int(np.argmin(np.abs(np.asarray(Ts) - evaluate.TC)))
    Ct = truth['m2'].shape[1]
    vals = []
    for _ in range(nboot):
        it = rs.randint(0, Ct, Ct)
        tt = evaluate.st(truth, it)
        diffs = []
        for a, c in pairs:
            ie = rs.randint(0, a['m2'].shape[1], a['m2'].shape[1])
            diffs.append(evaluate.Dvec(evaluate.st(a, ie), tt, iTc)[0] - evaluate.Dvec(evaluate.st(c, ie), tt, iTc)[0])
        vals.append(np.mean(diffs))
    vals = np.array(vals)
    return dict(mean=float(vals.mean()), ci95=np.percentile(vals, [2.5, 97.5]).tolist())
