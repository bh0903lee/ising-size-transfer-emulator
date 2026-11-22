"""Structure x objective factorial: confirmatory statistics C1-C5, H3 and the Holm family."""
import math

import numpy as np
from scipy import stats


FAMILY = ('C1', 'C2', 'C3', 'C4', 'C5')


def holm(pvals, family=FAMILY, alpha=0.05):
    complete = all((pvals.get(k) is not None and np.isfinite(pvals.get(k)) for k in family))
    out = {k: dict(p=pvals.get(k), p_holm=None, reject=None) for k in family}
    if not complete:
        return dict(holm_status='incomplete', m=len(family), missing=[k for k in family if out[k]['p'] is None], **out)
    items = sorted(family, key=lambda k: pvals[k])
    (m, prev, stop) = (len(family), 0.0, False)
    for (i, k) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * pvals[k]))
        prev = adj
        rej = adj < alpha and (not stop)
        stop = stop or not rej
        out[k] = dict(p=pvals[k], p_holm=adj, reject=bool(rej))
    return dict(holm_status='complete', m=m, **out)


def zero_se(status_dict, effect, note):
    d = dict(status_dict)
    d.update(status='degenerate', effect=effect, p=None, note=note)
    return d


def fixed_effects_mean(d):
    cells = list(d)
    K = len(cells)
    means = np.array([np.mean(d[c]) for c in cells])
    n = np.array([len(d[c]) for c in cells])
    ss = sum((((np.asarray(d[c]) - np.mean(d[c])) ** 2).sum() for c in cells))
    df = int(n.sum() - K)
    if df <= 0:
        return (float(means.mean()), float('nan'), df)
    s2 = ss / df
    se = math.sqrt(s2 * np.sum(1.0 / n) / K ** 2)
    return (float(means.mean()), se, df)


def select(rows, scfg):
    L = int(scfg.get('size', 24))
    req = set(scfg['required_seeds'])
    cand = set(scfg['candidate_arms'])
    cells = {}
    for r in rows:
        if r['arm'] not in cand:
            continue
        cells.setdefault((r['struct'], r['arm']), {})[r['seed']] = r
    (table, inel) = ({}, {})
    for ((sn, an), by) in cells.items():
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
        vs = float(R.var(ddof=1)) if n > 1 else 0.0
        table[key] = dict(struct=sn, arm=an, score=float(R.mean()), se=float(math.sqrt(vs / n + mc / n)), nll_Tc=float(nll.mean()), R_seeds=R.tolist())
    ctrl = scfg.get('nll_control', {})
    dn = float(scfg.get('delta_nll', np.inf))
    for (key, c) in table.items():
        if c['arm'] in ctrl:
            k2 = f"{c['struct']}|{ctrl[c['arm']]}"
            if k2 not in table:
                c['inadmissible'] = f"control missing ({k2}: {inel.get(k2, 'no val rows')})"
            elif c['nll_Tc'] - table[k2]['nll_Tc'] > dn:
                c['inadmissible'] = f"NLL degradation {c['nll_Tc'] - table[k2]['nll_Tc']:.4f} > {dn}"
    ok = {k: v for (k, v) in table.items() if 'inadmissible' not in v}
    if not ok:
        return dict(chosen=None, table=table, ineligible=inel, rule=scfg)
    best = min(ok, key=lambda k: ok[k]['score'])
    tk = float(scfg.get('tie_k', 1.0))
    ties = [best] + [k for (k, v) in ok.items() if k != best and v['score'] <= ok[best]['score'] + tk * math.sqrt(ok[best]['se'] ** 2 + v['se'] ** 2)]
    chosen = sorted(ties, key=lambda k: (ok[k]['nll_Tc'], k))[0]
    return dict(chosen=dict(struct=ok[chosen]['struct'], arm=ok[chosen]['arm'], score=ok[chosen]['score'], key=chosen), tie_set=sorted(ties), table=table, ineligible=inel, rule=scfg)


def _get(tab, sn, an, seed, L, key):
    v = tab.get((sn, an, seed, L), {}).get(key)
    return None if v is None or not np.isfinite(v) else float(v)


def seed_block_t(d, seeds):
    m = np.array([np.mean([d[c][q] for c in d]) for q in range(len(seeds))])
    S = len(m)
    if S < 2:
        return (float(m.mean()) if S else float('nan'), float('nan'), 0)
    return (float(m.mean()), float(m.std(ddof=1) / math.sqrt(S)), S - 1)


def c_contrast(tab, structs, arm, ctrl, seeds, L, key):
    (d, missing) = ({}, [])
    for sn in structs:
        vals = []
        for s in seeds:
            (a, b) = (_get(tab, sn, arm, s, L, key), _get(tab, sn, ctrl, s, L, key))
            if a is None or b is None:
                missing.append((sn, s))
            else:
                vals.append(a - b)
        d[sn] = vals
    if missing:
        return dict(status='incomplete', missing=missing)
    fe = fixed_effects_mean(d)
    (mu, se, df) = seed_block_t(d, seeds)
    if df <= 0:
        return dict(status='insufficient_df', effect=mu, df=df)
    if not se > 0:
        return zero_se(dict(se=se, df=df), mu, 'all per-seed means identical: no seed variability, no test')
    t = mu / se
    return dict(status='ok', effect=mu, se=se, df=df, t=t, p=float(stats.t.cdf(t, df)), ci90=[mu - stats.t.ppf(0.95, df) * se, mu + stats.t.ppf(0.95, df) * se], fe_se=fe[1], fe_df=fe[2])


def c3_interaction(tab, design, arm, seeds, L, floor0, key='P1'):
    (rfs, ars, hs) = (design['rf'], design['ar'], design['hist'])
    Y = np.full((len(rfs), len(ars), len(hs), len(seeds)), np.nan)
    missing = []
    for (i, rf) in enumerate(rfs):
        for (j, ar) in enumerate(ars):
            for (k, hh) in enumerate(hs):
                for (q, s) in enumerate(seeds):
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
    (m_i, m_j) = (cell.mean((1, 2)), cell.mean((0, 2)))
    inter = m_ij - m_i[:, None] - m_j[None, :] + g
    ss_int = n * len(hs) * (inter ** 2).sum()
    df_int = (len(rfs) - 1) * (len(ars) - 1)
    ss_res = ((Y - cell[..., None]) ** 2).sum()
    df_res = Y.size - cell.size
    Z = Y.mean(2)
    (zr, za, zs, zra) = (Z.mean((1, 2)), Z.mean((0, 2)), Z.mean((0, 1)), Z.mean(2))
    (zrs, zas) = (Z.mean(1), Z.mean(0))
    resid = Z - zra[..., None] - zrs[:, None, :] - zas[None] + zr[:, None, None] + za[None, :, None] + zs[None, None, :] - Z.mean()
    ss_err = len(hs) * (resid ** 2).sum()
    df_err = df_int * (n - 1)
    if df_err <= 0:
        return dict(status='insufficient_df', df=(df_int, df_err))
    F = ss_int / df_int / (ss_err / df_err)
    fe = ss_int / df_int / (ss_res / df_res) if df_res > 0 else float('nan')
    return dict(status='ok', F=float(F), df=(df_int, df_err), p=float(stats.f.sf(F, df_int, df_err)), fe_F=float(fe), fe_df=(df_int, df_res), interaction_table=inter.tolist(), cell_means=cell.tolist())


def c4_tost(tab, rfs, arm, seeds, L, delta, key='P1', hists=(1, 2, 3, 4), ar=4):
    (d, missing) = ({}, [])
    for rf in rfs:
        vals = []
        for s in seeds:
            v = [_get(tab, f'rf{rf}_ar{ar}_h{hh}', arm, s, L, key) for hh in hists]
            if any((x is None for x in v)):
                missing.append((rf, s))
            else:
                vals.append(np.mean(v[1:]) - v[0])
        d[rf] = vals
    if missing:
        return dict(status='incomplete', missing=missing)
    if not np.isfinite(delta):
        return dict(status='incomplete', missing=['delta (floor not available)'])
    (mu, se, df) = seed_block_t(d, seeds)
    if df <= 0:
        return dict(status='insufficient_df', effect=mu, df=df)
    if not se > 0:
        return zero_se(dict(se=se, df=df, delta=delta), mu, 'all per-seed differences identical: no test')
    p_lo = stats.t.sf((mu + delta) / se, df)
    p_hi = stats.t.cdf((mu - delta) / se, df)
    return dict(status='ok', effect=mu, se=se, df=df, delta=delta, p=float(max(p_lo, p_hi)), ci90=[mu - stats.t.ppf(0.95, df) * se, mu + stats.t.ppf(0.95, df) * se])


def slope_of(pts):
    x = np.log2([p[0] for p in pts])
    y = np.array([p[1] - p[2] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


def c5_slope(series, seeds, delta):
    (sl, missing) = ([], [])
    for s in seeds:
        pts = series.get(s)
        if isinstance(pts, dict):
            vals = []
            for (sn, pp) in pts.items():
                if not pp or any((v is None or not np.isfinite(v) for (_, v, _) in pp)):
                    missing.append((s, sn))
                else:
                    vals.append(slope_of(pp))
            if not vals:
                missing.append(s)
            elif not any((m == s or (isinstance(m, tuple) and m[0] == s) for m in missing)):
                sl.append(float(np.mean(vals)))
            continue
        if not pts or any((v is None or not np.isfinite(v) for (_, v, _) in pts)):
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
    (mu, se, df) = (sl.mean(), sl.std(ddof=1) / math.sqrt(len(sl)), len(sl) - 1)
    if not se > 0:
        return zero_se(dict(se=float(se), df=df, delta=delta, per_seed=sl.tolist()), float(mu), 'identical slopes across seeds: no test (upper bound = slope itself)')
    t = (mu - delta) / se
    return dict(status='ok', slope=float(mu), effect=float(mu), se=float(se), df=df, delta=delta, p=float(stats.t.cdf(t, df)), upper95=float(mu + stats.t.ppf(0.95, df) * se), per_seed=sl.tolist())


def build_slope_series(tab, structs, arm, seeds, sizes):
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
        if r is None or r.get('failed') or r.get('P1') is None or (not np.isfinite(r['P1'])) or r.get('nonstationary'):
            res.append(False)
        else:
            res.append(bool(r['P1'] < thr_u4 and r['P2'] < thr_tc))
    return dict(passed=all(res), per_seed=res)


def margin(spec, floors):
    if isinstance(spec, dict):
        f = floors.get(int(spec['L'])) if floors else None
        return float('nan') if f is None else float(spec['mult']) * f / float(spec.get('per', 1))
    return float(spec)


def analyze(tab, acfg, selected=None, slope_series=None, floors=None, slope_series_fn=None):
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
    out['C4'] = c4_tost(tab, acfg['c4_rfs'], acfg['c3_arm'], seeds, acfg['stageA_L'], acfg['delta_hist'], hists=tuple(acfg.get('c4_hists', (1, 2, 3, 4)))) if np.isfinite(acfg['delta_hist']) else dict(nofloor)
    c5s = acfg.get('c5_structs', B['structs'])
    c5arm = acfg.get('c5_arm', acfg['r1_arm'])
    sizes5 = acfg.get('c5_sizes', [16, 32, 64, B['L']])
    out['C5'] = c5_slope(slope_series_fn(tab, c5s, c5arm, seeds, sizes5), seeds, acfg['delta_slope']) if np.isfinite(acfg['delta_slope']) else dict(nofloor)
    out['C5']['structs'] = list(c5s)
    out['C5']['arm'] = c5arm
    if selected is not None and slope_series is not None:
        out['selected_slope'] = dict(c5_slope(slope_series, seeds, acfg['delta_slope']), exploratory=True, note='L24-selected cell: selection and test share the training seeds; descriptive only')
    good = acfg.get('good_structs')
    if good:
        h3 = c_contrast(tab, good, acfg['r1_arm'], acfg['control_arm'], seeds, B['L'], 'P1') if np.isfinite(acfg['delta_ni']) else dict(nofloor)
        if h3.get('status') == 'ok':
            h3['noninferior'] = bool(h3['ci90'][1] < acfg['delta_ni'])
        out['H3_NI'] = h3
    out['holm'] = holm({k: out[k].get('p') if out[k].get('status') == 'ok' else None for k in FAMILY})
    out['complete'] = out['holm']['holm_status'] == 'complete'
    return out


def h5_rank(nll, p64, nboot=4000, seed=20261109):
    """H5: Spearman correlation of seed-mean held-out NLL with seed-mean P1 at L=64 over structures, with a joint seed
    bootstrap (the same seeds resampled for both); returns (rho, 5th and 95th percentiles)."""
    rho = stats.spearmanr(nll.mean(1), p64.mean(1)).statistic
    rng = np.random.default_rng(seed); k = nll.shape[1]; bs = []
    for _ in range(nboot):
        i = rng.integers(0, k, k)
        bs.append(stats.spearmanr(nll[:, i].mean(1), p64[:, i].mean(1)).statistic)
    return float(rho), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
