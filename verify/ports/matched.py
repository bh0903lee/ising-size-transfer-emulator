"""Matched equilibrium and quench comparison: the scorer statistics (score_eq, score_quench), the
equilibrium stationarity diagnostic and the Binder-crossing helper, on per-chain arrays."""
import numpy as np


def tau_int(x, c=6.0):
    n = x.shape[0]
    y = x - x.mean(0)
    f = np.fft.rfft(y, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), n=2 * n, axis=0)[:n].mean(1) / (n - np.arange(n))
    if ac[0] <= 1e-14:
        return (float('nan'), False)
    rho = ac / ac[0]
    tau = 0.5
    for w in range(1, n // 2):
        tau += rho[w]
        if w >= c * max(tau, 0.5):
            return (float(tau), True)
    return (float(tau), False)


def split_rhat(x):
    n = x.shape[0] // 2
    s = np.concatenate([x[:n], x[-n:]], axis=1)
    w = s.var(0, ddof=1).mean()
    b = n * s.mean(0).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / max(w, 1e-30)))


def summarize_series(m):
    m = np.asarray(m, np.float64)
    m2 = m * m
    (t2, closed2) = tau_int(m2)
    (n, B) = m.shape
    ess = n * B / (2 * max(t2, 0.5)) if closed2 else 0.0
    return dict(m2c=m2.mean(0), m4c=(m2 * m2).mean(0), mabsc=np.abs(m).mean(0), tau_m2=t2, tau_m2_closed=bool(closed2), rhat_m2=split_rhat(m2), ess_m2=float(ess), nrec=n, chains=B)


def U4(m2, m4, axis=-1):
    return 1 - np.mean(m4, axis) / (3 * np.mean(m2, axis) ** 2)


def crossing_info(T, u_small, u_large):
    T = np.asarray(T, float)
    d = np.asarray(u_large, float) - np.asarray(u_small, float)
    fin = np.isfinite(d)
    for i in range(len(d) - 1):
        if fin[i] and fin[i + 1] and (d[i] > 0 >= d[i + 1]):
            return dict(Tx=float(T[i] + d[i] / (d[i] - d[i + 1]) * (T[i + 1] - T[i])), status='ok', gap=0.0)
    idx = np.flatnonzero(fin)
    for (a, b) in zip(idx[:-1], idx[1:]):
        if b > a + 1 and d[a] > 0 >= d[b]:
            return dict(Tx=float('nan'), status='gap', gap=float(T[b] - T[a]))
    return dict(Tx=float('nan'), status='none', gap=float('nan'))


def crossing(T, u_small, u_large):
    return crossing_info(T, u_small, u_large)['Tx']


def boot_indices(rs, n, nb):
    return rs.randint(0, n, size=(nb, n))


DEFAULT = dict(tol_m2=0.05, tol_U4=0.02, tol_group_sd=0.06, tol_a=0.02, tol_group_a=0.03, nb=200)


def _ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) > 1 else (np.nan, np.nan)


def signed_status(ci, tol):
    (lo, hi) = ci
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'undetermined'
    if -tol <= lo and hi <= tol:
        return 'stationary'
    if lo > tol or hi < -tol:
        return 'nonstationary'
    return 'undetermined'


def pos_status(ci, tol):
    (lo, hi) = ci
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'undetermined'
    return 'stationary' if hi <= tol else 'nonstationary' if lo > tol else 'undetermined'


def combine(statuses):
    if 'nonstationary' in statuses:
        return 'nonstationary'
    return 'stationary' if all((s == 'stationary' for s in statuses)) else 'undetermined'


def _groups(n):
    return [np.arange(k, n, 3) for k in range(3)] if n % 3 == 0 and n >= 6 else None


def eq_cell_stats(m2_h1, m2_h2, m4_h1, m4_h2, m2):
    (a1, a2) = (m2_h1.mean(), m2_h2.mean())
    (b1, b2) = (m4_h1.mean(), m4_h2.mean())
    M = m2.mean()
    return dict(drift_m2=(a2 - a1) / M, dU4=1 - b2 / (3 * a2 * a2) - (1 - b1 / (3 * a1 * a1)))


def _between(x, groups):
    means = np.array([x[g].mean() for g in groups])
    n = np.array([len(g) for g in groups], float)
    within = np.sum([((x[g] - x[g].mean()) ** 2).sum() for g in groups]) / (n.sum() - len(groups))
    return float(means.var(ddof=1) - within * np.mean(1 / n))


def group_theta(x):
    g = _groups(len(x))
    if g is None:
        return (np.nan, np.nan)
    th = _between(x, g)
    n = len(x)
    jk = []
    for i in range(n):
        keep = np.r_[0:i, i + 1:n]
        xi = x[keep]
        lab = keep % 3
        jk.append(_between(xi, [np.flatnonzero(lab == k) for k in range(3)]))
    jk = np.array(jk)
    return (th, float(np.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2))))


def eq_diagnostics(d, cfg=None, seed=20261018):
    c = dict(DEFAULT, **cfg or {})
    rs = np.random.RandomState(seed)
    if 'm2_h1' not in d:
        return dict(available=False, status=['undetermined'] * len(d['m2']), reason='no half-moment arrays stored')
    (nT, n) = d['m2'].shape
    res = []
    for i in range(nT):
        arr = {k: d[k][i] for k in ('m2', 'm2_h1', 'm2_h2', 'm4_h1', 'm4_h2')}
        pt = eq_cell_stats(arr['m2_h1'], arr['m2_h2'], arr['m4_h1'], arr['m4_h2'], arr['m2'])
        bs = []
        for _ in range(c['nb']):
            j = np.concatenate([g[rs.randint(0, len(g), len(g))] for g in _groups(n)]) if _groups(n) else rs.randint(0, n, n)
            bs.append(eq_cell_stats(*(arr[k][j] for k in ('m2_h1', 'm2_h2', 'm4_h1', 'm4_h2', 'm2'))))
        ci = {k: _ci([b[k] for b in bs]) for k in pt}
        st = [signed_status(ci['drift_m2'], c['tol_m2']), signed_status(ci['dU4'], c['tol_U4'])]
        (th, se) = group_theta(arr['m2'])
        if np.isfinite(th):
            lim = (c['tol_group_sd'] * arr['m2'].mean()) ** 2
            st.append('stationary' if th + 1.96 * se <= lim else 'nonstationary' if th - 1.96 * se > lim else 'undetermined')
            pt['group_sd_rel'] = float(np.sqrt(max(th, 0.0)) / arr['m2'].mean())
            ci['group_theta'] = (th - 1.96 * se, th + 1.96 * se)
        res.append(dict(point={k: float(v) for (k, v) in pt.items()}, ci=ci, status=combine(st)))
    return dict(available=True, cells=res, status=[r['status'] for r in res], tolerances=c)


def profile_stats(a_h1, a_h2, q_h1, q_h2, a):
    out = dict(drift_a=float(np.sqrt(np.mean((a_h2.mean(0) - a_h1.mean(0)) ** 2))), drift_q=float(np.sqrt(np.mean((q_h2.mean(0) - q_h1.mean(0)) ** 2))))
    g = _groups(a.shape[0])
    m = a.mean(0)
    out['group_spread_a'] = float(np.sqrt(np.mean([(a[i].mean(0) - m) ** 2 for i in g]))) if g else np.nan
    return out


def profile_diagnostics(d, cfg=None, seed=20261019):
    c = dict(DEFAULT, **cfg or {})
    rs = np.random.RandomState(seed)
    if 'a_h1' not in d:
        return dict(available=False, status='undetermined', reason='no half profiles stored')
    n = d['a'].shape[0]
    keys = ('a_h1', 'a_h2', 'q_h1', 'q_h2', 'a')
    pt = profile_stats(*(d[k] for k in keys))
    bs = []
    for _ in range(c['nb']):
        j = np.concatenate([g[rs.randint(0, len(g), len(g))] for g in _groups(n)]) if _groups(n) else rs.randint(0, n, n)
        bs.append(profile_stats(*(d[k][j] for k in keys)))
    ci = {k: _ci([b[k] for b in bs]) for k in pt}
    st = [pos_status(ci['drift_a'], c['tol_a']), pos_status(ci['drift_q'], c['tol_a'])]
    if np.isfinite(pt['group_spread_a']):
        st.append(pos_status(ci['group_spread_a'], c['tol_group_a']))
    return dict(available=True, point=pt, ci=ci, status=combine(st), tolerances=c)


PENALTY = dict(m2=1.0, U4=1.0)


def paired_ci(point, boots):
    d = np.asarray(boots, float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or point is None or (not np.isfinite(point)):
        return (None, None, None)
    sd = float(d.std(ddof=1))
    return (float(point - 1.96 * sd), float(point + 1.96 * sd), sd)


def strat_resample(rs, n, stratify=True):
    if not stratify or n % 3:
        return rs.randint(0, n, n)
    idx = np.empty(n, int)
    for k in range(3):
        s = np.arange(k, n, 3)
        idx[k::3] = s[rs.randint(0, len(s), len(s))]
    return idx


def strat_halves(rs, n, stratify=True):
    if not stratify or n % 3:
        p = rs.permutation(n)
        return (p[:n // 2], p[n // 2:2 * (n // 2)])
    (a, b) = ([], [])
    for k in range(3):
        s = rs.permutation(np.arange(k, n, 3))
        h = len(s) // 2
        a += s[:h].tolist()
        b += s[h:2 * h].tolist()
    return (np.array(a), np.array(b))


def moments(m2, m4, mabs, L, Ts, idx=None):
    if idx is not None:
        (m2, m4, mabs) = (m2[:, idx], m4[:, idx], None if mabs is None else mabs[:, idx])
    (a, b) = (m2.mean(1), m4.mean(1))
    Ts = np.asarray(Ts, float)
    out = dict(m2=a, U4=1 - b / (3 * a * a), chi=L * L * a / Ts)
    out['chic'] = L * L * (a - mabs.mean(1) ** 2) / Ts if mabs is not None else np.full(len(Ts), np.nan)
    return out


def _terms(p, t, mask, pen):
    em = np.abs(p['m2'][mask] / t['m2'][mask] - 1)
    eu = np.abs(p['U4'][mask] - t['U4'][mask])
    bad = ~(np.isfinite(em) & np.isfinite(eu))
    em = np.where(bad, pen['m2'], em)
    eu = np.where(bad, pen['U4'], eu)
    return (em, eu, int(bad.sum()))


def _summ(p, t, mask, pen, roll, ifocus, suffix):
    if not mask.any():
        return {f'E_m2{suffix}': np.nan, f'E_U4{suffix}': np.nan}
    (em, eu, nf) = _terms(p, t, mask, pen)
    r = {f'E_m2{suffix}': float(em.mean()), f'E_U4{suffix}': float(np.sqrt(np.mean(eu ** 2))), f'n_cells{suffix}': int(mask.sum()), f'n_fail{suffix}': nf}
    if roll:
        c = np.abs(p['chic'][mask] / t['chic'][mask] - 1)
        r[f'E_chic{suffix}'] = float(np.mean(c))
    if ifocus is not None and mask[ifocus]:
        (em1, eu1, _) = _terms(p, t, np.eye(len(mask), dtype=bool)[ifocus], pen)
        r[f'E_m2_focus{suffix}'] = float(em1[0])
        r[f'E_U4_focus{suffix}'] = float(eu1[0])
    return r


def _idx_of(Ts, Tsub):
    Ts = np.asarray(Ts, float)
    out = []
    for T in Tsub:
        j = int(np.argmin(np.abs(Ts - T)))
        if abs(Ts[j] - T) > 1e-06:
            raise ValueError(f'crossing temperature {T} not in the size grid')
        out.append(j)
    return np.array(out)


def score_eq(Ts, truth, methods, cross_T=None, focus=None, nb=1000, seed=20261014, ref='emu', stratify=True, promised=None, broad=None, penalty=None, stationarity=None, extra_pairs=()):
    Ls = sorted(truth)
    rs = np.random.RandomState(seed)
    cross_T = cross_T or {}
    pen = dict(PENALTY, **penalty or {})
    Ts = {L: np.asarray(Ts[L], float) for L in Ls}
    ifocus = {L: int(np.argmin(np.abs(Ts[L] - focus))) if focus is not None and np.min(np.abs(Ts[L] - focus)) < 1e-06 else None for L in Ls}
    is_roll = {n: all((np.ndim(v[L]['m2']) == 2 for L in v)) for (n, v) in methods.items()}

    def obs(n, L, idx=None):
        v = methods[n][L]
        if is_roll[n]:
            return moments(v['m2'], v['m4'], v.get('mabs'), L, Ts[L], idx)
        m2 = np.asarray(v['m2'], float)
        return dict(m2=m2, U4=np.asarray(v['U4'], float), chi=L * L * m2 / Ts[L], chic=np.full(len(Ts[L]), np.nan))
    prom = {}
    for n in methods:
        prom[n] = {}
        for L in Ls:
            if promised and n in promised:
                prom[n][L] = np.asarray(promised[n][L], bool)
            else:
                prom[n][L] = np.ones(len(Ts[L]), bool) if is_roll[n] else np.isfinite(obs(n, L)['m2'])
    tdiag = {L: eq_diagnostics(truth[L], stationarity) for L in Ls}
    tok = {L: np.array([s != 'nonstationary' for s in tdiag[L]['status']]) for L in Ls}
    mdiag = {n: {L: eq_diagnostics(methods[n][L], stationarity) for L in Ls} for n in methods if is_roll[n]}
    bmask = {L: (np.array([np.min(np.abs(np.asarray(broad, float) - T)) < 1e-06 for T in Ts[L]]) if broad is not None else np.zeros(len(Ts[L]), bool)) & tok[L] for L in Ls}
    own = {n: {L: prom[n][L] & tok[L] for L in Ls} for n in methods}
    pair = {n: {L: prom[n][L] & prom[ref][L] & tok[L] for L in Ls} for n in methods if ref in methods and n != ref}
    xpairs = [(a, b) for (a, b) in extra_pairs if a in methods and b in methods and (a != b)]
    xmask = {(a, b): {L: prom[a][L] & prom[b][L] & tok[L] for L in Ls} for (a, b) in xpairs}
    cidx = {(a, b): (_idx_of(Ts[a], T), _idx_of(Ts[b], T), np.asarray(T, float)) for ((a, b), T) in cross_T.items()}

    def all_errors(tidx, midx):
        T = {L: moments(truth[L]['m2'], truth[L]['m4'], truth[L]['mabs'], L, Ts[L], None if tidx is None else tidx[L]) for L in Ls}
        P = {n: {L: obs(n, L, None if midx is None or not is_roll[n] else midx[n][L]) for L in Ls} for n in methods}
        res = {}
        for n in methods:
            r = {}
            for L in Ls:
                for (k, v) in _summ(P[n][L], T[L], own[n][L], pen, is_roll[n], ifocus[L], f'_L{L}').items():
                    r[k] = v
                if is_roll[n]:
                    for (k, v) in _summ(P[n][L], T[L], bmask[L], pen, True, None, f'_broad_L{L}').items():
                        r[k] = v
            for ((a, b), (ia, ib, Tx)) in cidx.items():
                ci = crossing_info(Tx, P[n][a]['U4'][ia], P[n][b]['U4'][ib])
                ct = crossing_info(Tx, T[a]['U4'][ia], T[b]['U4'][ib])
                r[f'Tx_{a}_{b}'] = ci['Tx']
                r[f'dTx_{a}_{b}'] = abs(ci['Tx'] - ct['Tx'])
                r[f'Tx_status_{a}_{b}'] = ci['status']
            res[n] = r
        pr = {}
        for n in pair:
            pr[n] = {}
            for L in Ls:
                a = _summ(P[n][L], T[L], pair[n][L], pen, False, None, '')
                b = _summ(P[ref][L], T[L], pair[n][L], pen, False, None, '')
                for k in ('E_m2', 'E_U4'):
                    pr[n][f'{k}_L{L}'] = (a.get(k, np.nan), b.get(k, np.nan))
        res['_pair'] = pr
        xp = {}
        for ((a_, b_), msk) in xmask.items():
            xp[a_, b_] = {}
            for L in Ls:
                ea = _summ(P[a_][L], T[L], msk[L], pen, False, None, '')
                eb = _summ(P[b_][L], T[L], msk[L], pen, False, None, '')
                for k in ('E_m2', 'E_U4'):
                    xp[a_, b_][f'{k}_L{L}'] = (ea.get(k, np.nan), eb.get(k, np.nan))
        res['_xpair'] = xp
        res['_truth_Tx'] = {f'{a}_{b}': crossing_info(Tx, T[a]['U4'][ia], T[b]['U4'][ib]) for ((a, b), (ia, ib, Tx)) in cidx.items()}
        return res
    point = all_errors(None, None)
    nch = {L: truth[L]['m2'].shape[1] for L in Ls}
    boots = []
    for _ in range(nb):
        tidx = {L: strat_resample(rs, nch[L], stratify) for L in Ls}
        midx = {n: {L: strat_resample(rs, methods[n][L]['m2'].shape[1], stratify) for L in Ls} for n in methods if is_roll[n]}
        boots.append(all_errors(tidx, midx))
    summ = {}
    for n in methods:
        summ[n] = {}
        for (k, v) in point[n].items():
            if isinstance(v, str):
                cnt = {}
                for b in boots:
                    cnt[b[n][k]] = cnt.get(b[n][k], 0) + 1
                summ[n][k] = dict(point=v, bootstrap_counts=cnt)
                continue
            if k.startswith(('n_cells', 'n_fail')):
                summ[n][k] = dict(point=v)
                continue
            bs = np.array([b[n][k] for b in boots], float)
            fin = np.isfinite(bs)
            summ[n][k] = dict(point=_f(v), se=_f(bs[fin].std(ddof=1)) if fin.sum() > 1 else None, ci95=[_f(x) for x in np.percentile(bs[fin], [2.5, 97.5])] if fin.sum() > 1 else None, nan_rate=float(1 - fin.mean()))
        summ[n]['coverage'] = {f'L{L}': float(np.mean(np.isfinite(obs(n, L)['m2'])[prom[n][L]])) if prom[n][L].any() else None for L in Ls}
        summ[n]['promised_cells'] = {f'L{L}': int(prom[n][L].sum()) for L in Ls}
        if is_roll[n]:
            summ[n]['stationarity'] = {f'L{L}': {s: int(sum((x == s for x in mdiag[n][L]['status']))) for s in ('stationary', 'undetermined', 'nonstationary')} if mdiag[n][L]['available'] else 'not available' for L in Ls}
    deltas = {}
    for n in pair:
        deltas[n] = {}
        for (k, (a, b)) in point['_pair'][n].items():
            d = np.array([bb['_pair'][n][k][0] - bb['_pair'][n][k][1] for bb in boots], float)
            fin = np.isfinite(d)
            pt = a - b
            (lo, hi, se) = paired_ci(pt, d)
            deltas[n][k] = dict(method=_f(a), ref=_f(b), delta=_f(pt), se=_f(se), ci95=[lo, hi] if lo is not None else None, ci95_percentile=[_f(x) for x in np.percentile(d[fin], [2.5, 97.5])] if fin.sum() > 1 else None, z=_f(pt / se) if se else None, n_cells=int(pair[n][int(k.split('_L')[1])].sum()), ci_rule='point +- 1.96 bootstrap SD')
    contrasts = {}
    for ((a_, b_), vals) in point['_xpair'].items():
        key = f'{a_}__vs__{b_}'
        contrasts[key] = dict(variant=a_, comparator=b_)
        for (k, (ea, eb)) in vals.items():
            L = int(k.split('_L')[1])
            d = np.array([bb['_xpair'][a_, b_][k][0] - bb['_xpair'][a_, b_][k][1] for bb in boots], float)
            pt = ea - eb
            (lo, hi, se) = paired_ci(pt, d)
            contrasts[key][k] = dict(variant_err=_f(ea), comparator_err=_f(eb), delta=_f(pt), se=_f(se), ci95=[lo, hi] if lo is not None else None, n_common=int(xmask[a_, b_][L].sum()), mask=xmask[a_, b_][L].tolist(), rule='variant - comparator on the common promised mask (same path as deltas_vs_ref)')
    floor = {}
    for n in methods:
        floor[n] = {}
        for L in Ls:
            msk = own[n][L]
            if not msk.any():
                floor[n][f'L{L}'] = None
                continue
            acc = []
            for _ in range(200):
                (ha, hb) = strat_halves(rs, nch[L], stratify)
                A = moments(truth[L]['m2'], truth[L]['m4'], truth[L]['mabs'], L, Ts[L], ha)
                B = moments(truth[L]['m2'], truth[L]['m4'], truth[L]['mabs'], L, Ts[L], hb)
                acc.append([np.mean(np.abs(A['m2'][msk] / B['m2'][msk] - 1)), np.sqrt(np.mean((A['U4'][msk] - B['U4'][msk]) ** 2))])
            a = np.array(acc).mean(0)
            kind = 'rollout' if is_roll[n] else 'point'
            floor[n][f'L{L}'] = {k: dict(half_split=_f(v), rollout=_f(v / np.sqrt(2)), point=_f(v / 2), applies=kind) for (k, v) in zip(('E_m2', 'E_U4'), a)}
    tr = {L: moments(truth[L]['m2'], truth[L]['m4'], truth[L]['mabs'], L, Ts[L]) for L in Ls}
    per_T = {f'L{L}': dict(T=Ts[L].tolist(), truth_status=tdiag[L]['status'], broad=bmask[L].tolist(), truth={k: [_f(x) for x in v] for (k, v) in tr[L].items()}, promised={n: prom[n][L].tolist() for n in methods}, **{n: {k: [_f(x) for x in v] for (k, v) in obs(n, L).items()} for n in methods}) for L in Ls}
    excluded = {f'L{L}': Ts[L][~tok[L]].tolist() for L in Ls}
    return dict(summary=summ, deltas_vs_ref=deltas, pair_contrasts=contrasts, ref=ref, noise_floor=floor, truth_crossings={k: v for (k, v) in point['_truth_Tx'].items()}, crossing_sets={f'{a}_{b}': list(map(float, T)) for ((a, b), T) in cross_T.items()}, truth_stationarity={f'L{L}': {s: int(sum((x == s for x in tdiag[L]['status']))) for s in ('stationary', 'undetermined', 'nonstationary')} for L in Ls}, truth_excluded_nonstationary=excluded, extension_required=any((len(v) for v in excluded.values())), penalty=pen, per_T=per_T, nb=nb, seed=seed, focus_T=focus, stratified=bool(stratify and all((nch[L] % 3 == 0 for L in Ls))), note='GP-FSS/M4 uncertainty conditional on the contract (point predictions fixed in the bootstrap).')


def score_quench(truth, methods, nb=1000, seed=20261015, ref='emu'):
    rs = np.random.RandomState(seed)
    Ls = sorted(truth)
    lm = lambda m, idx=None: np.log(((m if idx is None else m[:, idx]) ** 2).mean(1))

    def errs(tidx, midx):
        out = {}
        for (n, v) in methods.items():
            out[n] = {}
            for L in Ls:
                lt = lm(truth[L], None if tidx is None else tidx[L])
                lp = lm(v[L], None if midx is None else midx[n][L]) if np.ndim(v[L]) == 2 else np.asarray(v[L], float)
                out[n][f'Eq_L{L}'] = float(np.mean(np.abs(lp - lt)))
        return out
    point = errs(None, None)
    boots = []
    for _ in range(nb):
        tidx = {L: rs.randint(0, truth[L].shape[1], truth[L].shape[1]) for L in Ls}
        midx = {n: {L: rs.randint(0, v[L].shape[1], v[L].shape[1]) for L in Ls} for (n, v) in methods.items() if np.ndim(v[Ls[0]]) == 2}
        boots.append(errs(tidx, midx))
    summ = {n: {k: dict(point=_f(p), se=_f(np.nanstd([b[n][k] for b in boots], ddof=1))) for (k, p) in point[n].items()} for n in methods}
    deltas = {n: {k: dict(delta=_f(point[n][k] - point[ref][k]), se=_f(np.nanstd([b[n][k] - b[ref][k] for b in boots], ddof=1))) for k in point[n]} for n in methods if n != ref and ref in methods}
    floor = {}
    for L in Ls:
        C = truth[L].shape[1]
        a = []
        for _ in range(200):
            p = rs.permutation(C)
            a.append(np.mean(np.abs(lm(truth[L], p[:C // 2]) - lm(truth[L], p[C // 2:2 * (C // 2)]))))
        v = float(np.mean(a))
        floor[f'L{L}'] = dict(half_split=v, rollout=v / np.sqrt(2), point=v / 2)
    return dict(summary=summ, deltas_vs_ref=deltas, ref=ref, noise_floor=floor, nb=nb, seed=seed)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None
