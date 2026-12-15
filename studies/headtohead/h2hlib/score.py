"""I5 scorer with chain bootstrap (revised after Audit audit A05/A06/A07; earlier fixes M2/M3/m6 kept).

Inputs per target size L: the evaluation grid Ts[L] (fixed before the lock), truth per-chain moments, per method either
per-chain moments (rollout) or point predictions (GP-FSS), and per method a PROMISED region promised[n][L] (bool over
Ts[L]) fixed before the lock: rollout methods promise the whole grid; GP-FSS promises the cells inside its prespecified
scaled-coordinate support (abstentions for 'outside support' are not failures; any other non-ok inside is).
MASKS (A06) - no method can change another pair's estimand:
  truth gate      truth_ok[L] = truth cell not 'nonstationary' (stationarity.eq_diagnostics, A07); excluded cells listed
  own mask        promised[n] & truth_ok                       -> E_*_L of method n
  pair mask       promised[n] & promised[ref] & truth_ok       -> paired deltas vs ref (both errors on the same cells)
  broad mask      broad grid temperatures (identical in every contract replicate) & truth_ok -> E_*_broad_L, rollout
                  methods only: a FIXED estimand next to the contract-adaptive eval grid (A05)
  FAILURE inside a promised region (non-finite prediction) is not dropped: it contributes the penalty error
  (cfg penalty: relative m2 error 1.0, U4 error 1.0) and is counted (n_fail_L).
Errors: E_m2 = mean |m2_p / m2_t - 1|, E_U4 = RMS(U4_p - U4_t), E_chic (rollout only), E_*_focus at the focus temperature.
Crossings: per size pair on its fixed crossing set, stats.crossing_info - only contiguous valid brackets; status counts
(ok / none / gap) and the bootstrap nan_rate are reported.
Bootstrap: truth and rollout chains resampled independently, stratified by initial condition (c % 3 when chains % 3 == 0);
the same truth resample enters every method in a replicate (paired). Point predictions fixed (conditional uncertainty).
Noise floors: per method on its own mask: half_split of truth chains, rollout = half/sqrt2, point = half/2.
"""
import numpy as np

from .stationarity import eq_diagnostics
from .stats import crossing_info

PENALTY = dict(m2=1.0, U4=1.0)


def paired_ci(point, boots):
    """Point-centred 95% interval for a paired difference (round-3 N3): point +- 1.96 SD of its bootstrap replicates.
    Percentile intervals were mis-centred: resampling a rollout method's chains inflates that method's error once more,
    shifting the replicate distribution against it (verifier r3_ci_calib: centre - point = -0.002..-0.006).
    Returns (lo, hi, sd) or (None, None, None)."""
    d = np.asarray(boots, float); d = d[np.isfinite(d)]
    if len(d) < 2 or point is None or not np.isfinite(point):
        return None, None, None
    sd = float(d.std(ddof=1)); return float(point - 1.96 * sd), float(point + 1.96 * sd), sd


def strat_resample(rs, n, stratify=True):
    """Resample n chain indices with replacement, within the 3 initial-condition strata (c % 3) when n % 3 == 0."""
    if not stratify or n % 3:
        return rs.randint(0, n, n)
    idx = np.empty(n, int)
    for k in range(3):
        s = np.arange(k, n, 3); idx[k::3] = s[rs.randint(0, len(s), len(s))]
    return idx


def strat_halves(rs, n, stratify=True):
    if not stratify or n % 3:
        p = rs.permutation(n); return p[:n // 2], p[n // 2:2 * (n // 2)]
    a, b = [], []
    for k in range(3):
        s = rs.permutation(np.arange(k, n, 3)); h = len(s) // 2; a += s[:h].tolist(); b += s[h:2 * h].tolist()
    return np.array(a), np.array(b)


def moments(m2, m4, mabs, L, Ts, idx=None):
    if idx is not None:
        m2, m4, mabs = m2[:, idx], m4[:, idx], (None if mabs is None else mabs[:, idx])
    a, b = m2.mean(1), m4.mean(1); Ts = np.asarray(Ts, float)
    out = dict(m2=a, U4=1 - b / (3 * a * a), chi=L * L * a / Ts)
    out['chic'] = L * L * (a - mabs.mean(1) ** 2) / Ts if mabs is not None else np.full(len(Ts), np.nan)
    return out


def _terms(p, t, mask, pen):
    """Per-cell error terms on mask; non-finite predictions inside the mask get the penalty."""
    em = np.abs(p['m2'][mask] / t['m2'][mask] - 1); eu = np.abs(p['U4'][mask] - t['U4'][mask])
    bad = ~(np.isfinite(em) & np.isfinite(eu))
    em = np.where(bad, pen['m2'], em); eu = np.where(bad, pen['U4'], eu)
    return em, eu, int(bad.sum())


def _summ(p, t, mask, pen, roll, ifocus, suffix):
    if not mask.any():
        return {f'E_m2{suffix}': np.nan, f'E_U4{suffix}': np.nan}
    em, eu, nf = _terms(p, t, mask, pen)
    r = {f'E_m2{suffix}': float(em.mean()), f'E_U4{suffix}': float(np.sqrt(np.mean(eu ** 2))), f'n_cells{suffix}': int(mask.sum()),
         f'n_fail{suffix}': nf}
    if roll:
        c = np.abs(p['chic'][mask] / t['chic'][mask] - 1); r[f'E_chic{suffix}'] = float(np.mean(c))
    if ifocus is not None and mask[ifocus]:
        em1, eu1, _ = _terms(p, t, np.eye(len(mask), dtype=bool)[ifocus], pen)
        r[f'E_m2_focus{suffix}'] = float(em1[0]); r[f'E_U4_focus{suffix}'] = float(eu1[0])
    return r


def _idx_of(Ts, Tsub):
    Ts = np.asarray(Ts, float); out = []
    for T in Tsub:
        j = int(np.argmin(np.abs(Ts - T)))
        if abs(Ts[j] - T) > 1e-6:
            raise ValueError(f'crossing temperature {T} not in the size grid')
        out.append(j)
    return np.array(out)


def score_eq(Ts, truth, methods, cross_T=None, focus=None, nb=1000, seed=20261014, ref='emu', stratify=True,
             promised=None, broad=None, penalty=None, stationarity=None, extra_pairs=()):
    """Ts: {L: [nT_L]}; truth: {L: per-chain dict}; methods: {name: {L: per-chain dict | dict(U4, m2) point}};
    promised: {name: {L: bool[nT_L]}} (default: rollout -> all True, point -> finite); broad: list of fixed temperatures."""
    Ls = sorted(truth); rs = np.random.RandomState(seed); cross_T = cross_T or {}; pen = dict(PENALTY, **(penalty or {}))
    Ts = {L: np.asarray(Ts[L], float) for L in Ls}
    ifocus = {L: (int(np.argmin(np.abs(Ts[L] - focus))) if focus is not None and np.min(np.abs(Ts[L] - focus)) < 1e-6 else None) for L in Ls}
    is_roll = {n: all(np.ndim(v[L]['m2']) == 2 for L in v) for n, v in methods.items()}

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
    bmask = {L: (np.array([np.min(np.abs(np.asarray(broad, float) - T)) < 1e-6 for T in Ts[L]]) if broad is not None
                 else np.zeros(len(Ts[L]), bool)) & tok[L] for L in Ls}
    own = {n: {L: prom[n][L] & tok[L] for L in Ls} for n in methods}
    pair = {n: {L: prom[n][L] & prom[ref][L] & tok[L] for L in Ls} for n in methods if ref in methods and n != ref}
    # Audit follow-up R02: additional (variant, comparator) contrasts go through the SAME pair-scoring path (common
    # promised mask of the two methods and truth-stationary cells), never through the methods' separate summaries.
    xpairs = [(a, b) for a, b in extra_pairs if a in methods and b in methods and a != b]
    xmask = {(a, b): {L: prom[a][L] & prom[b][L] & tok[L] for L in Ls} for a, b in xpairs}
    cidx = {(a, b): (_idx_of(Ts[a], T), _idx_of(Ts[b], T), np.asarray(T, float)) for (a, b), T in cross_T.items()}

    def all_errors(tidx, midx):
        T = {L: moments(truth[L]['m2'], truth[L]['m4'], truth[L]['mabs'], L, Ts[L], None if tidx is None else tidx[L]) for L in Ls}
        P = {n: {L: obs(n, L, None if midx is None or not is_roll[n] else midx[n][L]) for L in Ls} for n in methods}
        res = {}
        for n in methods:
            r = {}
            for L in Ls:
                for k, v in _summ(P[n][L], T[L], own[n][L], pen, is_roll[n], ifocus[L], f'_L{L}').items():
                    r[k] = v
                if is_roll[n]:
                    for k, v in _summ(P[n][L], T[L], bmask[L], pen, True, None, f'_broad_L{L}').items():
                        r[k] = v
            for (a, b), (ia, ib, Tx) in cidx.items():
                ci = crossing_info(Tx, P[n][a]['U4'][ia], P[n][b]['U4'][ib]); ct = crossing_info(Tx, T[a]['U4'][ia], T[b]['U4'][ib])
                r[f'Tx_{a}_{b}'] = ci['Tx']; r[f'dTx_{a}_{b}'] = abs(ci['Tx'] - ct['Tx']); r[f'Tx_status_{a}_{b}'] = ci['status']
            res[n] = r
        pr = {}
        for n in pair:
            pr[n] = {}
            for L in Ls:
                a = _summ(P[n][L], T[L], pair[n][L], pen, False, None, ''); b = _summ(P[ref][L], T[L], pair[n][L], pen, False, None, '')
                for k in ('E_m2', 'E_U4'):
                    pr[n][f'{k}_L{L}'] = (a.get(k, np.nan), b.get(k, np.nan))
        res['_pair'] = pr
        xp = {}
        for (a_, b_), msk in xmask.items():
            xp[(a_, b_)] = {}
            for L in Ls:
                ea = _summ(P[a_][L], T[L], msk[L], pen, False, None, ''); eb = _summ(P[b_][L], T[L], msk[L], pen, False, None, '')
                for k in ('E_m2', 'E_U4'):
                    xp[(a_, b_)][f'{k}_L{L}'] = (ea.get(k, np.nan), eb.get(k, np.nan))
        res['_xpair'] = xp
        res['_truth_Tx'] = {f'{a}_{b}': crossing_info(Tx, T[a]['U4'][ia], T[b]['U4'][ib]) for (a, b), (ia, ib, Tx) in cidx.items()}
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
        for k, v in point[n].items():
            if isinstance(v, str):
                cnt = {}
                for b in boots:
                    cnt[b[n][k]] = cnt.get(b[n][k], 0) + 1
                summ[n][k] = dict(point=v, bootstrap_counts=cnt); continue
            if k.startswith(('n_cells', 'n_fail')):
                summ[n][k] = dict(point=v); continue
            bs = np.array([b[n][k] for b in boots], float); fin = np.isfinite(bs)
            summ[n][k] = dict(point=_f(v), se=_f(bs[fin].std(ddof=1)) if fin.sum() > 1 else None,
                              ci95=[_f(x) for x in np.percentile(bs[fin], [2.5, 97.5])] if fin.sum() > 1 else None,
                              nan_rate=float(1 - fin.mean()))
        summ[n]['coverage'] = {f'L{L}': float(np.mean(np.isfinite(obs(n, L)['m2'])[prom[n][L]])) if prom[n][L].any() else None for L in Ls}
        summ[n]['promised_cells'] = {f'L{L}': int(prom[n][L].sum()) for L in Ls}
        if is_roll[n]:
            summ[n]['stationarity'] = {f'L{L}': {s: int(sum(x == s for x in mdiag[n][L]['status'])) for s in ('stationary', 'undetermined', 'nonstationary')}
                                       if mdiag[n][L]['available'] else 'not available' for L in Ls}
    deltas = {}
    for n in pair:
        deltas[n] = {}
        for k, (a, b) in point['_pair'][n].items():
            d = np.array([bb['_pair'][n][k][0] - bb['_pair'][n][k][1] for bb in boots], float); fin = np.isfinite(d)
            pt = a - b; lo, hi, se = paired_ci(pt, d)
            deltas[n][k] = dict(method=_f(a), ref=_f(b), delta=_f(pt), se=_f(se), ci95=[lo, hi] if lo is not None else None,
                                ci95_percentile=[_f(x) for x in np.percentile(d[fin], [2.5, 97.5])] if fin.sum() > 1 else None,
                                z=_f(pt / se) if se else None, n_cells=int(pair[n][int(k.split('_L')[1])].sum()),
                                ci_rule='point +- 1.96 bootstrap SD (round-3 N3)')
    contrasts = {}
    for (a_, b_), vals in point['_xpair'].items():
        key = f'{a_}__vs__{b_}'; contrasts[key] = dict(variant=a_, comparator=b_)
        for k, (ea, eb) in vals.items():
            L = int(k.split('_L')[1]); d = np.array([bb['_xpair'][(a_, b_)][k][0] - bb['_xpair'][(a_, b_)][k][1] for bb in boots], float)
            pt = ea - eb; lo, hi, se = paired_ci(pt, d)
            contrasts[key][k] = dict(variant_err=_f(ea), comparator_err=_f(eb), delta=_f(pt), se=_f(se), ci95=[lo, hi] if lo is not None else None,
                                     n_common=int(xmask[(a_, b_)][L].sum()), mask=xmask[(a_, b_)][L].tolist(),
                                     rule='variant - comparator on the common promised mask (same path as deltas_vs_ref)')
    floor = {}
    for n in methods:
        floor[n] = {}
        for L in Ls:
            msk = own[n][L]
            if not msk.any():
                floor[n][f'L{L}'] = None; continue
            acc = []
            for _ in range(200):
                ha, hb = strat_halves(rs, nch[L], stratify)
                A = moments(truth[L]['m2'], truth[L]['m4'], truth[L]['mabs'], L, Ts[L], ha)
                B = moments(truth[L]['m2'], truth[L]['m4'], truth[L]['mabs'], L, Ts[L], hb)
                acc.append([np.mean(np.abs(A['m2'][msk] / B['m2'][msk] - 1)), np.sqrt(np.mean((A['U4'][msk] - B['U4'][msk]) ** 2))])
            a = np.array(acc).mean(0); kind = 'rollout' if is_roll[n] else 'point'
            floor[n][f'L{L}'] = {k: dict(half_split=_f(v), rollout=_f(v / np.sqrt(2)), point=_f(v / 2), applies=kind)
                                 for k, v in zip(('E_m2', 'E_U4'), a)}
    tr = {L: moments(truth[L]['m2'], truth[L]['m4'], truth[L]['mabs'], L, Ts[L]) for L in Ls}
    per_T = {f'L{L}': dict(T=Ts[L].tolist(), truth_status=tdiag[L]['status'], broad=bmask[L].tolist(),
                           truth={k: [_f(x) for x in v] for k, v in tr[L].items()},
                           promised={n: prom[n][L].tolist() for n in methods},
                           **{n: {k: [_f(x) for x in v] for k, v in obs(n, L).items()} for n in methods}) for L in Ls}
    excluded = {f'L{L}': Ts[L][~tok[L]].tolist() for L in Ls}
    return dict(summary=summ, deltas_vs_ref=deltas, pair_contrasts=contrasts, ref=ref, noise_floor=floor,
                truth_crossings={k: v for k, v in point['_truth_Tx'].items()},
                crossing_sets={f'{a}_{b}': list(map(float, T)) for (a, b), T in cross_T.items()},
                truth_stationarity={f'L{L}': {s: int(sum(x == s for x in tdiag[L]['status'])) for s in ('stationary', 'undetermined', 'nonstationary')} for L in Ls},
                truth_excluded_nonstationary=excluded, extension_required=any(len(v) for v in excluded.values()),
                penalty=pen, per_T=per_T, nb=nb, seed=seed, focus_T=focus,
                stratified=bool(stratify and all(nch[L] % 3 == 0 for L in Ls)),
                note='GP-FSS/M4 uncertainty conditional on the contract (point predictions fixed in the bootstrap).')


def score_quench(truth, methods, nb=1000, seed=20261015, ref='emu'):
    """truth: {L: m[len(t), chains]}; methods: {name: {L: m[len(t), chains] (rollout) or logm2 [len(t)] (point)}}.
    Quench chains all start at infinite temperature: plain (unstratified) resampling."""
    rs = np.random.RandomState(seed); Ls = sorted(truth)
    lm = lambda m, idx=None: np.log(((m if idx is None else m[:, idx]) ** 2).mean(1))

    def errs(tidx, midx):
        out = {}
        for n, v in methods.items():
            out[n] = {}
            for L in Ls:
                lt = lm(truth[L], None if tidx is None else tidx[L])
                lp = lm(v[L], None if midx is None else midx[n][L]) if np.ndim(v[L]) == 2 else np.asarray(v[L], float)
                out[n][f'Eq_L{L}'] = float(np.mean(np.abs(lp - lt)))
        return out
    point = errs(None, None); boots = []
    for _ in range(nb):
        tidx = {L: rs.randint(0, truth[L].shape[1], truth[L].shape[1]) for L in Ls}
        midx = {n: {L: rs.randint(0, v[L].shape[1], v[L].shape[1]) for L in Ls} for n, v in methods.items() if np.ndim(v[Ls[0]]) == 2}
        boots.append(errs(tidx, midx))
    summ = {n: {k: dict(point=_f(p), se=_f(np.nanstd([b[n][k] for b in boots], ddof=1))) for k, p in point[n].items()} for n in methods}
    deltas = {n: {k: dict(delta=_f(point[n][k] - point[ref][k]), se=_f(np.nanstd([b[n][k] - b[ref][k] for b in boots], ddof=1)))
                  for k in point[n]} for n in methods if n != ref and ref in methods}
    floor = {}
    for L in Ls:
        C = truth[L].shape[1]; a = []
        for _ in range(200):
            p = rs.permutation(C); a.append(np.mean(np.abs(lm(truth[L], p[:C // 2]) - lm(truth[L], p[C // 2:2 * (C // 2)]))))
        v = float(np.mean(a)); floor[f'L{L}'] = dict(half_split=v, rollout=v / np.sqrt(2), point=v / 2)
    return dict(summary=summ, deltas_vs_ref=deltas, ref=ref, noise_floor=floor, nb=nb, seed=seed)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None
