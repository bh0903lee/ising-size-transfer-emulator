"""Correlation length under driving: the per-period score blocks of the original scorer (truth, models, s
exponents, noise floors, paired contrasts) on chain-weighted phase curves."""
import math
import warnings

import numpy as np

from verify.ports.periodic import strat_halves, strat_resample
from verify.ports.periodic_raw import cycle_areas, phase_curves
from verify.ports.xi import _f, ci, r_half, seed_of, xi12


def proto_of(cfg, P):
    r = next((x for x in cfg['periods'] if x['P'] == P))
    return dict(name=f'P{P}', **cfg['drive'], period=P, n_periods=r['n'], rec_every=r['rec_every'], burn=cfg['burn'], window_start=r['window_start'])


def window(p):
    return list(range(p['window_start'], p['n_periods']))


def band(b):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return (np.nanpercentile(b, 2.5, 1), np.nanpercentile(b, 97.5, 1), np.nanstd(b, 1, ddof=1))


def quant(R, w):
    g = lambda k: R.ph[k] @ w.T
    (m2, m4) = (g('m2'), g('m4'))
    l = R.L // 2
    with np.errstate(all='ignore'):
        q = dict(m2=m2, m2w=m2.mean(0), mw=g('m').mean(0), U4=1 - m4 / (3 * m2 ** 2), A=np.array([cycle_areas(R.t, R.T, y, R.p)[R.W].mean() for y in (R.m2s @ w.T).T]))
        if R.sf:
            (S1, S2) = (g('S10'), g('S20'))
            x2 = l * l * m2 / S1 - 1
            q.update(xi=xi12(S1, S2, l), rho=S1 / S2, RB1=R_from_sums(g('s0')[..., None], g('s1')[..., None]), xi2=np.where((q['U4'] < R.u4max) & (x2 > 0), np.sqrt(np.abs(x2)) / math.sin(math.pi / l), np.nan))
    return q


def rng_of(cfg, *key):
    return np.random.RandomState(seed_of(cfg['boot_label'], *key) % 2 ** 32)


STATES = ('valid', 'over_quarter', 'l128_l256_disagree', 'noisy', 'undefined_nonOZ', 'undefined_low')


def init_diag(R, b):
    if R.B % 3:
        return None
    nm = ('plus', 'minus', 'random')
    o = dict(strata={}, diffs={})
    v = {}
    for (k, n) in enumerate(nm):
        w = R.w[:, k::3] * 3
        w0 = np.full(R.B // 3, 3 / R.B)
        v[n] = {q: (R.ph[q][:, k::3] @ w0, R.ph[q][:, k::3] @ w.T) for q in ('m2', 'm')}
        o['strata'][n] = {f'{q}w': ci(v[n][q][0].mean(), v[n][q][1].mean(0)) for q in ('m2', 'm')}
    for (a, c) in (('plus', 'minus'), ('plus', 'random'), ('minus', 'random')):
        d = {}
        for q in ('m2', 'm'):
            c_ = ci(v[a][q][0].mean() - v[c][q][0].mean(), v[a][q][1].mean(0) - v[c][q][1].mean(0))
            c_['label'] = 'no difference resolved' if not c_['ci95'] or c_['ci95'][0] <= 0 <= c_['ci95'][1] else 'differ'
            d[f'd_{q}w'] = c_
        (lo, hi, _) = band(v[a]['m2'][1] - v[c]['m2'][1])
        d['frac_phases_m2_diff_excludes_0'] = float(np.mean((lo > 0) | (hi < 0)))
        o['diffs'][f'{a}-{c}'] = d
    o['label'] = 'differ' if any((x[f'd_{q}w']['label'] == 'differ' for x in o['diffs'].values() for q in ('m2', 'm'))) else 'no difference resolved'
    return o


def xi_state(xi, bxi, rho, L, th, extra_fs=None):
    l = L // 2
    (k1, k2) = (4 * math.sin(math.pi / l) ** 2, 4 * math.sin(2 * math.pi / l) ** 2)
    (lo, hi, sd) = band(bxi)
    ok = np.isfinite(xi)
    nb = np.isfinite(bxi).sum(1)
    st = np.full(len(xi), 'valid', dtype=object)
    with np.errstate(invalid='ignore'):
        st[ok & ((xi <= th['xi_sigma'] * sd) | (nb < th['min_defined_frac'] * bxi.shape[1]))] = 'noisy'
        if extra_fs is not None:
            st[ok & extra_fs] = 'l128_l256_disagree'
        st[ok & (xi / L > th['fs_xi_over_L'])] = 'over_quarter'
        st[~ok & (rho * k1 >= k2)] = 'undefined_nonOZ'
        st[~ok & ~(rho * k1 >= k2)] = 'undefined_low'
    return dict(state=st, ok=ok, use=st == 'valid', lo=lo, hi=hi, sd=sd, nb=nb)


def counts(st, mask=None):
    st = st if mask is None else st[mask]
    return {s: int((st == s).sum()) for s in STATES}


def valid_max(xi, bxi, v):
    if not v['use'].any():
        return (None, None)
    im = int(np.argmax(np.where(v['use'], xi, -np.inf)))
    return (im, ci(xi[im], bxi[im]))


def raw_max(xi, rho, v):
    if not v['ok'].any():
        return None
    i = int(np.nanargmax(xi))
    return dict(point=_f(xi[i]), phase=i, rho=_f(rho[i]), state=v['state'][i], note='diagnostic only')


def ratio_ci(c, x):
    return None if not c or c.get('point') is None else dict(point=c['point'] / x, ci95=[y / x for y in c['ci95']] if c.get('ci95') else None)


def sim_band(xi, bxi, use, level=0.95):
    nV = int(use.sum())
    o = dict(level=level, n_V=nV, c=None, frac_inf=None, lo_max=None, lo_max_phase=None, hi_max=None)
    if not nV:
        return o
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        (lx, lb) = (np.log(xi[use]), np.log(bxi[use]))
        sd = np.nanstd(lb, 1, ddof=1)
        z = np.abs(lb - lx[:, None]) / sd[:, None]
        T = np.where(np.isfinite(z).all(0), z.max(0), np.inf)
    c = float(np.quantile(T, level, method='higher'))
    o['frac_inf'] = float(np.mean(~np.isfinite(T)))
    if not np.isfinite(c):
        return o
    (lo, hi) = (xi[use] * np.exp(-c * sd), xi[use] * np.exp(c * sd))
    iv = np.flatnonzero(use)
    i = int(np.argmax(lo))
    o.update(c=c, lo_max=float(lo[i]), lo_max_phase=int(iv[i]), hi_max=float(hi.max()))
    return o


NOT_ASSESSABLE = ('over_quarter', 'undefined_nonOZ', 'l128_l256_disagree')


def train_label(bd, cnt, TL):
    if not bd['n_V']:
        return 'no valid phase'
    if bd['c'] is None:
        return 'undetermined (no simultaneous band)'
    if bd['lo_max'] > TL:
        return f"measured correlation length exceeds the training size in part of the cycle (simultaneous 95% band over {bd['n_V']} valid phases)"
    if bd['hi_max'] < TL:
        k = {s: cnt[s] for s in NOT_ASSESSABLE if cnt.get(s)}
        if not k:
            return 'consistent with the easy case on all phases (objection not rejected)'
        return f'valid phases below training size; {sum(k.values())} phases not assessable (states ' + ', '.join((f'{s} {n}' for (s, n) in k.items())) + '): undetermined for the cycle'
    return 'undetermined'


def truth_block(R, q, b, cfg, big=None):
    th = cfg['thresholds']
    L = R.L
    xi = q['xi'][:, 0]
    rho = q['rho'][:, 0]
    nph = len(xi)
    extra = None
    if big:
        (lo, hi, _) = band(b['xi'])
        xb = big[0]['xi'][:, 0]
        (lb, hb, _) = band(big[1]['xi'])
        with np.errstate(invalid='ignore'):
            extra = np.isfinite(xi) & np.isfinite(xb) & ((xi < lb) | (xi > hb)) & ((xb < lo) | (xb > hi))
    v = xi_state(xi, b['xi'], rho, L, th, extra)
    use = v['use']
    (im, xm) = valid_max(xi, b['xi'], v)
    st = v['state']
    oq = st == 'over_quarter'
    o = dict(L=L, n_phase=nph, phase=((np.arange(nph) + 1) / nph).tolist(), xi=[_f(x) for x in xi], xi_lo=[_f(x) for x in v['lo']], xi_hi=[_f(x) for x in v['hi']], xi_n_boot=v['nb'].tolist(), xi_state=st.tolist(), state_counts=counts(st), n_valid=int(use.sum()), phase_max=im, phase_max_coord=(im + 1) / nph if im is not None else None, xi_valid_max=xm, xi_valid_max_note='pointwise, not selection-adjusted', xi_valid_min=_f(xi[use].min()) if use.any() else None, over_quarter_max=dict(point=_f(xi[oq].max()), note='xi_12 at L exceeds L/4: L-limited diagnostic, not a lower bound') if oq.any() else None, xi_max_raw=raw_max(xi, rho, v), m2w=ci(q['m2w'][0], b['m2w']), mw=ci(q['mw'][0], b['mw']), A=ci(q['A'][0], b['A']), m2=q['m2'][:, 0].tolist(), U4=q['U4'][:, 0].tolist(), U4_range=[_f(np.nanmin(q['U4'])), _f(np.nanmax(q['U4']))], R_B1_range=[_f(np.nanmin(q['RB1'])), _f(np.nanmax(q['RB1']))], R_half=[_f(x) for x in R.Rh])
    o['ratios'] = {k: ratio_ci(xm, x) for (k, x) in (('train_L', th['train_L']), ('target_L', th['target_L']), ('rf', th['rf_micro']))}
    o['ratios_note'] = 'pointwise, not selection-adjusted (interval at the selected maximum phase); descriptive only'
    o['ratio_flags'] = [s for s in ('over_quarter', 'undefined_nonOZ') if o['state_counts'][s]]
    o['train_band'] = sim_band(xi, b['xi'], use)
    o['train_label'] = train_label(o['train_band'], o['state_counts'], th['train_L'])
    x2 = q['xi2'][:, 0]
    o['xi_2nd'] = dict(n_phase=int(np.isfinite(x2).sum()), range=[_f(np.nanmin(x2)), _f(np.nanmax(x2))] if np.isfinite(x2).any() else None)
    if big and im is not None:
        vb = xi_state(big[0]['xi'][:, 0], big[1]['xi'], big[0]['rho'][:, 0], cfg['big_L'], th)
        o['big_at_phase_max'] = dict(ci(big[0]['xi'][im, 0], big[1]['xi'][im], min_frac=th['min_defined_frac']), state=vb['state'][im])
    rf = np.isfinite(R.Rh)
    with np.errstate(invalid='ignore'):
        ru = rf & ((q['U4'][:, 0] > th['u4_disordered']) | ~v['ok'])
    iR = int(np.argmax(np.where(ru, R.Rh, -np.inf))) if ru.any() else None
    o.update(R_half_used=ru.tolist(), R_half_n_used=int(ru.sum()), R_half_n_nan=int((~rf).sum()), R_half_used_states=counts(st, ru), phase_max_R_half=iR, R_half_max=_f(R.Rh[iR]) if iR is not None else None, R_half_over_quarter=None if iR is None else bool(R.Rh[iR] > th['fs_rhalf_over_L'] * L))
    return (o, dict(use=use, im=im, iR=iR, state=st))


def s_label(c, delta):
    if not c or not c.get('ci95'):
        return 'undetermined (no interval)'
    (lo, hi) = c['ci95']
    if lo >= 2 - delta and hi <= 2 + delta:
        return f'compatible with self-averaging within delta = {delta:g}'
    if lo > 2 or hi < 2:
        return 'deviates from 2'
    return 'undetermined'


def s_block(La, Lb, A, Bq, delta):
    f = lambda a, b: -(np.log(b) - np.log(a)) / math.log(Lb / La)
    sp = f(A[0]['m2'][:, 0], Bq[0]['m2'][:, 0])
    (lo, hi, _) = band(f(A[1]['m2'], Bq[1]['m2']))
    w = ci(f(A[0]['m2w'][0], Bq[0]['m2w'][0]), f(A[1]['m2w'], Bq[1]['m2w']))
    ex = bool(w['ci95'] and (w['ci95'][0] > 2 or w['ci95'][1] < 2))
    ins = bool(w['ci95'] and w['ci95'][0] >= 2 - delta and (w['ci95'][1] <= 2 + delta))
    return dict(window=w, label=s_label(w, delta), ci_excludes_2=ex, ci_inside_delta=ins, phase_range=[float(sp.min()), float(sp.max())], phase=sp.tolist(), phase_lo=lo.tolist(), phase_hi=hi.tolist())


def errs(a, c, use=None, im=None):
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e = dict(E_m2=np.abs(np.log(a['m2']) - np.log(c['m2'])).mean(0), m2_ratio=a['m2w'] / c['m2w'], r=a['A'] / c['A'] - 1, m2w=a['m2w'], A=a['A'])
        if use is not None and 'xi' in a:
            n = a['xi'].shape[1]
            e['E_xi'] = np.abs(np.log(a['xi'][use]) - np.log(c['xi'][use])).mean(0) if use.any() else np.full(n, np.nan)
            e['xi_ratio'] = a['xi'][im] / c['xi'][im] if im is not None else np.full(n, np.nan)
    return e


def err_ci(pt, bs, min_frac):
    return {k: ci(pt[k][0], bs[k], 'pct' if k in ('m2w', 'A') else 'pc', min_frac if k in ('E_xi', 'xi_ratio') else 0.0) for k in pt}


def noise_half(R, aux, cfg, key):
    rs = rng_of(cfg, 'halves', *key)
    B = R.B
    (wa, wb) = (np.zeros((cfg['n_halfsplit'], B)), np.zeros((cfg['n_halfsplit'], B)))
    for i in range(cfg['n_halfsplit']):
        (a, b) = strat_halves(rs, B)
        wa[i, a] = 1 / len(a)
        wb[i, b] = 1 / len(b)
    (qa, qb) = (quant(R, wa), quant(R, wb))
    e = errs(qa, qb)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        h = dict(E_m2=np.mean(e['E_m2']), m2_ratio=np.mean(np.abs(np.log(e['m2_ratio']))), r=np.mean(np.abs(e['r'])), R_half_ratio=abs(math.log(R.RhA[aux['iR']] / R.RhB[aux['iR']])) if aux['iR'] is not None else np.nan)
        dxi = np.abs(np.log(qa['xi']) - np.log(qb['xi']))
    return dict(n_t=B, half_split={k: _f(v) for (k, v) in h.items()}, dxi=dxi, im=aux['im'])


def floor_of(h, n_p, use=None):
    f = math.sqrt((1 / n_p + 1 / h['n_t']) / (4 / h['n_t']))
    hs = dict(h['half_split'])
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hs['E_xi'] = _f(np.nanmean(h['dxi'][use].mean(0))) if use is not None and use.any() else None
        hs['xi_ratio'] = _f(np.nanmean(h['dxi'][h['im']])) if h['im'] is not None else None
    return dict(factor=f, half_split=hs, floor={k: None if v is None else v * f for (k, v) in hs.items()}, note='floor = half_split x factor; m2_ratio, xi_ratio, R_half_ratio as |log ratio|, r as |r|')


def multiples(o, fl):
    g = lambda k, f=abs: None if (o.get(k) or {}).get('point') is None or not fl.get(k) else _f(f(o[k]['point']) / fl[k])
    return dict(r=g('r'), E_m2=g('E_m2'), E_xi=g('E_xi'), m2_ratio=g('m2_ratio', lambda x: abs(math.log(x)) if x > 0 else np.nan))


def model_block(R, q, b, RT, qt, bt, aux, h, cfg, key):
    th = cfg['thresholds']
    xi = q['xi'][:, 0]
    v = xi_state(xi, b['xi'], q['rho'][:, 0], R.L, th)
    use = aux['use'] & v['use']
    (pt, bs) = (errs(q, qt, use, aux['im']), errs(b, bt, use, aux['im']))
    o = err_ci(pt, bs, th['min_defined_frac'])
    o['E_xi']['n_phase'] = int(use.sum())
    o['excluded_truth_valid_phases'] = counts(v['state'], aux['use'] & ~v['use'])
    im = aux['im']
    o['xi_ratio']['pred_state_at_phase'] = v['state'][im] if im is not None else None
    iR = aux['iR']
    o['R_half_ratio'] = _f(R.Rh[iR] / RT.Rh[iR]) if iR is not None else None
    (jm, xm) = valid_max(xi, b['xi'], v)
    nf = floor_of(h, R.B, use)
    o.update(L=R.L, chains=R.B, family=key[0].split('_s')[0], xi=[_f(x) for x in xi], xi_state=v['state'].tolist(), state_counts=counts(v['state']), xi_n_boot=v['nb'].tolist(), R_half=[_f(x) for x in R.Rh], m2=q['m2'][:, 0].tolist(), xi_valid_max=xm, xi_valid_max_phase=jm, xi_max_raw=raw_max(xi, q['rho'][:, 0], v), stationarity=stationarity(R, cfg, key), init=init_diag(R, b), noise_floor=nf)
    o['train_band'] = sim_band(xi, b['xi'], v['use'])
    o['train_label'] = train_label(o['train_band'], o['state_counts'], th['train_L'])
    o['floor_multiples'] = multiples(o, nf['floor'])
    return (o, dict(E_m2=(pt['E_m2'][0], bs['E_m2']), r=(pt['r'][0], bs['r']), floor=nf['floor'], n=R.B))


def paired(base, model, margin, n_truth=None, n_model=None):
    c = ci(base[0] - model[0], base[1] - model[1], 'pc')
    if not c['ci95']:
        c['label'] = 'undetermined (no interval)'
    elif c['ci95'][0] > 0:
        c['label'] = 'baseline worse'
    elif c['ci95'][1] < 0:
        c['label'] = 'baseline better'
    else:
        c['label'] = 'difference unresolved (CI includes 0)'
    c['within_truth_noise_floor'] = bool(c['ci95'] and margin is not None and (-margin <= c['ci95'][0]) and (c['ci95'][1] <= margin))
    c.update(margin=margin, n_truth=n_truth, n_model=n_model)
    if c['within_truth_noise_floor']:
        c['label_aux'] = '; difference within the truth sampling-noise floor at these chain counts'
    return c
