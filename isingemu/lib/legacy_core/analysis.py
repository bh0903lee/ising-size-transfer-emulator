"""Analysis of the calibration experiment. Works on whatever jobs have finished (partial runs are labelled as such).
Applies the preregistered decision rules and writes results.json. Decision denominators are the preregistered units
(every training seed x target); a unit without usable cells counts against the proposed method; paired comparisons use
the temperature cells that both methods resolved; exclusions are reported."""
import json, math, re
from pathlib import Path
import numpy as np
import sim as S

Q = S.QGRID


def U4(m2c, m4c):
    return 1 - m4c.mean(-1) / (3 * m2c.mean(-1) ** 2)


def band_cov(pred_q, truth_q):
    """Fraction of the truth |m| distribution inside the predicted central 90% band (both given as quantile functions)."""
    lo, hi = np.interp([.05, .95], Q, pred_q)
    cdf = lambda v: float(np.interp(v, truth_q, Q, left=0., right=1.))
    return cdf(hi) - cdf(lo)


def cell_metrics(pred, truth, i, cfg):
    """pred/truth: dicts with U4, m2, absq (arrays over temperature) and mixing fields; i = temperature index."""
    mx = cfg['mixing']
    ok = all(float(d['rhat'][i]) < mx['rhat_max'] and float(d['ess'][i]) >= mx['ess_min'] for d in (pred, truth) if 'rhat' in d)
    return dict(dU=abs(pred['U4'][i] - truth['U4'][i]), dm=abs(pred['m2'][i] / truth['m2'][i] - 1),
                cov=band_cov(pred['absq'][i], truth['absq'][i]) if pred.get('absq') is not None else np.nan,
                w1=float(np.mean(abs(np.asarray(pred['absq'][i]) - truth['absq'][i]))) if pred.get('absq') is not None else np.nan, resolved=bool(ok))


def ok_mix(d, i, cfg):
    mx = cfg['mixing']
    return bool(float(d['rhat'][i]) < mx['rhat_max'] and float(d['ess'][i]) >= mx['ess_min'])


def unit_ratio(ra, rb, met):
    """Error ratio a/b for one (simulator, target) unit over the temperature cells that BOTH methods resolved.
    Returns (ratio or None, number of common cells)."""
    if ra is None or rb is None:
        return None, 0
    idx = [i for i, (ca, cb) in enumerate(zip(ra['cells'], rb['cells'])) if ca is not None and cb is not None and ca['resolved'] and cb['resolved']]
    if not idx:
        return None, 0
    a = float(np.mean([ra['cells'][i][met] for i in idx])); b = float(np.mean([rb['cells'][i][met] for i in idx]))
    return a / max(b, 1e-12), len(idx)


def paired_item(a, b, units, met):
    """Pre-registered paired rule on a FIXED list of planned units: median ratio <= 0.7 and wins in >= 80% of the planned
    units. A unit without a usable comparison counts as a loss (ratio = +inf)."""
    ratios, ncell = [], 0
    for u in units:
        r, n = unit_ratio(a.get(u), b.get(u), met); ratios.append(math.inf if r is None else r); ncell += n
    ratios = np.array(ratios, float); avail = int(np.isfinite(ratios).sum()); wins = int((ratios < 1).sum()); need = math.ceil(.8 * len(units))
    med = float(np.median(ratios)) if len(ratios) else math.inf
    return dict(n_planned=len(units), n_available=avail, median_ratio=med if math.isfinite(med) else None, wins=wins, wins_needed=need, common_cells=ncell,
                passed=bool(len(units) > 0 and math.isfinite(med) and med <= .7 and wins >= need))


def decide(rows, cfg, sims, targets, Ls, complete):
    """Decision items for every size (only the largest size enters the verdict) and the overall verdict."""
    def sel(method, L):
        return {(r['sim'], r['target']): r for r in rows if r['method'] == method and r['L'] == L and r['sim'].startswith('emu')}
    dec = {}; Lmax = max(Ls); units = [(s, t) for s in sims for t in targets]; cellkey = {'E_U': 'dU', 'E_m': 'dm'}
    transfer = [t for t in targets if float(cfg['targets'][t]) != 0.]
    for L in Ls:
        a = sel('cal_RG', L)
        for alt in ('cal_U4', 'cal_affine'):
            b = sel(alt, L)
            for met in ('E_U', 'E_m'):
                dec[f'P1_L{L}_{alt}_{met}'] = paired_item(a, b, units, cellkey[met])
                for t in targets:
                    dec[f'P3_L{L}_{t}_{alt}_{met}'] = paired_item(a, b, [u for u in units if u[1] == t], cellkey[met])
        vals = {k: [a[u][k] if u in a else np.nan for u in units] for k in ('E_U', 'E_m', 'cov')}
        avail = int(np.sum(np.isfinite(vals['E_U'])))
        if avail:
            eu, em, cv = (float(np.nanmean(vals[k])) for k in ('E_U', 'E_m', 'cov')); tol = cfg['tolerance']
            dec[f'P2_L{L}'] = dict(n_planned=len(units), n_available=avail, mean_E_U=eu, mean_E_m=em, mean_cov90=cv,
                                   passed=bool(avail == len(units) and eu <= tol['U4'] and em <= tol['m2_rel'] and .80 <= cv <= .97))
        else:
            dec[f'P2_L{L}'] = dict(n_planned=len(units), n_available=0, mean_E_U=None, mean_E_m=None, mean_cov90=None, passed=False)
        bc = [a[u].get('band_cov_U4', np.nan) if u in a else np.nan for u in units]
        if np.isfinite(bc).any():
            dec[f'P5_L{L}'] = dict(n_planned=len(units), n_available=int(np.isfinite(bc).sum()), mean_band_cov_U4=float(np.nanmean(bc)), passed=bool(np.nanmean(bc) >= .75))
        x = sel('cal_RG_exactTc', L); v = [abs(r['dU_Tref']) for r in x.values() if np.isfinite(r['dU_Tref'])]
        if v:
            dec[f'P4_L{L}'] = dict(n_planned=len(sims), n_available=len(v), mean_abs_dU_Tref_exactTc=float(np.mean(v)), passed=bool(np.mean(v) <= .015))
    p1 = [dec[f'P1_L{Lmax}_{alt}_{met}']['passed'] for alt in ('cal_U4', 'cal_affine') for met in ('E_U', 'E_m')]
    p2 = dec[f'P2_L{Lmax}']['passed']
    p3 = [dec[f'P3_L{Lmax}_{t}_{alt}_{met}']['passed'] for t in transfer for alt in ('cal_U4', 'cal_affine') for met in ('E_U', 'E_m')]
    if not complete:
        verdict = 'INCOMPLETE'
    elif all(p1) and p2 and p3 and all(p3):
        verdict = 'CONTINUE'
    elif p2 or any(p1):
        verdict = 'PARTIAL'
    else:
        verdict = 'STOP'
    return dec, verdict


def calib_input_mixing(cfg, out, sims, targets):
    """Mixing diagnostics of the data that entered the calibrations (recorded, not used to gate anything)."""
    mx = cfg['mixing']; rep = []
    for name in [f'tsmall_{t}' for t in targets] + [f'curves_{s}' for s in sims + ['classical']]:
        f = out / f'{name}.npz'
        if not f.exists():
            continue
        z = np.load(f); n = bad = 0; open_tau = 0
        for k in z.files:
            if k.endswith('_rhat_m2') and not k.startswith('tau_'):
                e = z[k[:-len('_rhat_m2')] + '_ess_m2']; n += e.size; bad += int(((z[k] >= mx['rhat_max']) | (e < mx['ess_min'])).sum())
            if k.startswith('tau_') and k.endswith('_tau_m_closed'):
                open_tau += int((~z[k].astype(bool)).sum())
        rep.append(dict(file=name, cells=n, cells_failing=bad, tau_windows_open=open_tau))
    return rep


def main(cfg, out):
    out = Path(out); res = dict(config=cfg['name'], units=[], notes=[])
    targets = list(cfg['targets']); sims = [f'emu{s}' for s in cfg['train_seeds']]; Ls = cfg['eval_sizes']
    truth = {}
    for t in targets:
        for L in Ls:
            f = out / f'tlarge_{t}_L{L}.npz'
            if not f.exists():
                continue
            z = np.load(f); d = {}
            for tag in ('truth', 'replica'):
                d[tag] = dict(U4=U4(z[f'{tag}_m2c'], z[f'{tag}_m4c']), m2=z[f'{tag}_m2c'].mean(-1), absq=z[f'{tag}_absq'], rhat=z[f'{tag}_rhat_m2'], ess=z[f'{tag}_ess_m2'],
                              tau=z[f'{tag}_tau_m'] * float(z['stride_sweeps']), tau_closed=z[f'{tag}_tau_m_closed'])
            d['T'] = z['T']; truth[(t, L)] = d
    rows = []  # one row per (method, sim, target, L)

    def add(method, sim, t, L, pred, extra=None):
        tr = truth[(t, L)]['truth']; nT = len(truth[(t, L)]['T']); cells = []
        for i in range(nT):
            if pred.get('valid') is not None and not pred['valid'][i]:
                cells.append(None); continue
            cells.append(cell_metrics(pred, tr, i, cfg))
        good = [c for c in cells if c is not None and c['resolved']]
        ic = nT // 2  # Tref
        r = dict(method=method, sim=sim, target=t, L=L, n_cells=nT, n_used=len(good), n_abstain=sum(c is None for c in cells),
                 n_unresolved=sum(c is not None and not c['resolved'] for c in cells), cells=cells,
                 E_U=float(np.mean([c['dU'] for c in good])) if good else np.nan, E_m=float(np.mean([c['dm'] for c in good])) if good else np.nan,
                 cov=float(np.nanmean([c['cov'] for c in good])) if good else np.nan, w1=float(np.nanmean([c['w1'] for c in good])) if good else np.nan,
                 dU_Tref=float(pred['U4'][ic] - tr['U4'][ic]) if (cells[ic] is not None and cells[ic]['resolved']) else np.nan, U4_Tref=float(pred['U4'][ic]), U4_truth_Tref=float(tr['U4'][ic]),
                 m2_ratio_Tref=float(pred['m2'][ic] / tr['m2'][ic]))
        if extra:
            r.update(extra)
        rows.append(r)
    for (t, L), d in truth.items():
        add('truth_replica', 'truth', t, L, d['replica'])
        f = out / f'fss_{t}.json'
        if f.exists():
            fs = json.loads(f.read_text())
            for tag in ('est', 'exact'):
                p = fs['pred'][tag][str(L)]
                tr = d['truth']; ic = len(d['T']) // 2
                add(f'FSS_{tag}', 'none', t, L, dict(U4=np.array(p['U4']), m2=np.exp(np.array(p['logm2'])), absq=np.array(p['absq']), valid=np.array(p['inside_grid'])),
                    dict(tau_ratio=float(p['tau_sweeps_at_Tref'] / tr['tau'][ic]) if tr['tau_closed'][ic] else np.nan))
        for s in sims + ['classical']:
            f = out / f'eval_{s}_{t}_L{L}.npz'; fc = out / f'calib_{s}_{t}.json'
            if not f.exists() or not fc.exists():
                continue
            z = np.load(f); vs = json.loads((out / f'eval_{s}_{t}_L{L}.json').read_text())['variants']; cal = json.loads(fc.read_text())
            Tall = np.array(cal['T']); ix = [int(np.argmin(abs(Tall - x))) for x in d['T']]; ic = len(d['T']) // 2; tr = d['truth']
            for k, v in enumerate(vs):
                amp = z['amp'][k]; pred = dict(U4=U4(z['m2c'][k], z['m4c'][k]), m2=z['m2c'][k].mean(-1) * amp, absq=z['absq'][k] * np.sqrt(amp)[:, None],
                                               rhat=z['rhat_m2'][k], ess=z['ess_m2'][k], valid=z['valid'][k])
                ex = {}
                if v.startswith('cal_RG'):
                    tau_p = float(z['tau_m'][k][ic]) * float(z['stride_sweeps']) * cal['time_factor']
                    ex['tau_ratio'] = tau_p / float(tr['tau'][ic]) if (tr['tau_closed'][ic] and z['tau_m_closed'][k][ic] and cal.get('tau_closed', False)) else np.nan
                    b = cal['variants'][v].get('band', {}).get(str(L))
                    if b:
                        # reference metric: only temperatures with a resolved truth cell and a finite band are counted
                        tok = np.array([ok_mix(tr, i, cfg) for i in range(len(d['T']))])
                        lo = np.array(b['U4_q05'], float)[ix]; hi = np.array(b['U4_q95'], float)[ix]; use = tok & np.isfinite(lo) & np.isfinite(hi)
                        ex['band_cov_U4'] = float(np.mean(((tr['U4'] >= lo) & (tr['U4'] <= hi))[use])) if use.any() else np.nan
                        ex['band_width_U4'] = float(np.mean((hi - lo)[use])) if use.any() else np.nan; ex['band_cells_used'] = int(use.sum())
                        lo = np.array(b['logm2_q05'], float)[ix]; hi = np.array(b['logm2_q95'], float)[ix]; lm = np.log(tr['m2']); use = tok & np.isfinite(lo) & np.isfinite(hi)
                        ex['band_cov_m2'] = float(np.mean(((lm >= lo) & (lm <= hi))[use])) if use.any() else np.nan
                        ex['band_outside_grid_max'] = float(np.max(np.array(b.get('frac_outside_grid', [0.]), float)[ix]))
                    ex['dTin_boot_sd'] = float(np.nanmean(cal['variants'][v].get('T_in_boot_sd', [np.nan])))
                add(v, s, t, L, pred, ex)
    res['rows'] = rows
    # ---------------------------------------------------------------- pre-registered decisions
    expected = [out / f'eval_{s}_{t}_L{L}.npz' for s in sims for t in targets for L in Ls]
    expected += [out / f'eval_classical_{t}_L{L}.npz' for t in cfg.get('classical_targets', []) for L in Ls]
    expected += [out / f'tlarge_{t}_L{L}.npz' for t in targets for L in Ls] + [out / f'fss_{t}.json' for t in targets]
    expected += [out / f'calib_{s}_{t}.json' for s in sims for t in targets] + [out / f'calib_classical_{t}.json' for t in cfg.get('classical_targets', [])]
    missing = [f.name for f in expected if not f.exists()]
    complete = not missing
    dec, verdict = decide(rows, cfg, sims, targets, Ls, complete)
    res.update(decisions=dec, verdict=verdict, complete=bool(complete), missing_files=missing)
    res['calibration_input_mixing'] = calib_input_mixing(cfg, out, sims, targets)
    st = out.parent / 'state'
    res['failed_attempts'] = len(list(st.glob('*.fail.*'))) if st.exists() else None
    res['notes'].append('The uncalibrated emulator (`uncal`) was excluded from evaluation at L >= %d by the code at launch time. The preregistration does not state this restriction. Comparisons with the uncalibrated emulator exist only at smaller sizes.' % cfg['large_from'])
    res['notes'].append('Decision denominators are all preregistered units (training seed x target system). A unit without usable cells counts as a loss for the proposed method. Ratios between methods are computed only on temperature cells resolved by both methods.')
    res['notes'].append('Band coverage is a reference indicator that reflects only calibration-sample noise. Only temperatures with a finite band and a resolved truth cell are counted.')
    # ---------------------------------------------------------------- aggregate table
    methods = ['uncal', 'cal_U4', 'cal_affine', 'cal_RG', 'cal_RG_exactTc', 'FSS_est', 'FSS_exact', 'truth_replica']
    agg = []
    for t in targets + ['ALL']:
        for L in Ls:
            for m in methods:
                for group, filt in (('emulator', lambda s: s.startswith('emu')), ('classical', lambda s: s == 'classical'), ('other', lambda s: s in ('none', 'truth'))):
                    rr = [r for r in rows if r['method'] == m and r['L'] == L and filt(r['sim']) and (t == 'ALL' or r['target'] == t)]
                    if not rr:
                        continue
                    f = lambda k: (float(np.nanmean([r.get(k, np.nan) for r in rr])), float(np.nanstd([r.get(k, np.nan) for r in rr])))
                    agg.append(dict(target=t, L=L, method=m, group=group, n=len(rr), E_U=f('E_U'), E_m=f('E_m'), cov=f('cov'), tau_ratio=f('tau_ratio'),
                                    abstain=float(np.mean([r['n_abstain'] / r['n_cells'] for r in rr])), unresolved=float(np.mean([r['n_unresolved'] / r['n_cells'] for r in rr])),
                                    used=float(np.mean([r['n_used'] / r['n_cells'] for r in rr]))))
    res['aggregate'] = agg
    # compute cost from the job logs
    logs = out.parent / 'logs'; cost = {}
    if logs.exists():
        for f in logs.glob('*.log'):
            m = re.findall(r'JOB_OK \S+ ([\d.]+)s', f.read_text())
            if m:
                cost[f.stem] = float(m[-1])
    res['cost_seconds'] = cost
    # likelihood misalignment summary
    mis = []
    for s in cfg['train_seeds']:
        ft = out / f'train_s{s}.json'; fc = out / f'calib_emu{s}_NN.json'
        if ft.exists() and fc.exists():
            tr = json.loads(ft.read_text()); cal = json.loads(fc.read_text()); d = np.array(tr['nll_delta']); n = np.array(tr['nll'])
            ic = len(cal['T']) // 2; shift = cal['variants']['cal_RG']['T_in'][ic] - cal['T'][ic]
            mis.append(dict(seed=s, argmin_delta=float(d[np.argmin(n)]), shift=float(shift), nll_excess=float(np.interp(shift, d, n) - n.min())))
    res['likelihood_misalignment'] = mis
    (out.parent / 'results.json').write_text(json.dumps(res, indent=1, default=float))
    return res
