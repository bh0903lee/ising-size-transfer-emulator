"""N4-04: independent analysis of the raw V4/V5 series (validation/tau_raw/, written by validate_tau_raw.py).

Recomputes from the raw files only (no simulation):
  R0  reproduction of the original validate.json V4/V5 numbers from the [::5] subsample of the 'same' rerun (exact RNG
      identity => equality to round-off is required)
  R1  tau_int(|M|^2) at Tc with h2hlib.stats.tau_int (Sokal self-consistent window, c = 6) on the full 2-sweep series and
      on the original 10-sweep subsample; window sensitivity c = 4, 6, 8, 10; closure; the integrated curve tau(W)
  R2  chain bootstrap (stratified by the three initial-condition groups, nb = 400) 95% CIs of tau_int and of the
      effective exponent d log tau / d log L (three-size fit and the two pairwise slopes)
  R3  tail: exponential fit of the normalised autocorrelation on lags [tau_int, 3 tau_int] -> tau_exp (with bootstrap CI)
  R4  half and initial-condition diagnostics: tau_int and <m2> on the first / second record half and per start group;
      burn-in relaxation of the per-group <m2> (ordered vs random starts) -> the first time after which all group means
      stay within 3 standard errors of the record mean (t_relax)
  R5  record-length dependence: same estimators on the independent 4x longer 'long' runs, and on their first quarter
  R6  adequacy of the MAIN design (burn / nrec in sweeps) in units of tau_int, tau_exp and t_relax, with CIs
Writes validation/tau_analysis.json and validation/tau_analysis.md. Usage: python analyze_tau.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pottslib import H2H  # noqa: E402,F401
from h2hlib.stats import tau_int  # noqa: E402

RAW = HERE / 'validation' / 'tau_raw'
LS = (32, 64, 128)
NB = 400
MAIN = {64: (16000 * 2, 32000 * 2), 128: (40000 * 2, 48000 * 2)}      # cfg_main_draft burn / nrec (blocks x TAU) in sweeps
DT = 2                                                               # sweeps per record of the raw series


def per_chain_ac(x):
    n = x.shape[0]; y = x - x.mean(0); f = np.fft.rfft(y, n=2 * n, axis=0)
    return np.fft.irfft(f * np.conj(f), n=2 * n, axis=0)[:n] / (n - np.arange(n))[:, None]       # [n, B]


def tau_from_ac(ac, c=6.0):
    """Identical logic to h2hlib.stats.tau_int given the chain-mean autocovariance."""
    n = len(ac)
    if ac[0] <= 1e-14:
        return float('nan'), False
    rho = ac / ac[0]; tau = .5
    for w in range(1, n // 2):
        tau += rho[w]
        if w >= c * max(tau, .5):
            return float(tau), True
    return float(tau), False


def tau_exp_fit(ac, ti):
    rho = ac / ac[0]; a, b = max(1, int(ti)), max(int(ti) + 3, int(3 * ti))
    lag = np.arange(a, min(b, len(rho) // 2)); r = rho[lag]; ok = r > 0
    if ok.sum() < 3:
        return float('nan')
    sl = np.polyfit(lag[ok], np.log(r[ok]), 1)[0]
    return float(-1 / sl) if sl < 0 else float('nan')


def strat_idx(rs, B):
    idx = np.empty(B, int)
    for k in range(3):
        s = np.arange(k, B, 3); idx[k::3] = s[rs.randint(0, len(s), len(s))]
    return idx


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) > 2 else [None, None]


def analyse(M2, dt, rs, nb=NB):
    pac = per_chain_ac(M2); ac = pac.mean(1); B = M2.shape[1]
    t6, cl6 = tau_from_ac(ac, 6.); r = dict(tau_int_sweeps=t6 * dt, closed=cl6)
    r['window_c'] = {str(c): dict(tau=tau_from_ac(ac, c)[0] * dt, closed=tau_from_ac(ac, c)[1]) for c in (4., 6., 8., 10.)}
    r['tau_exp_sweeps'] = tau_exp_fit(ac, t6) * dt
    W = np.unique(np.round(np.geomspace(1, len(ac) // 2 - 1, 25)).astype(int))
    r['integrated_curve'] = dict(W_sweeps=(W * dt).tolist(), tau_sweeps=[float((.5 + np.cumsum(ac[1:] / ac[0])[w - 1]) * dt) for w in W])
    bt, be = [], []
    for _ in range(nb):
        j = strat_idx(rs, B); a = pac[:, j].mean(1); t = tau_from_ac(a, 6.)[0]; bt.append(t * dt); be.append(tau_exp_fit(a, t) * dt)
    r['tau_int_ci95'] = ci(bt); r['tau_exp_ci95'] = ci(be); r['_boot_tau'] = bt; r['_boot_texp'] = be
    return r


def relax(Mb, M2, every, tau_sweeps):
    """Burn-in relaxation of the start groups (ordered starts k%3 in {0,1} vs random starts k%3 == 2): D(t) = mean over
    ordered chains of m2(t) - mean over random chains of m2(t), smoothed by a moving average over ~tau_int/2. t_relax =
    the burn time after the LAST excursion of |D_smooth| above the 99th percentile of |D_smooth| in the record (where the
    groups are in equilibrium by construction of the comparison). None if the burn never settles."""
    B = Mb.shape[1]; o = np.r_[np.arange(0, B, 3), np.arange(1, B, 3)]; r = np.arange(2, B, 3)
    step = every // DT; rec = M2[step - 1::step]                                       # record at the burn spacing
    w = max(1, int(round(.5 * tau_sweeps / every)))
    sm = lambda x: np.convolve(x, np.ones(w) / w, mode='valid')
    Db, Dr = sm(Mb[:, o].mean(1) - Mb[:, r].mean(1)), sm(rec[:, o].mean(1) - rec[:, r].mean(1))
    thr = float(np.percentile(np.abs(Dr), 99)); bad = np.flatnonzero(np.abs(Db) > thr)
    sig = float(Dr.std()); tb = (np.arange(len(Db)) + w) * every
    first_low = np.flatnonzero(Db < 3 * sig); seg = slice(0, first_low[0] if len(first_low) else len(Db))
    fit = None
    if seg.stop >= 3:
        sl, ic = np.polyfit(tb[seg], np.log(Db[seg]), 1)
        if sl < 0:
            tauD = -1 / sl; fit = dict(tau_D_sweeps=float(tauD), D0=float(np.exp(ic)), noise_sd=sig,
                                       t_to_noise_over_10_sweeps=float(tauD * math.log(np.exp(ic) / (sig / 10))) if np.exp(ic) > sig / 10 else 0.,
                                       fit_points=int(seg.stop))
    t = None if len(bad) and bad[-1] >= len(Db) - 1 else (0 if not len(bad) else int((bad[-1] + w) * every))
    mu = M2.mean(); g = [np.arange(k, B, 3) for k in range(3)]
    return dict(t_relax_sweeps=t, exp_fit=fit, threshold=thr, smooth_window_sweeps=w * every, D_burn_start=float(Db[0]), D_burn_end=float(Db[-1]),
                record_mean=float(mu), group_record_means=[float(M2[:, gi].mean()) for gi in g],
                D_trajectory=dict(t_sweeps=((np.arange(len(Db)) + w) * every)[::max(1, len(Db) // 40)].tolist(),
                                  D=Db[::max(1, len(Db) // 40)].tolist()))


def halves_groups(M2, rs):
    n = M2.shape[0]; h1, h2 = M2[:n // 2], M2[n // 2:]; B = M2.shape[1]
    dr = [(h2[:, j].mean() - h1[:, j].mean()) / M2[:, j].mean() for j in (strat_idx(rs, B) for _ in range(NB))]
    halves = dict(tau_first=tau_int(h1)[0] * DT, tau_second=tau_int(h2)[0] * DT, m2_first=float(h1.mean()), m2_second=float(h2.mean()),
                  drift_rel=float((h2.mean() - h1.mean()) / M2.mean()), drift_rel_ci95=ci(dr))
    groups = {['ordered0', 'ordered1', 'random'][k]: dict(tau=tau_int(M2[:, k::3])[0] * DT, m2=float(M2[:, k::3].mean()),
                                                        m2_se=float(M2[:, k::3].mean(0).std(ddof=1) / math.sqrt(len(range(k, B, 3)))))
              for k in range(3)}
    return halves, groups


def slope(Ls, ts):
    return float(np.polyfit(np.log(Ls), np.log(ts), 1)[0])


def main():
    rs = np.random.RandomState(20261019); val = json.loads((HERE / 'validation' / 'validate.json').read_text()); res = dict(R0={}, same={}, long={}, long_q1={})
    data = {}
    for part in ('same', 'long'):
        for L in LS:
            f = RAW / f'{part}_L{L}.npz'
            if f.exists():
                data[(part, L)] = dict(np.load(f)); data[(part, L)]['sidecar'] = json.loads((RAW / f'{part}_L{L}.npz.sidecar.json').read_text())
    for L in LS:
        if ('same', L) not in data:
            continue
        d = data[('same', L)]; E5, M5 = d['E'][::5], d['M2'][::5]
        t5, c5 = tau_int(M5); ec = E5.mean(0)
        o4, o5 = val['V4'][f'L{L}'], val['V5'][f'L{L}']
        res['R0'][f'L{L}'] = dict(E=float(ec.mean()), E_orig=o4['E'], E_absdiff=abs(float(ec.mean()) - o4['E']),
                                  se=float(ec.std(ddof=1) / math.sqrt(len(ec))), tau10=float(t5 * 10), tau10_orig=o5['tau_int_m2_sweeps'],
                                  tau_absdiff=abs(float(t5 * 10) - o5['tau_int_m2_sweeps']), reproduced=bool(abs(float(ec.mean()) - o4['E']) < 1e-9 and abs(t5 * 10 - o5['tau_int_m2_sweeps']) < 1e-6))
        a = analyse(d['M2'], DT, rs); a10 = analyse(M5, 10, rs)
        a['subsample10'] = {k: a10[k] for k in ('tau_int_sweeps', 'closed', 'tau_int_ci95', 'tau_exp_sweeps', 'tau_exp_ci95')}; a['_boot10'] = a10['_boot_tau']
        a['halves'], a['groups'] = halves_groups(d['M2'], rs); B = d['M2'].shape[1]
        a['burn'] = relax(d['M2_burn'], d['M2'], 10, a['tau_int_sweeps']); a['burn_sweeps'] = d['sidecar']['burn_sweeps']; a['record_sweeps'] = d['sidecar']['record_sweeps']
        a['E'] = dict(mean=float(d['E'].mean()), se=float(d['E'].mean(0).std(ddof=1) / math.sqrt(B)))
        res['same'][f'L{L}'] = a
    for L in LS:
        if ('long', L) not in data:
            continue
        d = data[('long', L)]; a = analyse(d['M2'], DT, rs); a['burn'] = relax(d['M2_burn'], d['M2'], 10, a['tau_int_sweeps'])
        a['halves'], a['groups'] = halves_groups(d['M2'], rs); a['burn_sweeps'] = d['sidecar']['burn_sweeps']
        a['record_sweeps'] = d['sidecar']['record_sweeps']; res['long'][f'L{L}'] = a
        q = d['M2'][:d['M2'].shape[0] // 4]; aq = analyse(q, DT, rs); res['long_q1'][f'L{L}'] = aq
    # exponents
    ex = {}
    for part in ('same', 'long', 'long_q1'):
        have = [L for L in LS if f'L{L}' in res[part]]
        if len(have) < 2:
            continue
        for key, bkey in (('tau_int_sweeps', '_boot_tau'), ('tau_exp_sweeps', '_boot_texp')):
            pts = [res[part][f'L{L}'][key] for L in have]; bs = [res[part][f'L{L}'][bkey] for L in have]
            ok = all(np.isfinite(pts))
            e = dict(sizes=have, fit=slope(have, pts) if ok else None,
                     fit_ci95=ci([slope(have, [b[i] for b in bs]) for i in range(NB) if all(np.isfinite([b[i] for b in bs]))]))
            for i in range(len(have) - 1):
                a_, b_ = have[i], have[i + 1]
                e[f'{a_}_{b_}'] = dict(slope=math.log(pts[i + 1] / pts[i]) / math.log(b_ / a_) if ok else None,
                                       ci95=ci([math.log(bs[i + 1][k] / bs[i][k]) / math.log(b_ / a_) for k in range(NB)
                                                if np.isfinite(bs[i][k]) and np.isfinite(bs[i + 1][k]) and bs[i][k] > 0 and bs[i + 1][k] > 0]))
            ex[f'{part}:{key}'] = e
        if part == 'same':
            pts = [res[part][f'L{L}']['subsample10']['tau_int_sweeps'] for L in have]; bs = [res[part][f'L{L}']['_boot10'] for L in have]
            ex['same:subsample10_tau_int (original estimator)'] = dict(sizes=have, fit=slope(have, pts),
                                                                       fit_ci95=ci([slope(have, [b[i] for b in bs]) for i in range(NB)]))
    res['exponents'] = ex
    # main design adequacy
    ad = {}
    for L, (bu, nr) in MAIN.items():
        src = res['long'].get(f'L{L}') or res['same'].get(f'L{L}')
        if src is None:
            continue
        ti, te = src['tau_int_sweeps'], src['tau_exp_sweeps']; tr = src.get('burn', {}).get('t_relax_sweeps'); fit = src.get('burn', {}).get('exp_fit') or {}
        ad[f'L{L}'] = dict(main_burn_sweeps=bu, main_record_sweeps=nr, source='long' if f'L{L}' in res['long'] else 'same',
                           burn_over_tau_int=bu / ti, burn_over_tau_int_ci95=[bu / x for x in reversed(src['tau_int_ci95'])] if None not in src['tau_int_ci95'] else None,
                           record_over_tau_int=nr / ti, burn_over_tau_exp=bu / te if np.isfinite(te) else None,
                           burn_over_tau_exp_ci95=[bu / x for x in reversed(src['tau_exp_ci95'])] if None not in src['tau_exp_ci95'] else None,
                           t_relax_validation_sweeps=tr, burn_over_t_relax=bu / tr if tr else None,
                           tau_D_start_groups_sweeps=fit.get('tau_D_sweeps'), burn_over_tau_D=bu / fit['tau_D_sweeps'] if fit.get('tau_D_sweeps') else None,
                           t_D_below_noise_over_10_sweeps=fit.get('t_to_noise_over_10_sweeps'),
                           n_eff_per_chain=nr / (2 * ti))
    res['main_design'] = ad
    for part in ('same', 'long', 'long_q1'):
        for v in res[part].values():
            for k in [k for k in v if k.startswith('_boot')]:
                v.pop(k)
    (HERE / 'validation' / 'tau_analysis.json').write_text(json.dumps(res, indent=1, default=float))
    write_md(res); print(json.dumps(dict(R0=res['R0'], exponents=ex, main=ad), indent=1, default=float)[:6000])


def _f(x, n=1):
    return 'n/a' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{n}f}'


def write_md(res):
    md = ['# N4-04 tau analysis from raw series (analyze_tau.py)', '',
          '## R0 reproduction of validate.json (same RNG/design, [::5] subsample)', '', '| L | E rerun | E original | tau10 rerun | tau10 original | reproduced |', '|---|---:|---:|---:|---:|---|']
    for L, v in res['R0'].items():
        md.append(f"| {L} | {v['E']:.6f} | {v['E_orig']:.6f} | {v['tau10']:.2f} | {v['tau10_orig']:.2f} | {v['reproduced']} |")
    md += ['', '## R1-R4 tau_int(|M|^2) at Tc (sweeps), chain-bootstrap 95% CI', '',
           '| run | L | record | tau_int (2-sweep) | CI | tau_int (10-sweep, original) | CI | c=4 / 8 / 10 | tau_exp | CI | start-group tau_D | halves tau 1st/2nd | drift_rel CI |',
           '|---|---|---:|---:|---|---:|---|---|---:|---|---:|---|---|']
    for part in ('same', 'long', 'long_q1'):
        for L, v in res[part].items():
            s10 = v.get('subsample10', {}); h = v.get('halves', {}); b = v.get('burn', {})
            md.append(f"| {part} | {L} | {v.get('record_sweeps', 'q1')} | {_f(v['tau_int_sweeps'])} | {[_f(x) for x in v['tau_int_ci95']]} | "
                      f"{_f(s10.get('tau_int_sweeps'))} | {[_f(x) for x in s10.get('tau_int_ci95', [None, None])]} | "
                      f"{' / '.join(_f(v['window_c'][c]['tau']) for c in ('4.0', '8.0', '10.0'))} | {_f(v['tau_exp_sweeps'])} | {[_f(x) for x in v['tau_exp_ci95']]} | "
                      f"{_f((b.get('exp_fit') or {}).get('tau_D_sweeps'))} | {_f(h.get('tau_first'))}/{_f(h.get('tau_second'))} | {[_f(x, 4) for x in h.get('drift_rel_ci95', [None, None])]} |")
    md += ['', '## R2/R5 effective exponents d log tau / d log L', '', '| estimator | fit | CI | pairwise |', '|---|---:|---|---|']
    for k, e in res['exponents'].items():
        pw = '; '.join(f"{p}: {_f(e[p]['slope'], 2)} {[_f(x, 2) for x in e[p]['ci95']]}" for p in e if '_' in p and p[0].isdigit())
        md.append(f"| {k} | {_f(e['fit'], 3)} | {[_f(x, 2) for x in e['fit_ci95']]} | {pw} |")
    md += ['', 'R4 note: t_relax_sweeps in the JSON (last excursion of the smoothed start-group difference above its record 99th '
           'percentile) is a multiple-testing statistic that grows with the burn length; the exponential fit tau_D is used instead.']
    md += ['', '## R6 main design (cfg_main_draft) in units of the validation times', '',
           '| L | burn sweeps | record sweeps | burn / tau_int | CI | burn / tau_exp | CI | start-group tau_D | burn / tau_D | t(D < noise/10) | record / tau_int | N_eff per chain |', '|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|']
    for L, a in res['main_design'].items():
        md.append(f"| {L} | {a['main_burn_sweeps']} | {a['main_record_sweeps']} | {_f(a['burn_over_tau_int'])} | {[_f(x) for x in (a['burn_over_tau_int_ci95'] or [None, None])]} | "
                  f"{_f(a['burn_over_tau_exp'])} | {[_f(x) for x in (a['burn_over_tau_exp_ci95'] or [None, None])]} | {_f(a['tau_D_start_groups_sweeps'])} | {_f(a['burn_over_tau_D'])} | {_f(a['t_D_below_noise_over_10_sweeps'], 0)} | {_f(a['record_over_tau_int'])} | {_f(a['n_eff_per_chain'])} |")
    (HERE / 'validation' / 'tau_analysis.md').write_text('\n'.join(md) + '\n')


if __name__ == '__main__':
    main()
