"""Periodic-drive statistics on full per-chain arrays (the scorer functions), used by --from-arrays and by
the unit tests that tie the extract-based recomputation to the original scorer."""
import math

import numpy as np

from verify.ports.periodic import paired_ci, strat_resample


PERIODIC = dict(min_cycles=3, delta_cycle=0.05, delta_window=0.1, area_floor=0.005, nb=200)


def cycle_of(t, p):
    return ((np.asarray(t) - 1) // p['period']).astype(int)


def cycle_areas(t, T, y, p):
    if p['kind'] != 'periodic':
        return None
    cyc = cycle_of(t, p)
    out = []
    for c in range(p['n_periods']):
        sel = cyc == c
        (x, v) = (np.asarray(T, float)[sel], np.asarray(y, float)[sel])
        out.append(float(abs(np.dot(x, np.roll(v, -1)) - np.dot(v, np.roll(x, -1))) / 2))
    return np.array(out)


def phase_curves(t, y, p, cycles):
    cyc = cycle_of(t, p)
    rows = [np.asarray(y)[cyc == c] for c in cycles]
    return np.mean(rows, 0)


def periodic_stats(t, T, m2, ec, p, window, area_floor):
    (Am, Ae) = (cycle_areas(t, T, m2, p)[window], cycle_areas(t, T, ec, p)[window])
    c = np.arange(len(window))
    h = len(window) // 2
    out = {}
    for (nm, A) in (('m', Am), ('e', Ae)):
        den = max(abs(A.mean()), area_floor)
        out[f'slope_{nm}'] = float(np.polyfit(c, A, 1)[0] / den) if len(A) > 1 else np.nan
        out[f'half_change_{nm}'] = float((A[-h:].mean() - A[:h].mean()) / den) if h else np.nan
    out['A_m'] = float(Am.mean())
    out['A_e'] = float(Ae.mean())
    return out


def phase_u(t, y, yc, p, window):
    h = len(window) // 2
    (a, b) = (phase_curves(t, y, p, window[:h]), phase_curves(t, y, p, window[-h:]))
    scale = float(np.sqrt(np.mean((np.r_[a, b] - np.r_[a, b].mean()) ** 2)) + 1e-12)
    if yc is None:
        U = float(np.mean((b - a) ** 2))
        return dict(U=U, se=0.0, scale=scale, value=float(np.sqrt(U) / scale))
    D = phase_curves(t, yc, p, window[-h:]) - phase_curves(t, yc, p, window[:h])
    B = D.shape[1]
    S = D.sum(1)
    Q = (D ** 2).sum(1)
    U = float(np.mean((S ** 2 - Q) / (B * (B - 1))))
    Sj = S[:, None] - D
    Qj = Q[:, None] - D ** 2
    Uj = np.mean((Sj ** 2 - Qj) / ((B - 1) * (B - 2)), 0)
    se = float(np.sqrt((B - 1) / B * np.sum((Uj - Uj.mean()) ** 2)))
    return dict(U=U, se=se, scale=scale, value=float(np.sqrt(max(U, 0.0)) / scale))


def periodic_test(t, T, m, ec, p, window, cfg=None, rs=None, point=None):
    c = dict(PERIODIC, **cfg or {})
    if 'delta_phase' not in c:
        raise ValueError("periodic stationarity needs cfg['periodic']['delta_phase'] (power-based tolerance from the pilot null; 0.15 in the smoke configs)")
    if len(window) < c['min_cycles']:
        return dict(passed=False, reason=f"window has {len(window)} < min_cycles={c['min_cycles']} cycles")
    if point is not None:
        pt = periodic_stats(t, T, point[0], point[1], p, window, c['area_floor'])
        ci = {k: (v, v) for (k, v) in pt.items()}
        ph = {x: phase_u(t, y, None, p, window) for (x, y) in (('m', point[0]), ('e', point[1]))}
    else:
        rs = rs or np.random.RandomState(20261021)
        pt = periodic_stats(t, T, (m ** 2).mean(1), ec.mean(1), p, window, c['area_floor'])
        B = m.shape[1]
        bs = []
        for _ in range(c['nb']):
            j = strat_resample(rs, B)
            bs.append(periodic_stats(t, T, (m[:, j] ** 2).mean(1), ec[:, j].mean(1), p, window, c['area_floor']))
        ci = {k: tuple(np.percentile([b[k] for b in bs], [2.5, 97.5])) for k in pt}
        ph = {'m': phase_u(t, (m ** 2).mean(1), m ** 2, p, window), 'e': phase_u(t, ec.mean(1), ec, p, window)}
    ok = lambda k, d: abs(ci[k][0]) <= d and abs(ci[k][1]) <= d
    checks = {f'slope_{x}': ok(f'slope_{x}', c['delta_cycle']) for x in 'me'}
    checks.update({f'half_change_{x}': ok(f'half_change_{x}', c['delta_window']) for x in 'me'})
    checks.update({f'phase_change_{x}': ph[x]['U'] + 1.96 * ph[x]['se'] <= (c['delta_phase'] * ph[x]['scale']) ** 2 for x in 'me'})
    for x in 'me':
        pt[f'phase_change_{x}'] = ph[x]['value']
        hi = ph[x]['U'] + 1.96 * ph[x]['se']
        lo = ph[x]['U'] - 1.96 * ph[x]['se']
        ci[f'phase_change_{x}'] = (float(np.sqrt(max(lo, 0.0)) / ph[x]['scale']), float(np.sqrt(max(hi, 0.0)) / ph[x]['scale']))
    return dict(passed=all(checks.values()), checks=checks, ci={k: [float(a), float(b)] for (k, (a, b)) in ci.items()}, point=pt, phase_u={x: ph[x] for x in 'me'}, window=list(map(int, window)), tolerances=c)


def select_window(t, T, m, ec, p, cfg=None):
    c = dict(PERIODIC, **cfg or {})
    if 'delta_phase' not in c:
        raise ValueError("cfg['periodic']['delta_phase'] is required")
    n = p['n_periods']
    tried = []
    for start in range(0, n - c['min_cycles'] + 1):
        r = periodic_test(t, T, m, ec, p, list(range(start, n)), cfg)
        tried.append(dict(start=start, passed=r['passed']))
        if r['passed']:
            return (list(range(start, n)), tried)
    return (None, tried)


def errors(p, T, m2p, ecp, m2t, ect, Tc):
    d = np.abs(np.log(m2p) - np.log(m2t))
    dis = np.asarray(T) > Tc
    return dict(E_m2=float(np.mean(d)), E_m2_dis=float(np.mean(d[dis])) if dis.any() else np.nan, E_m2_ord=float(np.mean(d[~dis])) if (~dis).any() else np.nan, E_ec=float(np.mean(np.abs(ecp - ect))), E_m2_final=float(abs(math.log(m2p[-1]) - math.log(m2t[-1]))))


def cycles_report(p, t, pilot, K, Q, rs, nb, pcfg, primary=None, replication=None):
    (ts, T) = (t['t'], t['T'])
    if 'window_start' in p:
        ws = int(p['window_start'])
        if not 0 <= ws < p['n_periods']:
            raise ValueError(f"protocol {p['name']}: window_start {ws} must satisfy 0 <= window_start < n_periods = {p['n_periods']}")
        W = list(range(ws, p['n_periods']))
        pt_ = periodic_test(pilot['t'], pilot['T'], pilot['m'], pilot['ec'], p, W, pcfg, rs)
        tried = [dict(start=W[0], passed=pt_['passed'], rule='prespecified window_start; pilot test diagnostic only')]
    else:
        (W, tried) = select_window(pilot['t'], pilot['T'], pilot['m'], pilot['ec'], p, pcfg)
    At = cycle_areas(ts, T, (t['m'] ** 2).mean(1), p)
    Et = cycle_areas(ts, T, t['ec'].mean(1), p)
    out = dict(pilot_window=W, pilot_tried=tried, truth_A_m=At.tolist(), truth_A_e=Et.tolist(), methods={})
    out['quasi_static_control_area'] = dict(relax_energy=cycle_areas(ts, T, Q['relax']['ec'], p).tolist(), note='interpolation-discretisation area of the piecewise-linear quasi-static energy (0 for any smooth single-valued response)')
    W_eff = None
    if W is None:
        out['comparison'] = 'not available: pilot found no periodic-stationary window'
    else:
        tt = periodic_test(ts, T, t['m'], t['ec'], p, W, pcfg, rs)
        out['truth_test'] = tt
        W_eff = W if tt['passed'] else None
        out['comparison'] = 'periodic-stationary comparison on the pilot window' if tt['passed'] else 'not available: scored truth fails on the pilot window'
    meths = {}
    for (n, k) in list(K.items()) + list(Q.items()):
        roll = 'm' in k
        m2c = (k['m'] ** 2).mean(1) if roll else k['m2']
        ecc = k['ec'].mean(1) if roll else k['ec']
        (Am, Ae) = (cycle_areas(ts, T, m2c, p), cycle_areas(ts, T, ecc, p))
        r = dict(A_m=Am.tolist(), A_e=Ae.tolist(), transient_abs_dA_m=np.abs(Am - At).tolist(), transient_abs_dA_e=np.abs(Ae - Et).tolist())
        if W_eff is not None:
            mt = periodic_test(ts, T, k['m'] if roll else None, k['ec'] if roll else None, p, W_eff, pcfg, rs, point=None if roll else (m2c, ecc))
            r['stationary_test'] = dict(passed=mt['passed'], checks=mt.get('checks'))
            if mt['passed']:
                meths[n] = (k, roll)
            else:
                r['status'] = 'not periodic-stationary on the window: transient comparison only'
        out['methods'][n] = r
    if W_eff is not None and meths:
        B = t['m'].shape[1]
        win = lambda m2, ec: (cycle_areas(ts, T, m2, p)[W_eff].mean(), cycle_areas(ts, T, ec, p)[W_eff].mean())
        (at0, et0) = win((t['m'] ** 2).mean(1), t['ec'].mean(1))
        (pt, bs) = ({}, {n: [] for n in meths})
        for (n, (k, roll)) in meths.items():
            (am, ae) = win((k['m'] ** 2).mean(1), k['ec'].mean(1)) if roll else win(k['m2'], k['ec'])
            pt[n] = (am - at0, am / at0 - 1, ae - et0, ae / et0 - 1)
        for _ in range(nb):
            i = strat_resample(rs, B)
            (at, et) = win((t['m'][:, i] ** 2).mean(1), t['ec'][:, i].mean(1))
            for (n, (k, roll)) in meths.items():
                if roll:
                    j = strat_resample(rs, k['m'].shape[1])
                    (am, ae) = win((k['m'][:, j] ** 2).mean(1), k['ec'][:, j].mean(1))
                else:
                    (am, ae) = win(k['m2'], k['ec'])
                bs[n].append((am - at, am / at - 1, ae - et, ae / et - 1))
        for n in meths:
            b_ = np.array(bs[n])
            r = out['methods'][n]
            for (c_, nm) in enumerate(('dA_m', 'rel_A_m', 'dA_e', 'rel_A_e')):
                (lo, hi, sd) = paired_ci(pt[n][c_], b_[:, c_])
                r[nm] = float(pt[n][c_])
                r[f'{nm}_ci95'] = [lo, hi]
            r['A_m_rel'] = abs(pt[n][1])
            r['A_e_rel'] = abs(pt[n][3])
        if primary and all((x in meths for x in primary['pair'])):
            (a_, b2) = primary['pair']
            col = 1 if primary.get('metric', 'A_m_rel') == 'A_m_rel' else 3
            d0 = abs(pt[a_][col]) - abs(pt[b2][col])
            db = [abs(x[col]) - abs(y[col]) for (x, y) in zip(bs[a_], bs[b2])]
            (lo, hi, sd) = paired_ci(d0, db)
            out['primary'] = dict(spec=primary, statistic=f'|rel_{a_}| - |rel_{b2}| on the same truth resample', point=float(d0), ci95=[lo, hi], sd=sd)
        if primary and replication:
            b2 = primary['pair'][1]
            col = 1 if primary.get('metric', 'A_m_rel') == 'A_m_rel' else 3
            units = []
            for u in replication:
                if u in meths and b2 in meths:
                    d0 = abs(pt[u][col]) - abs(pt[b2][col])
                    (lo, hi, sd) = paired_ci(d0, [abs(x[col]) - abs(y[col]) for (x, y) in zip(bs[u], bs[b2])])
                    units.append(dict(method=u, delta=float(d0), ci95=[lo, hi], sd=sd))
                else:
                    units.append(dict(method=u, delta=None, status='not available (unit or comparator not periodic-stationary on the window, or missing)'))
            d = np.array([x['delta'] for x in units if x['delta'] is not None], float)
            out['primary_distribution'] = dict(n_units=len(units), n_available=int(len(d)), mean=float(d.mean()) if len(d) else None, sd=float(d.std(ddof=1)) if len(d) > 1 else None, min=float(d.min()) if len(d) else None, max=float(d.max()) if len(d) else None, frac_unit_better=float(np.mean(d < 0)) if len(d) else None, units=units, statistic=f'|rel_u| - |rel_{b2}| (negative: unit u closer to truth), paired on the same truth resample')
    if primary and 'primary' not in out:
        out['primary'] = dict(spec=primary, status='not available (no stationary window, or a primary method is not periodic-stationary)')
    if primary and replication and ('primary_distribution' not in out):
        out['primary_distribution'] = dict(n_units=len(replication), n_available=0, status='not available (no stationary window or no stationary method)', units=[dict(method=u, delta=None) for u in replication])
    return out
