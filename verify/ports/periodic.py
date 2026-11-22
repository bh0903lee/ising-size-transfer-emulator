"""Periodic-drive statistics (numpy only), re-implemented from the scorer of the driven-protocol studies.

Inputs are the per-chain extract arrays (schema periodic_chain_v1):
  area_m[B, C], area_e[B, C]  signed shoelace area of each chain's m^2 / e_c curve per cycle (over the applied T);
                              the scorer's cycle area of a chain-mean curve is |mean_i a_ic| (the area is linear in y)
  wm2[B], wec[B]              per-chain window means
  D_m[F, B], D_e[F, B]        per-chain phase-curve change (second minus first half of the window), input of phase_u
  phase_{a,b}_{m,e}[F]        chain-mean phase curves of the two halves (scale of the phase statistic)
  curve_m2[n], curve_ec[n]    chain-mean curves (deterministic methods: the prediction itself)
Random draws are replayed from recorded RandomState states, so intervals equal the scorer's to float precision.
"""
import numpy as np

PERIODIC = dict(min_cycles=3, delta_cycle=.05, delta_window=.10, area_floor=.005, nb=200)


def cycle_of(t, period):
    return ((np.asarray(t) - 1) // period).astype(int)


def shoelace_areas(t, T, y, period, n_periods):
    """Unsigned shoelace area per cycle of a curve y over the applied temperature T."""
    cyc = cycle_of(t, period); out = []
    for c in range(n_periods):
        sel = cyc == c; x, v = np.asarray(T, float)[sel], np.asarray(y, float)[sel]
        out.append(float(abs(np.dot(x, np.roll(v, -1)) - np.dot(v, np.roll(x, -1))) / 2))
    return np.array(out)


def signed_chain_areas(t, T, Y, period, n_periods):
    """Signed shoelace area per chain and cycle for per-chain curves Y [nrec, B] -> [B, C]."""
    cyc = cycle_of(t, period); T = np.asarray(T, float); out = np.empty((Y.shape[1], n_periods))
    for c in range(n_periods):
        sel = cyc == c; x = T[sel]; V = Y[sel]
        out[:, c] = (x @ np.roll(V, -1, 0) - (V * np.roll(x, -1)[:, None]).sum(0)) / 2
    return out


def phase_curve(t, y, period, cycles):
    cyc = cycle_of(t, period); rows = [np.asarray(y)[cyc == c] for c in cycles]
    return np.mean(rows, 0)


def strat_resample(rs, n, stratify=True):
    """n chain indices with replacement, within the three initial-condition strata (c % 3) when n % 3 == 0."""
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


def paired_ci(point, boots):
    """Point-centred 95% interval: point +- 1.96 SD of the bootstrap replicates. Returns (lo, hi, sd)."""
    d = np.asarray(boots, float); d = d[np.isfinite(d)]
    if len(d) < 2 or point is None or not np.isfinite(point):
        return None, None, None
    sd = float(d.std(ddof=1)); return float(point - 1.96 * sd), float(point + 1.96 * sd), sd


def chain_areas(ex, idx=None):
    """Cycle areas |mean_i a_ic| of the (resampled) chain-mean curves -> (A_m[C], A_e[C])."""
    am, ae = ex['area_m'], ex['area_e']
    if idx is not None:
        am, ae = am[idx], ae[idx]
    return np.abs(am.mean(0)), np.abs(ae.mean(0))


def stats_from_areas(Am, Ae, window, area_floor):
    """periodic_stats of the scorer from per-cycle areas."""
    Am, Ae = Am[window], Ae[window]
    c = np.arange(len(window)); h = len(window) // 2; out = {}
    for nm, A in (('m', Am), ('e', Ae)):
        den = max(abs(A.mean()), area_floor)
        out[f'slope_{nm}'] = float(np.polyfit(c, A, 1)[0] / den) if len(A) > 1 else np.nan
        out[f'half_change_{nm}'] = float((A[-h:].mean() - A[:h].mean()) / den) if h else np.nan
    out['A_m'] = float(Am.mean()); out['A_e'] = float(Ae.mean())
    return out


def phase_u_from(a, b, D=None):
    """Unbiased U-statistic of the phase-curve change and its delete-one-chain jackknife SE.
    a, b: chain-mean phase curves of the two window halves; D[F, B]: per-chain differences (None: deterministic)."""
    scale = float(np.sqrt(np.mean((np.r_[a, b] - np.r_[a, b].mean()) ** 2)) + 1e-12)
    if D is None:
        U = float(np.mean((b - a) ** 2)); return dict(U=U, se=0., scale=scale, value=float(np.sqrt(U) / scale))
    B = D.shape[1]; S = D.sum(1); Q = (D ** 2).sum(1)
    U = float(np.mean((S ** 2 - Q) / (B * (B - 1))))
    Sj = S[:, None] - D; Qj = Q[:, None] - D ** 2
    Uj = np.mean((Sj ** 2 - Qj) / ((B - 1) * (B - 2)), 0)
    se = float(np.sqrt((B - 1) / B * np.sum((Uj - Uj.mean()) ** 2)))
    return dict(U=U, se=se, scale=scale, value=float(np.sqrt(max(U, 0.)) / scale))


def periodic_test(ex, window, cfg, rs=None, deterministic=False, t=None, T=None, period=None, n_periods=None):
    """Equivalence test of periodic stationarity on a window, from extract arrays (see module docstring).
    Rollout methods consume cfg['nb'] stratified resamples from rs (replayed state)."""
    c = dict(PERIODIC, **(cfg or {}))
    if len(window) < c['min_cycles']:
        return dict(passed=False)
    if deterministic:
        Am = shoelace_areas(t, T, ex['curve_m2'], period, n_periods); Ae = shoelace_areas(t, T, ex['curve_ec'], period, n_periods)
        pt = stats_from_areas(Am, Ae, window, c['area_floor']); ci = {k: (v, v) for k, v in pt.items()}
        ph = {'m': phase_u_from(ex['phase_a_m'], ex['phase_b_m']), 'e': phase_u_from(ex['phase_a_e'], ex['phase_b_e'])}
    else:
        B = ex['area_m'].shape[0]
        pt = stats_from_areas(*chain_areas(ex), window, c['area_floor']); bs = []
        for _ in range(c['nb']):
            j = strat_resample(rs, B)
            bs.append(stats_from_areas(*chain_areas(ex, j), window, c['area_floor']))
        ci = {k: tuple(np.percentile([b[k] for b in bs], [2.5, 97.5])) for k in pt}
        ph = {'m': phase_u_from(ex['phase_a_m'], ex['phase_b_m'], ex['D_m']),
              'e': phase_u_from(ex['phase_a_e'], ex['phase_b_e'], ex['D_e'])}
    ok = lambda k, d: abs(ci[k][0]) <= d and abs(ci[k][1]) <= d
    checks = {f'slope_{x}': ok(f'slope_{x}', c['delta_cycle']) for x in 'me'}
    checks.update({f'half_change_{x}': ok(f'half_change_{x}', c['delta_window']) for x in 'me'})
    checks.update({f'phase_change_{x}': ph[x]['U'] + 1.96 * ph[x]['se'] <= (c['delta_phase'] * ph[x]['scale']) ** 2 for x in 'me'})
    for x in 'me':
        pt[f'phase_change_{x}'] = ph[x]['value']
        hi = ph[x]['U'] + 1.96 * ph[x]['se']; lo = ph[x]['U'] - 1.96 * ph[x]['se']
        ci[f'phase_change_{x}'] = (float(np.sqrt(max(lo, 0.)) / ph[x]['scale']), float(np.sqrt(max(hi, 0.)) / ph[x]['scale']))
    return dict(passed=all(checks.values()), checks=checks, ci={k: [float(a), float(b)] for k, (a, b) in ci.items()}, point=pt,
                phase_u=ph)


def window_mean(ex):
    """Window-mean <m^2> of the chain mean (equal-weight chains)."""
    return float(np.mean(ex['wm2']))


def area_comparison(truth, methods, window, rs, nb):
    """Loop-area comparison on the window with one shared truth resample per replicate (scorer order).
    methods: ordered dict name -> (extract, rollout: bool); deterministic extracts carry the curve areas in
    'areas' = (A_m[C], A_e[C]). Returns per method dict(dA_m, rel_A_m, dA_e, rel_A_e, *_ci95, A_m_rel, A_e_rel) and the
    bootstrap replicate table (for paired contrasts)."""
    W = list(window)

    def win(Am, Ae):
        return Am[W].mean(), Ae[W].mean()
    at0, et0 = win(*chain_areas(truth)); pt, bs = {}, {n: [] for n in methods}
    for n, (k, roll) in methods.items():
        am, ae = win(*chain_areas(k)) if roll else win(*k['areas'])
        pt[n] = (am - at0, am / at0 - 1, ae - et0, ae / et0 - 1)
    Bt = truth['area_m'].shape[0]
    for _ in range(nb):
        i = strat_resample(rs, Bt); at, et = win(*chain_areas(truth, i))
        for n, (k, roll) in methods.items():
            if roll:
                j = strat_resample(rs, k['area_m'].shape[0]); am, ae = win(*chain_areas(k, j))
            else:
                am, ae = win(*k['areas'])
            bs[n].append((am - at, am / at - 1, ae - et, ae / et - 1))
    out = {}
    for n in methods:
        b_ = np.array(bs[n]); r = {}
        for c_, nm in enumerate(('dA_m', 'rel_A_m', 'dA_e', 'rel_A_e')):
            lo, hi, sd = paired_ci(pt[n][c_], b_[:, c_]); r[nm] = float(pt[n][c_]); r[f'{nm}_ci95'] = [lo, hi]
        r['A_m_rel'] = abs(pt[n][1]); r['A_e_rel'] = abs(pt[n][3])
        out[n] = r
    return out, pt, bs


def paired_abs_contrast(pt, bs, a, b, col=1):
    """|rel_a| - |rel_b| on the same truth resample, point-centred interval."""
    d0 = abs(pt[a][col]) - abs(pt[b][col]); db = [abs(x[col]) - abs(y[col]) for x, y in zip(bs[a], bs[b])]
    lo, hi, sd = paired_ci(d0, db)
    return dict(point=float(d0), ci95=[lo, hi], sd=sd)


def log_m2_error(m2p, m2t, T=None, Tc=None):
    """E^log_{m^2} = mean_t |log m2_pred - log m2_ref| along the protocol."""
    return float(np.mean(np.abs(np.log(np.asarray(m2p, float)) - np.log(np.asarray(m2t, float)))))
