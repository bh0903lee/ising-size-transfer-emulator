"""Round 4 (A08 / P1): planning power of the confirmatory families with BETWEEN-TRAINING-SEED variance (n = 5 seeds).

  python gate_margins_v3.py OUT.json [nsim]
Does not overwrite gate/margins.json (v2, MC-only, kept as raw record). Writes gate/margins_v3.json.

Model (normal seed blocks, as analysis.py assumes): the per-seed statistic entering each test is
    x_s = (true effect) + b_s + m_s,
b_s ~ N(0, sd_seed^2) the training-seed component (shared block effect, dominant), m_s ~ N(0, sd_mc^2) the truth / emulator
chain resampling noise, which is SIMULATED from the pilot truth curves (192 chains, equal-sample floors) exactly as in
gate_margins.py. Between-seed SD proxies (no 5-seed paired factorial data exist yet):
  raw per-cell L64 SD of P1 = D(U4):      0.0039   (pilot C4r5 s1-s3: 0.0060 / 0.0129 / 0.0065; 95 % CI of the SD [0.0020, 0.0242])
  C4 paired-difference SD proxy:          0.00257  (Audit, from the pilot cell variance)
  H3 / C1 / C2 paired contrast SD proxy:  0.00223  (Audit)
  C5 per-seed slope SD proxy:             0.00079-0.00086 (pilot L16-L64 slopes 0.0016 / 0.0029 / 0.0014; L16-L128 0.0022 / 0.0038 / 0.0024)
Powers are reported for the true effect 0 (equivalence / non-inferiority families) and, for C1 / C2, as a function of the true
effect in units of the contrast SD, at alpha = 0.05 and at alpha = 0.01 (Holm first step of a family of 5; the actual Holm
power depends on the joint distribution, so 0.01 is a conservative reference, not the final power).
Margins are NOT changed here: delta_hist = floor(L64), delta_slope = floor(L128)/3 per doubling, delta_ni = 0.5 floor(L128).
"""
import os, sys, json, math
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import analysis, evaluate, fcore  # noqa: E402

SD = dict(cell_L64=0.0039, C4=0.00257, contrast=0.00223, slope=0.00086)
PILOT = dict(P1_C4r5=dict(L16=[0.0012, 0.0057, 0.0022], L32=[0.0043, 0.0069, 0.0044], L64=[0.0060, 0.0129, 0.0065],
                          L128=[0.01013, 0.01842, 0.01169]),
             slope_L16_L64=[0.0016, 0.0029, 0.0014], slope_L16_L128_floor_sub=[0.00218, 0.00376, 0.00240],
             Tc_rel_m2_L128_pct=[-5.03, 13.57, 9.25])


def power_t_onesided(effect, sd, n, delta, alpha):
    """P(reject H0: mu >= delta) for mu = effect, one-sided t (non-inferiority form; C1/C2 use delta = 0)."""
    df = n - 1
    nc = (effect - delta) / (sd / math.sqrt(n))
    tcrit = stats.t.ppf(alpha, df)
    return float(stats.nct.cdf(tcrit, df, nc))


def power_tost(effect, sd, n, delta, alpha, nsim=200000, rs=None):
    rs = rs or np.random.RandomState(0)
    x = effect + sd * rs.randn(nsim, n)
    m, se = x.mean(1), x.std(1, ddof=1) / math.sqrt(n)
    df = n - 1
    p_lo = stats.t.sf((m + delta) / se, df)
    p_hi = stats.t.cdf((m - delta) / se, df)
    return float(np.mean(np.maximum(p_lo, p_hi) < alpha))


def main():
    out = sys.argv[1]
    nsim = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    cfg = json.load(open(os.path.join(HERE, 'configs', 'full.json')))
    n = len(cfg['seeds'])
    Ts = cfg['eval']['Ts']
    tr = {16: np.load(os.path.join(fcore.P2DIR, 'curve_truth_L16.npz')), 32: np.load(os.path.join(fcore.P2DIR, 'curve_truth_L32.npz')),
          64: np.load(os.path.join(fcore.P2BDIR, 'curve_truth_L64.npz')), 128: np.load(os.path.join(fcore.P2BDIR, 'curve_truth_L128.npz'))}
    iTc = int(np.argmin(np.abs(np.asarray(Ts) - fcore.TC)))
    rs = np.random.RandomState(7)
    floors = {}
    for L, t in tr.items():
        C = t['m2'].shape[1]
        floors[L] = float(np.mean([evaluate.Dvec(evaluate.st(t, rs.randint(0, C, C)), evaluate.st(t, rs.randint(0, C, C)), iTc)[0]
                                   for _ in range(300)]))
    a = cfg['analysis']
    m = {k: analysis.margin(a[k], floors) for k in ('delta_hist', 'delta_slope', 'delta_ni')}
    # MC (chain-resampling) noise of P1 for an exact emulator, per L: SD over resamples
    mc_sd = {}
    for L, t in tr.items():
        C = t['m2'].shape[1]
        D = [evaluate.Dvec(evaluate.st(t, rs.randint(0, C, C)), evaluate.st(t), iTc)[0] for _ in range(2000)]
        mc_sd[L] = float(np.std(D))
    res = dict(n_seeds=n, floors=floors, margins=m, mc_sd_P1=mc_sd, sd_proxies=SD, pilot=PILOT,
               note='planning sensitivities with between-seed SD proxies; not measured 5-seed paired contrasts')
    tot = lambda sd_seed, L: math.sqrt(sd_seed ** 2 + mc_sd[L] ** 2)
    for alpha in (0.05, 0.01):
        r = {}
        # C4 TOST: per-seed d = mean over rf (3) x hist>1 (3) minus hist1 -> MC noise averaged over 12 cells vs 3 cells; use proxy
        sd4 = math.sqrt(SD['C4'] ** 2 + mc_sd[64] ** 2 * (1 / 9 + 1 / 3) / 1)
        r['C4_true0'] = power_tost(0.0, sd4, n, m['delta_hist'], alpha)
        r['C4_true_half_delta'] = power_tost(m['delta_hist'] / 2, sd4, n, m['delta_hist'], alpha)
        # H3 non-inferiority on 6 rf>=5 structures (paired contrast per seed = mean over 6 structures)
        sd3 = math.sqrt(SD['contrast'] ** 2 + 2 * mc_sd[128] ** 2 / 6)
        r['H3_true0'] = power_t_onesided(0.0, sd3, n, m['delta_ni'], alpha)
        # C5 slope non-inferiority on 8 prespecified structures (per-seed mean slope)
        sd5 = SD['slope'] / math.sqrt(8) * math.sqrt(8)   # slope SD proxy is already a per-seed quantity; structure averaging unknown -> keep
        r['C5_true0'] = power_t_onesided(0.0, sd5, n, m['delta_slope'], alpha)
        r['C5_true_pilot_mean_slope_0.0028'] = power_t_onesided(0.0028, sd5, n, m['delta_slope'], alpha)
        r['C5_true_pilot_L16_64_slope_0.0020'] = power_t_onesided(0.0020, sd5, n, m['delta_slope'], alpha)
        # C1 / C2: superiority; effect in SD units of the per-seed paired contrast (8 structures averaged)
        sd1 = math.sqrt(SD['contrast'] ** 2 + 2 * mc_sd[128] ** 2 / 8)
        r['C1_sd_total'] = sd1
        r['C1_power_vs_effect_sd'] = {str(k): power_t_onesided(-k * sd1, sd1, n, 0.0, alpha) for k in (0.5, 1.0, 1.5, 2.0, 3.0)}
        # effect for 80 % power
        lo, hi = 0.0, 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if power_t_onesided(-mid * sd1, sd1, n, 0.0, alpha) < 0.8:
                lo = mid
            else:
                hi = mid
        r['C1_effect_sd_for_80pct'] = hi
        r['C1_effect_abs_for_80pct'] = hi * sd1
        res[f'alpha_{alpha}'] = r
        print(alpha, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    # C3: power for the interaction size seen in pilot 2 (log P1 ratio C4r5 vs C4 ~ log(0.0043/0.20) ~ -3.8 on 1 of 12 cells)
    res['C3_note'] = ('F(6,24) with seed x ar:rf error; the pilot-2 effect (C4r5 vs C4 ~ 47x in P1 at L32) is far outside any '
                      'plausible noise, so C3 is not power-limited; no numeric power computed (no seed-SD proxy for log P1).')
    res['delta_slope_vs_pilot'] = dict(delta_slope=m['delta_slope'], pilot_mean_slope_L16_L128=float(np.mean(PILOT['slope_L16_L128_floor_sub'])),
                                       conclusion='the best pilot model (C4r5) FAILS C5 as written; kept (not raised to fit the pilot), see prereg §6/§7')
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('margins', 'mc_sd_P1')}, indent=1))


if __name__ == '__main__':
    main()
