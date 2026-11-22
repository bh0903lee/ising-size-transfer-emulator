"""CSV tables of the power analysis and the shared-noise null of the same-calibration rank correlation (design
analysis, not a result). Inputs are looked up by g1lib.inp, outputs go to g1lib.outdir()."""
import json, csv, numpy as np, g1lib as G
O = G.outdir()
order = ['V1_naive', 'V1d_double', 'V2_mom', 'V4f_bayes_lam1', 'V3_mom_lam', 'V3c_mom_lam_corr', 'V4_bayes']
# ---------- 1. validation on the primary zoo ----------
va = json.load(open(G.inp('validate_a3.json'))); STATS = [('all39', 'rho_B'), ('all39', 'rho_prime'), ('all39', 'rho_EE'), ('all39', 'rho_SS'), ('all39', 'd_rho'), ('natural24', 'rho_B'), ('natural24', 'd_rho'), ('nat+exist31', 'rho_B'), ('nat+exist31', 'd_rho'), ('nat+exist31', 'rho_EE')]
rows = []
for v in order:
    r = va['variants'][f'{v}|fit=all39']['sets']
    for s, q in STATS:
        x = r[s][q]; rows.append(dict(variant=v, fit='all39', set=s, stat=q, median=x['median'], lo=x['lo'], hi=x['hi'], obs=x['obs'], pct_obs=x['pct_obs']))
for fs in ('natural24', 'nat+exist31'):
    for v in order:
        r = va['variants'][f'{v}|fit={fs}']['sets'][fs]
        for q in ('rho_B', 'rho_prime', 'rho_EE', 'rho_SS', 'd_rho'): x = r[q]; rows.append(dict(variant=v, fit=fs, set=fs, stat=q, median=x['median'], lo=x['lo'], hi=x['hi'], obs=x['obs'], pct_obs=x['pct_obs']))
w = csv.DictWriter(open(O / 'validate_a3_table.csv', 'w'), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# ---------- 2. prediction for the held-out zoo ----------
pg = json.load(open(G.inp('predict_g1.json'))); order2 = ['V1_naive', 'V1d_double', 'V2_mom', 'V4f_bayes_lam1', 'V3_mom_lam', 'V3c_mom_lam_corr', 'V4_bayes']; rows = []
for sn, fs in (('natural16', 'natural16'), ('natural16', 'all24'), ('all24', 'all24'), ('interv8', 'all24')):
    for v in order2 + ['V3n_null']:
        r = pg[f'{v}|fit={fs}']['sets'][sn]; p = r['power']
        rows.append(dict(set=sn, fit=fs, variant=v, rhoB_q025=r['rho_B'][0], rhoB_med=r['rho_B'][2], rhoB_q975=r['rho_B'][4], d_q025=r['d_rho'][0], d_med=r['d_rho'][2], d_q975=r['d_rho'][4], P_d_le_0=r['P_d_le_0'], **p))
w = csv.DictWriter(open(O / 'predict_g1_table.csv', 'w'), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# ---------- 3. designs ----------
A = json.load(open(G.inp('designs_A.json'))); B = json.load(open(G.inp('designs_B.json')))
for name, rws in (('designs_A_table.csv', A), ('designs_B_table.csv', B)):
    keys = sorted({k for r in rws for k in r}); w = csv.DictWriter(open(O / name, 'w'), fieldnames=keys); w.writeheader(); w.writerows(rws)
# ---------- 4. is the same-calibration rho of the held-out natural set explained by shared noise alone? ----------
rng = np.random.default_rng(7505); L = json.load(open(G.inp('lambda_a3c.json'))); z = G.load_zoo('a3b'); zz = G.subset(z, z['group'] == 'natural'); a = np.stack([zz['S2_A'], zz['E_A']], 1); X = G.design(zz); M = 4000
obs_same = float(G.sp(a[:, 0], a[:, 1])); same = {}
for lab, lam, cs in (('noise x1 (replicates as measured)', (1., 1.), 1.), ('noise scaled by the recalibration factor', (L['lamS'], L['lamE']), 1.), ('recalibration factor + noise correlation x0.865', (L['lamS'], L['lamE']), .865)):
    N = G.ncov(zz, lam[0], lam[1], cs); b, T, Traw, Sres = G.fit_mom(a, X, N)
    for lab2, Tm in (('latent E128 variance 0 (pure noise)', np.diag([max(Sres[0, 0] - N[:, 0, 0].mean(), 1e-8), 0.])), ('latent r = 0, R_E 0.25', np.diag([max(Sres[0, 0] - N[:, 0, 0].mean(), 1e-8), N[:, 1, 1].mean() / 3]))):
        S, E = G.gen(a, X, np.broadcast_to(b, (M,) + b.shape), np.broadcast_to(Tm, (M, 2, 2)), np.broadcast_to(N, (M,) + N.shape), 2, rng, mode='uncond'); rs = G.sp(S[:, 0], E[:, 0]); rc = G.sp(S[:, 1], E[:, 0])
        same[f'{lab} | {lab2}'] = dict(median=float(np.median(rs)), q=[float(u) for u in np.quantile(rs, [.025, .975])], P_ge_obs=float(np.mean(rs >= obs_same)))
        print(f'{lab}; {lab2}: same-calibration rho {np.median(rs):.2f} [{np.quantile(rs, .025):.2f}, {np.quantile(rs, .975):.2f}], P(>= observed {obs_same:.3f}) {np.mean(rs >= obs_same):.3f}; independent-calibration rho {np.median(rc):+.2f}')
json.dump(same, open(O / 'same_cal_null.json', 'w'), indent=1)
