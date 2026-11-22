"""Predict the outcome of an independent recalibration B of the held-out zoo from calibration-A data + replicate noise.
Design analysis, not a result.
Primary set natural 16; statistic d_rho = rho(S2_B, E128_A) - rho(S1, E128_A). E128_A and S1 are fixed (already observed).
'a3b' = held-out zoo; simulator variants V1..V4: g1lib.params."""
import json, numpy as np, g1lib as G
rng = np.random.default_rng(7202); M = 2000
z = G.load_zoo('a3b'); a = np.stack([z['S2_A'], z['E_A']], 1); n = len(a); nat = z['group'] == 'natural'
SETS = {'natural16': nat, 'all24': np.ones(n, bool), 'interv8': ~nat}
L = json.load(open(G.inp('lambda_a3c.json'))); print('noise scale from the recalibration:', L)
for nm, mk in SETS.items():
    zz = G.subset(z, mk); aa = a[mk]; X = G.design(zz)
    for lab, N in (('lam=1', G.ncov(zz)), ('lam=recal', G.ncov(zz, L['lamS'], L['lamE'])), ('lam=recal,corr x0.865', G.ncov(zz, L['lamS'], L['lamE'], .865))):
        b, T, Traw, Sres = G.fit_mom(aa, X, N); Nm = N.mean(0)
        print(f'[{nm} {lab}] resid var S2 {Sres[0,0]:.5f} E {Sres[1,1]:.3e} cov {Sres[0,1]:.3e} (corr {Sres[0,1]/np.sqrt(Sres[0,0]*Sres[1,1]):.2f}) | noise var S2 {Nm[0,0]:.5f} E {Nm[1,1]:.3e} cov {Nm[0,1]:.3e} '
              f'| noise/obs: S2 {Nm[0,0]/Sres[0,0]:.2f} E {Nm[1,1]/Sres[1,1]:.2f} cov {Nm[0,1]/Sres[0,1]:.2f} | raw latent var S2 {Traw[0,0]:+.5f} E {Traw[1,1]:+.3e} cov {Traw[0,1]:+.3e}')
res = {}; draws = {}
VAR = ['V1_naive', 'V1d_double', 'V2_mom', 'V3_mom_lam', 'V3c_mom_lam_corr', 'V3n_null', 'V4f_bayes_lam1', 'V4_bayes']
def run(fitname, evalsets):
    fm = SETS[fitname]; zz = G.subset(z, fm); aa = a[fm]; X = G.design(zz)
    for v in VAR:
        b, T, N, kw = G.params(v, aa, X, zz, rng, M)
        S, E = G.gen(aa, X, b, T, N, 2, rng, mode='uncond' if v == 'V1d_double' else 'cond', **kw)
        Nm = N.mean(1); relE = T[:, 1, 1] / (T[:, 1, 1] + Nm[:, 1, 1]); relS = T[:, 0, 0] / (T[:, 0, 0] + Nm[:, 0, 0])
        rl = np.where((T[:, 0, 0] > 1e-12) & (T[:, 1, 1] > 1e-14), T[:, 0, 1] / np.sqrt(np.maximum(T[:, 0, 0] * T[:, 1, 1], 1e-300)), np.nan)
        key = f'{v}|fit={fitname}'; qs = lambda x: [float(u) for u in np.nanquantile(x, [.05, .5, .95])] if np.isfinite(x).any() else [None] * 3
        res[key] = dict(reliab_E_q05_50_95=qs(relE), reliab_S_q05_50_95=qs(relS), latent_r_q05_50_95=qs(rl), P_reliabE_lt_0p1=float(np.mean(relE < .1)), P_reliabE_gt_0p3=float(np.mean(relE > .3)), sets={})
        print(f'--- {key}: residual reliability E q05/50/95 {qs(relE)}, S2 {qs(relS)}, latent r {qs(rl)}, P(relE<0.1) {np.mean(relE<.1):.2f}')
        for sn in evalsets:
            mk = SETS[sn][fm]; o = G.evaluate(S[..., mk], E[..., mk], zz['S1'][mk], G.PAIRS['one'], zz['tauS_chain'][mk], zz['tauE_chain'][mk], rng, NB=400, NP=400)
            pw = {k: float(x) for k, x in G.rules(o).items()}; q = lambda x: [float(u) for u in np.quantile(x, [.025, .25, .5, .75, .975])]
            res[key]['sets'][sn] = dict(rho_B=q(o['rho']), d_rho=q(o['d']), rho_S1_median=float(np.median(o['rho1'])), P_rhoB_ge_0p5=float(np.mean(o['rho'] >= .5)), P_d_le_0=float(np.mean(o['d'] <= 0)), power=pw,
                                        rho_retest_E=q(G.sp(E[:, 0][:, mk], E[:, 1][:, mk])), rho_retest_S=q(G.sp(S[:, 0][:, mk], S[:, 1][:, mk])))
            draws[f'{key}|{sn}'] = np.stack([o['rho'], o['d']])
            r = res[key]['sets'][sn]
            print(f"  {sn:10s} rho_B med {r['rho_B'][2]:+.2f} [{r['rho_B'][0]:+.2f},{r['rho_B'][4]:+.2f}] | d_rho med {r['d_rho'][2]:+.2f} [{r['d_rho'][0]:+.2f},{r['d_rho'][4]:+.2f}] | rho(S1,E_A) {r['rho_S1_median']:+.3f} | retest E {r['rho_retest_E'][2]:.2f} S {r['rho_retest_S'][2]:.2f} | power " + ' '.join(f'{k} {x:.3f}' for k, x in pw.items()), flush=True)
run('natural16', ['natural16']); run('all24', ['natural16', 'all24', 'interv8'])
json.dump(res, open(G.outdir() / 'predict_g1.json', 'w'), indent=1); np.savez(G.outdir() / 'predict_g1_draws.npz', **draws)
