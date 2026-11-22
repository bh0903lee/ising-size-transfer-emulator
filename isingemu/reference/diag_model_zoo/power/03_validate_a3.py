"""Validate the 'independent calibration B' simulator on the primary zoo, where the real recalibration gives the truth.
Design analysis, not a result. The fit uses calibration-A data only (the simulator variants V3*/V4_bayes of g1lib.params
additionally use the measured recalibration noise scale, in-sample for that one input). 'a3' = primary zoo."""
import json, numpy as np, g1lib as G
rng = np.random.default_rng(7101); M = 2000
z = G.load_zoo('a3'); a = np.stack([z['S2_A'], z['E_A']], 1); n = len(a)
SETS = {'all39': np.ones(n, bool), 'natural24': z['group'] == 'natural', 'nat+exist31': z['group'] != 'intervention', 'interv8': z['group'] == 'intervention'}
def stats(S, E, S1, mk):
    s, e = S[..., mk], E[..., mk]; s1 = np.broadcast_to(S1[mk], s[:, 0].shape)
    o = dict(rho_B=G.sp(s[:, 1], e[:, 0]), rho_prime=G.sp(s[:, 0], e[:, 1]), rho_sameA=G.sp(s[:, 0], e[:, 0]), rho_sameB=G.sp(s[:, 1], e[:, 1]),
             rho_EE=G.sp(e[:, 0], e[:, 1]), rho_SS=G.sp(s[:, 0], s[:, 1]), rho_S1_EA=G.sp(s1, e[:, 0]))
    o['d_rho'] = o['rho_B'] - o['rho_S1_EA']; o['d_rho_rev'] = o['rho_prime'] - G.sp(s1, e[:, 1]); o['rho_cross_mean'] = (o['rho_B'] + o['rho_prime']) / 2
    return o
Sobs = np.stack([z['S2_A'], z['S2_B']])[None]; Eobs = np.stack([z['E_A'], z['E_B']])[None]
obs = {k: {q: float(v[0]) for q, v in stats(Sobs, Eobs, z['S1'], mk).items()} for k, mk in SETS.items()}
print('observed recalibration:'); [print(f'  {k:12s}', {q: round(v, 3) for q, v in o.items()}) for k, o in obs.items()]
res = {'observed': obs, 'variants': {}}; draws = {}
VAR = ['V1_naive', 'V1d_double', 'V2_mom', 'V3_mom_lam', 'V3c_mom_lam_corr', 'V4f_bayes_lam1', 'V4_bayes']
def run(fitmask, fitname, evalsets):
    zz = G.subset(z, fitmask); aa = a[fitmask]; X = G.design(zz)
    for v in VAR:
        b, T, N, kw = G.params(v, aa, X, zz, rng, M)
        S, E = G.gen(aa, X, b, T, N, 2, rng, mode='uncond' if v == 'V1d_double' else 'cond', **kw)
        Tm = T.mean(0); Nm = N.mean((0, 1)); relS = Tm[0, 0] / (Tm[0, 0] + Nm[0, 0]); relE = Tm[1, 1] / (Tm[1, 1] + Nm[1, 1])
        rlat = np.where((T[:, 0, 0] > 0) & (T[:, 1, 1] > 0), T[:, 0, 1] / np.sqrt(np.maximum(T[:, 0, 0] * T[:, 1, 1], 1e-300)), np.nan)
        key = f'{v}|fit={fitname}'; res['variants'][key] = {'latent_sd_S': float(np.sqrt(Tm[0, 0])), 'latent_sd_E': float(np.sqrt(Tm[1, 1])), 'reliab_S(resid)': float(relS), 'reliab_E(resid)': float(relE),
                                                          'latent_r_median': float(np.nanmedian(rlat)), 'latent_r_q05_q95': [float(x) for x in np.nanquantile(rlat, [.05, .95])], 'sets': {}}
        print(f'--- {key}: latent sd S {np.sqrt(Tm[0,0]):.3f} E {np.sqrt(Tm[1,1]):.4f}; residual reliability S {relS:.2f} E {relE:.2f}; latent r median {np.nanmedian(rlat):.2f}')
        for sn in evalsets:
            mk = SETS[sn][fitmask]; st = stats(S, E, zz['S1'], mk); row = {}
            for q, x in st.items():
                ob = obs[sn][q]; row[q] = dict(median=float(np.median(x)), lo=float(np.quantile(x, .025)), hi=float(np.quantile(x, .975)), obs=ob, pct_obs=float(np.mean(x <= ob)))
            if sn != 'interv8':
                o = G.evaluate(S[..., mk], E[..., mk], zz['S1'][mk], G.PAIRS['one'], zz['tauS_chain'][mk], zz['tauE_chain'][mk], rng, NB=300, NP=200)
                row['P_pass'] = {k: float(x) for k, x in G.rules(o).items()}
            res['variants'][key]['sets'][sn] = row; draws[f'{key}|{sn}'] = np.stack([st['rho_B'], st['rho_prime'], st['rho_EE'], st['rho_SS'], st['d_rho']])
            print(f'  {sn:12s} ' + ' '.join(f"{q} {row[q]['median']:.2f}[{row[q]['lo']:.2f},{row[q]['hi']:.2f}] obs {row[q]['obs']:.2f} (pct {row[q]['pct_obs']:.2f}) |" for q in ('rho_B', 'rho_prime', 'rho_EE', 'rho_SS', 'd_rho', 'rho_sameB')) + (f" P_pass {row['P_pass']}" if 'P_pass' in row else ''), flush=True)
run(np.ones(n, bool), 'all39', ['all39', 'natural24', 'nat+exist31', 'interv8'])
run(SETS['natural24'], 'natural24', ['natural24'])
run(SETS['nat+exist31'], 'nat+exist31', ['nat+exist31'])
json.dump(res, open(G.outdir() / 'validate_a3.json', 'w'), indent=1); np.savez(G.outdir() / 'validate_a3_draws.npz', **draws)
