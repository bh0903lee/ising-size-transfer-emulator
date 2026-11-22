"""Assemble per-model tables of the primary ('a3') and held-out ('a3b') zoos, reproduce the replicate numbers, and test
the replicate noise model against the real independent recalibration of the primary zoo. Design analysis, not a result."""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
import isingemu
isingemu.use('diag_model_zoo')
import calib as C
import g1lib as G
D0 = isingemu.data_path(''); O = G.outdir(); J = lambda f: json.load(open(f))
CFG = {'a3': isingemu.path('reference/diag_model_zoo/configs/primary.json'), 'a3b': isingemu.path('reference/diag_model_zoo/configs/heldout.json')}
ZDIR = {'a3': D0 / 'diag_model_zoo/primary/data', 'a3b': D0 / 'diag_model_zoo/heldout/data', 'a3c': D0 / 'diag_model_zoo/recalibration/data'}
sp = lambda a, b: spearmanr(a, b)[0]
ts = np.load(D0 / 'diag_tc_precision/data/tsm_NN.npz'); lt = np.log(np.load(D0 / 'diag_calibration/data/tlarge_NN_L128.npz')['truth_m2c'].mean(-1))
out = {}
def s2_chain_sd(D, m, rng, B=200):
    z = np.load(D + f's2roll_{m}_NN.npz'); amp = J(D + f'cal_{m}_NN.json')['amp']; i = z['idx']
    Ut = C.cell_U(ts['fine_L24_m2c'], ts['fine_L24_m4c'])[i]; Mt = np.log(ts['fine_L24_m2c'].mean(-1))[i]
    m2 = z['m2c'].astype(float); m4 = z['m4c'].astype(float); nc, ch = m2.shape; k = ch // 3; v = np.empty(B)
    for b in range(B):
        ii = np.concatenate([rng.integers(0, k, (nc, k)), rng.integers(k, 2 * k, (nc, k)), rng.integers(2 * k, ch, (nc, ch - 2 * k))], 1)
        a2 = np.take_along_axis(m2, ii, 1).mean(-1); a4 = np.take_along_axis(m4, ii, 1).mean(-1)
        v[b] = np.sqrt(np.mean((1 - a4 / (3 * a2 ** 2) - Ut) ** 2)) / .01 + np.sqrt(np.mean((np.log(a2) + np.log(amp) - Mt) ** 2)) / .05
    return v.std(ddof=1)
rng = np.random.default_rng(20261013)
for zoo in ('a3', 'a3b'):
    o = ZDIR[zoo].parent; cfg = J(CFG[zoo]); res = J(o / 'results_NN.json')['models']; rep = np.load(G.inp(f'rep_{zoo}.npz')); ids = [m['id'] for m in cfg['models']]
    assert ids == list(rep['ids']); n = len(ids)
    grp = np.array([{'natural': 'natural', 'existing': 'existing'}.get(m['kind'], 'intervention') for m in cfg['models']])
    var = np.array([m.get('variant', m['kind'] if m['kind'] != 'natural' else f"h{m['hidden']}i{m['iters']}") for m in cfg['models']])
    S1 = np.array([res[m]['S1'] for m in ids]); S2 = np.array([res[m]['S2'] for m in ids]); E = np.array([res[m]['E128'] for m in ids])
    assert np.abs(rep['E0'] - E).max() < 1e-7 and np.abs(rep['S20'] - S2).max() < 1e-9
    Eb, Sb = rep['Eb'], rep['Sb']; sdE = Eb.std(1, ddof=1); sdS = Sb.std(1, ddof=1); cSE = np.array([np.corrcoef(Eb[j], Sb[j])[0, 1] for j in range(n)])
    tauE = np.array([res[m]['E_boot_sd'] for m in ids]); tauS = np.array([s2_chain_sd(f'{ZDIR[zoo]}/', m, rng) for m in ids])
    bias_S = Sb.mean(1) - S2; bias_E = Eb.mean(1) - E
    cols = dict(id=ids, group=grp, variant=var, S1=S1, S2_A=S2, E_A=E, sdS_cal=sdS, sdE_cal=sdE, corr_cal=cSE, tauS_chain=tauS, tauE_chain=tauE, repbias_S=bias_S, repbias_E=bias_E)
    if zoo == 'a3':
        rc = J(ZDIR['a3c'].parent / 'results_NN.json')['zoos']['a3']['models']
        assert max(abs(rc[m]['S2_A'] - res[m]['S2']) for m in ids) < 1e-12
        cols['S2_B'] = np.array([rc[m]['S2_B'] for m in ids]); cols['E_B'] = np.array([rc[m]['E128_B'] for m in ids]); cols['tauS_B_results'] = np.array([rc[m]['S2_B_boot_sd'] for m in ids])
        cols['E64_A'] = np.array([rc[m]['E64_A'] for m in ids]); cols['E64_B'] = np.array([rc[m]['E64_B'] for m in ids])
    with open(O / f'data_{zoo}.csv', 'w') as f:
        f.write(','.join(cols) + '\n')
        for j in range(n): f.write(','.join(str(cols[k][j]) if isinstance(cols[k][j], str) else repr(float(cols[k][j])) for k in cols) + '\n')
    out[zoo] = cols
    nat = grp == 'natural'; print(f'=== {zoo} n={n} natural {nat.sum()}')
    print(f' E128 cross sd {E.std(ddof=1):.4f} median cal sd {np.median(sdE):.4f} noise var share {np.mean(sdE**2)/E.var(ddof=1):.2f} | natural: cross sd {E[nat].std(ddof=1):.4f} share {np.mean(sdE[nat]**2)/E[nat].var(ddof=1):.2f}')
    print(f' S2 cross sd {S2.std(ddof=1):.3f} median cal sd {np.median(sdS):.3f} share {np.mean(sdS**2)/S2.var(ddof=1):.2f} | natural: cross sd {S2[nat].std(ddof=1):.3f} share {np.mean(sdS[nat]**2)/S2[nat].var(ddof=1):.2f}')
    print(f' within corr median {np.median(cSE):.2f}; chain sd: S2 mean {tauS.mean():.4f}, E mean {tauE.mean():.4f}; replicate-mean bias S2 {bias_S.mean():+.4f} (sd {bias_S.std():.4f}), E {bias_E.mean():+.5f}')
    r2 = np.random.default_rng(1); pm = r2.permutation(200)
    ind = [sp(Sb[:, k], Eb[:, kk]) for k, kk in zip(range(200), pm)]; same = [sp(Sb[:, k], Eb[:, k]) for k in range(200)]
    print(f' rho(S2,E) {sp(S2,E):.3f} rho(S1,E) {sp(S1,E):.3f}; same-rep median {np.median(same):.3f}; indep-rep median {np.median(ind):.3f} [{np.quantile(ind,.025):.3f},{np.quantile(ind,.975):.3f}]')
    for lab, mk in (('natural', nat), ('nat+exist', grp != 'intervention'), ('interv', grp == 'intervention')):
        print(f'   {lab:10s} n={mk.sum():2d} rho(S2_A,E_A) {sp(S2[mk],E[mk]):+.3f} rho(S1,E_A) {sp(S1[mk],E[mk]):+.3f} rho(S1,S2_A) {sp(S1[mk],S2[mk]):+.3f}')
    if zoo == 'a3b':   # between-variant vs between-seed (8 variants x 2 seeds)
        for nm, x, nz in (('S2', S2, sdS), ('E128', E, sdE), ('S1', S1, None)):
            xx = x[nat].reshape(8, 2); msw = np.mean((xx[:, 0] - xx[:, 1]) ** 2) / 2; msb = 2 * xx.mean(1).var(ddof=1); icc = (msb - msw) / (msb + msw)
            print(f'   natural {nm}: within-variant sd {np.sqrt(msw):.4f}, between-variant-mean sd {xx.mean(1).std(ddof=1):.4f}, ICC(1) {icc:+.2f}' + (f', cal noise sd {np.sqrt(np.mean(nz[nat]**2)):.4f}' if nz is not None else ''))
# ---- noise model vs real recalibration (primary zoo) ----
a = out['a3']; n = 39; dS = a['S2_B'] - a['S2_A']; dE = a['E_B'] - a['E_A']
print('=== primary zoo: replicate noise model vs real recalibration')
vS = a['sdS_cal'] ** 2; vE = a['sdE_cal'] ** 2; tS2 = a['tauS_chain'] ** 2; tE2 = a['tauE_chain'] ** 2
zS = (dS - dS.mean()) / np.sqrt(2 * vS + 2 * tS2); zE = (dE - dE.mean()) / np.sqrt(2 * vE + 2 * tE2)
print(f' dS2 mean {dS.mean():+.4f} sd {dS.std(ddof=1):.4f}; model sd {np.sqrt(np.mean(2*vS+2*tS2)):.4f}; z sd {zS.std(ddof=1):.3f}')
print(f' dE   mean {dE.mean():+.5f} sd {dE.std(ddof=1):.5f}; model sd {np.sqrt(np.mean(2*vE+2*tE2)):.5f}; z sd {zE.std(ddof=1):.3f}')
lamS2 = (dS.var(ddof=1) / 2 - tS2.mean()) / vS.mean(); lamE2 = (dE.var(ddof=1) / 2 - tE2.mean()) / vE.mean()
print(f' lambda^2 (variance ratio, chain removed): S2 {lamS2:.3f} -> lambda_S {np.sqrt(lamS2):.3f}; E {lamE2:.3f} -> lambda_E {np.sqrt(lamE2):.3f}; relative SE of a variance at n=39: {np.sqrt(2/38):.2f}')
print(f' corr(dS2,dE) observed {np.corrcoef(dS,dE)[0,1]:.3f} (Spearman {sp(dS,dE):.3f}); model-implied {np.mean(a["corr_cal"]*a["sdS_cal"]*a["sdE_cal"])*lamS2**.5*lamE2**.5/np.sqrt((lamS2*vS.mean()+tS2.mean())*(lamE2*vE.mean()+tE2.mean())):.3f}')
print(f' measured noise variance fractions: S2 {dS.var(ddof=1)/2/a["S2_A"].var(ddof=1):.3f}, E {dE.var(ddof=1)/2/a["E_A"].var(ddof=1):.3f}; replicate-assumed {vS.mean()/a["S2_A"].var(ddof=1):.3f}, {vE.mean()/a["E_A"].var(ddof=1):.3f}')
for lab, mk in (('natural', a['group'] == 'natural'), ('existing', a['group'] == 'existing'), ('interv', a['group'] == 'intervention')):
    print(f'   {lab:9s} z sd: S2 {zS[mk].std(ddof=1):.2f} E {zE[mk].std(ddof=1):.2f}')
# does per-model replicate sd predict |d|?  and linearised E_B from A rollouts at B calibration
D3 = f"{ZDIR['a3']}/"; DC = f"{ZDIR['a3c']}/"; ids = a['id']; Elin = np.empty(n); Slin = np.empty(n)
for j, m in enumerate(ids):
    p = np.load(D3 + f'eval_{m}_NN_L128.npz'); q = np.load(DC + f'eval_{m}_NN_L128.npz'); lm = np.log(p['m2c'].mean(-1)); tin = np.asarray(p['T_in']); sl = np.gradient(lm, tin)
    Elin[j] = np.mean(np.abs(np.exp(lm + sl * (np.asarray(q['T_in']) - tin) + np.log(float(q['amp'])) - lt) - 1))
    s = np.load(D3 + f's2roll_{m}_NN.npz'); sb = np.load(DC + f's2roll_{m}_NN.npz'); i = s['idx']; assert (i == sb['idx']).all()
    tin24 = np.asarray(s['T_in'], float); lm24 = np.log(s['m2c'].mean(-1)); U24 = C.cell_U(s['m2c'], s['m4c']); sl24 = np.gradient(lm24, tin24); slU = np.gradient(U24, tin24)
    tb = np.asarray(sb['T_in'], float); ab = J(DC + f'cal_{m}_NN.json')['amp']
    U24t = C.cell_U(ts['fine_L24_m2c'], ts['fine_L24_m4c'])[i]; M24t = np.log(ts['fine_L24_m2c'].mean(-1))[i]
    Slin[j] = np.sqrt(np.mean((U24 + slU * (tb - tin24) - U24t) ** 2)) / .01 + np.sqrt(np.mean((lm24 + sl24 * (tb - tin24) + np.log(ab) - M24t) ** 2)) / .05
print(f' linearised (A rollouts shifted to calibration B) vs real B: E128 rmse {np.sqrt(np.mean((Elin-a["E_B"])**2)):.5f} (chain sd x sqrt2 = {np.sqrt(2*tE2.mean()):.5f}), Pearson {np.corrcoef(Elin,a["E_B"])[0,1]:.4f}, Spearman {sp(Elin,a["E_B"]):.3f}')
print(f'                                                       S2 rmse {np.sqrt(np.mean((Slin-a["S2_B"])**2)):.4f} (chain sd x sqrt2 = {np.sqrt(2*tS2.mean()):.4f}), Pearson {np.corrcoef(Slin,a["S2_B"])[0,1]:.4f}, Spearman {sp(Slin,a["S2_B"]):.3f}')
print(f'   rho(S2_lin_B, E_A) {sp(Slin,a["E_A"]):.3f} (real 0.711); rho(S2_A, E_lin_B) {sp(a["S2_A"],Elin):.3f} (real 0.612)')
json.dump(dict(lamS=float(np.sqrt(lamS2)), lamE=float(np.sqrt(lamE2)), lamS2=float(lamS2), lamE2=float(lamE2), n=39), open(O / 'lambda_a3c.json', 'w'))
np.savez(O / 'lin_a3c.npz', Elin=Elin, Slin=Slin)
