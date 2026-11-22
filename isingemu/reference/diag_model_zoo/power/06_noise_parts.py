"""Which calibration input carries the E128 / S2 calibration noise? Replicates with only the E64 crossing re-drawn, or only the
L16 wide-curve chains re-drawn (same machinery as 01_replicates.py). Design analysis, not a result."""
import json, sys, os
import numpy as np
import isingemu
isingemu.use('diag_model_zoo')
import calib as C
import g1lib as G
D0 = isingemu.data_path(''); O = G.outdir(); J = lambda f: json.load(open(f))
CFG = {'a3': isingemu.path('reference/diag_model_zoo/configs/primary.json'), 'a3b': isingemu.path('reference/diag_model_zoo/configs/heldout.json')}
ZDIR = {'a3': D0 / 'diag_model_zoo/primary/data', 'a3b': D0 / 'diag_model_zoo/heldout/data', 'a3c': D0 / 'diag_model_zoo/recalibration/data'}
lt = np.log(np.load(D0 / 'diag_calibration/data/tlarge_NN_L128.npz')['truth_m2c'].mean(-1))
ts = np.load(D0 / 'diag_tc_precision/data/tsm_NN.npz'); Tf = ts['T_fine']
tU = C.Curve(Tf, C.cell_U(ts['fine_L16_m2c'], ts['fine_L16_m4c'])); tM = C.Curve(Tf, np.log(ts['fine_L16_m2c'].mean(-1)))
U24t = C.cell_U(ts['fine_L24_m2c'], ts['fine_L24_m4c']); M24t = np.log(ts['fine_L24_m2c'].mean(-1))
out = {}
for zoo in ('a3b', 'a3'):
    D = f'{ZDIR[zoo]}/'; ids = [m['id'] for m in J(CFG[zoo])['models']]; n = len(ids); tcv = J(D + f'cal_{ids[0]}_NN.json')['tc']
    def calib(Tw, w2, w4, tce, T):
        wU = C.Curve(Tw, C.cell_U(w2, w4)); wM = C.Curve(Tw, np.log(np.asarray(w2).mean(-1)))
        return np.asarray(wU.inv(wU(tce) + tU(np.asarray(T)) - tU(tcv)), float), float(np.exp(tM(tcv) - wM(tce)))
    rng = np.random.default_rng(5150); NB = 100; R = {md: np.full((2, n, NB), np.nan) for md in ('e64', 'wide')}
    for j, m in enumerate(ids):
        p = np.load(D + f'eval_{m}_NN_L128.npz'); s = np.load(D + f's2roll_{m}_NN.npz'); cal = J(D + f'cal_{m}_NN.json'); ec = J(D + f'ecal_{m}.json'); wd = np.load(D + f'wide_{m}.npz')
        T128 = cal['eval']['128']['T']; lm = np.log(p['m2c'].mean(-1)); tin = np.asarray(p['T_in']); sl = np.gradient(lm, tin)
        i = s['idx']; tin24 = np.asarray(s['T_in'], float); lm24 = np.log(s['m2c'].mean(-1)); U24 = C.cell_U(s['m2c'], s['m4c']); sl24 = np.gradient(lm24, tin24); slU = np.gradient(U24, tin24)
        S2f = lambda tb, ab: np.sqrt(np.mean((U24 + slU * (tb - tin24) - U24t[i]) ** 2)) / .01 + np.sqrt(np.mean((lm24 + sl24 * (tb - tin24) + np.log(ab) - M24t[i]) ** 2)) / .05
        Ef = lambda tb, ab: np.mean(np.abs(np.exp(lm + sl * (tb - tin) + np.log(ab) - lt) - 1))
        W2, W4 = wd['wide_L16_m2c'], wd['wide_L16_m4c']; nch = W2.shape[1]
        for k in range(NB):
            for md in ('e64', 'wide'):
                if md == 'wide':
                    pi = np.stack([C.boot_idx(nch, 1, rng)[0] for _ in range(W2.shape[0])]); w2 = np.take_along_axis(W2, pi, -1); w4 = np.take_along_axis(W4, pi, -1); tce = ec['E64']
                else: w2, w4, tce = W2, W4, ec['E64_boot'][k]
                if tce is None or not np.isfinite(tce): continue
                tb, ab = calib(wd['T_wide'], w2, w4, tce, T128); tb24, _ = calib(wd['T_wide'], w2, w4, tce, Tf[i])
                if np.isfinite(tb).all() and np.isfinite(tb24).all(): R[md][0, j, k] = S2f(tb24, ab); R[md][1, j, k] = Ef(tb, ab)
    full = np.load(G.inp(f'rep_{zoo}.npz')); vf = np.array([full['Sb'].var(1, ddof=1).mean(), full['Eb'].var(1, ddof=1).mean()])
    out[zoo] = {}
    for md in R:
        v = np.nanvar(R[md], axis=2, ddof=1).mean(1); out[zoo][md] = dict(var_S2=float(v[0]), var_E=float(v[1]), frac_S2=float(v[0] / vf[0]), frac_E=float(v[1] / vf[1]))
        print(f'{zoo} only-{md:4s}: sd S2 {np.sqrt(v[0]):.4f} (var frac of joint {v[0]/vf[0]:.2f}); sd E128 {np.sqrt(v[1]):.5f} (var frac {v[1]/vf[1]:.2f})', flush=True)
    print(f'{zoo} joint: sd S2 {np.sqrt(vf[0]):.4f}, sd E128 {np.sqrt(vf[1]):.5f}; sum of parts / joint: S2 {(out[zoo]["e64"]["var_S2"]+out[zoo]["wide"]["var_S2"])/vf[0]:.2f}, E {(out[zoo]["e64"]["var_E"]+out[zoo]["wide"]["var_E"])/vf[1]:.2f}', flush=True)
json.dump(out, open(O / 'noise_parts.json', 'w'), indent=1)
