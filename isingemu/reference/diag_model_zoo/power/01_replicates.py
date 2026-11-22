"""Calibration replicates of every zoo model (the replicate loop of the calibration-noise check, same seeds and draw
order). Reads the released zoo data; writes rep_<zoo>.npz to the output folder and compares with the stored calibration-
noise arrays. Design analysis, not a result. Zoo keys: 'a3' = primary zoo, 'a3b' = held-out zoo."""
import json, sys, os
import numpy as np
import isingemu
isingemu.use('diag_model_zoo')
import calib as C
import g1lib as G
D0 = isingemu.data_path(''); O = G.outdir(); J = lambda f: json.load(open(f))
CFG = {'a3': isingemu.path('reference/diag_model_zoo/configs/primary.json'), 'a3b': isingemu.path('reference/diag_model_zoo/configs/heldout.json')}
ZDIR = {'a3': D0 / 'diag_model_zoo/primary/data', 'a3b': D0 / 'diag_model_zoo/heldout/data', 'a3c': D0 / 'diag_model_zoo/recalibration/data'}
t = np.load(D0 / 'diag_calibration/data/tlarge_NN_L128.npz'); lt = np.log(t['truth_m2c'].mean(-1))
ts = np.load(D0 / 'diag_tc_precision/data/tsm_NN.npz'); Tf = ts['T_fine']
tU = C.Curve(Tf, C.cell_U(ts['fine_L16_m2c'], ts['fine_L16_m4c'])); tM = C.Curve(Tf, np.log(ts['fine_L16_m2c'].mean(-1)))
U24t = C.cell_U(ts['fine_L24_m2c'], ts['fine_L24_m4c']); M24t = np.log(ts['fine_L24_m2c'].mean(-1))
ZOO = dict(a3=(ZDIR['a3'], CFG['a3'], 4242, D0 / 'diag_model_zoo/calnoise/calnoise_primary.npz'),
           a3b=(ZDIR['a3b'], CFG['a3b'], 4243, D0 / 'diag_model_zoo/calnoise/calnoise_heldout.npz'))
for zoo, (out, cf, seed, ref) in ZOO.items():
    D = f'{out}/'; cfg = J(cf); ids = [m['id'] for m in cfg['models']]; n = len(ids)
    tcv = J(D + f'cal_{ids[0] if zoo == "a3b" else "m101"}_NN.json')['tc']
    def calib(Tw, w2, w4, tce, T):
        wU = C.Curve(Tw, C.cell_U(w2, w4)); wM = C.Curve(Tw, np.log(np.asarray(w2).mean(-1)))
        return np.asarray(wU.inv(wU(tce) + tU(np.asarray(T)) - tU(tcv)), float), float(np.exp(tM(tcv) - wM(tce)))
    rng = np.random.default_rng(seed); NB = 200
    E0 = np.empty(n); S20 = np.empty(n); Eb = np.full((n, NB), np.nan); Sb = np.full((n, NB), np.nan)
    Tb = np.full((n, NB), np.nan); Ab = np.full((n, NB), np.nan)   # extra: mean T_in shift (L128 cells), log amp ratio
    for j, m in enumerate(ids):
        p = np.load(D + f'eval_{m}_NN_L128.npz'); s = np.load(D + f's2roll_{m}_NN.npz'); cal = J(D + f'cal_{m}_NN.json'); ec = J(D + f'ecal_{m}.json'); wd = np.load(D + f'wide_{m}.npz')
        T128 = cal['eval']['128']['T']; lm = np.log(p['m2c'].mean(-1)); tin = np.asarray(p['T_in']); sl = np.gradient(lm, tin)
        i = s['idx']; tin24 = np.asarray(s['T_in'], float); lm24 = np.log(s['m2c'].mean(-1)); U24 = C.cell_U(s['m2c'], s['m4c'])
        sl24 = np.gradient(lm24, tin24); slU = np.gradient(U24, tin24)
        S2f = lambda tb, ab: np.sqrt(np.mean((U24 + slU * (tb - tin24) - U24t[i]) ** 2)) / .01 + np.sqrt(np.mean((lm24 + sl24 * (tb - tin24) + np.log(ab) - M24t[i]) ** 2)) / .05
        Ef = lambda tb, ab: np.mean(np.abs(np.exp(lm + sl * (tb - tin) + np.log(ab) - lt) - 1))
        E0[j] = Ef(tin, float(p['amp'])); S20[j] = S2f(tin24, cal['amp'])
        nch = wd['wide_L16_m2c'].shape[1]
        for k in range(NB):
            pi = np.stack([C.boot_idx(nch, 1, rng)[0] for _ in range(wd['wide_L16_m2c'].shape[0])])
            w2 = np.take_along_axis(wd['wide_L16_m2c'], pi, -1); w4 = np.take_along_axis(wd['wide_L16_m4c'], pi, -1); tce = ec['E64_boot'][k]
            if tce is None or not np.isfinite(tce): continue
            tb, ab = calib(wd['T_wide'], w2, w4, tce, T128); tb24, _ = calib(wd['T_wide'], w2, w4, tce, Tf[i])
            if np.isfinite(tb).all() and np.isfinite(tb24).all():
                Eb[j, k] = Ef(tb, ab); Sb[j, k] = S2f(tb24, ab); Tb[j, k] = np.mean(tb - tin); Ab[j, k] = np.log(ab / float(p['amp']))
        print(zoo, m, 'nch', nch, flush=True)
    np.savez(O / f'rep_{zoo}.npz', ids=np.array(ids), Eb=Eb, Sb=Sb, E0=E0, S20=S20, Tb=Tb, Ab=Ab)
    r = np.load(ref)
    print(f'[{zoo}] vs stored npz: max|dEb| {np.nanmax(np.abs(Eb - r["Eb"])):.3e} max|dSb| {np.nanmax(np.abs(Sb - r["Sb"])):.3e} max|dE0| {np.abs(E0 - r["E0"]).max():.3e} max|dS20| {np.abs(S20 - r["S20"]).max():.3e} nan {np.isnan(Eb).mean()}', flush=True)
