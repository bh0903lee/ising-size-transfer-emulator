"""Analysis of question 2 (training with a stationarity penalty): equilibrium (D32/D16 with bootstrap), L32 autocorrelation times vs truth, val NLL, val drift,
preregistered selection rule. Writes OUT/train_summary.json."""
import os, json, glob
import numpy as np
import s2d
from evalboot import d_boot

OUT = s2d.OUT; CV = os.path.join(OUT, 'curves'); Ts = np.array(s2d.CFG['Ts']); NB = 500
rs = np.random.RandomState(11)


def acf_load(tag):
    d = np.load(os.path.join(CV, f'curve_{tag}_L32.npz')); return d['acov_m'].astype(np.float64), d['acov_E'].astype(np.float64)


def taus(a, W=None):
    """a [nT,C,tmax+1] -> rho [nT,tmax+1], tau [nT], ok [nT]; W optional bootstrap weights [nb,C]."""
    if W is None: A = a.mean(1); rho = A / A[:, :1]; t, _, ok = s2d.tau_int(rho); return rho, t, ok
    A = np.einsum('bc,tcl->btl', W, a) / W.sum(1)[:, None, None]; rho = A / A[..., :1]; t, _, ok = s2d.tau_int(rho); return t, ok


def boot_w(C, nb): return np.stack([np.bincount(rs.randint(0, C, C), minlength=C) for _ in range(nb)]).astype(np.float64)


TRUTH = {k: v for k, v in zip(('m', 'E'), acf_load('truth'))}
C = TRUTH['m'].shape[1]
TRT = {k: taus(v) for k, v in TRUTH.items()}
TRB = {k: taus(v, boot_w(C, NB)) for k, v in TRUTH.items()}


def dyn(tag):
    am, aE = acf_load(tag); out = {}
    for k, a in (('m', am), ('E', aE)):
        rho, t, ok = taus(a); tb, _ = taus(a, boot_w(C, NB))
        err = np.median(np.abs(t / TRT[k][1] - 1)); errb = np.median(np.abs(tb / TRB[k][0] - 1), 1)
        cv = TRT[k][2]  # post hoc: only temperatures where the truth Sokal window converged within tmax
        errc = float(np.median(np.abs(t[cv] / TRT[k][1][cv] - 1))); errcb = np.median(np.abs(tb[:, cv] / TRB[k][0][:, cv] - 1), 1)
        out[k] = dict(tau=t.tolist(), ok=ok.tolist(), err_med_conv=errc, err_conv_ci=np.percentile(errcb, [2.5, 97.5]).tolist(), rho1=rho[:, 1].tolist(), tau_truth=TRT[k][1].tolist(), ratio=(t / TRT[k][1]).tolist(),
                      err_med=float(err), err_ci=np.percentile(errb, [2.5, 97.5]).tolist(),
                      ratio_ci=np.percentile(tb / TRB[k][0], [2.5, 97.5], 0).T.tolist(), rho_lags=rho[:, [1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]].tolist())
    return out


res = {}
for f in sorted(glob.glob(os.path.join(OUT, 'info', 'info_S_*.json')) + glob.glob(os.path.join(OUT, 'info', 'info_WS_*.json'))):
    info = json.load(open(f)); tag = os.path.basename(f)[5:-5]
    if not os.path.exists(os.path.join(CV, f'curve_{tag}_L32.npz')): continue
    r = {k: info[k] for k in ('model', 'lam', 'seed', 'val_nll', 'val_nll_se', 'val_nll_Tc', 'P_val', 'W_m2', 'W_e1', 'train_s', 'roll_s_L16', 'roll_s_L32')}
    r['warm'] = bool(info.get('warm', False)); r['nll_last'] = info['hist'][-1][1]; r['P_last'] = info['hist'][-1][2]
    r.update(d_boot(os.path.join(CV, f'curve_{tag}'))); r['dyn'] = dyn(tag); res[tag] = r
ref = {}
for n in ('F3_s1', 'C4_s1', 'C4r5_s1'):
    if os.path.exists(os.path.join(CV, f'curve_{n}_L32.npz')): ref[n] = dict(dyn=dyn(n))
# bitwise checks: replica reproduces the output-structure pilot curves (same tag)
chk = {}
for n in list(ref) + ['truth']:
    a = np.load(os.path.join(CV, f'curve_{n}_L32.npz')); b = np.load(os.path.join(s2d.P2DIR, f'curve_{n}_L32.npz'))
    chk[n] = bool(np.array_equal(a['m2'], b['m2']) and np.array_equal(a['m4'], b['m4']))

# preregistered selection rule (validation only)
sel = {}
for model in ('F3', 'C4'):
    for seed in (1, 2):
        rows = {t: r for t, r in res.items() if r['model'] == model and r['seed'] == seed and t.startswith('S_') and r['lam'] in (0, 1, 10, 100)}
        base = [r for r in rows.values() if r['lam'] == 0]
        if not base: continue
        b = base[0]; cand = [(r['P_val'], t) for t, r in rows.items() if r['lam'] > 0 and r['val_nll'] <= b['val_nll'] + 0.01]
        pick = min(cand)[1] if cand else [t for t, r in rows.items() if r['lam'] == 0][0]
        oracle = min(rows, key=lambda t: rows[t]['D32_U4'])
        sel[f'{model}_s{seed}'] = dict(selected=pick, oracle_best_D32=oracle, lam0=[t for t, r in rows.items() if r['lam'] == 0][0])
summ = dict(runs=res, ref=ref, replica_bitwise_equal_pilot2=chk, selection=sel)
json.dump(summ, open(os.path.join(OUT, 'train_summary.json'), 'w'), indent=1)

print('replica == output-structure pilot curves:', chk)
print(f"{'tag':16s} {'valNLL':>7s} {'NLL_Tc':>7s} {'P_val':>8s} {'D32U4':>7s} {'ci':>17s} {'D32lm2':>7s} {'D16U4':>7s} {'tauErr m':>9s} {'tauErr E':>9s} {'mConv':>6s} {'EConv':>6s} rho1m trainS")
for t in sorted(res, key=lambda t: (res[t]['model'], res[t]['warm'], res[t]['seed'], res[t]['lam'])):
    r = res[t]
    print(f"{t:16s} {r['val_nll']:7.4f} {r['val_nll_Tc']:7.4f} {r['P_val']:8.4f} {r['D32_U4']:7.4f} [{r['D32_U4_ci'][0]:.4f},{r['D32_U4_ci'][1]:.4f}] "
          f"{r['D32_logm2']:7.3f} {r['D16_U4']:7.4f} {r['dyn']['m']['err_med']:9.3f} {r['dyn']['E']['err_med']:9.3f} {r['dyn']['m']['err_med_conv']:6.3f} {r['dyn']['E']['err_med_conv']:6.3f} {min(r['dyn']['m']['rho1']):+.2f} {r['train_s']:.0f}")
for n, r in ref.items(): print(f"ref {n:12s} tauErr m {r['dyn']['m']['err_med']:.3f} E {r['dyn']['E']['err_med']:.3f} conv m {r['dyn']['m']['err_med_conv']:.3f} E {r['dyn']['E']['err_med_conv']:.3f}")
print('truth tau m', np.round(TRT['m'][1], 1), 'ok', TRT['m'][2]); print('truth tau E', np.round(TRT['E'][1], 2))
print('selection', json.dumps(sel, indent=0))

