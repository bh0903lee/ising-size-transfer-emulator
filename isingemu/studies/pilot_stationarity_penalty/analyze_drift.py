"""Analysis of question 1 (one-step stationarity drift of the trained nets): drift summaries, Spearman with the output-structure pilot's D32 U4, sign of the bias. Writes
OUT/drift_summary.json."""
import os, json
import numpy as np
from scipy.stats import spearmanr
import s2d
from evalboot import d_boot

od = os.path.join(s2d.OUT, 'drift'); NETS = ['F3_s1', 'F3_s2', 'F3h2_s1', 'F5_s1', 'C2_s1', 'C4_s1', 'C4_s2', 'C4h2_s1', 'C4r5_s1', 'C4r5h2_s1', 'C4r5_s2', 'C4r5_s3']
c, sd = s2d.train_stats(); bs = json.load(open(os.path.join(s2d.P2DIR, 'boot_summary.json')))
D32 = {}
for n in NETS:
    if n in bs: D32[n] = bs[n]['D32_U4']
    else: D32[n] = d_boot(os.path.join(s2d.P2BDIR, f'curve_{n}'), nb=0)['D32_U4']
rs = np.random.RandomState(7); res = {}; boots = {}
iTc = len(s2d.TG) - 1
for n in NETS:
    d = np.load(os.path.join(od, f'drift_{n}.npz')); out = {}
    for key in ('main', 'aux'):
        s = s2d.summarise_drift(d[key], sd, nboot=1000 if key == 'main' else 0, rs=rs)
        out[key] = dict(P=s['P'], W_m2=s['W_m2'], W_e1=s['W_e1'],
                        z_win={f: s['z'][s2d.WIN, j].tolist() for j, f in enumerate(s2d.FN)},
                        se_win={f: s['se_z'][s2d.WIN, j].tolist() for j, f in enumerate(s2d.FN)},
                        z_Tc={f: float(s['z'][iTc, j]) for j, f in enumerate(s2d.FN)}, se_Tc={f: float(s['se_z'][iTc, j]) for j, f in enumerate(s2d.FN)},
                        z_all={f: s['z'][:, j].tolist() for j, f in enumerate(s2d.FN)})
        if key == 'main': boots[n] = s['P_boot']; out['P_ci'] = np.percentile(s['P_boot'], [2.5, 97.5]).tolist()
    out['D32_U4'] = D32[n]; res[n] = out
x = np.array([res[n]['main']['P'] for n in NETS]); y = np.array([D32[n] for n in NETS])
rho = spearmanr(x, y).correlation
B = np.stack([boots[n] for n in NETS], 1); rb = np.array([spearmanr(b, y).correlation for b in B])
perm = np.array([spearmanr(rs.permutation(x), y).correlation for _ in range(20000)]); p = float((perm >= rho).mean())
sec = {k: float(spearmanr([res[n]['main'][k] for n in NETS], y).correlation) for k in ('W_m2', 'W_e1')}
sec_aux = float(spearmanr([res[n]['aux']['P'] for n in NETS], y).correlation)
# exclude the three near-tied C4r5 seeds -> one representative to avoid inflated ties
summ = dict(order=NETS, spearman_P_vs_D32=float(rho), spearman_boot_ci=np.percentile(rb, [2.5, 97.5]).tolist(), perm_p_one_sided=p,
            spearman_secondary=sec, spearman_aux_estimator=sec_aux, nets=res, WIN_T=[float(s2d.TG[i]) for i in s2d.WIN])
json.dump(summ, open(os.path.join(s2d.OUT, 'drift_summary.json'), 'w'), indent=1)
print('Spearman(P_val, D32 U4) = %.3f  boot95 [%.3f, %.3f]  perm p=%.4f' % (rho, *summ['spearman_boot_ci'], p))
print('secondary', sec, 'aux-estimator', round(sec_aux, 3))
print(f"{'net':10s} {'D32U4':>7s} {'P_val':>9s} {'P_ci':>20s} {'W_m2':>7s} {'W_e1':>7s} | Tc z: m2, e1, e2, q, occ1 (se)")
for n in NETS:
    r = res[n]['main']; z = r['z_Tc']; se = r['se_Tc']
    print(f"{n:10s} {D32[n]:7.4f} {r['P']:9.4f} [{res[n]['P_ci'][0]:8.4f},{res[n]['P_ci'][1]:8.4f}] {r['W_m2']:7.3f} {r['W_e1']:7.3f} | "
          + ' '.join(f"{z[f]:+.3f}({se[f]:.3f})" for f in ('m2', 'e1', 'e2', 'q', 'occ1')))

# ---- post-hoc additions (not preregistered): noise-debiased P, within-family Spearman, sign over window temperatures
def debiased(n):
    s = s2d.summarise_drift(np.load(os.path.join(od, f'drift_{n}.npz'))['main'], sd, nboot=0)
    return float(((s['z'] ** 2 - s['se_z'] ** 2).mean(0)).sum()), float((s['se_z'] ** 2).mean(0).sum())
post = {}
for n in NETS: post[n] = dict(zip(('P_debiased', 'P_noise'), debiased(n)))
st = [n for n in NETS if not n.startswith('F')]; fa = [n for n in NETS if n.startswith('F')]
post['spearman_staged_only'] = float(spearmanr([res[n]['main']['P'] for n in st], [D32[n] for n in st]).correlation)
post['spearman_factorised_only'] = float(spearmanr([res[n]['main']['P'] for n in fa], [D32[n] for n in fa]).correlation)
post['spearman_debiased_all'] = float(spearmanr([post[n]['P_debiased'] for n in NETS], y).correlation)
summ['post_hoc'] = post; json.dump(summ, open(os.path.join(s2d.OUT, 'drift_summary.json'), 'w'), indent=1)
print('post-hoc:', {k: v for k, v in post.items() if k.startswith('spearman')})
for n in NETS: print(f"  {n:10s} P_debiased {post[n]['P_debiased']:+.5f}  noise {post[n]['P_noise']:.5f}")
print('window T', summ['WIN_T'])
for n in ('F3_s1', 'F5_s1', 'C4_s1', 'C4h2_s1', 'C4r5_s1'):
    r = res[n]['main']
    for f in ('m2', 'e1', 'e2', 'plaq'): print(f'  {n:8s} {f:4s} z', ' '.join(f'{a:+.3f}' for a in r['z_win'][f]), ' se', ' '.join(f'{a:.3f}' for a in r['se_win'][f]))
