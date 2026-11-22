"""Chain-bootstrap summary of the output-structure pilot (preregistered metrics). D = RMS over the 9 temperatures of
|U4_emu - U4_truth| and of log<m2> ratio. Noise floor = same statistic between two disjoint halves of the truth chains
(96 vs 96), averaged over random splits.
Usage: python boot.py [CURVE_DIR]   reads CURVE_DIR/curve_*.npz (default: the working directory) and CURVE_DIR/cfg.json
(else the released configuration); writes boot_summary.json to the working directory."""
import numpy as np, json, glob, os, sys
import isingemu
D_IN = sys.argv[1] if len(sys.argv) > 1 else '.'
_cfg = os.path.join(D_IN, 'cfg.json')
if not os.path.exists(_cfg): _cfg = isingemu.path('../experiments/pilot_output_structure/configs/main.json')
Ts = np.array(json.load(open(_cfg))['Ts']); rs = np.random.RandomState(20261014); NB = 2000
def stat(m2, m4): a, b = m2.mean(1), m4.mean(1); return 1 - b / (3 * a * a), a
def D(e, t): (ue, me), (ut, mt) = e, t; return np.sqrt(((ue - ut) ** 2).mean()), np.sqrt((np.log(me / mt) ** 2).mean())
def cross(u16, u32):  # first sign change of U4(L32) - U4(L16), linear interpolation
    d = u32 - u16; i = np.where((d[:-1] > 0) & (d[1:] <= 0))[0]
    return np.nan if len(i) == 0 else Ts[i[0]] + d[i[0]] / (d[i[0]] - d[i[0] + 1]) * (Ts[i[0] + 1] - Ts[i[0]])
def res(m2, m4, idx): return stat(m2[:, idx], m4[:, idx])
tr = {L: np.load(os.path.join(D_IN, f'curve_truth_L{L}.npz')) for L in (16, 32)}; C = tr[16]['m2'].shape[1]; out = {}
fl = {L: [] for L in (16, 32)}
for _ in range(500):
    p = rs.permutation(C)
    for L in (16, 32): fl[L].append(D(res(tr[L]['m2'], tr[L]['m4'], p[:C // 2]), res(tr[L]['m2'], tr[L]['m4'], p[C // 2:])))
for L in (16, 32): a = np.array(fl[L]); print(f'noise floor L{L} (truth half vs half): U4 {a[:,0].mean():.4f}  logm2 {a[:,1].mean():.4f}')
tc = cross(stat(tr[16]['m2'], tr[16]['m4'])[0], stat(tr[32]['m2'], tr[32]['m4'])[0]); print('truth (16,32) crossing T = %.4f' % tc)
names = sorted({os.path.basename(f)[6:-8] for f in glob.glob(os.path.join(D_IN, 'curve_[FC]*_L32.npz'))})
for n in names:
    e = {L: np.load(os.path.join(D_IN, f'curve_{n}_L{L}.npz')) for L in (16, 32)}; row = {}
    for L in (16, 32):
        pt = D(stat(e[L]['m2'], e[L]['m4']), stat(tr[L]['m2'], tr[L]['m4'])); bs = []
        for _ in range(NB):
            i, j = rs.randint(0, C, C), rs.randint(0, C, C); bs.append(D(res(e[L]['m2'], e[L]['m4'], i), res(tr[L]['m2'], tr[L]['m4'], j)))
        bs = np.array(bs); row[L] = (pt, np.percentile(bs, [2.5, 97.5], 0))
    xc = cross(stat(e[16]['m2'], e[16]['m4'])[0], stat(e[32]['m2'], e[32]['m4'])[0])
    hf = max(np.abs(e[32]['half'] / e[32]['m2'].mean(1)).max(), 0)
    out[n] = dict(D32_U4=float(row[32][0][0]), D32_U4_ci=row[32][1][:, 0].tolist(), D32_logm2=float(row[32][0][1]), D32_logm2_ci=row[32][1][:, 1].tolist(),
                  D16_U4=float(row[16][0][0]), cross_T=float(xc), max_rel_half_drift_L32=float(hf))
    print(f"{n:10s} D32 U4 {row[32][0][0]:.4f} [{row[32][1][0,0]:.4f},{row[32][1][1,0]:.4f}]  logm2 {row[32][0][1]:.4f} [{row[32][1][0,1]:.4f},{row[32][1][1,1]:.4f}]  D16 U4 {row[16][0][0]:.4f}  crossT {xc:.4f}  drift {hf:.3f}")
json.dump(out, open('boot_summary.json', 'w'), indent=1)
