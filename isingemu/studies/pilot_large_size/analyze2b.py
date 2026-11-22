"""Large-size pilot summary (preregistered metrics) for every size with a truth curve. Chain bootstrap of emulator and
truth; truth half-vs-half noise floor. Reads the released curves of the large-size pilot and, for L16/L32, of the
output-structure pilot. Independent of coarse_emulator.py.
"2b" in file names is the label of the large-size pilot.
Usage: python analyze2b.py [CFG]   (default CFG: the released configuration); writes summary2b.json to the working directory."""
import numpy as np, json, glob, os, sys
import isingemu
DIRS = (str(isingemu.data_path('pilot_large_size')), str(isingemu.data_path('pilot_output_structure')))
_cfg = sys.argv[1] if len(sys.argv) > 1 else isingemu.path('../experiments/pilot_large_size/configs/main.json')
Ts = np.array(json.load(open(_cfg))['Ts']); rs = np.random.RandomState(2026101402); NB = 2000; iTc = int(np.argmin(np.abs(Ts - 2.2691853)))
def find(n, L):
    for d in DIRS:
        f = f'{d}/curve_{n}_L{L}.npz'
        if os.path.exists(f): return np.load(f)
def st(d, idx=None):
    m2, m4 = (d['m2'], d['m4']) if idx is None else (d['m2'][:, idx], d['m4'][:, idx]); a, b = m2.mean(1), m4.mean(1); return 1 - b / (3 * a * a), a
def D(e, t): return np.array([np.sqrt(((e[0] - t[0]) ** 2).mean()), np.sqrt((np.log(e[1] / t[1]) ** 2).mean()), e[1][iTc] / t[1][iTc] - 1])
names = sorted({os.path.basename(f)[6:].rsplit('_L', 1)[0] for d in DIRS for f in glob.glob(f'{d}/curve_[FC]*_L*.npz')}); out = {}
for L in (16, 32, 64, 128):
    t = find('truth', L)
    if t is None: continue
    C = t['m2'].shape[1]; fl = []
    for _ in range(500): p = rs.permutation(C); fl.append(D(st(t, p[:C // 2]), st(t, p[C // 2:])))
    fl = np.array(fl); drift_t = np.abs(t['half'] / t['m2'].mean(1)).max()
    print(f'\nL{L}  truth U4 {np.round(st(t)[0], 3)}  floor: U4 {fl[:,0].mean():.4f} logm2 {fl[:,1].mean():.4f} |Tc rel m2| {np.abs(fl[:,2]).mean():.4f}  truth drift {drift_t:.3f}')
    for n in names:
        e = find(n, L)
        if e is None: continue
        pt = D(st(e), st(t)); bs = np.array([D(st(e, rs.randint(0, C, C)), st(t, rs.randint(0, C, C))) for _ in range(NB)]); lo, hi = np.percentile(bs, [2.5, 97.5], 0)
        dr = np.abs(e['half'] / e['m2'].mean(1)).max(); out[f'{n}_L{L}'] = dict(D_U4=pt[0], D_U4_ci=[lo[0], hi[0]], D_logm2=pt[1], D_logm2_ci=[lo[1], hi[1]], Tc_rel_m2=pt[2], Tc_rel_m2_ci=[lo[2], hi[2]], drift=float(dr))
        print(f'  {n:10s} D_U4 {pt[0]:.4f} [{lo[0]:.4f},{hi[0]:.4f}]  D_logm2 {pt[1]:.4f} [{lo[1]:.4f},{hi[1]:.4f}]  Tc rel m2 {pt[2]:+.4f} [{lo[2]:+.4f},{hi[2]:+.4f}]  drift {dr:.3f}')
json.dump(out, open('summary2b.json', 'w'), indent=1, default=float)
