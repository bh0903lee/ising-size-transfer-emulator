"""Statistical (not exact) check that the enumerated dynamics IS the pilot's: sample with lib/coarse_emulator.py::Micro
(imported unchanged, on CPU) on 4x4, one (y_t, y_{t+TAU}) pair per independent chain, and compare with exact J_TAU.
python -B mc_check.py [--out DIR] -> DIR/mc_check.json"""
import sys, os, json, time
sys.dont_write_bytecode = True
import isingemu
isingemu.use('pilot_exact_enumeration')
import numpy as np, torch, scipy.stats as st
import coarse_emulator as p2
from exact2d import Lattice, Exact, TC, OUT
p2.DEV = 'cpu'


def chi2(obs, exp, minexp=5.):
    m = exp >= minexp; o = np.r_[obs[m], obs[~m].sum()]; e = np.r_[exp[m], exp[~m].sum()]
    if e[-1] == 0: o, e = o[:-1], e[:-1]
    x = ((o - e) ** 2 / e).sum(); dof = len(o) - 1
    return dict(chi2=float(x), dof=int(dof), p=float(st.chi2.sf(x, dof)))


def main(B=1_000_000, burn=400):
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 4)))
    lat = Lattice(4, 4); res = {}
    for T in (TC, 3.0, 2.0):
        t0 = time.time(); g = torch.Generator(device='cpu'); g.manual_seed(20261014)
        sm = p2.Micro(4, np.full(B, T), g); x = sm.init(B)
        for _ in range(burn): x = sm.step(x)
        y0 = ((p2.coarse(x) * 2 + 2).round().long().reshape(B, 4).numpy() * lat.w).sum(1)
        for _ in range(p2.TAU): x = sm.step(x)
        y1 = ((p2.coarse(x) * 2 + 2).round().long().reshape(B, 4).numpy() * lat.w).sum(1)
        J = Exact(lat, T).J(p2.TAU)
        # (a) coarse marginal (625 cells)
        a = chi2(np.bincount(y0, minlength=625).astype(float), B * J.sum(1))
        # (b) joint of total up-count (0..16) before/after: 17x17
        K = lat.digits.sum(1)
        obs = np.zeros((17, 17)); np.add.at(obs, (K[y0], K[y1]), 1)
        ex = np.zeros((17, 17)); np.add.at(ex, (K[:, None].repeat(625, 1), K[None, :].repeat(625, 0)), B * J)
        b = chi2(obs.ravel(), ex.ravel())
        # (c) full joint restricted to cells with expected count >= 5
        obs3 = np.bincount(y0 * 625 + y1, minlength=625 * 625).astype(float)
        c = chi2(obs3, B * J.ravel())
        # (d) a pair statistic: E[v00' v01'] and E[m'^2] with z-scores
        v = lat.vals; f = dict(m2=v.mean(1) ** 2, nn=v[:, 0] * v[:, 1], cross=v.mean(1) * 0 + (v.mean(1) ** 2))
        z = {}
        for k in ('m2', 'nn'):
            emp = f[k][y1]; z[k] = float((emp.mean() - J.sum(0) @ f[k]) / (emp.std() / np.sqrt(B)))
        cr = (v.mean(1)[y0] ** 2) * (v.mean(1)[y1] ** 2); ex_cr = (v.mean(1) ** 2) @ J @ (v.mean(1) ** 2)
        z['m2_m2lag'] = float((cr.mean() - ex_cr) / (cr.std() / np.sqrt(B)))
        res[f'{T:.7g}'] = dict(marginal625=a, joint_upcount17=b, joint_full=c, z=z, B=B, burn_sweeps=burn, seconds=time.time() - t0)
        print(T, res[f'{T:.7g}'], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, 'mc_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
