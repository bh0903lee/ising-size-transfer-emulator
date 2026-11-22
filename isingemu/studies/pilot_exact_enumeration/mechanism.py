"""Mechanism diagnostics on the 4 x 4 lattice (S44): k-step drift of <m²> under a projected kernel (F_full, C2_full,
F_plus; names as in analyze.py) started from the exact coarse stationary law pi_c, stationary histogram of the total
up-count, and the probability of large coherent moves (|m' - m| >= 1/2 in one frame) under the exact coarse kernel Q
vs the projected kernel.
python -B mechanism.py [--out DIR] -> DIR/mechanism.json"""
import sys, os, json
sys.dont_write_bytecode = True
import numpy as np, torch
from exact2d import Lattice, Exact, stationary, TC, OUT
import families as fm
from run_exact import TS


def analyse(lat, T, tau, models):
    ex = Exact(lat, T); n = lat.nb; br, bc = lat.br, lat.bc; J = ex.J(tau); pic = ex.pic; Q = J / pic[:, None]
    m = lat.vals.mean(1); m2 = m ** 2; ks = lat.digits.sum(1); nk = 4 * n + 1
    hist = lambda p: np.bincount(ks, weights=p, minlength=nk)
    big = (np.abs(m[:, None] - m[None, :]) >= 0.5 - 1e-12)
    out = dict(T=T, tau=tau, exact_hist=hist(pic).tolist(), exact_bigmove=float((J * big).sum()),
               exact_m2=float(pic @ m2))
    Jt = J.reshape((5,) * 2 * n)
    for nm, ar, kind in models:
        K = np.exp(fm.project(Jt, n, 2, fm.stages(br, bc, ar), fm.neighbourhood(br, bc, kind))).reshape(lat.Ny, lat.Ny)
        p, _ = stationary(K)
        q = pic.copy(); dk = []
        tK = torch.from_numpy(K); tq = torch.from_numpy(q)
        for k in range(1, 201):
            tq = tq @ tK
            if k in (1, 2, 3, 5, 10, 20, 50, 100, 200): dk.append([k, float(tq.numpy() @ m2 - pic @ m2)])
        # one-step big-move flux from pi_c, and conditional on ordered starts |m|=1
        ordered = np.abs(m) > 1 - 1e-12
        out[nm] = dict(stat_hist=hist(p).tolist(), kstep_drift_m2=dk, bigmove_from_pic=float(((pic[:, None] * K) * big).sum()),
                       bigmove_from_ordered=float((pic[ordered, None] * K[ordered] * big[ordered]).sum() / pic[ordered].sum()),
                       exact_bigmove_from_ordered=float((pic[ordered, None] * Q[ordered] * big[ordered]).sum() / pic[ordered].sum()),
                       bigmove_under_own_stationary=float(((p[:, None] * K) * big).sum()))
    return out


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2)))
    res = []
    lat = Lattice(4, 4)
    for T in TS:
        res.append(analyse(lat, T, 2, [('F_full', 1, 'full'), ('C2_full', 2, 'full'), ('F_plus', 1, 'plus')])); print('S44', T, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(S44=res), open(os.path.join(OUT, 'mechanism.json'), 'w'), indent=1)
