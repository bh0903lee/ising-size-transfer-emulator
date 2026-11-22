"""Enumeration driver. python run_exact.py 44|46 [T ...] [--out DIR] -> DIR/S{sys}_T{T}.json (+ npz of stationary laws).
44 / 46 = the 4 x 4 / 4 x 6 lattice (S44 / S46)."""
import sys, os, json, time
sys.dont_write_bytecode = True
import numpy as np, torch
from exact2d import Lattice, Exact, stationary, TC, OUT
import families as fm

TS = [1.8, 2.0, 2.2, 2.2691853, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6]
TAUS = (1, 2, 4)


def pairs(br, bc):
    nb = fm.neighbourhood(br, bc, 'plus'); n = br * bc
    nn = [(a, b) for a in range(n) for b in range(a + 1, n) if b in nb[a]]
    dg = [(a, b) for a in range(n) for b in range(a + 1, n) if b not in nb[a]]
    return nn, dg


def observables(lat):
    v = lat.vals; m = v.mean(1); nn, dg = pairs(lat.br, lat.bc)
    f = dict(m=m, m2=m ** 2, m4=m ** 4, nn=np.mean([v[:, a] * v[:, b] for a, b in nn], 0))
    if dg: f['diag'] = np.mean([v[:, a] * v[:, b] for a, b in dg], 0)
    return f


def stats(p, f):
    d = {k: float(p @ x) for k, x in f.items() if k != 'm'}
    d['U4'] = 1 - d['m4'] / (3 * d['m2'] ** 2); return d


def tv_rows(pic, A, B):
    return float((pic * 0.5 * np.abs(A - B).sum(1)).sum())


def matmul(A, B): return (torch.from_numpy(A) @ torch.from_numpy(B)).numpy()


def acf_markov(K, p, fs, kmax):
    """normalised autocorrelation of each f under stationary chain (K, p), lags 0..kmax."""
    F = np.stack(fs, 1); tK = torch.from_numpy(K); g = torch.from_numpy(F.copy())
    mu = p @ F; var = p @ (F * F) - mu ** 2; out = [np.ones(len(fs))]
    for _ in range(kmax):
        g = tK @ g; out.append((p @ (F * g.numpy()) - mu ** 2) / var)
    return np.array(out)


def tau_int(r): return float(0.5 + r[1:].sum())


def run_T(sysname, T):
    t0 = time.time(); Lr, Lc = (4, 4) if sysname == '44' else (4, 6)
    lat = Lattice(Lr, Lc); ex = Exact(lat, T); n = lat.nb; Ny = lat.Ny; br, bc = lat.br, lat.bc
    f = observables(lat); pic = ex.pic
    rec = dict(system=sysname, T=T, micro=[Lr, Lc], coarse=[br, bc], exact=stats(pic, f), taus={})
    # exact J at needed lags, built incrementally
    need = sorted({t for tau in TAUS for t in (tau, 2 * tau)})
    Js = {}; u = ex.tS @ ex.tA; cur = 1
    for t in need:
        while cur < t: u = u @ ex.BA; cur += 1
        Js[t] = (u @ ex.tG).numpy()
    del u
    rec['stationarity_residual_Q'] = {t: float(np.abs(J.sum(0) - pic).max()) for t, J in Js.items()}
    rec['row_residual_Q'] = {t: float(np.abs(J.sum(1) - pic).max()) for t, J in Js.items()}
    rec['irreversibility_J'] = {t: float(np.abs(J - J.T).sum() / 2) for t, J in Js.items()}
    names = [('F', 1, 'full'), ('F', 1, 'plus'), ('F', 1, 'site'), ('C2', 2, 'full'), ('C2', 2, 'plus'),
             ('C4', 4, 'full'), ('C4', 4, 'plus')]
    statlaws = {}
    for tau in TAUS:
        J = Js[tau]; Q = J / pic[:, None]; Q2 = Js[2 * tau] / pic[:, None]; Jt = J.reshape((5,) * 2 * n)
        heavy = (sysname == '44') or tau == 2
        r = dict(models={})
        QQ = matmul(Q, Q)
        r['semigroup_TV_Q'] = tv_rows(pic, Q2, QQ); del QQ
        logQ = np.log(Q)
        kmax = 400 if sysname == '44' else 200
        fsel = [f['m2'], f['m']]
        if heavy:
            ac = (np.array([ex.autocorr_exact(x, kmax, tau) for x in fsel]).T - np.array([(pic @ x) ** 2 for x in fsel])) / \
                 np.array([pic @ x ** 2 - (pic @ x) ** 2 for x in fsel])
            r['acf_exact'] = dict(m2=ac[:, 0].tolist(), m=ac[:, 1].tolist(), tau_int_m2=tau_int(ac[:, 0]), tau_int_m=tau_int(ac[:, 1]))
        for (fam, ar, kind) in names:
            nm = f'{fam}_{kind}'
            if fam == 'C4' and kind == 'full' and sysname == '44': pass  # equals Q; computed anyway as a check
            lK = fm.project(Jt, n, 2, fm.stages(br, bc, ar), fm.neighbourhood(br, bc, kind)).reshape(Ny, Ny)
            K = np.exp(lK); rowerr = float(np.abs(K.sum(1) - 1).max()); K /= K.sum(1, keepdims=True)
            p, res = stationary(K)
            d = dict(row_sum_err=rowerr, stat_residual=res, stats=stats(p, f), tv_stationary=float(0.5 * np.abs(p - pic).sum()),
                     nll_excess_per_transition=float((J * (logQ - lK)).sum()), max_abs_K_minus_Q=float(np.abs(K - Q).max()))
            d['bias'] = {k: d['stats'][k] - rec['exact'][k] for k in d['stats']}
            d['drift'] = {k: float(pic @ (K @ x) - pic @ x) for k, x in f.items() if k != 'm'}
            if heavy:
                KK = matmul(K, K); d['semigroup_TV_vs_Q2tau'] = tv_rows(pic, Q2, KK); del KK
                a = acf_markov(K, p, fsel, kmax)
                d['acf'] = dict(m2=a[:, 0].tolist(), m=a[:, 1].tolist(), tau_int_m2=tau_int(a[:, 0]), tau_int_m=tau_int(a[:, 1]))
            r['models'][nm] = d; statlaws[f'tau{tau}_{nm}'] = p
            del K, lK
            print(sysname, T, tau, nm, 'bias m2 %.3e U4 %.3e drift m2 %.3e  t=%.0fs' % (d['bias']['m2'], d['bias']['U4'], d['drift']['m2'], time.time() - t0), flush=True)
        if sysname == '44':
            J3 = ex.J3(tau); r['h2'] = h2_models(lat, J3, J, pic, f, fsel, 100, Q, tau == 2)
            del J3
        rec['taus'][tau] = r
    rec['runtime_s'] = time.time() - t0
    tag = f'S{sysname}_T{T:.7g}'
    os.makedirs(OUT, exist_ok=True)
    json.dump(rec, open(os.path.join(OUT, tag + '.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(OUT, tag + '_stat.npz'), pic=pic, **statlaws)
    return rec


def h2_models(lat, J3, J2, pic, f, fsel, kmax, Q, heavy):
    n = lat.nb; Ny = lat.Ny; br, bc = lat.br, lat.bc; out = {}
    J3t = J3.reshape((5,) * 3 * n); Qh2 = J3 / J2[:, :, None]; logQh2 = np.log(Qh2)
    out['memory_info_nats'] = float((J3 * (logQh2 - np.log(Q)[None, :, :])).sum())   # E log Qh2 - E log Q (>=0)
    for (fam, ar, kind) in [('F', 1, 'full'), ('C2', 2, 'full'), ('C4', 4, 'full'), ('F', 1, 'plus'), ('C4', 4, 'plus')]:
        nm = f'{fam}_{kind}_h2'
        lK = fm.project(J3t, n, 3, fm.stages(br, bc, ar), fm.neighbourhood(br, bc, kind)).reshape(Ny, Ny, Ny)
        K = np.exp(lK); K /= K.sum(2, keepdims=True); tKp = torch.from_numpy(K).permute(1, 0, 2).contiguous()  # [b,a,c]
        p2 = torch.from_numpy(J2.copy()); it = 0
        for it in range(1, 200001):   # power iteration of the pair chain from the exact pair law
            q = torch.bmm(p2.T.reshape(Ny, 1, Ny), tKp).reshape(Ny, Ny); q /= q.sum(); dlt = float((q - p2).abs().sum()); p2 = q
            if dlt < 1e-14: break
        p2 = p2.numpy(); p = p2.sum(0)
        d = dict(power_iterations=it, last_change=dlt, pair_residual=float(np.abs(np.einsum('ab,abc->bc', p2, K) - p2).max()),
                 stats=stats(p, f), tv_stationary=float(0.5 * np.abs(p - pic).sum()),
                 tv_pair_law=float(0.5 * np.abs(p2 - J2).sum()),
                 nll_excess_vs_Qh2=float((J3 * (logQh2 - lK)).sum()))
        d['bias'] = {k: d['stats'][k] - stats(pic, f)[k] for k in d['stats']}
        d['drift'] = {k: float(np.einsum('ab,abc,c->', J2, K, x) - pic @ x) for k, x in f.items() if k != 'm'}
        if heavy:
            a = acf_pair_simple(tKp, p2, fsel, kmax)
            d['acf'] = dict(m2=a[:, 0].tolist(), m=a[:, 1].tolist(), tau_int_m2=tau_int(a[:, 0]), tau_int_m=tau_int(a[:, 1]))
        out[nm] = d
        print('   h2', nm, 'bias m2 %.3e U4 %.3e it %d' % (d['bias']['m2'], d['bias']['U4'], it), flush=True)
    return out


def acf_pair_simple(tKp, p2, fs, kmax):
    """tKp[b,a,c] = Pr(Y_{t+1}=c | Y_{t-1}=a, Y_t=b); p2 stationary pair law [a,b]."""
    Ny = p2.shape[0]; tp2 = torch.from_numpy(p2); p = p2.sum(0); res = []
    for f in fs:
        tf = torch.from_numpy(f); mu = p @ f; var = p @ (f * f) - mu ** 2
        g = tf[None, :].expand(Ny, -1).clone(); r = [1.]   # g[a,b] = E[f(Y_{t+k}) | Y_{t-1}=a, Y_t=b]
        for _ in range(kmax):
            g = torch.bmm(tKp, g.reshape(Ny, Ny, 1)).reshape(Ny, Ny).T.contiguous()   # new g[a,b] = sum_c K[a,b,c] g[b,c]
            r.append(float(((tp2 * tf[None, :] * g).sum() - mu ** 2) / var))
        res.append(r)
    return np.array(res).T


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 8)))
    sysname = sys.argv[1]; Ts = [float(x) for x in sys.argv[2:]] or TS
    for T in Ts: run_T(sysname, T)
