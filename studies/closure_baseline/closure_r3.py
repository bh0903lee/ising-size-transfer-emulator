"""r3 of the crossover closure (PLAN.md section 6): as closure.py (r2) but with a finite-size map whose large-L limit
self-averages by construction. Written after the r2 scores were seen (r2 had a free L-exponent, audit of 2026-11-23).

r3 map:  <m2> = P_L [1 + (P_L L^2 / (c l^kappa))^q]^(-1/q),  P_L = max(m_eq(T)^2, g0 L^(-eta)):
  l >> L -> P_L (finite-size plateau);  l << L -> c l^kappa / L^2 (self-averaging, exponent of L fixed at 2).
Free parameters a, b, g0, c, q, kappa (xi amplitude fixed as in r2). Everything else is r2.

Original r2 docstring:
Phenomenological crossover closure for periodic temperature driving (PLAN.md in this folder; post hoc, not blind).

Model (microscopic units, sweeps s; exact 2D Ising values Tc = 2/ln(1+sqrt 2), nu = 1, eta = 1/4; heat-bath z = 2.1665):
  bulk length l(s), integrated block by block (TAU = 2 sweeps per block) through the burn-in and the drive:
    T > Tc:  dl/ds = a l^(1-z) [1 - (l/xi(T))^z]           critical growth, saturating at the equilibrium length
    T < Tc:  dl/ds = a l^(1-z) [1 + b (l/xi(T))^(z-2)]     critical growth crossing over to coarsening (dl/ds ~ 1/l)
    xi(T) = xi_p |1 - T/Tc|^(-nu) above Tc and xi_p/2 |1 - T/Tc|^(-nu) below Tc (amplitude ratio 2 of the 2D Ising model);
    l >= 1; above Tc the step never crosses the fixed point l = xi.
  finite-size map:  <m2>(s, L) = Pl(T, L) [1 + (L / (x0 l))^q]^(-(2-eta)/q),  Pl = max(m_eq(T)^2, g0 L^(-eta)),
    m_eq = Onsager spontaneous magnetization (0 above Tc). Limits: l >> L -> Pl (finite-size plateau);
    l << L -> Pl (x0 l / L)^(2-eta) (self-averaging, <m2> ~ L^-2 l^(2-eta)).
  Six free parameters (a, b, xi_p, g0, x0, q), fitted in log space to log <m2> of the L = 8, 16, 24 runs of the same drive
  (chain-mean phase curves of the evaluation window) by a Levenberg-Marquardt search from 24 fixed starts (100 iterations).

Stages:
  fit    reads only the small-system runs; writes OUT/pred_<study>_<proto>.npz (point fit and NB bootstrap refits on
         stratified chain resamples of each small size) and OUT/PRED_LOCK.json (sha256 of every prediction file, of this
         script and of PLAN.md), before any reference file is opened.
  score  checks PRED_LOCK.json, then reads the references: E^log_m2 and the relative loop-area error r at L = 64, 128,
         256 (as in dxi.errs / proto.cycle_areas), with intervals from replicate j of the refits paired with replicate j
         of the reference chains; writes OUT/score.json and OUT/score.md.
Run:  python closure.py fit [--jobs 24]   then   python closure.py score
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import hashlib
import json
import warnings
import math
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
sys.path.insert(0, str(NEXT / 'protocol')); sys.path.insert(0, str(NEXT / 'headtohead'))
import proto  # noqa: E402  (frozen; imported only)
from proto import cycle_areas, phase_curves, schedule, TAU  # noqa: E402
from h2hlib.score import strat_resample  # noqa: E402

TC = 2 / math.log(1 + math.sqrt(2)); NU = 1.0; ETA = 0.25; Z = 2.1665
XI_P = 0.5673   # 2D Ising amplitude of the (exponential) correlation length above Tc; below Tc XI_P / 2
NSUB = 8        # Euler substeps per block (TAU / NSUB sweeps)
NB = 100; NSTART = 24; ITERS = 100
LO = np.log([1e-3, 1e-3, 0.1, 1e-3, 0.5, 1.2]); HI = np.log([100., 100., 3., 1e3, 8., 2.4])   # a, b: rates, wide; kappa: physical range
NSTART_BOOT = 8   # random starts of a bootstrap refit (plus the point fit)
NAMES = ['a', 'b', 'g0', 'c', 'q', 'kappa']
OUT = HERE / 'OUT_r3'


def studies():
    """(study, proto name, protocol dict, burn blocks, small dir, small file pattern, truth dir, truth sizes, emulator score)."""
    S = []
    c8 = json.loads((NEXT / 'driven_xi/OUT/cfg_effective.json').read_text())
    for r in c8['periods']:
        P = r['P']; p = dict(name=f'P{P}', **c8['drive'], period=P, n_periods=r['n'], rec_every=r['rec_every'], burn=c8['burn'], window_start=r['window_start'])
        S.append(dict(study='N8', proto=f'P{P}', p=p, burn=c8['burn'], small=NEXT / 'driven_xi/OUT/pred', sfile=f'small_P{P}_L{{L}}.npz',
                      truth=NEXT / 'driven_xi/OUT/truth', tfile=f'truth_P{P}_L{{L}}.npz', sizes=c8['truth_sizes']))
    c9 = json.loads((NEXT / 'protocol/MAIN_OUT/cfg_effective.json').read_text())
    for nm in ('hyst', 'hystslow'):
        p = dict(next(q for q in c9['protocols'] if q['name'] == nm)); b9 = proto.burn_of(p, c9['eval'])
        S.append(dict(study='I9', proto=nm, p=p, burn=b9, small=NEXT / 'protocol/MAIN_OUT/pred', sfile=f'small_{nm}_L{{L}}.npz',
                      truth=NEXT / 'protocol/MAIN_OUT/truth', tfile=f'truth_{nm}_L{{L}}.npz', sizes=c9['eval']['sizes']))
    return S


def window(p):
    return list(range(p['window_start'], p['n_periods']))


def m_eq2(T):
    T = np.asarray(T, float); x = np.sinh(2 / T) ** -4.
    return np.where(T < TC, np.clip(1 - x, 0, None) ** 0.25, 0.)


def simulate(theta, p, burn, Ls):
    """theta [N, 6] (log parameters) -> <m2> [N, len(Ls), nrec] at the record times of the protocol."""
    a, b, g0, cc, q, kap = np.exp(theta).T; xp = XI_P
    Tk, rec, _ = schedule(p); K = len(Tk); want = np.full(K, -1); want[rec] = np.arange(len(rec))
    tt = np.r_[np.full(burn, Tk[0]), Tk]; above = tt > TC
    u = np.abs(1 - tt / TC) ** -NU * np.where(above, 1., 0.5); u = np.minimum(u, 1e12)
    lnl = np.zeros(len(a)); Lrec = np.zeros((len(a), len(rec))); dt = float(TAU) / NSUB
    for k in range(len(tt)):
        xi = xp * u[k]; lx = math.log(xi)
        for _ in range(NSUB):
            l = np.exp(lnl); g = a * l ** (-Z)
            if above[k]:
                new = lnl + dt * g * (1 - (l / xi) ** Z)
                new = np.where(lnl > lx, np.maximum(new, lx), np.minimum(new, lx))
            else:
                new = lnl + np.minimum(dt * g * (1 + b * (l / xi) ** (Z - 2)), 1.0)   # at most a factor e per substep
            lnl = np.clip(new, 0., 50.)   # cutoff l >= 1 lattice spacing (model assumption)
        j = want[k - burn] if k >= burn else -1
        if j >= 0:
            Lrec[:, j] = np.exp(lnl)
    Trec = Tk[rec]; me = m_eq2(Trec); out = []
    for L in Ls:
        Pl = np.maximum(me[None], (g0 * L ** -ETA)[:, None])
        sa = cc[:, None] * Lrec ** kap[:, None] / L ** 2   # self-averaging limit
        out.append(Pl * (1 + (Pl / sa) ** q[:, None]) ** (-1 / q[:, None]))
    return np.stack(out, 1)


def residual(theta, p, burn, Ls, t, target):
    m2 = simulate(theta, p, burn, Ls); W = window(p)
    ph = np.stack([np.stack([phase_curves(t, m2[i, j], p, W) for j in range(len(Ls))]) for i in range(len(theta))])
    return (np.log(ph) - np.log(target)[None]).reshape(len(theta), -1)


def fit(p, burn, Ls, t, target, seed, warm=None):
    """Vectorized Levenberg-Marquardt from NSTART fixed starts; returns the best log-parameter vector and its cost."""
    rs = np.random.RandomState(seed); x = LO + (HI - LO) * rs.rand(NSTART if warm is None else NSTART_BOOT, len(NAMES))
    if warm is not None:   # bootstrap refits also start from the point fit (audit S2)
        x = np.vstack([warm, x])
    lam = np.full(len(x), 1e-2); h = 1e-3
    r0 = residual(x, p, burn, Ls, t, target); cost = (r0 ** 2).sum(1)
    for _ in range(ITERS):
        lanes = np.concatenate([x] + [x + h * np.eye(len(NAMES))[i] for i in range(len(NAMES))])
        R = residual(lanes, p, burn, Ls, t, target).reshape(len(NAMES) + 1, len(x), -1)
        J = np.stack([(R[i + 1] - R[0]) / h for i in range(len(NAMES))], -1)                  # [NSTART, M, 6]
        A = np.einsum('smi,smj->sij', J, J); g = np.einsum('smi,sm->si', J, R[0])
        trial = np.empty_like(x)
        for s in range(len(x)):
            D = np.diag(np.diag(A[s]) + 1e-12)
            trial[s] = np.clip(x[s] - np.linalg.solve(A[s] + lam[s] * D, g[s]), LO, HI)
        ct = (residual(trial, p, burn, Ls, t, target) ** 2).sum(1)
        ok = np.isfinite(ct) & (ct < cost)
        x[ok], cost[ok] = trial[ok], ct[ok]; lam = np.where(ok, lam / 3, lam * 4)
    i = int(np.nanargmin(cost))
    return x[i], float(cost[i]), bool(warm is not None and i == 0)


def seed_of(*key):
    return zlib.crc32(json.dumps([str(k) for k in key]).encode()) % 2 ** 32


def small_target(st, w=None):
    """Chain-mean window phase curves of log-fit target per small size; w: {L: chain weights} for a bootstrap replicate."""
    p = st['p']; W = window(p); tg = []; t = None
    for L in (8, 16, 24):
        d = np.load(st['small'] / st['sfile'].format(L=L)); t = d['t']; m2 = d['m'].astype(np.float64) ** 2
        y = m2.mean(1) if w is None else m2 @ w[L]
        tg.append(phase_curves(t, y, p, W))
    return t, np.stack(tg)


def fit_one(args):
    st, rep, warm = args
    if rep < 0:
        t, tg = small_target(st)
    else:
        rs = np.random.RandomState(seed_of('closure', 'small', st['study'], st['proto'], rep)); w = {}
        for L in (8, 16, 24):
            B = np.load(st['small'] / st['sfile'].format(L=L))['m'].shape[1]
            w[L] = np.bincount(strat_resample(rs, B), minlength=B) / B
        t, tg = small_target(st, w)
    x, c, w = fit(st['p'], st['burn'], [8, 16, 24], t, tg, seed_of('closure', 'starts', st['study'], st['proto']), warm)
    pred = simulate(x[None], st['p'], st['burn'], st['sizes'])[0]
    return st['study'], st['proto'], rep, x, c, pred, t, w, tg.size


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def deps():
    fs = [NEXT / 'protocol/proto.py', NEXT / 'headtohead/h2hlib/score.py', NEXT / 'driven_xi/OUT/cfg_effective.json', NEXT / 'protocol/MAIN_OUT/cfg_effective.json']
    return {str(f.relative_to(NEXT)): sha(f) for f in fs}


def stage_fit(jobs):
    OUT.mkdir(exist_ok=True)
    if (OUT / 'PRED_LOCK.json').exists():
        raise SystemExit('PRED_LOCK.json exists: predictions are already locked')
    S = studies(); res = {}
    with ProcessPoolExecutor(jobs) as ex:   # point fits first; the bootstrap refits also start from them
        for tasks in ([(st, -1, None) for st in S], None):
            if tasks is None:
                tasks = [(st, rep, res[(st['study'], st['proto'], -1)][0]) for st in S for rep in range(NB)]
            for study, pr, rep, x, c, pred, t, w, M in ex.map(fit_one, tasks, chunksize=1):
                res[(study, pr, rep)] = (x, c, pred, t, w, M)
                print(study, pr, rep, f'rms {math.sqrt(c / M):.4f}', 'warm' if w else '', flush=True)
    files = {}
    for st in S:
        k = (st['study'], st['proto']); x0, c0, p0, t, _, M = res[k + (-1,)]
        f = OUT / f"pred_{k[0]}_{k[1]}.npz"
        np.savez(f, t=t, sizes=np.array(st['sizes']), theta=x0, cost=c0, rms=math.sqrt(c0 / M), m2=p0, burn=st['burn'],
                 boot_warm=np.array([res[k + (r,)][4] for r in range(NB)]), cost_boot=np.array([res[k + (r,)][1] for r in range(NB)]),
                 theta_boot=np.stack([res[k + (r,)][0] for r in range(NB)]), m2_boot=np.stack([res[k + (r,)][2] for r in range(NB)]))
        files[f.name] = sha(f)
    lock = dict(created_utc=__import__('time').strftime('%Y-%m-%d %H:%M:%S', __import__('time').gmtime()), files=files,
                code_sha256=sha(__file__), plan_sha256=sha(HERE / 'PLAN.md') if (HERE / 'PLAN.md').exists() else None, r2_lock_sha256=sha(HERE / 'OUT' / 'PRED_LOCK.json'), deps_sha256=deps(),
                note='written before any reference file was opened by this script; the references themselves were known (post hoc study)')
    (OUT / 'PRED_LOCK.json').write_text(json.dumps(lock, indent=1)); print('locked', len(files), 'files')


def stage_score():
    lk = json.loads((OUT / 'PRED_LOCK.json').read_text())
    for f, h in lk['files'].items():
        assert sha(OUT / f) == h, f
    if lk['code_sha256'] != sha(__file__) or lk['deps_sha256'] != deps():   # code / config hashes: not pinned in the released code
        warnings.warn('code or a dependency changed after the lock (not enforced)')
    res = dict(lock=lk, rows=[])
    for st in studies():
        d = np.load(OUT / f"pred_{st['study']}_{st['proto']}.npz"); p = st['p']; W = window(p)
        for i, L in enumerate(st['sizes']):
            tr = np.load(st['truth'] / st['tfile'].format(L=L)); t, T = tr['t'], tr['T']; m2 = tr['m'].astype(np.float64) ** 2; B = m2.shape[1]
            assert np.array_equal(t, d['t']) and np.allclose(T, schedule(p)[0][schedule(p)[1]])
            rs = np.random.RandomState(seed_of('closure', 'truth', st['study'], st['proto'], L))
            wt = np.stack([np.bincount(strat_resample(rs, B), minlength=B) / B for _ in range(NB)])

            def metr(pred, ref):
                pp, pr = phase_curves(t, pred, p, W), phase_curves(t, ref, p, W)
                A = lambda y: cycle_areas(t, T, y, p)[W].mean()
                return float(np.mean(np.abs(np.log(pp) - np.log(pr)))), float(A(pred) / A(ref) - 1), float(pp.mean() / pr.mean())
            E0, r0, q0 = metr(d['m2'][i], m2.mean(1))
            bs = np.array([metr(d['m2_boot'][j, i], m2 @ wt[j]) for j in range(NB)])
            pc = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            res['rows'].append(dict(study=st['study'], proto=st['proto'], L=int(L), E_m2=E0, E_m2_ci95=pc(bs[:, 0]), r=r0, r_ci95=pc(bs[:, 1]),
                                    m2w_ratio=q0, theta=dict(zip(NAMES, np.exp(d['theta']).tolist())), fit_rms=float(d['rms']),
                                    fit_poor=bool(d['rms'] > 0.05), at_bound=[n for n, v in zip(NAMES, d['theta']) if min(v - LO[NAMES.index(n)], HI[NAMES.index(n)] - v) < 1e-3], boot_from_point_fit=int(d['boot_warm'].sum()), nboot=NB))
            print(st['study'], st['proto'], L, f'E {E0:.3f} r {r0:+.3f}', flush=True)
    (OUT / 'score.json').write_text(json.dumps(res, indent=1))
    lines = ['| study | protocol | L | E^log_m2 [95%] | r [95%] | window-mean m2 ratio | fit RMS (small) |', '|---|---|---|---|---|---|---|']
    for x in res['rows']:
        lines.append(f"| {x['study']} | {x['proto']} | {x['L']} | {x['E_m2']:.3f} [{x['E_m2_ci95'][0]:.3f}, {x['E_m2_ci95'][1]:.3f}] | "
                     f"{x['r']:+.3f} [{x['r_ci95'][0]:+.3f}, {x['r_ci95'][1]:+.3f}] | {x['m2w_ratio']:.3f} | {x['fit_rms']:.3f}{' (poor)' if x['fit_poor'] else ''} |")
    (OUT / 'score.md').write_text('\n'.join(lines) + '\n'); print('wrote score')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['fit', 'score']); ap.add_argument('--jobs', type=int, default=24)
    a = ap.parse_args(argv)
    return stage_fit(a.jobs) if a.stage == 'fit' else stage_score()


if __name__ == '__main__':
    main()
