"""Power / false-positive rate of the recalibration test and alternative designs on the natural-variation models of the
held-out zoo. Design analysis, not a result.
Part A: unconditional effect-size grid (latent corr r between S2* and E128* given S1; E128 reliability R_E) -> power, and FPR at r = 0.
Part B: conditional on the observed calibration-A data of the 16 held-out natural models (simulator variants of g1lib.params), incl. new seeds
and pooling with the primary zoo.
usage: 05_designs.py A|B"""
import sys, json, time, numpy as np, g1lib as G
part = sys.argv[1]; L = json.load(open(G.inp('lambda_a3c.json')))
z = G.load_zoo('a3b'); nat = z['group'] == 'natural'; zz = G.subset(z, nat); a = np.stack([zz['S2_A'], zz['E_A']], 1); X = G.design(zz); n0 = 16
# measured job-hours per model: recalibration-study means for a recalibration, held-out natural means for a new model
CAL = .043 + .251 + 1.048 + .079; S2R = .019; EV = .403; NEW = .098 + (.75 + 4.03 + 17.06 + 6.69 + 1.25 + .40 + 1.15 + .01) / 16
def cost(pairs, n, lin=False):
    ev = 0. if lin else EV
    per = {'one': CAL + S2R, 'sym2': CAL + S2R + ev, 'split3': (CAL + ev) + (CAL + S2R), 'sym3': 2 * (CAL + S2R + ev), 'sym4': 3 * (CAL + S2R + ev)}[pairs]
    return n * per + (n - n0) * NEW
KUSE = {'one': 2, 'sym2': 2, 'split3': 3, 'sym3': 3, 'sym4': 4}
def tile(x, n): return x[np.arange(n) % len(x)]
rows = []
def record(o, **kw):
    r = dict(kw); r.update({k: float(v) for k, v in G.rules(o).items()}); r.update(rho_med=float(np.median(o['rho'])), d_med=float(np.median(o['d'])), d_q025=float(np.quantile(o['d'], .025)), d_q975=float(np.quantile(o['d'], .975)))
    rows.append(r); print(json.dumps(r), flush=True)
if part == 'A':
    rng = np.random.default_rng(7303); M = 1000; N0 = G.ncov(zz, L['lamS'], L['lamE']); b0, T0, _, _ = G.fit_mom(a, X, N0)
    sds = np.sqrt(T0[0, 0]); nE = N0[:, 1, 1].mean(); print('sigma_s', sds, 'R_S', T0[0, 0] / (T0[0, 0] + N0[:, 0, 0].mean()), 'b', b0.tolist())
    for RE in (.1, .25, .45):
        sde = np.sqrt(RE / (1 - RE) * nE)
        for r in (0., .5, .8, 1.):
            T = np.array([[sds ** 2, r * sds * sde], [r * sds * sde, sde ** 2]])
            for n in (16, 24, 32, 48):
                Xn = tile(X, n); Nn = tile(N0, n); t0 = time.time()
                S, E = G.gen(np.zeros((n, 2)), Xn, np.broadcast_to(b0, (M,) + b0.shape), np.broadcast_to(T, (M, 2, 2)), np.broadcast_to(Nn, (M,) + Nn.shape), 4, rng, mode='uncond')
                for pn in ('one', 'sym2', 'split3', 'sym3', 'sym4'):
                    K = KUSE[pn]; o = G.evaluate(S[:, :K], E[:, :K], tile(zz['S1'], n), G.PAIRS[pn], tile(zz['tauS_chain'], n), tile(zz['tauE_chain'], n), rng, NB=250, NP=250)
                    record(o, part='A', R_E=RE, r=r, n=n, design=pn, cost=cost(pn, n), cost_lin=cost(pn, n, True), sec=round(time.time() - t0, 1))
    json.dump(rows, open(G.outdir() / 'designs_A.json', 'w'), indent=1)
else:
    rng = np.random.default_rng(7404); M = 1000
    # primary-zoo natural 24: real calibrations A and B -> fixed stratum for the pooled design
    z3 = G.load_zoo('a3'); m3 = z3['group'] == 'natural'; S3 = np.stack([z3['S2_A'][m3], z3['S2_B'][m3]])[None]; E3 = np.stack([z3['E_A'][m3], z3['E_B'][m3]])[None]
    pool = {pn: G.evaluate(S3, E3, z3['S1'][m3], G.PAIRS[pn], z3['tauS_chain'][m3], z3['tauE_chain'][m3], rng, NB=250, NP=250, keep=True) for pn in ('one', 'sym2')}
    print('primary natural 24 observed:', {pn: (round(float(o['d'][0]), 3), round(float(o['d_lo025'][0]), 3)) for pn, o in pool.items()})
    for v in ('V1_naive', 'V2_mom', 'V3_mom_lam', 'V3c_mom_lam_corr', 'V4_bayes'):
        b, T, N, kw = G.params(v, a, X, zz, rng, M)
        for n in (16, 24, 32, 48):
            nn = n - n0; cyc = np.arange(nn) % n0
            S, E = G.gen(a, X, b, T, N, 4, rng, mode='cond', **kw)
            if nn:
                Sn, En = G.gen(a[cyc], X[cyc], b, T, N[:, cyc], 4, rng, mode='uncond', **kw)   # new seeds: population draw (V1: noisy copies of observed values)
                S = np.concatenate([S, Sn], 2); E = np.concatenate([E, En], 2)
            for pn in (('one', 'sym2', 'split3', 'sym3', 'sym4') if n == 16 else ('one', 'sym2', 'sym4')):
                K = KUSE[pn]; o = G.evaluate(S[:, :K], E[:, :K], tile(zz['S1'], n), G.PAIRS[pn], tile(zz['tauS_chain'], n), tile(zz['tauE_chain'], n), rng, NB=250, NP=250, keep=(n == 16 and pn in pool))
                record(o, part='B', variant=v, n=n, design=pn, cost=cost(pn, n), cost_lin=cost(pn, n, True))
                if n == 16 and pn in pool:   # (d) pooled with the primary natural 24, weights n_s; stratified bootstrap / permutation
                    p = pool[pn]; w3, wb = 24 / 40, 16 / 40; d = w3 * p['d'][0] + wb * o['d']; bd = w3 * p['boot_d'][0][None] + wb * o['boot_d']; pdm = w3 * p['perm_d'][0][None] + wb * o['perm_d']
                    pv = (1 + (pdm >= d[:, None] - 1e-12).sum(1)) / (pdm.shape[1] + 1)
                    r = dict(part='B', variant=v, n=40, design='pooled_' + pn, cost=cost(pn, 16), cost_lin=cost(pn, 16, True), R1=float(np.mean(np.nanquantile(bd, .025, 1) > 0)), R2=float(np.mean(np.nanquantile(bd, .10, 1) > 0)),
                             R3=None, R4=float(np.mean(pv <= .05)), R5=None, d_med=float(np.median(d)), d_q025=float(np.quantile(d, .025)), d_q975=float(np.quantile(d, .975)))
                    rows.append(r); print(json.dumps(r), flush=True)
    json.dump(rows, open(G.outdir() / 'designs_B.json', 'w'), indent=1)
