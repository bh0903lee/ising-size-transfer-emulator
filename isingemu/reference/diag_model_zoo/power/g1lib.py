"""Power analysis library for an independent recalibration of the held-out model zoo (design analysis, not a result).
Generative model per zoo/set:  latent l_j = (S2*_j, E128*_j) = X_j b + u_j,  u_j ~ N(0, T)   (X_j: intercept, S1, group dummy)
one calibration c:  (S2_jc, E_jc) = l_j + eps_jc,  eps_jc ~ N(0, N_j),  N_j = D Sig_j D (+ corr scaling) + diag(tau^2)
Sig_j = within-model covariance of the calibration replicates (01_replicates.py), D = diag(lamS, lamE), tau = chain sd.
S1 is treated as noise-free and fixed.
Simulator variants (params): V1_naive latent := observed values (V1d_double: calibration 0 simulated too); V2_mom moment
fit with the replicate noise; V3_mom_lam noise rescaled by the measured recalibration factors (lambda_a3c.json), V3c with
corr scaling 0.865, V3n_null with zero latent S2-E128 covariance; V4_bayes grid posterior with noise-scale draws,
V4f_bayes_lam1 with unit noise scale. Decision rules of rules(): RULE_DESC.
Zoo keys: 'a3' = primary zoo, 'a3b' = held-out zoo, 'a3c' = recalibration study; 'g1' in file names = this power analysis."""
import os, json
import numpy as np
from scipy.stats import rankdata
import isingemu

isingemu.use('diag_model_zoo')


def outdir():
    """Output folder of the power scripts ($ISEMU_WORK/diag_model_zoo/power), created on first use."""
    p = isingemu.work_path('diag_model_zoo/power'); p.mkdir(parents=True, exist_ok=True)
    return p


def inp(name):
    """An input produced by an earlier power script: the working copy if present, else the released file."""
    p = isingemu.work_path('diag_model_zoo/power') / name
    return p if p.exists() else isingemu.data_path('diag_model_zoo/power') / name


def load_zoo(zoo):
    import csv
    rows = list(csv.DictReader(open(inp(f'data_{zoo}.csv')))); rep = np.load(inp(f'rep_{zoo}.npz'))
    z = {k: (np.array([r[k] for r in rows]) if k in ('id', 'group', 'variant') else np.array([float(r[k]) for r in rows])) for k in rows[0]}
    assert list(rep['ids']) == list(z['id'])
    z['Sig'] = np.stack([np.cov(rep['Sb'][j], rep['Eb'][j]) for j in range(len(rows))])   # order (S2, E)
    return z

def subset(z, mask):
    return {k: v[mask] for k, v in z.items()}

def ncov(z, lamS=1., lamE=1., cs=1.):
    """per-model noise covariance of one calibration (calibration part rescaled, chain part added). lam, cs scalars or (K,)"""
    lamS, lamE, cs = (np.asarray(x, float)[..., None] for x in (lamS, lamE, cs)); S = z['Sig']
    N = np.empty(lamS.shape[:-1] + S.shape)
    N[..., 0, 0] = lamS ** 2 * S[:, 0, 0] + z['tauS_chain'] ** 2; N[..., 1, 1] = lamE ** 2 * S[:, 1, 1] + z['tauE_chain'] ** 2
    N[..., 0, 1] = N[..., 1, 0] = lamS * lamE * cs * S[:, 0, 1]
    return N

def design(z):
    """X (n, q): intercept, centred/scaled S1 (zero for interventions), intervention dummy if present"""
    itv = z['group'] == 'intervention'; s1 = z['S1'].copy(); ref = ~itv if (~itv).any() else itv
    x = np.where(itv, 0., (s1 - s1[ref].mean()) / s1[ref].std(ddof=1)) if (~itv).any() else (s1 - s1.mean()) / s1.std(ddof=1)
    cols = [np.ones(len(s1)), x] + ([itv.astype(float)] if itv.any() and (~itv).any() else [])
    return np.stack(cols, 1)

def psd(T, floor=0.):
    w, v = np.linalg.eigh(T); return (v * np.clip(w, floor, None)[..., None, :]) @ np.swapaxes(v, -1, -2)

def msqrt(C):
    w, v = np.linalg.eigh(C); return v * np.sqrt(np.clip(w, 0, None))[..., None, :]

def fit_mom(a, X, N):
    """OLS mean, T = Cov(resid) - mean N, projected to PSD. a (n,2), X (n,q), N (n,2,2)"""
    b = np.linalg.lstsq(X, a, rcond=None)[0]; r = a - X @ b; Sres = r.T @ r / (len(a) - X.shape[1])
    Traw = Sres - N.mean(0); return b, psd(Traw), Traw, Sres

def grid_posterior(a, X, N, ng=21, nr=20, smax=2.0):
    """flat prior on mean coefs (integrated out), uniform prior on (sd_s, sd_e, r) grid. Returns grid T (G,2,2) and weights."""
    n, q = X.shape; r0 = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]; sc = r0.std(0, ddof=q)
    gs = np.linspace(0, smax, ng) * sc[0]; ge = np.linspace(0, smax, ng) * sc[1]; gr = np.linspace(-.95, .95, nr)
    A, B, R = np.meshgrid(gs, ge, gr, indexing='ij'); A, B, R = A.ravel(), B.ravel(), R.ravel()
    T = np.zeros((len(A), 2, 2)); T[:, 0, 0] = A ** 2; T[:, 1, 1] = B ** 2; T[:, 0, 1] = T[:, 1, 0] = R * A * B
    Vj = T[:, None] + N[None]; det = Vj[..., 0, 0] * Vj[..., 1, 1] - Vj[..., 0, 1] ** 2
    Vi = np.empty_like(Vj); Vi[..., 0, 0] = Vj[..., 1, 1] / det; Vi[..., 1, 1] = Vj[..., 0, 0] / det; Vi[..., 0, 1] = Vi[..., 1, 0] = -Vj[..., 0, 1] / det
    # mean params beta (q,2) -> vec; X_j kron identity(2)
    XtVX = np.einsum('jp,gjab,jr->gparb', X, Vi, X).reshape(len(A), 2 * q, 2 * q); XtVy = np.einsum('jp,gjab,jb->gpa', X, Vi, a).reshape(len(A), 2 * q)
    bh = np.linalg.solve(XtVX, XtVy[..., None])[..., 0]; res = a[None] - np.einsum('jp,gpa->gja', X, bh.reshape(len(A), q, 2))
    ll = -.5 * np.log(det).sum(1) - .5 * np.linalg.slogdet(XtVX)[1] - .5 * np.einsum('gja,gjab,gjb->g', res, Vi, res)
    w = np.exp(ll - ll.max()); w /= w.sum()
    return dict(T=T, w=w, bh=bh.reshape(len(A), q, 2), bcov=np.linalg.inv(XtVX), sd_s=A, sd_e=B, r=R)

def draw_params_bayes(a, X, Nk, per, rng):
    """Nk (K,n,2,2): one noise-scale draw each; per draws of (b,T) per K. returns b (K*per,q,2), T (K*per,2,2), N (K*per,n,2,2)"""
    bs, Ts, Ns = [], [], []
    for N in Nk:
        g = grid_posterior(a, X, N); ix = rng.choice(len(g['w']), per, p=g['w']); q = X.shape[1]
        L = np.linalg.cholesky(g['bcov'][ix]); b = g['bh'][ix].reshape(per, 2 * q) + np.einsum('gab,gb->ga', L, rng.normal(size=(per, 2 * q)))
        bs.append(b.reshape(per, q, 2)); Ts.append(g['T'][ix]); Ns.append(np.broadcast_to(N, (per,) + N.shape))
    return np.concatenate(bs), np.concatenate(Ts), np.concatenate(Ns)

def gen(a, X, b, T, N, K, rng, mode='cond', n_new=0, Xnew=None, Nnew=None, latent_obs=False):
    """Simulate K calibrations. b (M,q,2), T (M,2,2), N (M,n,2,2).  mode 'cond': calibration 0 = observed a, latent ~ posterior;
    'uncond': latent ~ population, calibration 0 simulated too. latent_obs: naive plug-in (latent := observed).
    n_new extra models drawn from the population (appended), with Xnew (n_new,q), Nnew (M,n_new,2,2).
    Returns S, E of shape (M, K, n+n_new)."""
    M, n = N.shape[0], N.shape[1]; mu = np.einsum('jp,mpa->mja', X, b)
    if latent_obs: lat = np.broadcast_to(a, (M, n, 2)).copy()
    elif mode == 'cond':
        G = T[:, None] @ np.linalg.inv(T[:, None] + N); m = mu + np.einsum('mjab,mjb->mja', G, a[None] - mu); C = T[:, None] - G @ T[:, None]
        lat = m + np.einsum('mjab,mjb->mja', msqrt((C + np.swapaxes(C, -1, -2)) / 2), rng.normal(size=(M, n, 2)))
    else: lat = mu + np.einsum('mab,mjb->mja', msqrt(T), rng.normal(size=(M, n, 2)))
    obs = lat[:, None] + np.einsum('mjab,mkjb->mkja', np.linalg.cholesky(N), rng.normal(size=(M, K, n, 2)))
    if mode == 'cond': obs[:, 0] = a
    if n_new:
        latn = np.einsum('jp,mpa->mja', Xnew, b) + np.einsum('mab,mjb->mja', msqrt(T), rng.normal(size=(M, n_new, 2)))
        obsn = latn[:, None] + np.einsum('mjab,mkjb->mkja', np.linalg.cholesky(Nnew), rng.normal(size=(M, K, n_new, 2)))
        obs = np.concatenate([obs, obsn], 2)
    return obs[..., 0], obs[..., 1]

def rk(x): return rankdata(x, axis=-1)
def pcorr(x, y):
    x = x - x.mean(-1, keepdims=True); y = y - y.mean(-1, keepdims=True)
    d = np.sqrt((x * x).sum(-1) * (y * y).sum(-1)); return (x * y).sum(-1) / np.where(d > 0, d, np.nan)
def sp(x, y): return pcorr(rk(x), rk(y))

PAIRS = {'one': [(1, (0,))], 'sym2': [(1, (0,)), (0, (1,))], 'split3': [(2, (0, 1))],
         'sym3': [(0, (1, 2)), (1, (0, 2)), (2, (0, 1))], 'sym4': [(i, tuple(j for j in range(4) if j != i)) for i in range(4)],
         'same': [(0, (0,))]}

def stat(S, E, S1, pairs):
    """mean over pairs of rho(S2_i, mean E_js) and rho(S1, mean E_js). S,E (..., K, n); S1 (..., n)"""
    rs, r1 = 0., 0.
    for i, js in pairs:
        Eb = rk(E[..., list(js), :].mean(-2)); rs = rs + pcorr(rk(S[..., i, :]), Eb); r1 = r1 + pcorr(rk(S1), Eb)
    return rs / len(pairs), r1 / len(pairs)

def evaluate(S, E, S1, pairs, tauS, tauE, rng, NB=300, NP=300, chunk=100, keep=False):
    """Per simulated dataset: point stats, model(+chain-jitter) bootstrap quantiles, permutation p-values.
    S, E (M,K,n); S1 (n,) or (M,n); tau (n,) chain sd used as bootstrap jitter (as in the recalibration study: models resampled, chains re-drawn)."""
    M, K, n = S.shape; S1 = np.broadcast_to(S1, (M, n)); o = {k: np.empty(M) for k in ('rho', 'rho1', 'd', 'd_lo025', 'd_lo10', 'd_lo05', 'rho_lo025', 'p_swap', 'p_rho')}
    bd, pd_ = [], []
    for c0 in range(0, M, chunk):
        sl = slice(c0, min(M, c0 + chunk)); s, e, s1 = S[sl], E[sl], S1[sl]; c = len(s)
        o['rho'][sl], o['rho1'][sl] = stat(s, e, s1, pairs); o['d'][sl] = o['rho'][sl] - o['rho1'][sl]
        ix = rng.integers(0, n, (c, NB, n))
        sj = s[:, None] + tauS * rng.normal(size=(c, NB, K, n)); ej = e[:, None] + tauE * rng.normal(size=(c, NB, K, n))
        ixk = np.broadcast_to(ix[:, :, None, :], (c, NB, K, n))
        sj = np.take_along_axis(sj, ixk, -1); ej = np.take_along_axis(ej, ixk, -1); s1j = np.take_along_axis(np.broadcast_to(s1[:, None], (c, NB, n)), ix, -1)
        rb, r1b = stat(sj, ej, s1j, pairs); db = rb - r1b
        o['d_lo025'][sl], o['d_lo05'][sl], o['d_lo10'][sl] = np.nanquantile(db, [.025, .05, .10], axis=1); o['rho_lo025'][sl] = np.nanquantile(rb, .025, axis=1)
        # permutation tests on ranks (within the set)
        mask = rng.random((NP, n)) < .5; perm = np.argsort(rng.random((NP, n)), -1); dper = 0.; rper = 0.; r1s = rk(s1)
        for i, js in pairs:
            re = rk(e[:, list(js), :].mean(1)); rs = rk(s[:, i, :])
            m1 = np.where(mask[None], r1s[:, None], rs[:, None]); m2 = np.where(mask[None], rs[:, None], r1s[:, None])
            dper = dper + pcorr(m1, re[:, None]) - pcorr(m2, re[:, None]); rper = rper + pcorr(rs[:, None], re[:, perm])
        dper /= len(pairs); rper /= len(pairs)
        o['p_swap'][sl] = (1 + (dper >= o['d'][sl, None] - 1e-12).sum(1)) / (NP + 1); o['p_rho'][sl] = (1 + (rper >= o['rho'][sl, None] - 1e-12).sum(1)) / (NP + 1)
        if keep: bd.append(db); pd_.append(dper)
    if keep: o['boot_d'] = np.concatenate(bd); o['perm_d'] = np.concatenate(pd_)
    return o

def rules(o):
    return {'R1': np.mean(o['d_lo025'] > 0), 'R2': np.mean(o['d_lo10'] > 0), 'R3': np.mean((o['rho'] >= .5) & (o['rho_lo025'] >= .25)),
            'R4': np.mean(o['p_swap'] <= .05), 'R5': np.mean(o['p_rho'] <= .05)}
RULE_DESC = {'R1': 'bootstrap 95% CI lower bound of d_rho > 0 (recalibration rule 2 style)', 'R2': 'bootstrap one-sided 90% lower bound of d_rho > 0',
             'R3': 'rho_cross >= 0.5 and bootstrap 2.5% bound >= 0.25 (recalibration rule 1 ROBUST style; not a test against S1)',
             'R4': 'paired-swap permutation test of d_rho, one-sided p <= 0.05', 'R5': 'permutation test of rho_cross > 0, one-sided p <= 0.05 (reference; not against S1)'}

def lam_draws(K, rng, uncertain=True):
    L = json.load(open(inp('lambda_a3c.json')))
    if not uncertain: return np.full(K, L['lamS']), np.full(K, L['lamE']), np.ones(K)
    f = lambda v: np.sqrt(v * 38 / rng.chisquare(38, K))
    return f(L['lamS2']), f(L['lamE2']), rng.uniform(.865, 1., K)

def params(variant, a, X, z, rng, M):
    """returns b (M,q,2), T (M,2,2), N (M,n,2,2), gen kwargs"""
    L = json.load(open(inp('lambda_a3c.json'))); q = X.shape[1]; rep = lambda arr: np.broadcast_to(arr, (M,) + arr.shape).copy()
    if variant in ('V1_naive', 'V1d_double'):
        N = ncov(z); return rep(np.zeros((q, 2))), rep(np.zeros((2, 2))), rep(N), dict(latent_obs=True)
    if variant == 'V2_mom':
        N = ncov(z); b, T, _, _ = fit_mom(a, X, N); return rep(b), rep(T), rep(N), {}
    if variant in ('V3_mom_lam', 'V3c_mom_lam_corr', 'V3n_null'):
        N = ncov(z, L['lamS'], L['lamE'], .865 if variant == 'V3c_mom_lam_corr' else 1.); b, T, _, _ = fit_mom(a, X, N)
        if variant == 'V3n_null': T = np.diag(np.diag(T))
        return rep(b), rep(T), rep(N), {}
    if variant in ('V4_bayes', 'V4f_bayes_lam1'):
        K = 25; per = M // K; assert per * K == M
        Nk = ncov(z, *lam_draws(K, rng)) if variant == 'V4_bayes' else ncov(z, np.ones(K), np.ones(K), np.ones(K))
        b, T, N = draw_params_bayes(a, X, Nk, per, rng); return b, T, N, {}
    raise ValueError(variant)
