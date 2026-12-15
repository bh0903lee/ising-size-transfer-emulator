"""R1: rollout-level training signal (training-objective axis).  Version 2 (after review M2/F04, M3/F01, F05).

Loss  R(theta) = mean_{L in sizes} mean_{T} mean_j w_j * ((G_j(mu_{L,T}(theta)) - g_j(L,T)) / s_j)^2
mu = stationary expectation of the coarse observable vector f (fcore.Obs) under the emulator itself at size L, temperature T;
G = (U4, log<m2>, coarse bond correlation e, log S(k1), log S(k11), rho(4), rho(16)); g = microscopic reference statistics
of the TRAINING pool (L = 8, 16 only; L24 is validation, see train.validate). rho(d) at fixed lags penalises 'same
stationary law, wrong clock' (doc 77 §2) for the lags used; it does not pin the whole transition law or long tau (F09).

Gradient estimator (v2)
-----------------------
grad R = mean_{L,T} sum_j (2 w_j / s_j^2) (G_j - g_j) * sum_k dG_j/dmu_k * grad mu_k.
Three factors are estimated from three DISJOINT groups of persistent chains (chain index c mod 3, inside every temperature):
  residual r_j = G_j - g_j        from group a, delete-one-chain JACKKNIFE (bias O(1/n^2) instead of O(1/n));
  Jacobian dG_j/dmu_k             from group b (plug-in; its O(1/n) bias multiplies r, i.e. O(r/n), vanishing at the target);
  grad mu_k (score function)      from group c, truncated likelihood-ratio estimator over a credit window K:
      grad mu ~ E[(f(y_u) - b) * sum_{s=u-K}^{u-1} grad log p(y_{s+1} | y_s..)], baseline b = mean of the other two groups.
Every group plays the score role once and the other two groups are used in both (a, b) orders, so all chains are used.
Because the three factors are independent, the product is unbiased up to (i) the jackknife's O(1/n^2) residual bias,
(ii) the O(r/n) Jacobian term, (iii) truncation of correlations longer than K steps (direction and size not fixed in general),
(iv) non-stationarity of the persistent pool after a parameter update. Version 1 used one half for both r and the Jacobian:
their covariance gives an O(1/n) bias that does NOT vanish at the target (verifier V2: z^2 ~ 10 near the target at C = 128).
Diagnostics: R_plugin (biased upward by noise ~ Var/s^2) and R_unbiased = mean over ordered group pairs of r_a * r_b
(jackknifed, independent groups -> unbiased up to O(1/n^2)).

Why a score-function estimator (and not Gumbel/straight-through or relaxed unrolls): log p of a sampled transition is exact
for the staged model (teacher forcing), it can be recomputed after the rollout from stored integer frames in memory-bounded
micro-batches, and it is unbiased for the stationary gradient up to the credit window; relaxed estimators are biased for
5-class states and the bias compounds over the hundreds of steps of the stationary law near Tc.

Memory (M3/F01): log p backward keeps the activations of all ar stages x 2 (Z2) forward passes. Micro-batches are chosen
from a MEASURED bytes-per-site of the actual network (`MemPlan`, probe on a small batch) and a budget `mem_gb`; a single
transition is split over chains when needed, so the cap is a hard bound up to the probe's accuracy.
"""
import math
import numpy as np
import torch

from fcore import Obs, stats_from_moments, stat_names, from_code, to_code, gen, assert_contract

NGROUP = 3


class NonFiniteError(FloatingPointError):
    pass


def check_finite(x, what):
    if not bool(torch.isfinite(x).all()):
        raise NonFiniteError(f'non-finite values in {what}')


def truncated_credit(r, K, first):
    """r: [N, ...] (reward for frame u = 1..N stored at index u-1), K credit window, first = first frame index that is rewarded.
    Returns c [N, ...]: c[s] = sum_{u = s+1}^{min(s+K, N)} r_u * [u >= first], the credit of transition s (frame s -> s+1)."""
    N = r.shape[0]
    u = torch.arange(1, N + 1, device=r.device).view(-1, *([1] * (r.dim() - 1)))
    rm = torch.where(u >= first, r, torch.zeros_like(r))
    cs = torch.cat([torch.zeros_like(rm[:1]), torch.cumsum(rm, 0)])        # cs[j] = sum_{u<=j}
    s = torch.arange(N, device=r.device)
    hi = torch.clamp(s + K, max=N)
    return cs[hi] - cs[s]


@torch.no_grad()
def rollout_frames(net, ys0, T, nsteps, g):
    """Run the emulator nsteps from history ys0 [B,hist,l,l] (newest first). Returns int8 codes X [hist+nsteps, B, l, l] in
    chronological order (X[hist-1] = frame 0) and the final history."""
    hist = ys0.shape[1]
    X = [to_code(ys0[:, h]) for h in range(hist - 1, -1, -1)]
    ys = ys0
    for _ in range(nsteps):
        yn = net.step(ys, T, g)
        ys = torch.cat([yn[:, None], ys[:, :-1]], 1)
        X.append(to_code(yn))
    return torch.stack(X), ys


def history_at(X, s, hist, device, idx=None):
    """Inputs of transition s (producing frame s+1): frames s, s-1, .., s-hist+1 newest first (chains idx or all)."""
    i0 = hist - 1 + s
    sel = (lambda a: a) if idx is None else (lambda a: a[idx])
    return torch.stack([from_code(sel(X[i0 - h]), device) for h in range(hist)], 1)


class MemPlan:
    """Bytes per site-evaluation of logp-with-backward for one network, measured on a probe batch (CUDA peak), and the
    resulting micro-batch size for a memory budget. On CPU a conservative analytic estimate is used."""

    def __init__(s, net, mem_gb, l=8, probe_B=8):
        s.mem_bytes = float(mem_gb) * 2 ** 30
        dev = next(net.parameters()).device
        if dev.type == 'cuda':
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            ys = torch.zeros(probe_B, net.hist, l, l, device=dev)
            y = torch.zeros(probe_B, l, l, device=dev)
            T = torch.full((probe_B,), 2.3, device=dev)
            lp = net.logp(ys, T, y).sum()
            lp.backward()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - base
            for p in net.parameters():
                p.grad = None
            s.bytes_per_site = 1.5 * peak / (probe_B * l * l)       # 1.5x safety for allocator / workspace
        else:
            nconv = len([m for m in net.net if isinstance(m, torch.nn.Conv2d)])
            s.bytes_per_site = 1.5 * 4 * net.hidden * 2 * nconv * 2 * max(net.ar, 1)
        s.sites = max(1, int(s.mem_bytes // s.bytes_per_site))


def surrogate_backward(net, X, T, weights, steps, plan, scale):
    """Accumulate grad of scale * sum_{s in steps} sum_b weights[s, b] * log p(frame s+1 | history s) into net's .grad.
    Recomputes log p with teacher forcing in micro-batches of at most plan.sites site-evaluations (transitions are grouped;
    a single transition is split over chains if it alone exceeds the budget). Returns the surrogate value."""
    hist = net.hist
    dev = T.device
    B, l = X.shape[1], X.shape[-1]
    sites_per_tr = B * l * l
    steps = list(steps)
    total = 0.
    if sites_per_tr <= plan.sites:
        per = max(1, plan.sites // sites_per_tr)
        for i in range(0, len(steps), per):
            ss = steps[i:i + per]
            ys = torch.cat([history_at(X, s, hist, dev) for s in ss])
            y = torch.cat([from_code(X[hist + s], dev) for s in ss])
            w = torch.cat([weights[s] for s in ss])
            val = scale * (net.logp(ys, T.repeat(len(ss)), y) * w).sum()
            val.backward()
            total += float(val.detach())
    else:
        cb = max(1, plan.sites // (l * l))
        for s in steps:
            for c0 in range(0, B, cb):
                idx = torch.arange(c0, min(c0 + cb, B), device=dev)
                ys = history_at(X, s, hist, dev, idx)
                y = from_code(X[hist + s][idx], dev)
                val = scale * (net.logp(ys, T[idx], y) * weights[s][idx]).sum()
                val.backward()
                total += float(val.detach())
    return total


def group_index(C, device):
    return torch.arange(C, device=device) % NGROUP


def jackknife_residual(x, obs, ref):
    """x: [nT, n, F] per-chain window means of one group; ref [nT, G]. Returns jackknifed r = G - g [nT, G]."""
    from fcore import jackknife_stats
    return jackknife_stats(x, obs) - ref


def jacobian(mu, obs):
    """dG/dmu at mu [nT, F] -> [nT, G, F] (rows of different T are independent)."""
    mu = mu.detach().double().requires_grad_(True)
    G = stats_from_moments(mu, obs)
    rows = []
    for j in range(G.shape[-1]):
        gj, = torch.autograd.grad(G[:, j].sum(), mu, retain_graph=True)
        rows.append(gj)
    return torch.stack(rows, 1).float()


class R1Objective:
    """Reference statistics, persistent emulator chains and the v2 estimator for the TRAINING sizes."""

    def __init__(s, net, refs, cfg, job, device, role='train', sizes=None):
        """refs: {L: dict (fcore.load_ref)}; cfg: the 'r1' config block. role 'train' (sizes = cfg['sizes']) or 'val'."""
        s.cfg, s.dev = cfg, device
        s.obs = Obs(tuple(int(d) for d in cfg['lags']))
        s.gnames = stat_names(s.obs)
        key = lambda n: 'rho' if n.startswith('rho') else n
        s.weights = torch.tensor([float(cfg['stat_weights'].get(key(n), 1.0)) for n in s.gnames], device=device)
        s.scales = torch.tensor([float(cfg['stat_scales'][key(n)]) for n in s.gnames], device=device)
        s.sizes = [int(L) for L in (sizes if sizes is not None else cfg['sizes'])]
        for L in s.sizes:
            assert_contract(L, role)
        s.temps = np.asarray(cfg['temps'], dtype=np.float64)
        s.C = int(cfg['chains'])
        if s.C < 3 * 8:
            raise ValueError('need >= 8 chains per group')
        s.pool, s.T, s.g, s.ref = {}, {}, {}, {}
        s.plan = MemPlan(net, float(cfg.get('mem_gb', 4.0)))
        for L in s.sizes:
            r = refs[L]
            if list(r['fnames']) != s.obs.fnames:
                raise ValueError('reference observables differ from R1 observables')
            idx = [int(np.argmin(np.abs(r['temps'] - t))) for t in s.temps]
            if not np.allclose(r['temps'][idx], s.temps):
                raise ValueError(f'reference at L={L} lacks some R1 temperatures')
            s.ref[L] = torch.as_tensor(np.asarray(r['stats'])[idx], dtype=torch.float32, device=device)
            check_finite(s.ref[L], f'reference stats L{L}')
            s.T[L] = torch.as_tensor(np.repeat(s.temps, s.C), dtype=torch.float32, device=device)
            s.g[L] = gen('r1pool', job, L, device=device)
            l = L // 2
            y = (torch.randint(0, 5, (len(s.T[L]), l, l), device=device, generator=s.g[L]).float() - 2) / 2
            k = torch.arange(len(s.T[L]), device=device) % 3   # same initial-state mix as p2 (1/3 +1, 1/3 -1, 1/3 random)
            y[k == 0] = 1.
            y[k == 1] = -1.
            s.pool[L] = y[:, None].repeat(1, net.hist, 1, 1)
        s.burned = False

    def burn(s, net):
        for L in s.sizes:
            _, s.pool[L] = rollout_frames(net, s.pool[L], s.T[L], int(s.cfg['burn'][str(L)]), s.g[L])
        s.burned = True

    def loss_terms(s, G, L):
        return s.weights * ((G - s.ref[L]) / s.scales) ** 2                    # [nT, G]

    def loss_of(s, Ef, L):
        """plug-in R contribution of size L from expectations Ef [nT, F]"""
        return s.loss_terms(stats_from_moments(Ef, s.obs), L).mean()

    def _window_means(s, f, W, nT):
        """f [W, B, F] rewarded frames -> per-chain window means [nT, C, F]"""
        return f.mean(0).view(nT, s.C, -1)

    def diagnostics(s, xbar, L):
        """xbar [nT, C, F] per-chain means. Returns R_plugin, R_unbiased and per-stat residuals (jackknife, all chains)."""
        grp = group_index(s.C, s.dev)
        r = [jackknife_residual(xbar[:, grp == a].double(), s.obs, s.ref[L].double()) for a in range(NGROUP)]
        wsc = (s.weights / s.scales ** 2).double()
        pairs = [(a, b) for a in range(NGROUP) for b in range(NGROUP) if a != b]
        Ru = float(torch.stack([(wsc * r[a] * r[b]).mean() for a, b in pairs]).mean())
        Rp = float(s.loss_of(xbar.mean(1), L))
        rall = jackknife_residual(xbar.double(), s.obs, s.ref[L].double())
        return dict(R_plugin=Rp, R_unbiased=Ru, resid_over_scale=(rall / s.scales.double()).cpu().numpy().tolist(),
                    G=(rall + s.ref[L].double()).cpu().numpy().tolist())

    def step(s, net, lam):
        """One R1 gradient estimate: rolls every size's persistent chains K+W steps, then accumulates lam * dR/dtheta (v2
        estimate) into net.grad. Returns diagnostics (R_plugin, R_unbiased per size; their means)."""
        if not s.burned:
            s.burn(net)
        diag = {}
        nT, C = len(s.temps), s.C
        grp = group_index(C, s.dev)
        wsc = 2 * s.weights / s.scales ** 2 / (nT * len(s.gnames) * len(s.sizes))   # dR/dG per (T, j) / r
        for L in s.sizes:
            K, W = int(s.cfg['K'][str(L)]), int(s.cfg['W'])
            if max(s.obs.lags) > K:
                raise ValueError('lag larger than credit window K')
            N = K + W
            X, s.pool[L] = rollout_frames(net, s.pool[L], s.T[L], N, s.g[L])
            frames = from_code(X[net.hist - 1:], s.dev)                 # frames 0..N
            f = s.obs.series(frames)[1:]                                # rewards of frames 1..N  [N, B, F]
            valid = s.obs.lag_valid(N + 1, s.dev)[1:]                   # explicit lag mask (frame index >= d)
            fw = f[K:]
            check_finite(fw, f'rewarded observables L{L}')
            xbar = s._window_means(fw, W, nT)                            # [nT, C, F]
            mu = torch.stack([xbar[:, grp == a].mean(1) for a in range(NGROUP)])          # [3, nT, F]
            r = torch.stack([jackknife_residual(xbar[:, grp == a].double(), s.obs, s.ref[L].double()).float()
                             for a in range(NGROUP)])                                      # [3, nT, G]
            J = torch.stack([jacobian(mu[a], s.obs) for a in range(NGROUP)])               # [3, nT, G, F]
            check_finite(r, 'residuals')
            check_finite(J, 'Jacobian')
            a_h, b_h = [], []
            for h in range(NGROUP):
                o = [a for a in range(NGROUP) if a != h]
                aa = 0.5 * sum(torch.einsum('tg,tgf->tf', wsc * r[p], J[q]) for p, q in ((o[0], o[1]), (o[1], o[0])))
                a_h.append(aa)                                          # [nT, F]  outer factor for score group h
                b_h.append(0.5 * (mu[o[0]] + mu[o[1]]))                 # baseline from the other groups
            with torch.no_grad():
                a_c = torch.stack(a_h)[grp].permute(1, 0, 2)            # [nT, C, F]
                b_c = torch.stack(b_h)[grp].permute(1, 0, 2)
                cen = torch.where(valid[:, None, None, :], f.view(N, nT, C, -1) - b_c, torch.zeros_like(f.view(N, nT, C, -1)))
                rew = (cen * a_c).sum(-1)                               # projected centred reward [N, nT, C]
                cred = truncated_credit(rew, K, K + 1).reshape(N, nT * C)
                check_finite(cred, 'credit')
                d = s.diagnostics(xbar, L)
                diag[f'R_plugin_L{L}'] = d['R_plugin']
                diag[f'R_unbiased_L{L}'] = d['R_unbiased']
                diag[f'resid_L{L}'] = d['resid_over_scale']
            n_h = torch.stack([(grp == h).sum() for h in range(NGROUP)]).float()
            scale_c = (1.0 / (NGROUP * n_h[grp] * W)).repeat(nT)        # per-chain normalisation [B]
            surrogate_backward(net, X, s.T[L], cred * scale_c[None], range(1, N), s.plan, lam)
        for p in net.parameters():
            if p.grad is not None:
                check_finite(p.grad, 'R1 gradient')
        diag['R_plugin'] = float(np.mean([diag[f'R_plugin_L{L}'] for L in s.sizes]))
        diag['R_unbiased'] = float(np.mean([diag[f'R_unbiased_L{L}'] for L in s.sizes]))
        diag['R'] = diag['R_unbiased']
        return diag

    @torch.no_grad()
    def measure(s, net, windows, batches=5):
        """No-gradient statistic: per size, per-chain means over `windows` consecutive windows of W frames (pool continues),
        R_unbiased and R_plugin from all windows, and the SE of R_unbiased from `batches` consecutive window batches."""
        if not s.burned:
            s.burn(net)
        out = {}
        nT, C = len(s.temps), s.C
        dmax = max(s.obs.lags)
        W = int(s.cfg['W'])
        for L in s.sizes:
            per = []
            for _ in range(int(windows)):
                X, s.pool[L] = rollout_frames(net, s.pool[L], s.T[L], W + dmax, s.g[L])
                f = s.obs.series(from_code(X[net.hist - 1:], s.dev))[1 + dmax:]
                check_finite(f, 'measure observables')
                per.append(f.mean(0).view(nT, C, -1))
            xb = torch.stack(per)                                       # [windows, nT, C, F]
            d = s.diagnostics(xb.mean(0), L)
            nb = max(1, min(batches, len(per)))
            bs = [s.diagnostics(xb[i::nb].mean(0), L)['R_unbiased'] for i in range(nb)]
            out[f'R_L{L}'] = d['R_unbiased']
            out[f'R_unbiased_L{L}'] = d['R_unbiased']
            out[f'R_unbiased_se_L{L}'] = float(np.std(bs, ddof=1) / math.sqrt(nb)) if nb > 1 else float('nan')
            out[f'R_plugin_L{L}'] = d['R_plugin']
            out[f'G_L{L}'] = d['G']
            out[f'resid_L{L}'] = d['resid_over_scale']
        out['R'] = float(np.mean([out[f'R_L{L}'] for L in s.sizes]))
        return out


def stationary_grad_estimate(net, ys0, T, f_fn, K, W, g, mem_gb=1.0, baseline=None):
    """Generic score-function estimate of d/dtheta E_pi[f] for a LINEAR statistic (unit tests): f_fn frames [n,B,l,l] -> [n,B]."""
    for p in net.parameters():
        p.grad = None
    N = K + W
    X, _ = rollout_frames(net, ys0, T, N, g)
    frames = from_code(X[net.hist - 1:], T.device)
    f = f_fn(frames)[1:]
    b = f[K:].mean() if baseline is None else baseline
    cred = truncated_credit(f - b, K, K + 1)
    B = ys0.shape[0]
    surrogate_backward(net, X, T, cred, range(1, N), MemPlan(net, mem_gb), 1.0 / (B * W))
    grad = torch.cat([p.grad.reshape(-1) for p in net.parameters()])
    return grad, float(f[K:].mean())
