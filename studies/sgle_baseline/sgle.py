"""N17 sGLE / model-A coarse field model (studies/sgle_baseline/PLAN.md section 4).  POST-HOC BASELINE.

Continuous field psi on the periodic (L/2)^2 coarse lattice. Reduced free energy (each bond once):
    F[psi] = sum_i [a2 psi^2/2 + a4 psi^4/4 + a6 psi^6/6 + a8 psi^8/8]
             + K1/2 sum_<ij> (psi_i - psi_j)^2 + K2/2 sum_<<ij>> (psi_i - psi_j)^2
    d psi_i = -G dF/dpsi_i dt + sqrt(2 G) dW_i            (t in blocks; 1 block = TAU = 2 sweeps)
a2, a4, K1, K2 and log G are cubic polynomials in u = 8 (1/T - 1/Tc_est); a6, a8 constants. With additive noise and
constant mobility exp(-F) is exactly stationary. The force is odd in psi (exact Z2 symmetry).

Integrators. 'mala' (production): four-colour (i%2, j%2) checkerboard Metropolis-adjusted Langevin; every colour is a set
of non-interacting sites even with the diagonal coupling, each site gets an Euler-Maruyama proposal at fixed neighbours
and a MALA accept/reject against its exact conditional, so exp(-F) is exactly stationary for any step h and the
dynamics converge to the SDE as h -> 0. 'em': plain simultaneous Euler-Maruyama (reference / synthetic data).
Time: the kernel works in unit-mobility Langevin time s; one block advances s by G_eff(T).

Parameters: dict th with tensors 'a2','a4','K1','K2','lG' (4 polynomial coefficients each, lowest order first) and
scalars 'a6','a8'; 'la4' instead of 'a4' means a4 = exp(cubic) (the fitted models use la4). meta = dict(Tc=centre). This module opens no file.
"""
import math
import os

import numpy as np
import torch

DEV = os.environ.get('H2H_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
POLY = ('a2', 'a4', 'K1', 'K2', 'lG')
SCAL = ('a6', 'a8')


def ufeat(T, Tc):
    return 8. * (1. / T - 1. / Tc)


def poly(c, u):
    """c [deg+1] lowest order first; u tensor -> sum c_j u^j (Horner)."""
    out = torch.zeros_like(u) + c[-1]
    for cj in reversed(c[:-1]):
        out = out * u + cj
    return out


def coeffs(th, T, Tc, dtype=None, shape=(-1, 1, 1)):
    """Per-chain coefficients as [B,1,1] tensors (dtype of the field). T [B] tensor (any device)."""
    Td = torch.as_tensor(T, dtype=torch.float64)
    u = ufeat(Td, Tc)
    dev = Td.device
    c = {k: poly(torch.as_tensor(th[k], dtype=torch.float64, device=dev), u) for k in POLY if k in th}
    if 'la4' in th:   # positive quartic, a4 = exp(cubic in u) (PLAN change log r1)
        c['a4'] = torch.exp(poly(torch.as_tensor(th['la4'], dtype=torch.float64, device=dev), u))
    c['G'] = torch.exp(c.pop('lG'))
    for k in SCAL:
        c[k] = torch.as_tensor(th[k], dtype=torch.float64, device=dev) + torch.zeros_like(u)
    return {k: v.to(dtype or torch.float32).reshape(shape) for k, v in c.items()}


def nn_sum(p):
    return torch.roll(p, 1, -2) + torch.roll(p, -1, -2) + torch.roll(p, 1, -1) + torch.roll(p, -1, -1)


def dg_sum(p):
    a, b = torch.roll(p, 1, -2), torch.roll(p, -1, -2)
    return torch.roll(a, 1, -1) + torch.roll(a, -1, -1) + torch.roll(b, 1, -1) + torch.roll(b, -1, -1)


def Vp(x, c):
    x2 = x * x
    return x * (c['a2'] + x2 * (c['a4'] + x2 * (c['a6'] + x2 * c['a8'])))


def Vpp(x, c):
    x2 = x * x
    return c['a2'] + x2 * (3 * c['a4'] + x2 * (5 * c['a6'] + x2 * 7 * c['a8']))


def Vppp(x, c):
    x2 = x * x
    return x * (6 * c['a4'] + x2 * (20 * c['a6'] + x2 * 42 * c['a8']))


def V(x, c):
    x2 = x * x
    return x2 * (c['a2'] / 2 + x2 * (c['a4'] / 4 + x2 * (c['a6'] / 6 + x2 * c['a8'] / 8)))


def force(p, c):
    """-dF/dpsi on the whole lattice (unit mobility)."""
    return -Vp(p, c) + c['K1'] * (nn_sum(p) - 4 * p) + c['K2'] * (dg_sum(p) - 4 * p)


def energy(p, c):
    """F per chain [B] (each bond once)."""
    g1 = (p - torch.roll(p, 1, -2)) ** 2 + (p - torch.roll(p, 1, -1)) ** 2
    q = torch.roll(p, 1, -2)
    g2 = (p - torch.roll(q, 1, -1)) ** 2 + (p - torch.roll(q, -1, -1)) ** 2
    return (V(p, c) + c['K1'] / 2 * g1 + c['K2'] / 2 * g2).sum((-2, -1))


_COLS = {}


def colours(l, device):
    """Four (i%2, j%2) colour masks [1, l, l]; l must be even."""
    if l % 2:
        raise ValueError('four-colour update needs an even coarse side')
    key = (l, str(device))
    if key not in _COLS:
        i, j = torch.meshgrid(torch.arange(l, device=device), torch.arange(l, device=device), indexing='ij')
        _COLS[key] = [((i % 2 == a) & (j % 2 == b))[None] for a in (0, 1) for b in (0, 1)]
    return _COLS[key]


def _loc(x, c, hn):
    """Local conditional energy and force at a site with neighbour field hn = K1 n1 + K2 n2."""
    kk = 2 * (c['K1'] + c['K2'])
    return V(x, c) + kk * x * x - hn * x, -Vp(x, c) - 2 * kk * x + hn


@torch.no_grad()
def metropolis_sweep(p, c, delta, cols, g):
    """One four-colour Metropolis sweep, exactly invariant for exp(-F). Returns (p, acceptance [B])."""
    acc = torch.zeros(p.shape[0], device=p.device)
    for m in cols:
        hn = c['K1'] * nn_sum(p) + c['K2'] * dg_sum(p)
        prop = p + delta * torch.randn(p.shape, device=p.device, generator=g)
        e0, _ = _loc(p, c, hn); e1, _ = _loc(prop, c, hn)
        u = torch.rand(p.shape, device=p.device, generator=g)
        ok = m & (torch.log(u) < -(e1 - e0))
        p = torch.where(ok, prop, p)
        acc += ok.float().sum((1, 2))
    return p, acc / (p.shape[1] * p.shape[2])


def _mala_colour(p, hn, xi, logu, m, c, h, sq):
    e0, f0 = _loc(p, c, hn)
    prop = p + h * f0 + sq * xi
    e1, f1 = _loc(prop, c, hn)
    la = -(e1 - e0) - ((p - prop - h * f1) ** 2 - (sq * xi) ** 2) / (4 * h)
    ok = m & (logu < la)
    return torch.where(ok, prop, p), ok


ACC = dict(n=0, acc=0.)


@torch.no_grad()
def mala(p, c, h, nsub, g):
    """nsub substeps of four-colour checkerboard MALA, Langevin step h (float or [B,1,1]). Random numbers per colour:
    normal then uniform, from g."""
    cols = colours(p.shape[-1], p.device)
    if not torch.is_tensor(h):
        h = torch.full((p.shape[0], 1, 1), float(h), device=p.device, dtype=p.dtype)
    sq = torch.sqrt(2 * h); per = p.numel() // 4
    for _ in range(nsub):
        for m in cols:
            hn = c['K1'] * nn_sum(p) + c['K2'] * dg_sum(p)
            xi = torch.randn(p.shape, device=p.device, generator=g, dtype=p.dtype)
            logu = torch.log(torch.rand(p.shape, device=p.device, generator=g, dtype=p.dtype))
            p, ok = _mala_colour(p, hn, xi, logu, m, c, h, sq)
            ACC['n'] += per; ACC['acc'] = ACC['acc'] + ok.sum()
    return p


@torch.no_grad()
def em(p, c, h, nsub, g):
    """Plain simultaneous Euler-Maruyama, unit mobility, step h."""
    if not torch.is_tensor(h):
        h = torch.full((p.shape[0], 1, 1), float(h), device=p.device, dtype=p.dtype)
    sq = torch.sqrt(2 * h)
    for _ in range(nsub):
        p = p + h * force(p, c) + sq * torch.randn(p.shape, device=p.device, generator=g, dtype=p.dtype)
    return p


INTEGRATORS = dict(mala=mala, em=em)


def curvature_bound(th, Tc, T_range, psi_max=1.5):
    """Upper bound of the local stiffness |V''| + 8(|K1| + |K2|) at |psi| <= psi_max over T_range."""
    worst = 0.
    for T in T_range:
        c = coeffs(th, torch.tensor([float(T)]), Tc, torch.float64, shape=(-1,))
        x = torch.linspace(0, psi_max, 201, dtype=torch.float64)
        vpp = Vpp(x, {k: v[0] for k, v in c.items()}).abs().max()
        worst = max(worst, float(vpp + 8 * (c['K1'].abs() + c['K2'].abs())[0]))
    return worst


def stable_hmax(th, Tc, T_range, h_cap=0.05):
    return min(h_cap, 0.5 / max(curvature_bound(th, Tc, T_range), 1e-9))


def h_of(th, Tc, Ts, scale=1., h_cap=0.05):
    """Temperature-dependent Langevin step (PLAN 5.5, change log r1): h(T) = scale * min(h_cap, 0.5 / curvature(T)),
    curvature = max_{|psi| <= 1.5} |V''| + 8 (|K1| + |K2|). Returns numpy array over Ts."""
    Ts = np.atleast_1d(np.asarray(Ts, float)); u, inv = np.unique(np.round(Ts, 9), return_inverse=True)
    hv = np.array([scale * stable_hmax(th, Tc, [t], h_cap) for t in u])
    return hv[inv]


def init_thirds(B, l, g, device=None):
    """Same start as h2hlib.rollout.kernel_init_eq: k%3==0 all +1, k%3==1 all -1, else random 5-valued."""
    device = device or DEV
    y = (torch.randint(0, 5, (B, l, l), device=device, generator=g).float() - 2) / 2
    k = torch.arange(B, device=device) % 3; y[k == 0] = 1.; y[k == 1] = -1.
    return y


def coarse_energy(y):
    """Same as h2hlib.sim.coarse_energy (local copy so that this module has no import side effects)."""
    return -(y * (torch.roll(y, 1, 1) + torch.roll(y, 1, 2))).mean((1, 2))


def init_columns(nT, C, l, g, device=None):
    """Static-sampler start (r3): chains temperature-major [nT * C]; the start type depends on the column c only:
    c % 3 == 0 all +1, 1 all -1, 2 random 5-valued. Replica exchange swaps configurations only within a column, so every
    column keeps one start stratum along the whole ladder (the strata check compares columns)."""
    device = device or DEV
    y = (torch.randint(0, 5, (nT * C, l, l), device=device, generator=g).float() - 2) / 2
    c = torch.arange(nT * C, device=device) % C % 3; y[c == 0] = 1.; y[c == 1] = -1.
    return y


@torch.no_grad()
def exchange(p, c, nT, C, parity, g):
    """One replica-exchange sweep along the (sorted) temperature ladder: for every column and every adjacent pair
    (i, i+1) with i % 2 == parity, swap the two configurations with probability
    min(1, exp(F_i(x_i) + F_{i+1}(x_{i+1}) - F_i(x_{i+1}) - F_{i+1}(x_i))). Exact for the product of exp(-F_i).
    Returns (p, accepted [n_pairs, C] bool)."""
    l = p.shape[-1]; pp = p.view(nT, C, l, l).double(); cc = {k: v.view(nT, C, 1, 1).double() for k, v in c.items()}
    lo = torch.arange(parity, nT - 1, 2, device=p.device); hi = lo + 1
    if len(lo) == 0:
        return p, None
    cl = {k: v[lo] for k, v in cc.items()}; ch = {k: v[hi] for k, v in cc.items()}
    d = energy(pp[hi], cl) + energy(pp[lo], ch) - energy(pp[lo], cl) - energy(pp[hi], ch)
    u = torch.rand(d.shape, device=p.device, generator=g, dtype=torch.float64)
    acc = torch.log(u) < -d
    q = p.view(nT, C, l, l).clone(); a = acc[:, :, None, None]
    q[lo] = torch.where(a, p.view(nT, C, l, l)[hi], p.view(nT, C, l, l)[lo]); q[hi] = torch.where(a, p.view(nT, C, l, l)[lo], p.view(nT, C, l, l)[hi])
    return q.view_as(p), acc


def strata_check(m2, z=4., abs_tol=.02):
    """Start-strata agreement (r3, B1): m2 [nT, C] per-chain time means, column stratum c % 3. At every temperature every
    pair of strata must agree within z * SE (SE from the chain spread) + abs_tol. Returns dict(ok, worst, per_T)."""
    m2 = np.asarray(m2); nT, C = m2.shape; st = np.arange(C) % 3; rows = []; worst = None
    for i in range(nT):
        g = [m2[i, st == s] for s in range(3) if (st == s).any()]
        mu = [float(x.mean()) for x in g]; se = [float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0. for x in g]
        bad = []
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                lim = z * np.hypot(se[a], se[b]) + abs_tol; d = abs(mu[a] - mu[b])
                if worst is None or d - lim > worst[0]:
                    worst = (d - lim, i, a, b, d, lim)
                if d > lim:
                    bad.append((a, b, d, lim))
        rows.append(dict(i=i, mean=mu, se=se, bad=bad))
    return dict(ok=not any(r['bad'] for r in rows), worst=None if worst is None else dict(excess=worst[0], T_index=worst[1], strata=[worst[2], worst[3]], diff=worst[4], limit=worst[5]),
                per_T=rows)


@torch.no_grad()
def static_sample(th, Tc, Ts, l, chains, n_eq, n_meas, g, adapt_every=25, return_state=False, device=None, exchange_every=1):
    """Exact sampling of exp(-F) at every temperature of Ts on an l x l lattice: four-colour Metropolis sweeps plus (r3)
    replica exchange along the temperature ladder after every `exchange_every` sweeps (alternating even / odd pairs;
    exchange_every = 0 switches it off - reference only). Chains are temperature-major in the order of Ts; the ladder is
    the sorted Ts. Columns start as +1 / -1 / random (init_columns). Proposal widths adapt to acceptance 0.45 during
    equilibration only. Returns per-chain time means (m2, m4, ec, q2, acc) as numpy [nT, chains] in the order of Ts, plus
    'strata' (strata_check of m2) and 'swap_acc' (mean acceptance per adjacent pair of the sorted ladder)."""
    device = device or DEV
    T_in = np.asarray(Ts, float); order = np.argsort(T_in, kind='stable'); inv = np.argsort(order)
    Ts = torch.as_tensor(T_in[order], dtype=torch.float64); nT = len(Ts); B = nT * chains
    T = Ts.repeat_interleave(chains); c = {k: v.to(device) for k, v in coeffs(th, T, Tc).items()}
    cols = colours(l, device); p = init_columns(nT, chains, l, g, device)
    delta = torch.full((B, 1, 1), .5, device=device); ar = torch.zeros(B, device=device)
    sw_n = torch.zeros(max(nT - 1, 1), device=device); sw_a = torch.zeros_like(sw_n); par = 0

    def xch(p, k):
        nonlocal par
        if exchange_every and nT > 1 and (k + 1) % exchange_every == 0:
            p, acc = exchange(p, c, nT, chains, par, g)
            if acc is not None:
                lo = torch.arange(par, nT - 1, 2, device=device); sw_n[lo] += acc.shape[1]; sw_a[lo] += acc.sum(1).float()
            par ^= 1
        return p
    for k in range(n_eq):
        p, a = metropolis_sweep(p, c, delta, cols, g); ar += a; p = xch(p, k)
        if (k + 1) % adapt_every == 0:
            delta = (delta * torch.exp(ar / adapt_every - .45)[:, None, None]).clamp(.02, 3.); ar.zero_()
    s = {k: torch.zeros(B, device=device, dtype=torch.float64) for k in ('m2', 'm4', 'ec', 'q2', 'acc')}
    for k in range(n_meas):
        p, a = metropolis_sweep(p, c, delta, cols, g); p = xch(p, n_eq + k)
        m = p.mean((1, 2)).double(); s['m2'] += m ** 2; s['m4'] += m ** 4; s['ec'] += coarse_energy(p).double()
        s['q2'] += (p * p).mean((1, 2)).double(); s['acc'] += a.double()
    if not torch.isfinite(p).all():
        raise FloatingPointError('non-finite field in static_sample')
    out = {k: (v / n_meas).view(nT, chains).cpu().numpy()[inv] for k, v in s.items()}
    out['strata'] = strata_check(out['m2']); out['swap_acc'] = (sw_a / sw_n.clamp(min=1)).cpu().numpy()
    if return_state:   # state in the order of Ts
        pv = p.view(nT, chains, l, l)[torch.as_tensor(inv, device=device)].reshape(B, l, l)
        return out, pv
    return out


def quantize(p):
    """Readout Q(psi): nearest of {-1, -.5, 0, .5, 1} (bin edges +-1/4, +-3/4); diagnostics only."""
    return (torch.round(p.clamp(-1, 1) * 2) / 2)


def run_chainwise(f, p, c, h, nvec, g):
    """Chain-wise substep counts (temperature groups within one block): chain b gets nvec[b] substeps of step h[b].
    Substep k updates only the chains with nvec > k (sub-batch; the colour updates of a chain do not depend on other
    chains). When every chain is active the call is f(p, c, h, 1, g), so with equal counts the result is bitwise the
    unsplit f(p, c, h, n, g) (same random-number consumption)."""
    nmax = int(nvec.max())
    for k in range(nmax):
        act = nvec > k
        if bool(act.all()):
            p = f(p, c, h, 1, g)
        else:
            idx = act.nonzero().reshape(-1)
            sub = f(p[idx].contiguous(), {q: v[idx] for q, v in c.items()}, h[idx], 1, g)
            p = p.clone(); p[idx] = sub
    return p


class SGLEKernel:
    """h2hlib kernel interface (hist = 1): step(ys [B,1,l,l], T [B], g) -> psi [B,l,l]. One call = one block = Langevin
    time G_eff(T) = exp(lG(u)), step h(T) = h_of(scale). split=True (default): chain-wise n_b = ceil(G_b / h(T_b)) substeps
    of step G_b / n_b (run_chainwise); split=False: one n = max_b ceil(G_b / h(T_b)) for the whole batch. With one
    temperature per block (the periodic drive) both are identical; they differ when a batch mixes temperatures
    (gate rollouts, tau runs), where split removes the cost of the coldest temperature setting n for all chains."""
    hist = 1

    def __init__(s, th, Tc, h_scale, integrator='mala', h_cap=0.05, split=True):
        s.th = {k: (list(map(float, v)) if k in POLY or k == 'la4' else float(v)) for k, v in th.items()}
        s.Tc = float(Tc); s.h_scale = float(h_scale); s.h_cap = float(h_cap); s.integrator = integrator; s.f = INTEGRATORS[integrator]
        s.split = bool(split); s.n_substeps = 0; s.n_chain_substeps = 0; s._cache = None

    def _coef(s, T):
        if s._cache is not None and s._cache[0].shape == T.shape and torch.equal(s._cache[0], T):
            return s._cache[1]
        c = {k: v.to(T.device) for k, v in coeffs(s.th, T.double().cpu(), s.Tc).items()}
        G = c['G'].reshape(-1); hT = torch.as_tensor(h_of(s.th, s.Tc, T.double().cpu().numpy(), s.h_scale, s.h_cap), dtype=G.dtype, device=G.device)
        nb = torch.ceil(G / hT - 1e-6).clamp(min=1).to(torch.int64)
        if not s.split:
            nb = torch.full_like(nb, int(nb.max()))
        s._cache = (T.clone(), (c, (G / nb)[:, None, None], nb))
        return s._cache[1]

    @torch.no_grad()
    def step(s, ys, T, g, clamp=None):
        if clamp is not None:
            raise NotImplementedError('clamped boundaries are not used')
        if T.dim() != 1:
            raise ValueError('SGLEKernel takes one temperature per chain ([B])')
        c, h, nb = s._coef(T)
        p = run_chainwise(s.f, ys[:, 0].contiguous(), c, h, nb, g)
        s.n_substeps += int(nb.max()); s.n_chain_substeps += int(nb.sum())
        if not torch.isfinite(p).all():
            raise FloatingPointError('sGLE field became non-finite')
        return p
