"""Stochastic time-dependent Ginzburg-Landau (model A) baseline for the coarse (2x2-block) field.  POST-HOC, EXPLORATORY.

MODEL. Continuous field phi_I on the coarse l x l periodic lattice (l = L/2, one coarse site = one 2x2 block, the same
lattice the emulator lives on). Reduced free energy (already divided by k_B T), r = Tc / T, Tc = known Tc of the source:
    beta F[phi] = sum_I [ A(T) phi_I^2 + b phi_I^4 ] - Kc(T) sum_<IJ> phi_I phi_J,
    A(T) = a0 + a1 (r - 1),   Kc(T) = K r      (every nearest-neighbour bond counted once)
i.e. a temperature-independent local (entropic) potential plus an exchange coupling proportional to 1/T, with one extra
linear-in-(r-1) on-site term. Static parameters theta_s = (a0, a1, b, K).
Dynamics (model A, non-conserved, Glauber's universality class: z ~ 2.17, Allen-Cahn coarsening R ~ t^(1/2)):
    d phi_I / ds = - d(beta F)/d phi_I + sqrt(2) xi_I(s)       (s = Langevin time, unit mobility)
One TAU = 2-sweep block advances the Langevin time by gamma(T) = gamma0 exp(g1 (r - 1)) (kinetic parameters
theta_k = (gamma0, g1); g1 = 0 is the constant-mobility variant). Integrator: n = ceil(gamma / h_max) equal substeps
per block of checkerboard Metropolis-adjusted Langevin (langevin()): exp(-beta F) is exactly stationary for any h, and
the dynamics converge to model A as h -> 0 (plain Euler-Maruyama has a static bias: 0.08 in log m^2 at h = 0.02 on
the contract L = 8 cells). Dynamic convergence in h is checked by fit.fit_kinetic.

OBSERVABLES (identical estimators to the driven-protocols scorer): m = coarse-lattice mean of phi, coarse energy
-mean_I phi_I (phi_{I+x} + phi_{I+y}) (h2hlib.sim.coarse_energy). The model can represent coarsening at any L: below Tc
domains of both signs grow by curvature-driven wall motion, so window-mean m^2 falls with L at fixed protocol time.

INFORMATION. Only contract frames (equilibrium + quench, L <= 24) and the known Tc of the source enter (see fit.py).
This module touches no file at all.
"""
import math
import os

import torch

from h2hlib.sim import DEV, coarse_energy

STATIC = ('a0', 'a1', 'b', 'K')
KINETIC = ('gamma0', 'g1')


def nn_sum(phi):
    """Sum of the 4 nearest neighbours on the periodic coarse lattice; phi [B, l, l]."""
    return torch.roll(phi, 1, 1) + torch.roll(phi, -1, 1) + torch.roll(phi, 1, 2) + torch.roll(phi, -1, 2)


def coeffs(th, T, Tc):
    """(A, b, Kc) per chain, broadcastable to [B, 1, 1]; T [B] tensor."""
    r = Tc / T
    A = th['a0'] + th['a1'] * (r - 1)
    return A[:, None, None], float(th['b']), (th['K'] * r)[:, None, None]


def energy(phi, th, T, Tc):
    """beta F per chain [B] (each bond once)."""
    A, b, Kc = coeffs(th, T, Tc)
    bonds = phi * (torch.roll(phi, 1, 1) + torch.roll(phi, 1, 2))
    return (A * phi ** 2 + b * phi ** 4 - Kc * bonds).sum((1, 2))


def force(phi, A, b, Kc):
    """- d(beta F) / d phi."""
    return -(2 * A * phi + 4 * b * phi ** 3 - Kc * nn_sum(phi))


def gamma_of(th, T, Tc):
    """Langevin time per TAU block, [B]."""
    return th['gamma0'] * torch.exp(th['g1'] * (Tc / T - 1))


def stable_hmax(th, Tc, T_range, h_cap, phi_max=2.0):
    """Euler step bound: h * (local curvature at |phi| = phi_max) <= 0.5 over the temperature range (prespecified
    safety rule; the curvature of beta F at phi is 2A + 12 b phi^2 + 4|Kc| (Gershgorin))."""
    worst = 0.
    for T in T_range:
        r = Tc / T; A = th['a0'] + th['a1'] * (r - 1); Kc = th['K'] * r
        worst = max(worst, abs(2 * A + 12 * th['b'] * phi_max ** 2) + 4 * abs(Kc))
    return min(h_cap, .5 / worst)


def checker(l, device=DEV):
    ii, jj = torch.meshgrid(torch.arange(l, device=device), torch.arange(l, device=device), indexing='ij')
    par = ((ii + jj) % 2)[None]
    return [par == 0, par == 1]


@torch.no_grad()
def metropolis_sweep(phi, A, b, Kc, delta, cols, g):
    """One checkerboard Metropolis sweep targeting exp(-beta F) exactly (same-colour sites do not interact).
    delta [B, 1, 1] proposal width. Returns (phi, acceptance [B])."""
    acc = torch.zeros(phi.shape[0], device=phi.device)
    for m in cols:
        prop = phi + delta * torch.randn(phi.shape, device=phi.device, generator=g)
        n = nn_sum(phi)
        dE = A * (prop ** 2 - phi ** 2) + b * (prop ** 4 - phi ** 4) - Kc * (prop - phi) * n
        u = torch.rand(phi.shape, device=phi.device, generator=g)
        ok = m & (u < torch.exp(-dE.clamp(min=-50., max=50.)))
        phi = torch.where(ok, prop, phi)
        acc += ok.float().sum((1, 2))
    return phi, acc / (phi.shape[1] * phi.shape[2])


def init_thirds(B, l, g, device=DEV):
    """Mixed start: chains k%3==0 all +1, k%3==1 all -1, k%3==2 random 5-valued (as h2hlib.rollout.kernel_init_eq)."""
    y = (torch.randint(0, 5, (B, l, l), device=device, generator=g).float() - 2) / 2
    k = torch.arange(B, device=device) % 3; y[k == 0] = 1.; y[k == 1] = -1.
    return y


@torch.no_grad()
def static_sample(th, Ts, l, chains, n_eq, n_meas, g, Tc, adapt_every=25, return_state=False):
    """Exact equilibrium sampling of exp(-beta F) (checkerboard Metropolis) on every temperature in Ts at size l.
    Chains are temperature-major (index = iT * chains + c). Proposal width adapted towards acceptance 0.45 during the
    equilibration only. Returns per-chain time means m2, m4, ec, q2 as [nT, chains] numpy arrays (and the final state)."""
    Ts = torch.as_tensor(Ts, dtype=torch.float32, device=DEV); nT = len(Ts); B = nT * chains
    T = Ts.repeat_interleave(chains); A, b, Kc = coeffs(th, T, Tc); cols = checker(l)
    phi = init_thirds(B, l, g); delta = torch.full((B, 1, 1), .5, device=DEV); acc_run = torch.zeros(B, device=DEV)
    for k in range(n_eq):
        phi, acc = metropolis_sweep(phi, A, b, Kc, delta, cols, g); acc_run += acc
        if (k + 1) % adapt_every == 0:
            delta = (delta * torch.exp((acc_run / adapt_every - .45))[:, None, None]).clamp(.02, 3.); acc_run.zero_()
    s = {k: torch.zeros(B, device=DEV) for k in ('m2', 'm4', 'ec', 'q2', 'acc')}
    for k in range(n_meas):
        phi, acc = metropolis_sweep(phi, A, b, Kc, delta, cols, g)
        m = phi.mean((1, 2)); s['m2'] += m ** 2; s['m4'] += m ** 4; s['ec'] += coarse_energy(phi)
        s['q2'] += (phi ** 2).mean((1, 2)); s['acc'] += acc
    out = {k: (v / n_meas).view(nT, chains).cpu().double().numpy() for k, v in s.items()}
    if not torch.isfinite(phi).all():
        raise FloatingPointError('non-finite field in static_sample')
    return (out, phi) if return_state else out


@torch.no_grad()
def euler(phi, A, b, Kc, h, nsub, g):
    """Plain Euler-Maruyama (reference only; its O(h) static bias is what the production integrator removes)."""
    sq = torch.sqrt(2 * h) if torch.is_tensor(h) else math.sqrt(2 * h)
    for _ in range(nsub):
        phi = phi + h * force(phi, A, b, Kc) + sq * torch.randn(phi.shape, device=phi.device, generator=g)
    return phi


ACC = dict(n=0, acc=0.)   # running Metropolis-adjusted acceptance of the production integrator (diagnostic)


def _mala_colour(phi, n, xi, logu, m, A, b, Kc, h, sq):
    """One colour of checkerboard MALA (pure elementwise; fused by torch.compile on CUDA). xi ~ N(0,1), logu = log U."""
    p2 = phi * phi; Kn = Kc * n
    mu = phi + h * (Kn - phi * (2 * A + 4 * b * p2)); prop = mu + sq * xi; q2 = prop * prop
    mu_r = prop + h * (Kn - prop * (2 * A + 4 * b * q2))
    dE = A * (q2 - p2) + b * (q2 * q2 - p2 * p2) - Kn * (prop - phi)
    la = -dE - ((phi - mu_r) ** 2 - (sq * xi) ** 2) / (4 * h)
    ok = m & (logu < la.clamp(max=0.))
    return torch.where(ok, prop, phi), ok


_COMPILED = {}
_COLS = {}


def _colour_fn(device):
    if device.type != 'cuda' or os.environ.get('B2_NO_COMPILE'):
        return _mala_colour
    if 'f' not in _COMPILED:
        _COMPILED['f'] = torch.compile(_mala_colour, dynamic=True)
    return _COMPILED['f']


@torch.no_grad()
def langevin(phi, A, b, Kc, h, nsub, g):
    """Production integrator: nsub substeps of checkerboard Metropolis-adjusted Langevin (MALA). Per substep each colour
    in turn gets an Euler-Maruyama proposal of step h at fixed neighbours, accepted per site with the MALA ratio. Each
    site update is reversible w.r.t. its exact conditional of exp(-beta F), so exp(-beta F) is EXACTLY stationary for any
    h (no static integrator bias); as h -> 0 the acceptance -> 1 and the dynamics converge to model A in Langevin time
    (h per substep). h: float or [B, 1, 1]. Random numbers are drawn outside the fused function, from g, in a fixed order
    (normal then uniform per colour), so CPU and CUDA paths consume the stream identically."""
    key = (phi.shape[-1], str(phi.device))
    if key not in _COLS:
        _COLS[key] = checker(phi.shape[-1], phi.device)
    cols = _COLS[key]; f = _colour_fn(phi.device)
    if not torch.is_tensor(h):
        h = torch.full((phi.shape[0], 1, 1), float(h), device=phi.device)
    sq = torch.sqrt(2 * h); per = phi.shape[0] * (phi.shape[-1] ** 2 // 2)
    for _ in range(nsub):
        for m in cols:
            xi = torch.randn(phi.shape, device=phi.device, generator=g)
            logu = torch.log(torch.rand(phi.shape, device=phi.device, generator=g))
            phi, ok = f(phi, nn_sum(phi), xi, logu, m, A, b, Kc, h, sq)
            ACC['n'] += per; ACC['acc'] = ACC['acc'] + ok.sum()   # stays on device (no sync)
    return phi


class TDGLKernel:
    """Kernel interface of the driven-protocols study (h2hlib.kernels docstring): hist = 1, step(ys [B, 1, l, l], T [B], g) -> next field.
    One call = one TAU block = Langevin time gamma(T), integrated with ceil(gamma / h_max) Euler substeps (per call the
    largest gamma in the batch fixes the substep count; each chain uses its own h = gamma_chain / n)."""
    hist = 1

    def __init__(s, th, Tc, h_max):
        s.th = {k: float(v) for k, v in th.items()}; s.Tc = float(Tc); s.h_max = float(h_max); s.n_substeps = 0

    @torch.no_grad()
    def step(s, ys, T, g, clamp=None):
        if clamp is not None:
            raise NotImplementedError('clamped boundaries are not used by the driven-protocols study')
        if T.dim() != 1:
            raise ValueError('TDGLKernel takes one temperature per chain ([B])')
        phi = ys[:, 0]; A, b, Kc = coeffs(s.th, T, s.Tc); gam = gamma_of(s.th, T, s.Tc)
        n = max(1, int(math.ceil(float(gam.max()) / s.h_max - 1e-6)))   # tolerance: 0.2 / 0.05 must give 4
        h = (gam / n)[:, None, None]
        s.n_substeps += n
        phi = langevin(phi, A, b, Kc, h, n, g)
        if not torch.isfinite(phi).all():
            raise FloatingPointError('TDGL field became non-finite (integrator unstable)')
        return phi
