"""Rollout engines and the curves every pipeline scores.

Time mapping (all tasks): kernel step k (k = 0, 1, ...) advances the state by TAU = 2 microscopic sweeps; the microscopic
reference performs exactly TAU sweeps per block with the temperature of that block. Observation k is taken after block k,
i.e. at time TAU (k + 1) sweeps; time 0 is the initial state.

Estimators are identical for emulator and microscopic truth: the coarse-lattice mean of the emulator equals the
micro-lattice mean of coarse(x) exactly (2x2 block mean), so m, m^2, m^4, |m| and coarse_energy are computed from the
coarse field in both cases.

`eq_curve` reproduces coarse_emulator.curve bitwise for m2, m4 and half (same RNG label, same random-number
consumption; tests/matched_comparison/test_rollout.py) and additionally returns <|m|> and the coarse energy, which consume no randomness.
"""
import numpy as np
import torch

from .sim import DEV, TAU, Micro, coarse, coarse_energy, gen


def _step(kernel, ys, T, g, clamp):
    return kernel.step(ys, T, g) if clamp is None else kernel.step(ys, T, g, clamp)


@torch.no_grad()
def kernel_run(kernel, y0, nsteps, T_of_step, g, observe, clamp=None):
    """Advance a kernel for nsteps from coarse state y0 [B, l, l] (history initialised by repeating y0, as coarse_emulator.curve).
    T_of_step(k) returns the temperature tensor ([B] or [B, l, l]) of block k; observe(k, y) is called after block k."""
    ys = y0[:, None].repeat(1, kernel.hist, 1, 1)
    for k in range(nsteps):
        yn = _step(kernel, ys, T_of_step(k), g, clamp)
        ys = torch.cat([yn[:, None], ys[:, :-1]], 1)
        observe(k, yn)
    return ys[:, 0]


@torch.no_grad()
def micro_run(sm, x, nsteps, T_of_step, observe):
    """Advance a Micro for nsteps blocks of TAU sweeps. T_of_step(k) -> temperature of block k, or None to keep the
    current one (set_T is called only when the returned object changes)."""
    last = None
    for k in range(nsteps):
        if T_of_step is not None:
            T = T_of_step(k)
            if T is not last:
                sm.set_T(T); last = T
        for _ in range(TAU):
            x = sm.step(x)
        observe(k, x)
    return x


def kernel_init_eq(B, l, g):
    """coarse_emulator.curve's emulator start: random 5-valued sites; chains k%3==0 all +1, k%3==1 all -1."""
    y = (torch.randint(0, 5, (B, l, l), device=DEV, generator=g).float() - 2) / 2
    k = torch.arange(B, device=DEV) % 3; y[k == 0] = 1.; y[k == 1] = -1.
    return y


class _Acc:
    """Per-chain time averages of m^2, m^4, |m|, coarse energy, the first-minus-second-half m^2 drift (coarse_emulator's 'half'), and
    per-chain first-/second-half m^2 and m^4 (stationarity diagnostics). Consumes no randomness."""

    def __init__(s, B, burn, nrec):
        z = lambda: torch.zeros(B, device=DEV)
        s.m2, s.m4, s.ma, s.ec, s.h1, s.h2, s.q1, s.q2 = z(), z(), z(), z(), z(), z(), z(), z(); s.burn, s.nrec = burn, nrec

    def __call__(s, i, yc):
        if i < s.burn:
            return
        m = yc.mean((1, 2)); s.m2 += m ** 2; s.m4 += m ** 4; s.ma += m.abs(); s.ec += coarse_energy(yc)
        if i < s.burn + s.nrec // 2:
            s.h1 += m ** 2; s.q1 += m ** 4
        else:
            s.h2 += m ** 2; s.q2 += m ** 4

    def out(s, sh):
        n = s.nrec; f = lambda a: (a / n).view(sh).cpu().numpy()
        n1, n2 = n // 2, n - n // 2; g = lambda a, k: (a / k).view(sh).cpu().numpy()
        return dict(m2=f(s.m2), m4=f(s.m4), mabs=f(s.ma), ec=f(s.ec),
                    half=((s.h1 - s.h2) / (n / 2)).view(sh).mean(1).cpu().numpy(),
                    m2_h1=g(s.h1, n1), m2_h2=g(s.h2, n2), m4_h1=g(s.q1, n1), m4_h2=g(s.q2, n2))


@torch.no_grad()
def eq_curve(kind, kernel, L, Ts, chains, burn, nrec, tag, J2=0., label='roll'):
    """Per-chain time averages at each temperature for a kernel ('emu', coarse side L/2) or the microscopic truth.
    Returns dict of arrays [len(Ts), chains]: m2, m4, mabs, ec; half [len(Ts)] (stationarity check, as coarse_emulator)."""
    g = gen(label, tag, L); T = np.repeat(np.asarray(Ts, float), chains); B = len(T)
    acc = _Acc(B, burn, nrec)
    if kind == 'truth':
        sm = Micro(L, T, g, J2=J2); x = sm.init(B)
        micro_run(sm, x, burn + nrec, None, lambda i, x: acc(i, coarse(x)))
    else:
        Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV)
        y = kernel_init_eq(B, L // 2, g)
        kernel_run(kernel, y, burn + nrec, lambda k: Tt, g, acc)
    return acc.out((len(Ts), chains))


def curve_fn(kernel):
    """The minimal emulator interface of the matched comparison: (L, Ts, chains, burn, nrec, tag) -> per-chain moments like coarse_emulator.curve."""
    return lambda L, Ts, chains, burn, nrec, tag: eq_curve('emu', kernel, L, Ts, chains, burn, nrec, tag)


def record_steps(t_sweeps):
    """Kernel/micro block indices k whose observation time TAU (k + 1) equals the requested times (even, >= TAU)."""
    t = np.asarray(t_sweeps, int)
    if np.any(t % TAU) or np.any(t < TAU) or np.any(np.diff(t) <= 0):
        raise ValueError(f'record times must be increasing multiples of TAU={TAU} sweeps')
    return t // TAU - 1


@torch.no_grad()
def quench_curve(kind, kernel, L, Tq, chains, t_sweeps, tag, J2=0., label='quench'):
    """Critical quench from infinite temperature (independent random spins) to Tq at time 0.
    Kernel start = coarse(random micro spins) drawn from the same stream, so the initial coarse distribution is exactly
    that of the microscopic quench. Returns dict(t=[sweeps], m=[len(t), chains], ec=[len(t), chains])."""
    g = gen(label, tag, L); B = chains; ks = record_steps(t_sweeps); want = {int(k): i for i, k in enumerate(ks)}
    M = torch.zeros(len(ks), B, device=DEV); E = torch.zeros(len(ks), B, device=DEV)

    def obs(k, yc):
        if k in want:
            M[want[k]] = yc.mean((1, 2)); E[want[k]] = coarse_energy(yc)
    T = np.full(B, float(Tq))
    sm = Micro(L, T, g, J2=J2); x0 = sm.init_random(B)
    if kind == 'truth':
        micro_run(sm, x0, int(ks[-1]) + 1, None, lambda k, x: obs(k, coarse(x)))
    else:
        Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV)
        kernel_run(kernel, coarse(x0), int(ks[-1]) + 1, lambda k: Tt, g, obs)
    return dict(t=np.asarray(t_sweeps, int), m=M.cpu().numpy(), ec=E.cpu().numpy())
