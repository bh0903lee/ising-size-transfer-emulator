"""VERBATIM copy of pottslib/rollout.py BEFORE the 2026-10-19 fixes (only the two relative imports made absolute). Used by
tests/test_fixes.py to prove the resumable implementation is bit-identical to the smoke-validated one. Do not edit."""
"""Rollouts for the Potts replication: equilibrium curves and block-held temperature protocols, for an emulator ('emu',
coarse side L/2) or the microscopic reference ('truth'). Time mapping identical to h2hlib.rollout: kernel step k = TAU = 2
sweeps, observation after block k; estimators identical for both (computed from the coarse field: m = |M| is exactly the
microscopic value, energy = sim.coarse_energy).

Output layout matches h2hlib.rollout.eq_curve (m2, m4, mabs, ec, half, m2_h1, m2_h2, m4_h1, m4_h2 [nT, chains]) so that
h2hlib.score.score_eq and h2hlib.stationarity.eq_diagnostics are used unchanged; protocol output matches
protocol/proto.py::run_protocol (t, T, m [nrec, B] with m = |M|, ec) so that proto.cycles_report / periodic_test / errors
are used unchanged (they only ever use m ** 2 and ec).
"""
import numpy as np
import torch

from pottslib.sim import CODE_ORDERED, DEV, NCAT, TAU, PottsMicro, coarse_codes, coarse_energy, gen, mag_codes


def kernel_init_eq(B, l, g):
    """Emulator start (analogue of p2.curve): uniform random codes; chains k%3==0 all-colour-0 blocks, k%3==1 all-colour-1."""
    c = torch.randint(0, NCAT, (B, l, l), device=DEV, generator=g)
    k = torch.arange(B, device=DEV) % 3
    c[k == 0] = CODE_ORDERED[0]; c[k == 1] = CODE_ORDERED[1]
    return c


@torch.no_grad()
def kernel_run(model, c0, nsteps, T_of_step, g, observe):
    """History initialised by repeating c0 (as h2hlib.rollout.kernel_run). observe(k, codes) after block k."""
    ch = c0[:, None].repeat(1, model.hist, 1, 1)
    for k in range(nsteps):
        cn = model.step_codes(ch, T_of_step(k), g)
        ch = torch.cat([cn[:, None], ch[:, :-1]], 1)
        observe(k, cn)
    return ch[:, 0]


@torch.no_grad()
def micro_run(sm, x, nsteps, T_of_step, observe):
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


class _Acc:
    def __init__(s, B, burn, nrec):
        z = lambda: torch.zeros(B, device=DEV, dtype=torch.float64)
        s.m2, s.m4, s.ma, s.ec, s.h1, s.h2, s.q1, s.q2 = z(), z(), z(), z(), z(), z(), z(), z(); s.burn, s.nrec = burn, nrec

    def __call__(s, i, code):
        if i < s.burn:
            return
        m = mag_codes(code).double(); m2 = m * m
        s.m2 += m2; s.m4 += m2 * m2; s.ma += m; s.ec += coarse_energy(code).double()
        if i < s.burn + s.nrec // 2:
            s.h1 += m2; s.q1 += m2 * m2
        else:
            s.h2 += m2; s.q2 += m2 * m2

    def out(s, sh):
        n = s.nrec; f = lambda a, k=n: (a / k).view(sh).cpu().numpy()
        n1, n2 = n // 2, n - n // 2
        return dict(m2=f(s.m2), m4=f(s.m4), mabs=f(s.ma), ec=f(s.ec),
                    half=((s.h1 - s.h2) / (n / 2)).view(sh).mean(1).cpu().numpy(),
                    m2_h1=f(s.h1, n1), m2_h2=f(s.h2, n2), m4_h1=f(s.q1, n1), m4_h2=f(s.q2, n2))


@torch.no_grad()
def eq_curve(kind, model, L, Ts, chains, burn, nrec, tag, label='roll'):
    """Per-chain time averages at each temperature (burn and nrec in TAU blocks). RNG gen(label, tag, L)."""
    g = gen(label, tag, L); T = np.repeat(np.asarray(Ts, float), chains); B = len(T)
    acc = _Acc(B, burn, nrec); Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV)
    if kind == 'truth':
        sm = PottsMicro(L, T, g); x = sm.init(B)
        micro_run(sm, x, burn + nrec, None, lambda i, x: acc(i, coarse_codes(x)))
    else:
        kernel_run(model, kernel_init_eq(B, L // 2, g), burn + nrec, lambda k: Tt, g, acc)
    return acc.out((len(Ts), chains))


@torch.no_grad()
def run_protocol(kind, model, L, p, chains, burn, tag):
    """Block-held control protocol (proto.py A01 semantics, proto.schedule). RNG gen('protocol', tag, name, L) as I9."""
    from pottslib.protoreuse import schedule
    Tk, rec, ts = schedule(p); g = gen('protocol', tag, p['name'], L); B = chains
    want = {int(k): i for i, k in enumerate(rec)}
    M = torch.zeros(len(rec), B, device=DEV); E = torch.zeros(len(rec), B, device=DEV)
    Tt = [torch.full((B,), float(t), device=DEV) for t in Tk]

    def obs(k, code):
        k = k - burn
        if k in want:
            M[want[k]] = mag_codes(code); E[want[k]] = coarse_energy(code)
    sched = lambda k: Tt[0] if k < burn else Tt[k - burn]
    if kind == 'truth':
        sm = PottsMicro(L, np.full(B, Tk[0]), g); x = sm.init(B)
        micro_run(sm, x, burn + len(Tk), sched, lambda k, x: obs(k, coarse_codes(x)))
    else:
        kernel_run(model, kernel_init_eq(B, L // 2, g), burn + len(Tk), sched, g, obs)
    return dict(t=ts, T=Tk[rec], m=M.cpu().numpy(), ec=E.cpu().numpy())
