"""Rollouts for the Potts replication: equilibrium curves and block-held temperature protocols, for an emulator ('emu',
coarse side L/2) or the microscopic reference ('truth'). Time mapping identical to h2hlib.rollout: kernel step k = TAU = 2
sweeps, observation after block k; estimators identical for both (computed from the coarse field: m = |M| is exactly the
microscopic value, energy = sim.coarse_energy).

Output layout matches h2hlib.rollout.eq_curve (m2, m4, mabs, ec, half, m2_h1, m2_h2, m4_h1, m4_h2 [nT, chains]) so that
h2hlib.score.score_eq and h2hlib.stationarity.eq_diagnostics are used unchanged; protocol output matches
proto.py::run_protocol (t, T, m [nrec, B] with m = |M|, ec) so that proto.cycles_report / periodic_test / errors
are used unchanged (they only ever use m ** 2 and ec).

RESUMABLE. eq_curve / run_protocol accept ckpt=guard.Ckpt: the complete sampler state (coarse history or
microscopic state, torch.Generator state, float64 accumulators, protocol record arrays, completed step index) is saved
atomically during the run and restored exactly, so an interrupted + resumed run is bit-identical to an uninterrupted one
(checked by the tests). Checkpointing does not change the numbers.
eq_curve(..., return_state=True) also returns the final state (truth pass 1: needed by the one-time stationarity
extension, which CONTINUES the same chains); eq_extend() runs that continuation for a subset of cells.
"""
import time

import numpy as np
import torch

from .guard import gen_state, maybe_fault
from .sim import CODE_ORDERED, DEV, NCAT, TAU, PottsMicro, coarse_codes, coarse_energy, gen, mag_codes

ACC_KEYS = ('m2', 'm4', 'ma', 'ec', 'h1', 'h2', 'q1', 'q2')


def kernel_init_eq(B, l, g):
    """Emulator start (analogue of coarse_emulator.curve): uniform random codes; chains k%3==0 all-colour-0 blocks, k%3==1 all-colour-1."""
    c = torch.randint(0, NCAT, (B, l, l), device=DEV, generator=g)
    k = torch.arange(B, device=DEV) % 3
    c[k == 0] = CODE_ORDERED[0]; c[k == 1] = CODE_ORDERED[1]
    return c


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

    def state(s):
        return {k: getattr(s, k).cpu().clone() for k in ACC_KEYS}

    def load(s, st):
        for k in ACC_KEYS:
            setattr(s, k, st[k].to(DEV))

    def out(s, sh):
        return acc_out(s.state(), s.nrec, sh)


def acc_out(st, n, sh):
    """Per-chain time averages from raw float64 sums (the formulas of _Acc.out)."""
    f = lambda a, k=n: (a / k).view(sh).cpu().numpy()
    n1, n2 = n // 2, n - n // 2
    return dict(m2=f(st['m2']), m4=f(st['m4']), mabs=f(st['ma']), ec=f(st['ec']),
                half=((st['h1'] - st['h2']) / (n / 2)).view(sh).mean(1).cpu().numpy(),
                m2_h1=f(st['h1'], n1), m2_h2=f(st['h2'], n2), m4_h1=f(st['q1'], n1), m4_h2=f(st['q2'], n2))


def _run_loop(nsteps, k0, step, ckpt, snapshot, job, burn):
    for k in range(k0, nsteps):
        step(k)
        if ckpt is not None and k + 1 < nsteps and ckpt.due(k + 1):
            ckpt.save(k + 1, snapshot())
        maybe_fault('burn' if k + 1 <= burn else 'record', job, k + 1)


@torch.no_grad()
def eq_curve(kind, model, L, Ts, chains, burn, nrec, tag, label='roll', ckpt=None, job='', return_state=False):
    """Per-chain time averages at each temperature (burn and nrec in TAU blocks). RNG gen(label, tag, L)."""
    g = gen(label, tag, L); T = np.repeat(np.asarray(Ts, float), chains); B = len(T)
    acc = _Acc(B, burn, nrec); Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV); n = burn + nrec
    st = ckpt.load() if ckpt is not None else None
    if kind == 'truth':
        sm = PottsMicro(L, T, g); x = [sm.init(B) if st is None else st['x'].to(DEV).long()]

        def step(k):
            for _ in range(TAU):
                x[0] = sm.step(x[0])
            acc(k, coarse_codes(x[0]))
        snap = lambda: dict(x=x[0].to(torch.int8).cpu(), g=gen_state(g), acc=acc.state())
    else:
        ch = [kernel_init_eq(B, L // 2, g)[:, None].repeat(1, model.hist, 1, 1) if st is None else st['ch'].to(DEV).long()]

        def step(k):
            cn = model.step_codes(ch[0], Tt, g)
            ch[0] = torch.cat([cn[:, None], ch[0][:, :-1]], 1)
            acc(k, cn)
        snap = lambda: dict(ch=ch[0].to(torch.int8).cpu(), g=gen_state(g), acc=acc.state())
    k0 = 0
    if st is not None:
        g.set_state(st['g']); acc.load(st['acc']); k0 = int(st['k'])
    _run_loop(n, k0, step, ckpt, snap, job, burn)
    res = acc.out((len(Ts), chains))
    if return_state:
        return res, dict(x=x[0].to(torch.int8).cpu() if kind == 'truth' else None, g=gen_state(g), acc=acc.state(), nrec=nrec)
    return res


@torch.no_grad()
def eq_extend(L, Ts, chains, cells, state, nrec, ckpt=None, job=''):
    """One-time stationarity extension of TRUTH cells: continue the chains of `cells` (indices into Ts) from their
    pass-1 final microscopic state for another nrec blocks, RNG = the pass-1 generator continued from its saved final
    state (batch = the listed cells only, temperature-major, chain order kept). Returns raw float64 sums of the extension
    (keys ACC_KEYS with h1/q1 = the whole extension; the caller combines them with pass 1: record 2 nrec, halves = pass 1
    record vs extension record)."""
    cells = sorted(int(c) for c in cells)
    idx = torch.as_tensor(np.concatenate([np.arange(c * chains, (c + 1) * chains) for c in cells]))
    T = np.repeat(np.asarray(Ts, float)[cells], chains); B = len(T)
    g = torch.Generator(device=DEV); g.set_state(state['g'])
    acc = _Acc(B, 0, 2 * nrec)          # h1/q1 collect all nrec blocks (i < 0 + 2 nrec // 2)
    sm = PottsMicro(L, T, g); st = ckpt.load() if ckpt is not None else None
    x = [state['x'][idx].to(DEV).long() if st is None else st['x'].to(DEV).long()]

    def step(k):
        for _ in range(TAU):
            x[0] = sm.step(x[0])
        acc(k, coarse_codes(x[0]))
    k0 = 0
    if st is not None:
        g.set_state(st['g']); acc.load(st['acc']); k0 = int(st['k'])
    _run_loop(nrec, k0, step, ckpt, lambda: dict(x=x[0].to(torch.int8).cpu(), g=gen_state(g), acc=acc.state()), job, 0)
    return acc.state()


@torch.no_grad()
def run_protocol(kind, model, L, p, chains, burn, tag, ckpt=None, job=''):
    """Block-held control protocol (schedule semantics of proto.schedule). RNG gen('protocol', tag, name, L) as in the driven-protocol study."""
    from .protoreuse import schedule
    Tk, rec, ts = schedule(p); g = gen('protocol', tag, p['name'], L); B = chains
    want = {int(k): i for i, k in enumerate(rec)}
    M = torch.zeros(len(rec), B, device=DEV); E = torch.zeros(len(rec), B, device=DEV)
    Tt = [torch.full((B,), float(t), device=DEV) for t in Tk]
    st = ckpt.load() if ckpt is not None else None

    def obs(k, code):
        k = k - burn
        if k in want:
            M[want[k]] = mag_codes(code); E[want[k]] = coarse_energy(code)
    sched = lambda k: Tt[0] if k < burn else Tt[k - burn]
    n = burn + len(Tk)
    if kind == 'truth':
        sm = PottsMicro(L, np.full(B, Tk[0]), g); x = [sm.init(B) if st is None else st['x'].to(DEV).long()]; last = [None]

        def step(k):
            Tc = sched(k)
            if Tc is not last[0]:
                sm.set_T(Tc); last[0] = Tc
            for _ in range(TAU):
                x[0] = sm.step(x[0])
            obs(k, coarse_codes(x[0]))
        snap = lambda: dict(x=x[0].to(torch.int8).cpu(), g=gen_state(g), M=M.cpu().clone(), E=E.cpu().clone())
    else:
        ch = [kernel_init_eq(B, L // 2, g)[:, None].repeat(1, model.hist, 1, 1) if st is None else st['ch'].to(DEV).long()]

        def step(k):
            cn = model.step_codes(ch[0], sched(k), g)
            ch[0] = torch.cat([cn[:, None], ch[0][:, :-1]], 1)
            obs(k, cn)
        snap = lambda: dict(ch=ch[0].to(torch.int8).cpu(), g=gen_state(g), M=M.cpu().clone(), E=E.cpu().clone())
    k0 = 0
    if st is not None:
        g.set_state(st['g']); M.copy_(st['M'].to(DEV)); E.copy_(st['E'].to(DEV)); k0 = int(st['k'])
    _run_loop(n, k0, step, ckpt, snap, job, burn)
    return dict(t=ts, T=Tk[rec], m=M.cpu().numpy(), ec=E.cpu().numpy())


def micro_run(sm, x, nsteps, T_of_step, observe):
    """Microscopic loop: TAU sweeps per step, optional per-step temperature, observe(k, x) after each step (contract generation)."""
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


@torch.no_grad()
def kernel_run(model, c0, nsteps, T_of_step, g, observe):
    """Emulator loop without checkpoints: step_codes -> history shift -> observe(k, codes); returns the final codes."""
    ch = c0[:, None].repeat(1, model.hist, 1, 1)
    for k in range(nsteps):
        cn = model.step_codes(ch, T_of_step(k), g)
        ch = torch.cat([cn[:, None], ch[:, :-1]], 1)
        observe(k, cn)
    return ch[:, 0]


def timed(fn, *a, **kw):
    t0 = time.time(); r = fn(*a, **kw); return r, time.time() - t0
