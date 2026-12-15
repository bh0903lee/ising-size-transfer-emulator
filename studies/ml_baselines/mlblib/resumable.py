"""Resumable versions of the FROZEN rollout engines (h2hlib.rollout.eq_curve / quench_curve, proto.run_protocol), for
the emulator ('emu') branch only. Same initial state, same RNG label and stream, same per-step operations
(h2hlib.rollout.kernel_run: kernel.step -> history shift -> observe), same accumulators (the frozen _Acc class itself
for eq; the same M/E record tensors for quench and protocol) and the same output dicts. tests/test_resume.py checks
BITWISE equality with the frozen functions (uninterrupted) and of interrupted+resumed with uninterrupted runs.

The only addition is a Checkpoint (mlblib.ckstate) of the full state between steps. Checkpointing does not change the
trajectory, the record schedule or any sample count. NUMERICAL file (hashed into mlb.ROLL_CODE).
"""
import socket
import time

import numpy as np
import torch

from h2hlib.rollout import _Acc, kernel_init_eq, record_steps
from h2hlib.sim import DEV, Micro, coarse, coarse_energy, gen

from . import ops
from .ckstate import rng_state, set_rng_state
from .numerics import env_ident

ACC_FIELDS = ('m2', 'm4', 'ma', 'ec', 'h1', 'h2', 'q1', 'q2')


@torch.no_grad()
def _loop(kernel, ys, g, k0, nsteps, T_of_step, observe, ck, acc_dump, phase_of, elapsed0, counters):
    """kernel_run's loop from step k0 (state ys = history [B, hist, l, l]), with checkpoints between steps."""
    t0 = time.monotonic(); seg0 = k0
    if ck is not None:
        ck.seg_saves = 0
    for k in range(k0, nsteps):
        yn = kernel.step(ys, T_of_step(k), g)
        ys = torch.cat([yn[:, None], ys[:, :-1]], 1)
        observe(k, yn)
        kn = k + 1
        ops.pause('step')   # test hook only (MLB_PAUSE), no-op otherwise
        if ck is not None and kn < nsteps and ck.due(kn):
            ck.save(dict(k=kn, ys=ys.cpu(), g=g.get_state(), rng=rng_state(), acc=acc_dump(),
                         elapsed_s=elapsed0 + time.monotonic() - t0, counters=counters))
        if ck is not None and ck.seg_saves and kn < nsteps and kn > seg0:   # runner-test fault points (no-op unless MLB_FAULT
            ops.fault(f'{phase_of(kn)}_mid')                               # is set): die mid-interval, after >= 1 save
    elapsed = elapsed0 + time.monotonic() - t0
    if ck is not None:   # final state (k == nsteps): a crash during the final writes never recomputes steps
        ck.save(dict(k=nsteps, ys=ys.cpu(), g=g.get_state(), rng=rng_state(), acc=acc_dump(), elapsed_s=elapsed, counters=counters))
    return ys, elapsed


def _resume(ck, ys, g, acc_load):
    """Load a checkpoint into (ys, g, accumulators); returns (ys, k0, elapsed, counters)."""
    st = ck.load() if ck is not None else None
    if st is None:
        return ys, 0, 0., dict(segments=[])
    ys = st['ys'].to(ys.device)
    if tuple(ys.shape) != tuple(st['ys'].shape):
        raise RuntimeError('checkpoint state shape mismatch')
    g.set_state(st['g']); set_rng_state(st['rng']); acc_load(st['acc'])
    return ys, int(st['k']), float(st['elapsed_s']), st.get('counters') or dict(segments=[])


def eq_curve_resumable(kernel, L, Ts, chains, burn, nrec, tag, ck=None, label='roll'):
    """= h2hlib.rollout.eq_curve('emu', kernel, L, Ts, chains, burn, nrec, tag, label=label), resumable."""
    g = gen(label, tag, L); T = np.repeat(np.asarray(Ts, float), chains); B = len(T)
    acc = _Acc(B, burn, nrec); Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV)
    y0 = kernel_init_eq(B, L // 2, g); ys = y0[:, None].repeat(1, kernel.hist, 1, 1)

    def dump():
        return {f: getattr(acc, f).cpu() for f in ACC_FIELDS}

    def load(d):
        for f in ACC_FIELDS:
            getattr(acc, f).copy_(d[f].to(DEV))
    ys, k0, el, cnt = _resume(ck, ys, g, load)
    cnt['segments'] = list(cnt.get('segments', [])) + [dict(start=k0, utc=ops.utc(), host=socket.gethostname(), env=env_ident())]
    _, el = _loop(kernel, ys, g, k0, burn + nrec, lambda k: Tt, acc, ck, dump, lambda k: 'burn' if k < burn else 'record', el, cnt)
    return acc.out((len(Ts), chains)), dict(elapsed_s=el, steps_total=burn + nrec, steps_run_this_segment=burn + nrec - k0, resumed_from=k0,
                                            segments=cnt['segments'])


def quench_curve_resumable(kernel, L, Tq, chains, t_sweeps, tag, ck=None, label='quench', J2=0.):
    """= h2hlib.rollout.quench_curve('emu', kernel, L, Tq, chains, t_sweeps, tag, label=label), resumable."""
    g = gen(label, tag, L); B = chains; ks = record_steps(t_sweeps); want = {int(k): i for i, k in enumerate(ks)}
    M = torch.zeros(len(ks), B, device=DEV); E = torch.zeros(len(ks), B, device=DEV)

    def obs(k, yc):
        if k in want:
            M[want[k]] = yc.mean((1, 2)); E[want[k]] = coarse_energy(yc)
    T = np.full(B, float(Tq))
    sm = Micro(L, T, g, J2=J2); x0 = sm.init_random(B)
    Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV)
    ys = coarse(x0)[:, None].repeat(1, kernel.hist, 1, 1); n = int(ks[-1]) + 1

    def load(d):
        M.copy_(d['M'].to(DEV)); E.copy_(d['E'].to(DEV))
    ys, k0, el, cnt = _resume(ck, ys, g, load)
    cnt['segments'] = list(cnt.get('segments', [])) + [dict(start=k0, utc=ops.utc(), host=socket.gethostname(), env=env_ident())]
    _, el = _loop(kernel, ys, g, k0, n, lambda k: Tt, obs, ck, lambda: dict(M=M.cpu(), E=E.cpu()), lambda k: 'record', el, cnt)
    return (dict(t=np.asarray(t_sweeps, int), m=M.cpu().numpy(), ec=E.cpu().numpy()),
            dict(elapsed_s=el, steps_total=n, steps_run_this_segment=n - k0, resumed_from=k0, segments=cnt['segments']))


def run_protocol_resumable(proto, kernel, L, p, chains, burn, tag, ck=None):
    """= proto.run_protocol('emu', kernel, L, p, chains, burn, tag), resumable (proto = the frozen module)."""
    Tk, rec, ts = proto.schedule(p); g = gen('protocol', tag, p['name'], L); B = chains
    want = {int(k): i for i, k in enumerate(rec)}; M = torch.zeros(len(rec), B, device=DEV); E = torch.zeros(len(rec), B, device=DEV)
    Tt = [torch.full((B,), float(t), device=DEV) for t in Tk]

    def obs(k, y):
        k = k - burn
        if k in want:
            M[want[k]] = y.mean((1, 2)); E[want[k]] = coarse_energy(y)
    sched = lambda k: Tt[0] if k < burn else Tt[k - burn]
    ys = kernel_init_eq(B, L // 2, g)[:, None].repeat(1, kernel.hist, 1, 1); n = burn + len(Tk)

    def load(d):
        M.copy_(d['M'].to(DEV)); E.copy_(d['E'].to(DEV))
    ys, k0, el, cnt = _resume(ck, ys, g, load)
    cnt['segments'] = list(cnt.get('segments', [])) + [dict(start=k0, utc=ops.utc(), host=socket.gethostname(), env=env_ident())]
    _, el = _loop(kernel, ys, g, k0, n, sched, obs, ck, lambda: dict(M=M.cpu(), E=E.cpu()), lambda k: 'burn' if k < burn else 'record', el, cnt)
    return (dict(t=ts, T=Tk[rec], m=M.cpu().numpy(), ec=E.cpu().numpy()),
            dict(elapsed_s=el, steps_total=n, steps_run_this_segment=n - k0, resumed_from=k0, segments=cnt['segments']))
