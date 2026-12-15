"""Quench runs and the measured quantities of B1.

Definitions (pre-registered, PREREGISTRATION_B1.md section 4):
  * every simulator is observed through the coarse field phi = 2x2 block mean on the L/2 lattice (values in {-1,-.5,0,.5,1});
    the emulators live on it, the microscopic simulators are coarse-grained with sim.coarse;
  * initial state: infinite temperature. Microscopic: i.i.d. +-1 spins with p = 1/2. Emulator: the coarse-graining of that
    state, i.e. category k = number of up spins in the block ~ Binomial(4, 1/2) i.i.d. (NOT sim.EmuSim.init, whose hot start
    is uniform over the 5 categories);
  * m(t) = mean of phi (= microscopic magnetization); Q1 observable <m^2>(t) = chain mean of m^2;
  * S(n, t) = |sum_r phi(r) exp(-2 pi i n.r / l)|^2 / l^2 for the integer wave vector n of the coarse lattice (side l = L/2),
    physical wave number |k| = 2 pi |n| / L;
  * shell average S_j(t) = mean of S(n) over n with round(|n|) = j, j = 1 .. l/2 (= L/4);
  * R(t) = 2 pi * sum_{n != 0} <S(n)> / sum_{n != 0} |k(n)| <S(n)>, sums over the whole coarse Brillouin zone,
    <.> = chain mean (ratio of means). A single Fourier mode n0 gives R = L / |n0|.
Time: the microscopic simulators make one sweep per step; the emulators TAU = 2 nominal sweeps per step."""
import math, os, time
import numpy as np
import torch
from . import common as K
from .common import S


# ------------------------------------------------------------------------------------------------ time grids

def target_times(tmin, tmax, n):
    """n log-spaced integer times (sweeps) from tmin to tmax; must be distinct."""
    t = np.round(tmin * (tmax / tmin) ** (np.arange(n) / (n - 1))).astype(np.int64)
    if len(np.unique(t)) != n:
        raise ValueError(f'time grid {tmin}..{tmax} with {n} points has repeated integers')
    return t


def sim_steps(max_steps, per_decade, dense_upto, extra=()):
    """Record steps of a simulator rollout: every step 0..dense_upto, then per_decade log-spaced steps up to max_steps,
    plus `extra` (snapshot steps)."""
    s = set(range(0, min(dense_upto, max_steps) + 1))
    if max_steps > dense_upto:
        nd = math.log10(max_steps / dense_upto)
        s |= set(np.round(dense_upto * 10 ** (np.arange(1, int(math.ceil(nd * per_decade)) + 1) / per_decade)).astype(np.int64).tolist())
    s |= {int(x) for x in extra}; s.add(int(max_steps))          # the last step is always recorded (no gap before t_max)
    return np.array(sorted(x for x in s if 0 <= x <= max_steps), np.int64)


# ------------------------------------------------------------------------------------------------ measurement

def shell_map(l):
    """(shell index per coarse wave vector [l, l] with 0 = not in any shell, |n| per wave vector, J)."""
    f = np.fft.fftfreq(l) * l                        # integer components in (-l/2, l/2]
    nx, ny = np.meshgrid(f, f, indexing='ij'); nn = np.hypot(nx, ny)
    J = l // 2; j = np.rint(nn).astype(np.int64); j[(j > J) | (nn == 0)] = 0
    return j, nn, J


class Q2Meter:
    """Per-chain shell structure factor and the two sums of the first moment (torch, on the device of the field)."""

    def __init__(self, L, device):
        l = L // 2; j, nn, J = shell_map(l)
        self.L, self.l, self.J = L, l, J
        self.j = torch.as_tensor(j.ravel(), device=device)
        self.cnt = torch.bincount(self.j, minlength=J + 1).to(torch.float64)
        self.k = torch.as_tensor((2 * math.pi * nn / L).ravel(), dtype=torch.float64, device=device)

    def __call__(self, phi):
        B = phi.shape[0]
        P = (torch.fft.fft2(phi.to(torch.float64)).abs() ** 2 / self.l ** 2).reshape(B, -1)
        sh = torch.zeros(B, self.J + 1, dtype=torch.float64, device=phi.device).index_add_(1, self.j, P) / self.cnt.clamp(min=1)
        s0 = P.sum(1) - P[:, 0]; s1 = (P * self.k).sum(1)
        return sh[:, 1:].float(), s0.float(), s1.float()


def R_from_sums(s0, s1, L=None):
    """R = 2 pi <s0> / <s1> along the last (chain) axis."""
    return 2 * math.pi * np.asarray(s0, np.float64).mean(-1) / np.asarray(s1, np.float64).mean(-1)


# ------------------------------------------------------------------------------------------------ simulators

def field_of(kind, state):
    return (state.float() - 2) / 2 if kind == 'emu' else S.coarse(state)


def categories_of(kind, state):
    return state.to(torch.int8) if kind == 'emu' else (S.coarse(state) * 2 + 2).round().to(torch.int8)


def init_state(kind, B, L, gen):
    if kind == 'emu':
        l = L // 2
        return (torch.rand(B, l, l, 4, device=S.DEV, generator=gen) < .5).sum(-1).long()
    return torch.where(torch.rand(B, L, L, device=S.DEV, generator=gen) < .5, 1., -1.)


def micro_sim(L, T, J2, B, gen):
    return S.IsingSim(L, np.full(B, float(T)), float(J2), gen)


def table_sim(net, T, L, B, gen):
    tab = S.Table(net, [float(T)])
    return S.EmuSim(tab, L // 2, np.zeros(B, np.int64), gen)


@torch.no_grad()
def run_quench(sim, kind, B, L, rec_steps, q2, snap_steps=(), n_snap=0, ckpt=None, save_every=240.):
    """Quench from the infinite-temperature state. Records at the given steps (0 = initial state):
    m[nrec, B]; if q2: S[nrec, B, J], s0[nrec, B], s1[nrec, B]; snapshots (categories, first n_snap chains) at snap_steps.
    Resumable through `ckpt` (state, generator state, step, records)."""
    rec_steps = np.asarray(rec_steps, np.int64); snap_steps = np.asarray(sorted(set(int(x) for x in snap_steps)), np.int64)
    if not set(snap_steps.tolist()) <= set(rec_steps.tolist()):
        raise ValueError('snapshot steps must be record steps')
    nrec = len(rec_steps); meter = Q2Meter(L, S.DEV) if q2 else None; l = L // 2
    out = dict(m=torch.zeros(nrec, B))
    if q2:
        out.update(S=torch.zeros(nrec, B, meter.J), s0=torch.zeros(nrec, B), s1=torch.zeros(nrec, B))
    if n_snap:
        out['snap'] = torch.zeros(len(snap_steps), n_snap, l, l, dtype=torch.int8)
    step, r = 0, 0
    if ckpt and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        state = ck['state'].to(S.DEV); state = state.long() if kind == 'emu' else state.float()
        sim.gen.set_state(ck['gen']); step, r = ck['step'], ck['r']; out = ck['out']
    else:
        state = init_state(kind, B, L, sim.gen)
    last = time.time(); smap = {int(s): i for i, s in enumerate(snap_steps)}

    def save():
        if not ckpt:
            return
        tmp = ckpt + '.tmp'
        torch.save(dict(state=state.to(torch.int8).cpu(), gen=sim.gen.get_state(), step=step, r=r, out=out), tmp)
        os.replace(tmp, ckpt)
    t_run0 = step
    while r < nrec:
        if step == rec_steps[r]:
            phi = field_of(kind, state)
            out['m'][r] = phi.mean((1, 2)).float().cpu()
            if q2:
                sh, s0, s1 = meter(phi); out['S'][r] = sh.cpu(); out['s0'][r] = s0.cpu(); out['s1'][r] = s1.cpu()
            if n_snap and step in smap:
                out['snap'][smap[step]] = categories_of(kind, state[:n_snap]).cpu()
            r += 1
            continue
        state = sim.step(state); step += 1
        if step % 64 == 0 and K.due(last, save_every):
            save(); last = time.time()
    K.add_cost(B, (step - t_run0) * sim.unit_sweeps, L)
    if ckpt and os.path.exists(ckpt):
        os.remove(ckpt)
    return {k: v.numpy() for k, v in out.items()}
