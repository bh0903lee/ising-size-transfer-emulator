"""Simulation primitives for the calibration experiment (GPU, torch).

Truth: 2D Ising, heat-bath dynamics, periodic; nearest-neighbour coupling 1 and optional diagonal coupling J2
(two-colour checkerboard for J2=0, four-colour otherwise, so that simultaneously updated sites never interact).
Coarse variable: 2x2 block mean in {-1,-.5,0,.5,1}. Emulator: site-factorized categorical CNN with a 3x3 input,
exactly Z2-equivariant, one step = TAU sweeps; rollouts use an exact lookup table of the network.

All randomness goes through explicit torch generators seeded from named streams; long runs checkpoint and resume.
"""
import hashlib, math, os, time
import numpy as np
import torch
from torch import nn

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TC_NN = 2 / math.log(1 + math.sqrt(2))
TAU = 2


def stream_seed(*labels):
    return int.from_bytes(hashlib.sha256(repr(labels).encode()).digest()[:8], 'little') % (2 ** 62)


def make_gen(*labels):
    g = torch.Generator(device=DEV)
    g.manual_seed(stream_seed(*labels))
    return g


class Emu(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(2, hidden, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                                 nn.Conv2d(hidden, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, 5, 1))

    def raw(self, y, T):
        t = ((1 / T - 1 / TC_NN) * 8)[:, None, None].expand_as(y)
        return self.net(torch.stack([y, t], 1))

    def forward(self, y, T):  # exact Z2 equivariance: p(y'|y) = p(-y'|-y)
        return .5 * (self.raw(y, T) + self.raw(-y, T).flip(1))


def start_kind(B, group=None):
    """0 = cold+, 1 = cold-, 2 = hot; balanced thirds inside every cell of `group` consecutive chains."""
    group = group or B
    j = torch.arange(B, device=DEV) % group
    return torch.where(j < group // 3, 0, torch.where(j < 2 * (group // 3), 1, 2))


def coarse(s):
    B, L, _ = s.shape
    return s.view(B, L // 2, 2, L // 2, 2).mean((2, 4))


class IsingSim:
    """Microscopic truth (or classical surrogate). One step() = one sweep."""
    unit_sweeps = 1

    def __init__(self, L, T, J2, gen):
        self.L, self.J2, self.gen = L, float(J2), gen
        self.b2 = (2 / torch.as_tensor(T, dtype=torch.float32, device=DEV))[:, None, None]
        ii = torch.arange(L, device=DEV)
        if self.J2 == 0:
            par = (ii[:, None] + ii[None, :]) % 2
            self.masks = [(par == a)[None] for a in (0, 1)]
        else:
            if L % 2:
                raise ValueError('four-colour update needs even L')
            self.masks = [((ii[:, None] % 2 == a) & (ii[None, :] % 2 == c))[None] for a in (0, 1) for c in (0, 1)]

    def init(self, B, group=None):
        s = torch.where(torch.rand(B, self.L, self.L, device=DEV, generator=self.gen) < .5, 1., -1.)
        k = start_kind(B, group)
        s[k == 0] = 1.
        s[k == 1] = -1.
        return s

    @torch.no_grad()
    def step(self, s):
        for m in self.masks:
            h = torch.roll(s, 1, 1) + torch.roll(s, -1, 1) + torch.roll(s, 1, 2) + torch.roll(s, -1, 2)
            if self.J2:
                h = h + self.J2 * (torch.roll(s, (1, 1), (1, 2)) + torch.roll(s, (1, -1), (1, 2))
                                   + torch.roll(s, (-1, 1), (1, 2)) + torch.roll(s, (-1, -1), (1, 2)))
            u = torch.rand(s.shape, device=DEV, generator=self.gen)
            s = torch.where(m, torch.where(u < torch.sigmoid(self.b2 * h), 1., -1.), s)
        return s

    def mag(self, s):
        return s.mean((1, 2))

    def pack(self, s):
        return s.to(torch.int8).cpu()

    def unpack(self, x):
        return x.to(DEV).float()


class Table:
    """Exact lookup-table form of the 3x3 emulator for a list of input temperatures."""

    def __init__(self, net, T_list):
        self.T_list = [float(t) for t in T_list]
        n = 5 ** 9
        idx = torch.arange(n, device=DEV)
        digits = torch.stack([(idx // 5 ** k) % 5 for k in range(9)], 1)
        patch = ((digits.float() - 2) / 2).view(n, 3, 3)
        tabs = []
        with torch.no_grad():
            for T in self.T_list:
                cdf = []
                for a in range(0, n, 2 ** 18):
                    p = patch[a:a + 2 ** 18]
                    lg = net(p, torch.full((len(p),), T, device=DEV))[:, :, 1, 1]
                    cdf.append(torch.softmax(lg.double(), 1).cumsum(1)[:, :4].float())
                tabs.append(torch.cat(cdf))
        self.tab = torch.stack(tabs)


class EmuSim:
    """Emulator rollout on the coarse lattice (side l). One step() = one emulator step = TAU sweeps."""
    unit_sweeps = TAU

    def __init__(self, table, l, tidx, gen):
        self.tab, self.l, self.gen = table.tab, l, gen
        self.tidx = torch.as_tensor(tidx, dtype=torch.long, device=DEV)

    def init(self, B, group=None):
        c = torch.randint(0, 5, (B, self.l, self.l), device=DEV, generator=self.gen)
        k = start_kind(B, group)
        c[k == 0] = 4
        c[k == 1] = 0
        return c

    @torch.no_grad()
    def step(self, c):
        ix = torch.zeros_like(c)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ix += torch.roll(c, (-di, -dj), (1, 2)) * 5 ** (3 * (1 + di) + (1 + dj))
        cdf = self.tab[self.tidx[:, None, None].expand_as(ix), ix]
        u = torch.rand(c.shape, device=DEV, generator=self.gen)
        return (u[..., None] > cdf).sum(-1)

    def mag(self, c):
        return (c.float().mean((1, 2)) - 2) / 2

    def pack(self, c):
        return c.to(torch.int8).cpu()

    def unpack(self, x):
        return x.to(DEV).long()


def run_chains(sim, B, burn, nrec, stride, ckpt=None, save_every=240., group=None):
    """Burn `burn` steps, then record the magnetization every `stride` steps, `nrec` times. Returns m[nrec, B] (numpy).
    If `ckpt` is given the run is resumable: state, generator state and progress are saved atomically."""
    out = torch.empty(nrec, B, device=DEV)
    done_burn, r = 0, 0
    if ckpt and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        state = sim.unpack(ck['state']); sim.gen.set_state(ck['gen']); done_burn, r = ck['burn'], ck['r']
        out[:r] = ck['out'].to(DEV)
    else:
        state = sim.init(B, group)
    last = time.time()

    def save():
        if not ckpt:
            return
        tmp = ckpt + '.tmp'
        torch.save(dict(state=sim.pack(state), gen=sim.gen.get_state(), burn=done_burn, r=r, out=out[:r].cpu()), tmp)
        os.replace(tmp, ckpt)

    while done_burn < burn:
        state = sim.step(state); done_burn += 1
        if done_burn % 256 == 0 and time.time() - last > save_every:
            save(); last = time.time()
    while r < nrec:
        for _ in range(stride):
            state = sim.step(state)
        out[r] = sim.mag(state); r += 1
        if r % 16 == 0 and time.time() - last > save_every:
            save(); last = time.time()
    res = out.cpu().numpy()
    if ckpt and os.path.exists(ckpt):
        os.remove(ckpt)
    return res


# ---------------------------------------------------------------- statistics

def tau_int(x, c=6.0):
    """Integrated autocorrelation time of x[nrec, B] in record units, chain-centred. Returns (tau, closed)."""
    n = x.shape[0]
    y = x - x.mean(0)
    f = np.fft.rfft(y, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), n=2 * n, axis=0)[:n].mean(1) / (n - np.arange(n))
    if ac[0] <= 1e-14:
        return float('nan'), False
    rho = ac / ac[0]; tau = .5
    for w in range(1, n // 2):
        tau += rho[w]
        if w >= c * max(tau, .5):
            return float(tau), True
    return float(tau), False


def tau_int_sym(m, c=6.0):
    """Autocorrelation time of the magnetization using <m>=0 by Z2 symmetry (captures sign flips)."""
    n = m.shape[0]
    f = np.fft.rfft(m, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), n=2 * n, axis=0)[:n].mean(1) / (n - np.arange(n))
    rho = ac / ac[0]; tau = .5
    for w in range(1, n // 2):
        tau += rho[w]
        if w >= c * max(tau, .5):
            return float(tau), True
    return float(tau), False


def split_rhat(x):
    n = x.shape[0] // 2
    s = np.concatenate([x[:n], x[-n:]], axis=1)
    w = s.var(0, ddof=1).mean(); b = n * s.mean(0).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / max(w, 1e-30)))


QGRID = np.linspace(.005, .995, 199)


def summarize(m):
    """Compact per-cell summary of a magnetization series m[nrec, chains] (no amplitude factor applied)."""
    m = np.asarray(m, np.float64); m2 = m * m
    t2, closed2 = tau_int(m2); tm, closedm = tau_int_sym(m)
    n, B = m.shape
    ess = n * B / (2 * max(t2, .5)) if closed2 else 0.
    return dict(m2c=m2.mean(0).astype(np.float32), m4c=(m2 * m2).mean(0).astype(np.float32),
                m6c=(m2 ** 3).mean(0).astype(np.float32), mabsc=np.abs(m).mean(0).astype(np.float32),
                absq=np.quantile(np.abs(m), QGRID).astype(np.float32),
                tau_m=np.float32(tm), tau_m_closed=bool(closedm), tau_m2=np.float32(t2), tau_m2_closed=bool(closed2),
                rhat_m2=np.float32(split_rhat(m2)), ess_m2=np.float32(ess), nrec=n, chains=B)


def U4_from(m2c, m4c):
    return 1 - np.mean(m4c) / (3 * np.mean(m2c) ** 2)
