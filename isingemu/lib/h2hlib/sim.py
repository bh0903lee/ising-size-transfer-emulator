"""Microscopic reference simulator, coarse-graining and named RNG streams.

Dynamics: heat-bath (Glauber) single-spin updates of the 2D Ising model on an L x L periodic lattice, coupling 1 to the 4
nearest neighbours and J2 to the 4 diagonal neighbours. One `step()` = one sweep. Update order:
  * J2 == 0: two-colour checkerboard (colour 0 then 1). This is operation-for-operation identical to
    coarse_emulator.Micro (verified bitwise in tests/matched_comparison/test_sim.py), so the default NN dynamics and
    time unit are exactly those the output-structure pilot emulators were trained on.
  * J2 != 0: four-colour (i%2, j%2) update, colours (0,0),(0,1),(1,0),(1,1) - the same rule as legacy_core/sim.py,
    because diagonal neighbours share a checkerboard colour. Needs even L.

Temperature input. `T` is either one value per chain (shape [B]) or a per-site field (shape [B, L, L]).
  mode='site' (default): site i is updated with its own inverse temperature, P(s_i = +1) = sigmoid(2 beta_i h_i).
      Each site is attached to its own bath; with a non-uniform field this is a non-equilibrium steady state (heat flows),
      which is what a local kernel with a per-site temperature input represents.
  mode='bond': equilibrium Gibbs measure of H/T with bond couplings K_ij = J_ij (beta_i + beta_j) / 2,
      P(s_i = +1) = sigmoid(2 sum_j K_ij s_j). Each single-colour update is a Gibbs (heat-bath) update: it is reversible
      with respect to that Gibbs measure, and so the full fixed-order sweep PRESERVES it (stationarity, checked against
      exact enumeration in tests). The fixed-order sweep itself is NOT detailed-balanced (2x2 enumeration:
      max|pi_i P_ij - pi_j P_ji| = 8.5e-3 while max|pi P - pi| = 1e-16); the same holds for the homogeneous model.
      The reference dynamics is therefore 'fixed-order checkerboard heat bath', and time units / dynamic exponents are
      those of that dynamics, not of a random-site or reversible sweep.
  For a uniform field both modes reduce to the homogeneous model (site mode bitwise; bond mode up to float rounding).

Clamped sites (optional fixed boundary). `clamp=(mask[L, L] bool, value)` holds the masked spins at `value` (+1/-1) at all
times (re-imposed after every colour update and at initialisation). A clamped strip in a periodic lattice acts as a fixed
wall on both of its sides.

Time unit: one emulator step = TAU = 2 sweeps (as in coarse_emulator). All time-dependent protocols are defined on TAU blocks.
"""
import hashlib
import math
import os

import numpy as np
import torch

DEV = os.environ.get('H2H_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
TC_NN = 2 / math.log(1 + math.sqrt(2))   # exact NN critical temperature; used only as the emulator's feature centre
TAU = 2


def seed_of(*lab):
    """Deterministic 62-bit seed of a label tuple (same rule as coarse_emulator.gen)."""
    return int.from_bytes(hashlib.sha256(repr(lab).encode()).digest()[:8], 'little') % 2 ** 62


def gen(*lab, device=None):
    """Named torch RNG stream; gen(*lab) on cuda equals coarse_emulator.gen(*lab)."""
    g = torch.Generator(device=device or DEV)
    g.manual_seed(seed_of(*lab))
    return g


class Micro:
    def __init__(s, L, T, g, J2=0., mode='site', clamp=None):
        if mode not in ('site', 'bond'):
            raise ValueError('mode must be site or bond')
        if J2 != 0 and L % 2:
            raise ValueError('four-colour update needs even L')
        s.L, s.g, s.J2, s.mode = L, g, float(J2), mode
        s.dev = g.device
        ii, jj = torch.meshgrid(torch.arange(L, device=s.dev), torch.arange(L, device=s.dev), indexing='ij')
        if s.J2 == 0:
            s.par = ((ii + jj) % 2)[None]
            s.colours = [s.par == 0, s.par == 1]
        else:
            lab = ((ii % 2) * 2 + (jj % 2))[None]
            s.colours = [lab == c for c in range(4)]
        s.clamp = None
        if clamp is not None:
            m, v = clamp
            s.clamp = (torch.as_tensor(m, dtype=torch.bool, device=s.dev)[None], float(v))
        s.set_T(T)

    def set_T(s, T):
        """Change the temperature (used by protocols). T: [B] per chain, [L, L] one map for all chains, or [B, L, L]."""
        T = torch.as_tensor(T, dtype=torch.float32, device=s.dev)
        if not torch.all(T > 0):
            raise ValueError('temperatures must be positive')
        if T.dim() == 1:
            s.beta = (1 / T)[:, None, None]          # identical expression to coarse_emulator.Micro (beta [B, 1, 1])
        elif T.dim() == 2 and tuple(T.shape) == (s.L, s.L):
            s.beta = (1 / T)[None]
        elif T.dim() == 3 and tuple(T.shape[1:]) == (s.L, s.L):
            s.beta = 1 / T
        else:
            raise ValueError(f'temperature must have shape [B], [L, L] or [B, L, L]; got {tuple(T.shape)}')

    def _clamp(s, x):
        return x if s.clamp is None else torch.where(s.clamp[0], torch.full_like(x, s.clamp[1]), x)

    def init(s, B):
        """coarse_emulator initial condition: chains k%3==0 all +1, k%3==1 all -1, k%3==2 random (same RNG use as coarse_emulator.Micro.init)."""
        x = (torch.randint(0, 2, (B, s.L, s.L), device=s.dev, generator=s.g) * 2 - 1).float()
        k = torch.arange(B, device=s.dev) % 3
        x[k == 0] = 1.
        x[k == 1] = -1.
        return s._clamp(x)

    def init_random(s, B):
        """Infinite-temperature start (critical quench): every spin independent +-1."""
        x = (torch.randint(0, 2, (B, s.L, s.L), device=s.dev, generator=s.g) * 2 - 1).float()
        return s._clamp(x)

    def _field(s, x):
        r = lambda a, b: torch.roll(x, (a, b), (1, 2))
        if s.mode == 'site':
            h = torch.roll(x, 1, 1) + torch.roll(x, -1, 1) + torch.roll(x, 1, 2) + torch.roll(x, -1, 2)
            if s.J2:
                h = h + s.J2 * (r(1, 1) + r(1, -1) + r(-1, 1) + r(-1, -1))
            return 2 * s.beta * h
        be = s.beta.expand(-1, s.L, s.L)
        rb = lambda a, b: torch.roll(be, (a, b), (1, 2))
        K = sum(.5 * (be + rb(a, b)) * r(a, b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        if s.J2:
            K = K + s.J2 * sum(.5 * (be + rb(a, b)) * r(a, b) for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)))
        return 2 * K

    @torch.no_grad()
    def step(s, x):
        if s.J2 == 0 and s.mode == 'site':
            for c in (0, 1):   # operation-for-operation coarse_emulator.Micro.step
                h = torch.roll(x, 1, 1) + torch.roll(x, -1, 1) + torch.roll(x, 1, 2) + torch.roll(x, -1, 2)
                new = (torch.rand(x.shape, device=s.dev, generator=s.g) < torch.sigmoid(2 * s.beta * h)).float() * 2 - 1
                x = torch.where(s.par == c, new, x)
                x = s._clamp(x)
            return x
        for m in s.colours:
            new = (torch.rand(x.shape, device=s.dev, generator=s.g) < torch.sigmoid(s._field(x))).float() * 2 - 1
            x = s._clamp(torch.where(m, new, x))
        return x


def coarse(x):
    """2x2 block mean (values in {-1, -.5, 0, .5, 1}); identical to coarse_emulator.coarse."""
    B, L, _ = x.shape
    return x.view(B, L // 2, 2, L // 2, 2).mean((2, 4))


def coarse_energy(y):
    """Coarse bond-energy proxy per coarse site: -mean_I y_I (y_{I+x} + y_{I+y}) on the periodic coarse lattice.
    The emulator state is the coarse field only, so this is the energy-like observable that BOTH the emulator and the
    microscopic reference (applied to coarse(x)) can report with the same estimator. It is not the microscopic energy."""
    return -(y * (torch.roll(y, 1, 1) + torch.roll(y, 1, 2))).mean((1, 2))


def micro_energy(x, J2=0.):
    """Microscopic energy per site (reference only; the emulator cannot report it)."""
    e = x * (torch.roll(x, 1, 1) + torch.roll(x, 1, 2))
    if J2:
        e = e + J2 * x * (torch.roll(x, (1, 1), (1, 2)) + torch.roll(x, (1, -1), (1, 2)))
    return -e.mean((1, 2))
