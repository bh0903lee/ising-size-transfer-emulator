"""2D q=3 Potts model: microscopic heat-bath simulator, 2x2 block-count coarse variable, observables, named RNG streams.

Model. H = -J sum_<ij> delta(s_i, s_j), J = 1, s_i in {0, 1, 2}, L x L periodic square lattice, nearest neighbours only.
Exact critical point beta_c J = ln(1 + sqrt 3), Tc = 1 / ln(1 + sqrt 3) = 0.9949728... (Baxter); universality class of the
2D 3-state Potts model: nu = 5/6, beta/nu = 2/15, gamma/nu = 26/15, alpha = 1/3; exact internal energy at Tc in the
thermodynamic limit E/N = -(1 + 1/sqrt 3) (two bonds per site). These constants are used ONLY by the validation script
and the tests (and Tc as the task definition of the protocol / quench temperature), never by a method.

Dynamics. Heat bath (Gibbs sampler) single-site updates in two-colour checkerboard order (nearest neighbours never share a
colour, so a colour update is an exact simultaneous Gibbs update), P(s_i = c) proportional to exp(beta * n_c(i)), n_c(i) =
number of the 4 neighbours in state c. One `step()` = one sweep (colour 0 then colour 1), one uniform per site per colour
(same random-number consumption pattern as studies/headtohead/h2hlib/sim.py::Micro for Ising).
Time unit: one emulator step = TAU = 2 sweeps (identical to the Ising pipeline).

Coarse variable. 2x2 block state COUNTS (n0, n1, n2), n0 + n1 + n2 = 4: 15 categories, encoded as an integer code 0..14 in
the fixed order COMP (n0 descending-major, see below). The counts are a lossless coarse-graining of the block's colour
composition (the analogue of the Ising 2x2 block mean, which is the count of + spins); majority-with-ties would discard
information and break the exact identity below. The global order parameter is EXACTLY a function of the coarse field:
  rho_c = mean over blocks of n_c / 4 = fraction of sites in state c,
  M = sum_c rho_c exp(2 pi i c / 3),   |M|^2 = (3 sum_c rho_c^2 - 1) / 2  in [0, 1].
`m` in this package always means |M| (non-negative), so m^2 = |M|^2 and m^4 = |M|^4 satisfy the bounded-spin moment
constraints m2^2 <= m4 <= m2 of shared/fss/fss.py. The Binder ratio is computed with the SAME estimator as the Ising
pipeline, U4 = 1 - <m^4> / (3 <m^2>^2); for a two-component order parameter its limits are 1/3 (disordered, Gaussian) and
2/3 (ordered) instead of 0 and 2/3 - a definitional difference that does not move crossings and is documented in the
preregistration.
Frames are stored as int8 codes; the 'Ising encoding' y = (code - 2) / 2 (float) is used only as a transport format so that
h2hlib.kernels.train_kernel / heldout_nll / chain_split can be reused unchanged (they decode with (fr - 2) / 2 and use
fr.long() as the target). It carries no meaning; Potts models invert it exactly (code = 2 y + 2).
"""
import math
import os

import numpy as np
import torch

from . import H2H  # noqa: F401  (puts studies/headtohead on sys.path)
from h2hlib.sim import gen, seed_of  # noqa: E402,F401  (named RNG streams: identical rule to the Ising pipeline)

DEV = os.environ.get('H2H_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
Q = 3
TC_POTTS = 1 / math.log(1 + math.sqrt(3))       # exact; task definition / validation only
NU, BETA_NU, GAMMA_NU, ALPHA = 5 / 6, 2 / 15, 26 / 15, 1 / 3
E_TC_INF = -(1 + 1 / math.sqrt(3))              # exact energy per site at Tc, L -> infinity
TAU = 2

# composition table: code -> (n0, n1, n2)
COMP = np.array([(a, b, 4 - a - b) for a in range(4, -1, -1) for b in range(4 - a, -1, -1)], np.int64)
NCAT = len(COMP)                                  # 15
_LUT = np.full(25, -1, np.int64)
for _k, (_a, _b, _c) in enumerate(COMP):
    _LUT[_a * 5 + _b] = _k
PERMS = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)]   # S3; perm p maps colour c -> p[c]


def perm_out(p):
    """Category permutation induced by colour permutation p: index of the composition of p acting on COMP[k].
    (p acts on configurations by s -> p[s]; the count of colour p[c] in the image equals the count of c.)"""
    out = []
    for n in COMP:
        m = [0, 0, 0]
        for c in range(3):
            m[p[c]] = n[c]
        out.append(int(_LUT[m[0] * 5 + m[1]]))
    return out


PERM_OUT = [perm_out(p) for p in PERMS]
CODE_ORDERED = [int(_LUT[4 * 5 + 0]), int(_LUT[0 * 5 + 4])]   # all-0 block, all-1 block


def _tab(dev):
    return torch.as_tensor(COMP, dtype=torch.float32, device=dev) / 4      # [15, 3] fractions


def frac_of(code):
    """code [..., l, l] (long) -> fractions [..., 3, l, l] (float): channel c = n_c / 4."""
    f = _tab(code.device)[code]                                          # [..., l, l, 3]
    return f.movedim(-1, -3)


def coarse_codes(s):
    """Micro states s [B, L, L] (long, 0..2) -> block codes [B, L/2, L/2] (long)."""
    B, L, _ = s.shape
    blk = lambda c: (s == c).view(B, L // 2, 2, L // 2, 2).sum((2, 4))
    lut = torch.as_tensor(_LUT, device=s.device)
    return lut[blk(0) * 5 + blk(1)]


def rho_codes(code):
    """Global colour fractions [B, 3] of a coarse field [B, l, l]."""
    return frac_of(code).mean((-2, -1))


def m2_from_rho(rho):
    return (3 * (rho ** 2).sum(-1) - 1) / 2


def mag_codes(code):
    """|M| [B] of a coarse field (exactly equal to the microscopic |M|)."""
    return m2_from_rho(rho_codes(code)).clamp_min(0).sqrt()


def mag_micro(s):
    rho = torch.stack([(s == c).float().mean((1, 2)) for c in range(3)], -1)
    return m2_from_rho(rho).clamp_min(0).sqrt()


def coarse_energy(code):
    """Coarse bond-overlap proxy per coarse site: -mean_I sum_c f_I,c (f_{I+x},c + f_{I+y},c), f = n/4. The Potts analogue of
    h2hlib.sim.coarse_energy (both emulator and microscopic reference report it with the same estimator from the coarse
    field). Not the microscopic energy."""
    f = frac_of(code)                                                    # [B, 3, l, l]
    return -(f * (torch.roll(f, 1, -2) + torch.roll(f, 1, -1))).sum(-3).mean((-2, -1))


def micro_energy(s):
    """Microscopic energy per site -mean_i [delta(s_i, s_i+x) + delta(s_i, s_i+y)] (reference / validation only)."""
    return -((s == torch.roll(s, 1, 1)).float() + (s == torch.roll(s, 1, 2)).float()).mean((1, 2))


def encode(code):
    """int codes -> transport float y = (code - 2) / 2 (see module docstring)."""
    return (code.float() - 2) / 2


def decode(y):
    return torch.round(y * 2 + 2).long()


class PottsMicro:
    """Heat-bath q=3 Potts reference. T: [B] per chain (protocols call set_T)."""

    def __init__(s, L, T, g):
        if L % 2:
            raise ValueError('checkerboard update needs even L')
        s.L, s.g = L, g; s.dev = g.device
        ii, jj = torch.meshgrid(torch.arange(L, device=s.dev), torch.arange(L, device=s.dev), indexing='ij')
        s.par = ((ii + jj) % 2)[None]
        s.set_T(T)

    def set_T(s, T):
        T = torch.as_tensor(T, dtype=torch.float32, device=s.dev)
        if T.dim() != 1 or not torch.all(T > 0):
            raise ValueError('temperature must be a positive [B] vector')
        s.beta = (1 / T)[:, None, None, None]                            # [B, 1, 1, 1]

    def init(s, B):
        """Chains k%3==0 all colour 0, k%3==1 all colour 1, k%3==2 independent uniform colours (thirds, as the Ising p2 start)."""
        x = torch.randint(0, 3, (B, s.L, s.L), device=s.dev, generator=s.g)
        k = torch.arange(B, device=s.dev) % 3
        x[k == 0] = 0; x[k == 1] = 1
        return x

    def init_random(s, B):
        """Infinite-temperature start (quench)."""
        return torch.randint(0, 3, (B, s.L, s.L), device=s.dev, generator=s.g)

    def cond_probs(s, x):
        """Heat-bath conditional P(s_i = c | neighbours) for every site, [B, 3, L, L]."""
        n = torch.stack([((torch.roll(x, 1, 1) == c).float() + (torch.roll(x, -1, 1) == c).float()
                          + (torch.roll(x, 1, 2) == c).float() + (torch.roll(x, -1, 2) == c).float()) for c in range(3)], 1)
        return torch.softmax(s.beta * n, 1)

    @torch.no_grad()
    def step(s, x):
        for c in (0, 1):
            p = s.cond_probs(x)
            u = torch.rand(x.shape, device=s.dev, generator=s.g)
            new = (u > p[:, 0]).long() + (u > p[:, 0] + p[:, 1]).long()
            x = torch.where(s.par == c, new, x)
        return x
