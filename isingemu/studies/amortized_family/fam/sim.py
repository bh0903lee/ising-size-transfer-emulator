"""Microscopic truth for the family: heat-bath dynamics on a periodic H x W square lattice.

Hamiltonian (array axes [batch, i = row (y), j = column (x)]):
  Ising (s = +-1):   E = - sum_<ij>_x Jx s s' - sum_<ij>_y Jy s s' - sum_<<ij>>_diag J2 s s'
  Potts (q = 3):     same bonds with s s' replaced by delta(s, s')
Jx couples (i, j)-(i, j+1), Jy couples (i, j)-(i+1, j), J2 couples both diagonals (i+-1, j+-1) with the same constant.
With Jx = Jy = 1 this is exactly lib/legacy_core/sim.py (NN coupling 1, diagonal J2).

Update order. One sweep = sequential heat-bath updates of the colour classes. The four-colour classes (i % 2, j % 2)
are independent sets for NN + diagonal couplings (every coupled neighbour differs in the parity of i or j), so a
simultaneous update of one class is an exact product of single-site heat-bath moves and leaves the Boltzmann
distribution invariant. The two-colour checkerboard ((i + j) % 2) is NOT an independent set when J2 != 0 (diagonal
neighbours share the colour); it is kept only as a negative control for the exact-enumeration test.
Unlike the output-structure pilot (two colours for NN), the family always uses four colours, so dynamics at J2 = 0 differ from the pilot's
in the sweep order (equilibrium is the same).

Exact enumeration helpers (enumerate_states, boltzmann, class_update_exact) build the exact transition operator of one
colour-class update from the SAME cond_probs() that step() samples from, without assuming independence.

All per-chain parameters (beta, Jx, Jy, J2) are tensors of shape [B, 1, 1], so one simulator can hold many
temperatures (and, if wanted, systems).
"""
import math

import numpy as np
import torch

from .util import DEV

POTTS_Q = 3
# Half of the bond shifts (each bond counted once in the energy) and the coupling each one carries.
HALF_BONDS = (((0, 1), 'Jx'), ((1, 0), 'Jy'), ((1, 1), 'J2'), ((1, -1), 'J2'))
ALL_BONDS = HALF_BONDS + tuple(((-a, -b), k) for (a, b), k in HALF_BONDS)


def onsager_tc(Jx, Jy):
    """Exact critical temperature of the anisotropic NN Ising model: sinh(2Jx/T) sinh(2Jy/T) = 1 (J2 = 0 only)."""
    f = lambda T: math.sinh(2 * Jx / T) * math.sinh(2 * Jy / T) - 1
    lo, hi = 1e-3, 50.
    for _ in range(200):
        mid = .5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return .5 * (lo + hi)


def colour_masks(H, W, colours, device):
    ii = torch.arange(H, device=device)[:, None]
    jj = torch.arange(W, device=device)[None, :]
    if colours == 4:
        if H % 2 or W % 2:
            raise ValueError('four-colour update needs even H and W')
        return [((ii % 2 == a) & (jj % 2 == c))[None] for a in (0, 1) for c in (0, 1)]
    if colours == 2:
        if (H % 2) or (W % 2):
            raise ValueError('checkerboard needs even H and W')
        return [(((ii + jj) % 2) == a)[None] for a in (0, 1)]
    raise ValueError('colours must be 2 or 4')


def _per_chain(x, B, device, dtype):
    t = torch.as_tensor(x, dtype=dtype, device=device).reshape(-1)
    if t.numel() == 1:
        t = t.expand(B)
    if t.numel() != B:
        raise ValueError('per-chain parameter has wrong length')
    return t.reshape(B, 1, 1).clone()


class LatticeModel:
    """Heat-bath simulator. kind = 'ising' (state float +-1) or 'potts' (state long 0..q-1). One step() = one sweep."""

    def __init__(self, kind, H, W, T, Jx=1., Jy=1., J2=0., colours=4, device=None, dtype=torch.float32,
                 allow_invalid_colouring=False):
        if kind not in ('ising', 'potts'):
            raise ValueError(kind)
        self.kind, self.H, self.W = kind, int(H), int(W)
        self.device, self.dtype = device or DEV, dtype
        Tt = torch.as_tensor(T, dtype=dtype, device=self.device).reshape(-1)
        self.B = Tt.numel()
        self.beta = (1 / Tt).reshape(self.B, 1, 1)
        self.J = dict(Jx=_per_chain(Jx, self.B, self.device, dtype), Jy=_per_chain(Jy, self.B, self.device, dtype),
                      J2=_per_chain(J2, self.B, self.device, dtype))
        if colours == 2 and bool((self.J['J2'] != 0).any()) and not allow_invalid_colouring:
            raise ValueError('two-colour checkerboard is not an independent set when J2 != 0')
        self.colours = colours
        self.masks = colour_masks(self.H, self.W, colours, self.device)
        self.q = 2 if kind == 'ising' else POTTS_Q

    # ------------------------------------------------------------------ local conditionals
    def p_up(self, s):
        """Ising heat-bath probability of s_i = +1 at every site: sigmoid(2 beta h_i), h_i = sum_j J_ij s_j.
        Never depends on the site's own value. Shared by cond_probs() (exact tests) and step() (sampling)."""
        r = lambda a, b: torch.roll(s, (a, b), (1, 2))
        bx, by, b2 = (2 * self.beta * self.J[k] for k in ('Jx', 'Jy', 'J2'))
        h = bx * (r(0, 1) + r(0, -1)) + by * (r(1, 0) + r(-1, 0))
        if bool((self.J['J2'] != 0).any()):
            h = h + b2 * (r(1, 1) + r(1, -1) + r(-1, 1) + r(-1, -1))
        return torch.sigmoid(h)

    def p_up_class(self, s, a, c):
        """p_up() evaluated only on colour class (i % 2 == a, j % 2 == c), as an [B, H/2, W/2] sub-lattice.
        Site (2I + a, 2J + c): its x neighbours are sub-lattice (a, 1 - c) at J and J - 1 (c = 0) or J and J + 1
        (c = 1); likewise for y; diagonal neighbours are sub-lattice (1 - a, 1 - c) at the four combinations."""
        da, dc = (1 if a == 0 else -1), (1 if c == 0 else -1)
        X, Y, D = s[:, a::2, 1 - c::2], s[:, 1 - a::2, c::2], s[:, 1 - a::2, 1 - c::2]
        bx, by, b2 = (2 * self.beta * self.J[k] for k in ('Jx', 'Jy', 'J2'))
        h = bx * (X + torch.roll(X, dc, 2)) + by * (Y + torch.roll(Y, da, 1))
        if bool((self.J['J2'] != 0).any()):
            h = h + b2 * (D + torch.roll(D, da, 1) + torch.roll(D, dc, 2) + torch.roll(D, (da, dc), (1, 2)))
        return torch.sigmoid(h)

    def cond_probs(self, s):
        """Heat-bath probabilities of every possible new value at every site given the current state.
        Returns [B, q, H, W]; Ising classes are ordered (-1, +1). Never depends on the site's own value."""
        if self.kind == 'ising':
            p1 = self.p_up(s)
            return torch.stack([1 - p1, p1], 1)
        w = []
        for k in range(self.q):
            wk = torch.zeros(s.shape, dtype=self.dtype, device=self.device)
            for sh, key in ALL_BONDS:
                wk = wk + self.J[key] * (torch.roll(s, sh, (1, 2)) == k).to(self.dtype)
            w.append(wk)
        return torch.softmax(self.beta[:, None] * torch.stack(w, 1), 1)

    def _from_class(self, idx):
        return (2 * idx - 1).to(self.dtype) if self.kind == 'ising' else idx

    def _to_class(self, s):
        return ((s + 1) / 2).long() if self.kind == 'ising' else s.long()

    @torch.no_grad()
    def step(self, s, g):
        if self.kind == 'ising' and self.colours == 4:
            # fast path: update each colour class on its own strided sub-lattice; p_up_class() equals p_up()
            # restricted to the class (unit-tested), new value = +1 with that probability
            s = s.clone()
            for a, c in ((0, 0), (0, 1), (1, 0), (1, 1)):
                p = self.p_up_class(s, a, c)
                u = torch.rand(p.shape, generator=g, device=self.device, dtype=self.dtype)
                s[:, a::2, c::2] = torch.where(u < p, 1., -1.).to(self.dtype)
            return s
        for m in self.masks:
            p = self.cond_probs(s)
            u = torch.rand(s.shape, generator=g, device=self.device, dtype=self.dtype)
            idx = (u[:, None] > p.cumsum(1)[:, :-1]).sum(1)  # inverse-CDF sample of the class index
            s = torch.where(m, self._from_class(idx), s)
        return s

    def init(self, g, B=None):
        """Start type of chain j is start_types(B)[j] = j % 3: 0 cold (Ising all +1 / Potts state (j//3) % q),
        1 cold (all -1 / next Potts state), 2 hot (uniform). Callers keep chains per temperature a multiple of 3
        so every temperature has equal thirds (asserted in data.py / evaluate.py)."""
        B = B or self.B
        j = torch.arange(B, device=self.device)
        r = torch.randint(0, self.q, (B, self.H, self.W), generator=g, device=self.device)
        cold_state = torch.where(j % 3 == 0, (j // 3) % self.q, (j // 3 + 1) % self.q)
        if self.kind == 'ising':
            cold_state = torch.where(j % 3 == 0, 1, 0)
        r = torch.where((j % 3 == 2)[:, None, None], r, cold_state[:, None, None].expand_as(r))
        return self._from_class(r)

    # ------------------------------------------------------------------ observables
    def energy(self, s):
        """Total energy per chain [B] from the bond sum (independent of cond_probs)."""
        E = torch.zeros(s.shape[0], dtype=self.dtype, device=self.device)
        for sh, k in HALF_BONDS:
            nb = torch.roll(s, sh, (1, 2))
            pair = s * nb if self.kind == 'ising' else (s == nb).to(self.dtype)
            E = E - (self.J[k] * pair).sum((1, 2))
        return E

    def order_sq(self, s):
        """Squared order parameter per chain [B]: Ising m^2, Potts |sum_k exp(2 pi i s / 3)/N|^2."""
        if self.kind == 'ising':
            return s.mean((1, 2)) ** 2
        ang = 2 * math.pi * s.to(self.dtype) / self.q
        return torch.cos(ang).mean((1, 2)) ** 2 + torch.sin(ang).mean((1, 2)) ** 2


def start_types(n):
    """Start type per chain index (0 cold+, 1 cold-, 2 hot); identical convention for micro and emulator chains."""
    return np.arange(n) % 3


# ---------------------------------------------------------------------- coarse graining
_POTTS_COMPOSITIONS = [(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]  # 15 classes


def n_coarse_classes(kind):
    return 5 if kind == 'ising' else len(_POTTS_COMPOSITIONS)


def coarse_codes(s, kind):
    """2 x 2 block coarse variable as an integer class.
    Ising: block mean in {-1,-.5,0,.5,1} -> code 0..4 (code = 2 * mean + 2, same as the output-structure pilot).
    Potts: block composition (n0, n1, n2), n0 + n1 + n2 = 4 -> index into _POTTS_COMPOSITIONS (15 classes)."""
    B, H, W = s.shape
    if kind == 'ising':
        return ((s.reshape(B, H // 2, 2, W // 2, 2).sum((2, 4)) + 4) / 2).round().to(torch.int8)
    oh = torch.nn.functional.one_hot(s.long(), POTTS_Q).reshape(B, H // 2, 2, W // 2, 2, POTTS_Q).sum((2, 4))
    lut = torch.full((5, 5), -1, dtype=torch.long, device=s.device)
    for c, (a, b, _) in enumerate(_POTTS_COMPOSITIONS):
        lut[a, b] = c
    return lut[oh[..., 0], oh[..., 1]].to(torch.int8)


def ising_code_to_value(code):
    """Ising coarse code 0..4 -> block mean value in [-1, 1]."""
    return (code.float() - 2) / 2


# ---------------------------------------------------------------------- exact enumeration
def enumerate_states(kind, H, W, dtype=torch.float64):
    """All q^(H W) states on CPU. Returns (states [N, H, W], digits [N, H*W] long); site k = i * W + j, index =
    sum_k digit_k q^k; Ising digit 0 <-> -1, 1 <-> +1."""
    q = 2 if kind == 'ising' else POTTS_Q
    n = H * W
    N = q ** n
    idx = torch.arange(N)
    digits = torch.stack([(idx // q ** k) % q for k in range(n)], 1)
    st = digits.view(N, H, W)
    st = (2 * st - 1).to(dtype) if kind == 'ising' else st
    return st, digits


def boltzmann(model, states):
    """Exact Boltzmann distribution over enumerated states (model holds B = 1 chain; parameters broadcast)."""
    E = torch.cat([model.energy(states[a:a + 65536]) for a in range(0, len(states), 65536)])
    lw = -model.beta.reshape(()) * E
    lw = lw - lw.max()
    p = torch.exp(lw)
    return p / p.sum()


def class_update_exact(model, states, digits, p, mask):
    """Apply the exact operator of one simultaneous heat-bath update of all sites in `mask` to distribution p.

    p'(s') = sum_s p(s) prod_{i in mask} P_i(s'_i | s), with P_i taken from model.cond_probs(s) at the OLD state s
    (exactly what step() does). No independence assumption is made, so an invalid colouring shows up as a
    non-stationary operator.
    """
    q = model.q
    sites = torch.nonzero(mask.reshape(-1)).reshape(-1)
    c = len(sites)
    N = len(states)
    pw = q ** sites  # place value of each class site
    base = (digits * (q ** torch.arange(digits.shape[1]))).sum(1) - (digits[:, sites] * pw).sum(1)  # index with class digits zeroed
    a = torch.arange(q ** c)
    new_dig = torch.stack([(a // q ** k) % q for k in range(c)], 1)  # [q^c, c]
    offs = (new_dig * pw).sum(1)
    out = torch.zeros(N, dtype=p.dtype)
    for lo in range(0, N, 8192):
        cp = model.cond_probs(states[lo:lo + 8192])  # [n, q, H, W]
        cp = cp.reshape(cp.shape[0], q, -1)[:, :, sites]  # [n, q, c]
        prob = torch.ones(cp.shape[0], q ** c, dtype=p.dtype)
        for k in range(c):
            prob = prob * cp[:, new_dig[:, k], k]
        tgt = base[lo:lo + 8192, None] + offs[None]
        out.index_add_(0, tgt.reshape(-1), (p[lo:lo + 8192, None] * prob).reshape(-1))
    return out


def exact_stationarity(kind, H, W, T, Jx, Jy, J2, colours=4):
    """Max |p' - pi| (and relative to max pi) after each colour-class update and after a full sweep, starting from the
    exact Boltzmann distribution pi. Returns dict(per_class=[...], sweep=..., pi_max=..., mass_error=...)."""
    model = LatticeModel(kind, H, W, T=[T], Jx=Jx, Jy=Jy, J2=J2, colours=colours, device='cpu',
                         dtype=torch.float64, allow_invalid_colouring=True)
    states, digits = enumerate_states(kind, H, W)
    pi = boltzmann(model, states)
    per, p = [], pi.clone()
    for m in model.masks:
        per.append(float((class_update_exact(model, states, digits, pi, m[0]) - pi).abs().max()))
        p = class_update_exact(model, states, digits, p, m[0])
    return dict(per_class=per, sweep=float((p - pi).abs().max()), pi_max=float(pi.max()),
                mass_error=float(abs(p.sum() - 1)), n_states=len(states))


def exact_energy_distribution(kind, H, W, T, Jx, Jy, J2):
    """Exact distribution of the energy (rounded to 1e-6) -> (values ndarray, probs ndarray)."""
    model = LatticeModel(kind, H, W, T=[T], Jx=Jx, Jy=Jy, J2=J2, device='cpu', dtype=torch.float64)
    states, _ = enumerate_states(kind, H, W)
    pi = boltzmann(model, states).numpy()
    E = np.round(model.energy(states).numpy(), 6)
    vals, inv = np.unique(E, return_inverse=True)
    return vals, np.bincount(inv, weights=pi)
