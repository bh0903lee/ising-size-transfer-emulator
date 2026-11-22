"""Conditional C4r5 emulator and amortised set encoder (Ising family).

CondEmu is the output-structure pilot's best structure C4r5 (lib/coarse_emulator.py: four-colour staged output, 5 x 5 receptive field,
one history frame, exact Z2 symmetrisation), conditioned on c = [t(T), z]:
  * c enters the first convolution as constant channels (as T does in the pilot), and
  * FiLM (per-channel scale and shift) on the three hidden layers; the FiLM head is zero-initialised, so at
    initialisation the network is the pilot's C4r5 with extra constant input channels.
t(T) = (1/T - 1/TC_NN) * 8 (the pilot's temperature feature, the same for every system).

Conditioning modes (FamilyModel.mode; MODES below is the single source of the information contract)
  oracle               z = code_true(system): true couplings normalised to the training box (upper-bound control).
  oracle_tref          z = [code_true, t(Tref_small)]: oracle plus the small-size Tc reference (control).
  amortised            z = SetEncoder(context); element = (y_t, y_{t+1}) frame pair + feature t(T) of its absolute
                       temperature. Context temperatures are Tref_small * (1 + fixed offsets), so the encoder DOES see
                       Tref_small through them; it never sees couplings or system names.
  amortised_tonly      same encoder, frames replaced by zeros: z can only use the context temperatures (= Tref_small).
                       Control: how much of `amortised` is explained by Tref alone.
  amortised_framesonly same encoder, temperature feature replaced by the context offset T / Tref_small - 1 (a fixed
                       design constant, identical for every system): z sees only trajectories, never Tref.
The emulator itself always receives the absolute query temperature t(T) of the step it predicts (task input).

Z2: the emulator satisfies p(y' | y, c) = p(-y' | -y, c) exactly; the encoder is invariant to flipping any context
element (phi(x) and phi(-x) are averaged, hand statistics are even), so z is Z2-invariant.
Set encoder: z = rho( mean_e psi(e) ), so z is exactly invariant to permutations of the context elements and
accepts any number of elements and any mix of sizes (per-element global pooling).
"""
import torch
from torch import nn

from .util import TC_NN

N_STATS = 8


def t_feature(T):
    return (1 / T - 1 / TC_NN) * 8


def stage_masks(l, ar, device):
    ii, jj = torch.meshgrid(torch.arange(l, device=device), torch.arange(l, device=device), indexing='ij')
    lab = torch.zeros_like(ii) if ar == 1 else ((ii + jj) % 2 if ar == 2 else (ii % 2) * 2 + (jj % 2))
    return [(lab == s).float()[None] for s in range(ar)]


class CondEmu(nn.Module):
    def __init__(self, cond_dim, hidden=64, rf=5, ar=4, n_classes=5):
        super().__init__()
        if n_classes != 5:
            raise NotImplementedError('only the Ising coarse variable (5 classes) has an emulator; Potts is sim-only')
        self.ar, self.rf, self.hidden, self.cond_dim = ar, rf, hidden, cond_dim
        cin = 1 + cond_dim + (2 + ar if ar > 1 else 0)
        convs = [nn.Conv2d(cin, hidden, 3, padding=1, padding_mode='circular')]
        if rf == 5:
            convs.append(nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode='circular'))
        convs.append(nn.Conv2d(hidden, hidden, 1))
        self.convs = nn.ModuleList(convs)
        self.out = nn.Conv2d(hidden, n_classes, 1)
        self.film = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, 2 * hidden * len(convs)))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def raw(self, ys, c, vis, known, stg):
        B, _, l, _ = ys.shape
        x = [ys, c[:, :, None, None].expand(-1, -1, l, l)]
        if self.ar > 1:
            x += [vis[:, None], known[:, None].expand(B, 1, l, l), stg[None].expand(B, -1, l, l)]
        h = torch.cat(x, 1)
        fm = self.film(c).view(B, len(self.convs), 2, self.hidden)
        for k, conv in enumerate(self.convs):
            h = conv(h)
            h = h * (1 + fm[:, k, 0, :, None, None]) + fm[:, k, 1, :, None, None]
            h = nn.functional.silu(h)
        return self.out(h)

    def forward(self, ys, c, vis=None, known=None, stg=None):
        """Exactly Z2-symmetrised logits: .5 * (raw(y) + flip_classes(raw(-y))); both branches in one batched pass."""
        B = ys.shape[0]
        v2 = None if vis is None else torch.cat([vis, -vis])
        r = self.raw(torch.cat([ys, -ys]), torch.cat([c, c]), v2, known, stg)
        return .5 * (r[:B] + r[B:].flip(1))

    def stages(self, l, device):
        out, known = [], None
        for k, m in enumerate(stage_masks(l, self.ar, device)):
            known = torch.zeros_like(m) if known is None else known
            oh = torch.zeros(self.ar, 1, 1, device=device)
            oh[k] = 1
            out.append((m, known.clone(), oh))
            known = known + m
        return out

    def nll_sites(self, ys, c, tgt):
        """Per-sample mean per-site NLL [B] of the staged model (exact joint likelihood). tgt: codes 0..4 [B, l, l]."""
        if self.ar == 1:
            return nn.functional.cross_entropy(self(ys, c), tgt, reduction='none').mean((1, 2))
        yn = (tgt.float() - 2) / 2
        tot = 0.
        for m, known, oh in self.stages(ys.shape[-1], ys.device):
            ce = nn.functional.cross_entropy(self(ys, c, yn * known, known, oh), tgt, reduction='none')
            tot = tot + (ce * m).mean((1, 2))
        return tot

    @torch.no_grad()
    def step(self, ys, c, g):
        """One emulator step (TAU sweeps). ys: values in [-1, 1], [B, 1, l, l]. Returns new values [B, l, l]."""
        def samp(lg):
            p = torch.softmax(lg.float(), 1)
            u = torch.rand(p[:, 0].shape, generator=g, device=p.device)
            return ((u[:, None] > p.cumsum(1)[:, :-1]).sum(1).float() - 2) / 2
        if self.ar == 1:
            return samp(self(ys, c))
        y = torch.zeros_like(ys[:, 0])
        for m, known, oh in self.stages(ys.shape[-1], ys.device):
            y = y + samp(self(ys, c, y, known, oh)) * m[0]
        return y


def element_stats(a, b):
    """Z2-even hand statistics of a coarse frame pair (a = y_t, b = y_{t+1}), values in [-1, 1]: [n, N_STATS]."""
    ma, mb = a.mean((1, 2)), b.mean((1, 2))
    cx = (a * torch.roll(a, 1, 2)).mean((1, 2))
    cy = (a * torch.roll(a, 1, 1)).mean((1, 2))
    cd = .5 * ((a * torch.roll(a, (1, 1), (1, 2))).mean((1, 2)) + (a * torch.roll(a, (1, -1), (1, 2))).mean((1, 2)))
    return torch.stack([ma * ma, ma.abs(), ma * mb, cx, cy, cd, (a * b).mean((1, 2)), (a * a).mean((1, 2))], 1)


class SetEncoder(nn.Module):
    def __init__(self, z_dim, width=32):
        super().__init__()
        self.z_dim = z_dim
        self.phi = nn.Sequential(nn.Conv2d(2, width, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                                 nn.Conv2d(width, width, 3, padding=1, padding_mode='circular'), nn.SiLU())
        self.psi = nn.Sequential(nn.Linear(width + N_STATS + 1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.rho = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, z_dim))

    def elements(self, pairs, feat):
        """Per-element embeddings [n, width]. pairs: [n, 2, l, l] values in [-1, 1]; feat: [n] scalar temperature
        feature chosen by the mode (see context_view)."""
        f = .5 * (self.phi(pairs).mean((2, 3)) + self.phi(-pairs).mean((2, 3)))
        return self.psi(torch.cat([f, element_stats(pairs[:, 0], pairs[:, 1]), feat[:, None]], 1))

    def forward(self, groups):
        """groups: list of (pairs [n_k, 2, l_k, l_k], feat [n_k]) belonging to ONE system (sizes may differ).
        Returns z [z_dim]; exactly invariant to the order of elements within and across groups."""
        e = torch.cat([self.elements(p, T) for p, T in groups], 0)
        return self.rho(e.mean(0))


MODES = {
    'oracle': dict(code='oracle', sees='true couplings (Jy, J2), normalised'),
    'oracle_tref': dict(code='oracle', sees='true couplings + t(Tref_small)'),
    'amortised': dict(code='encoder', frames=True, temp='absolute', sees='context frame pairs + absolute context T '
                      '(hence Tref_small)'),
    'amortised_tonly': dict(code='encoder', frames=False, temp='absolute', sees='context temperatures only '
                            '(frames zeroed) = Tref_small'),
    'amortised_framesonly': dict(code='encoder', frames=True, temp='offset', sees='context frame pairs + offsets '
                                 'T/Tref_small - 1 (no Tref)'),
}
OFFSET_SCALE = 10.


def context_view(mode, pairs, T, Tref):
    """The ONLY place where context data are turned into encoder input; enforces the mode's information view.
    pairs [n, 2, l, l] values; T [n] absolute context temperatures; Tref scalar. Returns (pairs', feat)."""
    spec = MODES[mode]
    if spec['code'] != 'encoder':
        raise ValueError('oracle modes take no context')
    p = pairs if spec['frames'] else torch.zeros_like(pairs)
    feat = t_feature(T) if spec['temp'] == 'absolute' else (T / Tref - 1) * OFFSET_SCALE
    return p, feat


def oracle_code(mode, code, Tref):
    spec = MODES[mode]
    if spec['code'] != 'oracle':
        raise ValueError('encoder modes take no couplings')
    c = torch.as_tensor(code, dtype=torch.float32)
    if mode == 'oracle_tref':
        c = torch.cat([c, t_feature(torch.tensor([float(Tref)]))])
    return c


class FamilyModel(nn.Module):
    def __init__(self, mode, z_dim=4, hidden=64, rf=5, ar=4, enc_width=32, oracle_dim=2):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.is_oracle = MODES[mode]['code'] == 'oracle'
        self.z_dim = (oracle_dim + (mode == 'oracle_tref')) if self.is_oracle else z_dim
        self.emu = CondEmu(1 + self.z_dim, hidden, rf, ar)
        self.encoder = None if self.is_oracle else SetEncoder(z_dim, enc_width)

    def system_code(self, oracle_code=None, context=None):
        """z for one system. Oracle modes: oracle_code (from model.oracle_code); encoder modes: context groups built
        with context_view(). The other argument must be None, which makes the information used explicit."""
        if self.is_oracle:
            if oracle_code is None or context is not None:
                raise ValueError('oracle mode uses exactly the true code')
            return oracle_code
        if context is None or oracle_code is not None:
            raise ValueError('amortised mode uses exactly a context set (no couplings)')
        return self.encoder(context)

    @staticmethod
    def cond(T, z):
        """Per-sample conditioning vector [B, 1 + z_dim]; z: [z_dim] (broadcast) or [B, z_dim]."""
        z = z.expand(T.shape[0], -1) if z.dim() == 1 else z
        return torch.cat([t_feature(T)[:, None], z], 1)
