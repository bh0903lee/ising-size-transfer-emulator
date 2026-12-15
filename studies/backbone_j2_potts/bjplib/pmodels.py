"""Potts versions of the two alternative backbones of N3 (dilated ResNet 'dilres', message-passing 'mpnn').

NUMERICAL file (hashed into every candidate / net / rollout identity of the Potts task).

Construction: a PottsBackbone IS a pottslib.emu.PottsEmu (the Potts emulator of the paper) whose convolutional trunk
`net` is replaced by the BODY of the corresponding N3 model (mlblib.models.DilResKernel / MPNNKernel, unchanged code).
So, exactly as in N3 for the Ising tasks, everything except the backbone is the emulator's own frozen code path:
  * input map (PottsEmu.raw): 3 colour-fraction channels of the current frame, t = 8 (1/T - 1/centre) with the
    contract-derived centre, 3 'vis' channels, the known-site mask, the 4-stage one-hot  -> 12 channels;
  * output: 15-category block-count variable, four-colour staged autoregression, exact joint likelihood
    (PottsEmu.nll / nll_per_chain), staged sampler (PottsEmu.step_codes / step), exact S3 symmetrisation
    (PottsEmu._sym, mean over the 6 colour permutations), periodic boundary, hist = 1, chunking by MAX_SITES;
  * training loop, chain split, candidate grid, rollout_val selection, rollout engines: pottslib.select /
    pottslib.rollout / h2hlib.kernels, called with a factory of this class.
What differs from PottsEmu: the trunk (receptive field / context) and, as in N3, the training-noise axis.

Trunk reuse without modifying mlblib: the N3 model is constructed with its own constructor, then its first layer
(8 Ising input channels) and its last layer (5 Ising levels) are REPLACED by layers with the Potts widths (12 inputs,
15 outputs); the trunk is called through its unchanged `body(x)` method (dilated residual stack / encoder + unshared
message-passing steps + per-site LayerNorm + decoder, incl. activation checkpointing and optional torch.compile).

Training memory (execution option, not architecture; PLAN.md section 9.1): train_ckpt_sites = n > 0 evaluates the
symmetrised logits, while gradients are being recorded, in consecutive chain chunks of at most n coarse sites, each
chunk under activation checkpointing (torch.utils.checkpoint, use_reentrant=False): only the chunk inputs are kept and
the chunk's forward is recomputed during backward. The function and the gradient are mathematically unchanged (chains
are independent: no batch statistics anywhere); peak training memory becomes about one chunk's activations instead of
the whole batch's. No random numbers are drawn inside forward. Evaluation (no grad) is unaffected.

Training noise (the N3 axis; GNS / Stachenfeld et al.): while model.training, each input-history site is replaced with
probability `noise` by a category drawn uniformly from the 15 block-count categories (N3: uniformly from the 5 Ising
levels). Teacher-forced current-frame values are never corrupted; eval mode never corrupts. The global torch RNG is
used (train_candidate seeds it with torch.manual_seed(seed) before the factory), so training is deterministic.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import use_mlb, use_potts

use_mlb(); use_potts()
from mlblib import models as MM  # noqa: E402
from pottslib.emu import PottsEmu, VARIANTS  # noqa: E402
from pottslib.sim import NCAT, encode  # noqa: E402

AR = 4                      # staged output of the paper's emulator (controlled factor, as in N3)
CIN = 3 + 1 + (3 + 1 + AR)  # PottsEmu.raw channel count for hist = 1, ar = 4


class _Trunk(nn.Module):
    """x [B, CIN, l, l] -> logits [B, NCAT, l, l] through the unchanged mlblib body."""

    def __init__(s, k):
        super().__init__(); s.k = k

    def forward(s, x):
        return s.k.body(x)


def _trunk(arch):
    a = {k: v for k, v in arch.items() if k not in ('family', 'noise')}; fam = arch['family']
    if a.get('ar', AR) != AR:
        raise ValueError('the Potts backbones keep the 4-stage output of the emulator (ar = 4)')
    a.pop('ar', None)
    k = MM.FAMILIES[fam](ar=AR, noise=0., **a)          # noise is handled by PottsBackbone.nll (Potts categories)
    w = k.width
    if fam == 'dilres':
        k.enc = nn.Conv2d(CIN, w, 1)
    elif fam == 'mpnn':
        k.enc1 = nn.Conv2d(CIN, w, 1)
    else:
        raise ValueError(f'unknown family {fam}')
    k.dec[-1] = nn.Conv2d(w, NCAT, 1)
    k.cin = CIN
    return k


class PottsBackbone(PottsEmu):
    train_ckpt_sites = 0

    def __init__(s, arch, noise=0., centre=1.0):
        super().__init__(hist=1, rf=3, ar=AR, hidden=1, centre=centre)   # placeholder trunk, replaced below
        s.arch_cfg = dict(arch); s.noise = float(noise); s.family = arch['family']
        s.net = _Trunk(_trunk(arch))
        s.rf = None                                                     # not a 3x3 / 5x5 model; see radius

    @property
    def radius(s):
        return s.net.k.radius

    def forward(s, F, T, V=None, known=None, stg=None):
        n = int(s.train_ckpt_sites or 0)
        if not (n > 0 and torch.is_grad_enabled()):
            return super().forward(F, T, V, known, stg)
        B = F.shape[0]; cb = max(1, n // (F.shape[-1] * F.shape[-2]))
        return torch.cat([checkpoint(s._sym, F[a:a + cb], T[a:a + cb], None if V is None else V[a:a + cb], known, stg, use_reentrant=False)
                          for a in range(0, B, cb)], 0)

    @property
    def n_params(s):
        return sum(p.numel() for p in s.parameters())

    def corrupt(s, ys):
        """ys: transport-encoded codes [B, hist, l, l]. Training only."""
        if not (s.training and s.noise > 0):
            return ys
        m = torch.rand(ys.shape, device=ys.device) < s.noise
        r = encode(torch.randint(0, NCAT, ys.shape, device=ys.device)).to(ys.dtype)
        return torch.where(m, r, ys)

    def nll(s, ys, T, tgt):
        return super().nll(s.corrupt(ys), T, tgt)

    def arch(s):
        return dict(s.arch_cfg, noise=s.noise, ar=AR, centre=float(s.centre))


def build(arch, noise, centre, max_sites=None, train_ckpt_sites=0):
    """Model on the current device. max_sites: PottsEmu.MAX_SITES override (execution option; None = PottsEmu default);
    train_ckpt_sites: chunked activation checkpointing while training (execution option; 0 = off)."""
    from pottslib.sim import DEV
    m = PottsBackbone(arch, noise, centre)
    if max_sites:
        m.MAX_SITES = int(max_sites)
    m.train_ckpt_sites = int(train_ckpt_sites or 0)
    return m.to(DEV)


def emulator_params(variant='AR4-RF5', hidden=64):
    """Parameter count of the Potts emulator structure the budget is measured against (structure = cfg entry)."""
    e = PottsEmu(hist=1, hidden=hidden, centre=1.0, **VARIANTS[variant])
    return sum(p.numel() for p in e.parameters())
