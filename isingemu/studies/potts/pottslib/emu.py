"""PottsEmu: the paper's final emulator family (coarse_emulator.Emu, variant C4r5 = AR4-RF5, hidden 64, H1) adapted
to the 15-category Potts block-count variable.

What is kept identical to coarse_emulator.Emu / h2hlib.kernels.Staged (line by line):
  * layers: Conv3x3(cin, 64, circular) SiLU [Conv3x3(64, 64, circular) SiLU if rf = 5] Conv1x1 SiLU Conv1x1(-> categories);
  * staged output: ar = 4 four-colour (i%2, j%2) stages from h2hlib.kernels.stage_masks; later stages see the already
    sampled values of earlier stages ('vis', zero on unknown sites), the known-site mask and a one-hot stage indicator;
    exact joint likelihood = sum of per-stage masked cross entropies (mean per site);
  * temperature channel t = 8 (1/T - 1/centre) as a constant map;
  * symmetrisation by averaging logits over the symmetry group of the model, here S3 (6 colour permutations) instead of
    Z2: logit_k(y) = mean_p raw(p y)[p k]  =>  p(p y' | p y) = p(y' | y) exactly.
What changes (forced by the variable): input = 3 fraction channels n_c/4 per history frame (and 3 'vis' channels), output
= 15 logits. Temperature centre: a contract-derived constant (the pilot centre c0, truth-free) instead of the exact Tc -
any constant is absorbed exactly by the first-layer bias (h2hlib.kernels docstring), so this only removes an oracle
appearance.
Interface: the h2hlib KERNEL INTERFACE (hist, step(ys, T, g), nll(ys, T, tgt), nll_per_chain) with the transport encoding
ys = (code - 2) / 2 (pottslib.sim docstring), so h2hlib.kernels.train_kernel / heldout_nll / validation_nll run unchanged.
"""
import torch
from torch import nn

from .sim import NCAT, PERM_OUT, PERMS, decode, encode, frac_of
from h2hlib.kernels import stage_masks  # noqa: E402

VARIANTS = {'AR4-RF5': dict(ar=4, rf=5), 'AR1-RF3': dict(ar=1, rf=3), 'AR4-RF3': dict(ar=4, rf=3)}


class PottsEmu(nn.Module):
    def __init__(s, hist=1, rf=5, ar=4, hidden=64, centre=1.0):
        super().__init__()
        if rf not in (3, 5) or ar not in (1, 2, 4):
            raise ValueError('rf in {3, 5}, ar in {1, 2, 4}')
        s.hist, s.ar, s.rf = hist, ar, rf
        s.register_buffer('centre', torch.tensor(float(centre)))
        cin = 3 * hist + 1 + (3 + 1 + ar if ar > 1 else 0)
        L = [nn.Conv2d(cin, hidden, 3, padding=1, padding_mode='circular'), nn.SiLU()]
        if rf == 5:
            L += [nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode='circular'), nn.SiLU()]
        L += [nn.Conv2d(hidden, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, NCAT, 1)]
        s.net = nn.Sequential(*L)
        s.register_buffer('inv_idx', torch.tensor([[p.index(d) for d in range(3)] for p in PERMS]))   # channel gather per perm
        s.register_buffer('out_idx', torch.tensor(PERM_OUT))

    # ---------------------------------------------------------------- logits
    def raw(s, F, T, V=None, known=None, stg=None):
        """F [B, hist, 3, l, l] fractions, T [B]; V [B, 3, l, l] (visible sampled fractions, 0 where unknown)."""
        B, H, _, l, _ = F.shape
        t = ((1 / T - 1 / s.centre) * 8)[:, None, None, None].expand(-1, 1, l, l)
        x = [F.reshape(B, 3 * H, l, l), t]
        if s.ar > 1:
            x += [V, known[:, None].expand(B, 1, l, l) if known.dim() == 3 else known.expand(B, 1, l, l),
                  stg[None].expand(B, -1, l, l)]
        return s.net(torch.cat(x, 1))

    MAX_SITES = 1 << 18      # chains are processed in chunks of <= MAX_SITES coarse sites (memory); no effect on values or RNG

    def forward(s, F, T, V=None, known=None, stg=None):
        """S3-symmetrised logits [B, 15, l, l]: mean over colour permutations p of raw(p F)[:, p k]."""
        B = F.shape[0]; cb = max(1, s.MAX_SITES // (F.shape[-1] * F.shape[-2]))
        if B > cb:
            return torch.cat([s._sym(F[a:a + cb], T[a:a + cb], None if V is None else V[a:a + cb], known, stg)
                              for a in range(0, B, cb)], 0)
        return s._sym(F, T, V, known, stg)

    def _sym(s, F, T, V, known, stg):
        B = F.shape[0]; G = len(PERMS)
        Fp = torch.cat([F[:, :, s.inv_idx[g]] for g in range(G)], 0)
        Vp = None if V is None else torch.cat([V[:, s.inv_idx[g]] for g in range(G)], 0)
        Tp = T.repeat(G)
        out = s.raw(Fp, Tp, Vp, known, stg).view(G, B, NCAT, *F.shape[-2:])
        return torch.stack([out[g][:, s.out_idx[g]] for g in range(G)], 0).mean(0)

    # ---------------------------------------------------------------- staged likelihood / sampler
    def stages(s, l):
        ms = stage_masks(l, s.ar); out = []; known = torch.zeros_like(ms[0])
        for k, m in enumerate(ms):
            oh = torch.zeros(s.ar, 1, 1, device=m.device); oh[k] = 1
            out.append((m, known.clone(), oh)); known = known + m
        return out

    def _F(s, ys):
        return frac_of(decode(ys))                                        # [B, hist, 3, l, l]

    def nll_per_chain(s, ys, T, tgt):
        F = s._F(ys); T = T.to(F.device)
        if s.ar == 1:
            return nn.functional.cross_entropy(s(F, T), tgt, reduction='none').mean((1, 2))
        ft = frac_of(tgt); tot = 0.
        for m, known, oh in s.stages(ys.shape[-1]):
            ce = nn.functional.cross_entropy(s(F, T, ft * known[:, None], known, oh), tgt, reduction='none')
            tot = tot + (ce * m).mean((1, 2))
        return tot

    def nll(s, ys, T, tgt):
        """Mean per-site NLL (exact joint likelihood of the staged model); same normalisation as Staged.nll."""
        F = s._F(ys); T = T.to(F.device)
        if s.ar == 1:
            return nn.functional.cross_entropy(s(F, T), tgt)
        ft = frac_of(tgt); tot = 0.
        for m, known, oh in s.stages(ys.shape[-1]):
            ce = nn.functional.cross_entropy(s(F, T, ft * known[:, None], known, oh), tgt, reduction='none')
            tot = tot + (ce * m).mean()
        return tot

    @torch.no_grad()
    def step_codes(s, codes_hist, T, g):
        """codes_hist [B, hist, l, l] long (newest first) -> next codes [B, l, l]. One uniform per site per stage."""
        F = frac_of(codes_hist)

        def samp(lg):
            cdf = torch.softmax(lg.double(), 1).cumsum(1).float()           # double softmax: cdf end exactly ~1
            u = torch.rand(lg.shape[0], *lg.shape[2:], device=lg.device, generator=g)
            return (u[:, None] > cdf[:, :NCAT - 1]).sum(1)
        if s.ar == 1:
            return samp(s(F, T))
        y = torch.zeros_like(codes_hist[:, 0])
        for m, known, oh in s.stages(codes_hist.shape[-1]):
            V = frac_of(y) * known[:, None]
            y = torch.where(m.bool(), samp(s(F, T, V, known, oh)), y)
        return y

    @torch.no_grad()
    def step(s, ys, T, g, clamp=None):
        """h2hlib KERNEL INTERFACE (transport encoding). Clamps are not supported (not needed here)."""
        if clamp is not None:
            raise NotImplementedError('clamped boundaries are not part of the Potts replication')
        return encode(s.step_codes(decode(ys), T, g))


def new_emu(variant='AR4-RF5', centre=1.0, hidden=64, hist=1):
    return PottsEmu(hist=hist, hidden=hidden, centre=centre, **VARIANTS[variant])
