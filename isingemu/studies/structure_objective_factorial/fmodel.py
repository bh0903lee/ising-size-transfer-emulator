"""Configurable coarse-grained emulator for the factorial (structure axis).

The module generalises `coarse_emulator.Emu` (imported as p2; below p2 = coarse_emulator) along three axes and keeps
p2's variants as exact special cases:

  rf    receptive field (Chebyshev diameter) of the CONDITIONAL-LOGIT network of one stage: the logits of a site depend on the
        past frames and on the already-sampled sites of the current frame within radius (rf-1)/2. For ar = 1 this is the
        one-step receptive field. For ar > 1 it is NOT: a later-stage site depends on earlier-stage current values, which
        depend on past frames within their own radius, so the one-step marginal dependence radius grows up to
        ar * (rf-1)/2 (checked in tests/structure_objective_factorial/test_model.py). Values 3, 5, 7, 9.
        rf_mode='depth' (default, p2-compatible): (rf-1)/2 stacked 3x3 circular convs, then 1x1 conv + SiLU + 1x1 output.
        rf_mode='kernel': one rf x rf conv, then the same 1x1 head (control: depth fixed at 1 hidden conv, but parameters still
        grow with the kernel area).
        rf_mode='fixeddepth': always `depth` (default 4) hidden conv layers; the first (rf-1)/2 are 3x3, the rest 1x1 (control:
        nonlinear depth fixed while rf varies). Together with `hidden` (width) this gives matched-depth / matched-parameter
        controls (fmodel.width_for_params). Without these controls an rf effect is an effect of the whole
        (rf, depth, parameter count) package.
  ar    number of output stages (sublattice colours) sampled sequentially within one step:
        1  all sites independent given the past (p2 'F'),
        2  checkerboard (i+j)%2 (p2 'C2'),
        4  2x2 sublattice (i%2)*2+(j%2) (p2 'C4'),
        16 4x4 sublattice (i%4)*4+(j%4) (extension: removes the residual conditional independence of same-colour sites
           at Chebyshev distance 2 that remains in the 4-colour model; requires coarse side l % 4 == 0).
  hist  number of past coarse frames given as input (memory), newest first, constant spacing TAU sweeps.

Pilot names map to (hist, rf, ar):  F3=(1,3,1) F3h2=(2,3,1) F5=(1,5,1) C2=(1,3,2) C4=(1,3,4) C4h2=(2,3,4) C4r5=(1,5,4)
C4r5h2=(2,5,4).  With rf_mode='depth' the nn.Sequential layout (and therefore the state_dict keys) is identical to p2, so a p2
checkpoint loads with load_state_dict(strict=True) and gives bit-identical logits
(tests/structure_objective_factorial/test_model.py).

Coarse state values y in {-1, -.5, 0, .5, 1} (2x2 block mean); class index c = 2y + 2 in {0..4}.
Z2 symmetry is imposed exactly as in p2: logits(y) = (raw(y) + flip_classes(raw(-y))) / 2.
Temperature enters as the constant channel (1/T - 1/TC) * 8. NOTE (oracle disclosure): the centre TC is the exact 2D Ising Tc,
inherited from p2. Because the first layer is affine in this channel, the centre is a reparametrisation of the first-layer bias,
not extra information; the information that matters is that the training temperature grid contains Tc.
"""
import math
import torch
from torch import nn

TC = 2 / math.log(1 + math.sqrt(2))
NCLS = 5
P2_VARIANTS = {'F3': dict(), 'F3h2': dict(hist=2), 'F5': dict(rf=5), 'C2': dict(ar=2), 'C4': dict(ar=4), 'C4h2': dict(ar=4, hist=2),
               'C4r5': dict(ar=4, rf=5), 'C4r5h2': dict(ar=4, rf=5, hist=2)}
ALLOWED_AR = (1, 2, 4, 16)


def stage_labels(l, ar, device):
    """Integer colour label per coarse site; stage k samples the sites with label k (labels 0..ar-1 in increasing order)."""
    ii, jj = torch.meshgrid(torch.arange(l, device=device), torch.arange(l, device=device), indexing='ij')
    if ar == 1:
        return torch.zeros_like(ii)
    if ar == 2:
        return (ii + jj) % 2
    if ar == 4:
        return (ii % 2) * 2 + (jj % 2)
    if ar == 16:
        if l % 4:
            raise ValueError(f'ar=16 needs coarse side divisible by 4, got {l}')
        return (ii % 4) * 4 + (jj % 4)
    raise ValueError(f'ar must be one of {ALLOWED_AR}')


def struct_name(hist, rf, ar, rf_mode='depth', hidden=64, depth=4):
    s = f'rf{rf}_ar{ar}_h{hist}'
    if rf_mode != 'depth':
        s += f'_{rf_mode}' + (str(depth) if rf_mode == 'fixeddepth' else '')
    if hidden != 64:
        s += f'_w{hidden}'
    return s


class FEmu(nn.Module):
    def __init__(s, hist=1, rf=3, ar=1, hidden=64, rf_mode='depth', depth=4):
        super().__init__()
        if rf not in (3, 5, 7, 9):
            raise ValueError('rf must be 3, 5, 7 or 9')
        if ar not in ALLOWED_AR:
            raise ValueError(f'ar must be one of {ALLOWED_AR}')
        s.hist, s.rf, s.ar, s.hidden, s.rf_mode, s.depth = hist, rf, ar, hidden, rf_mode, depth
        cin = hist + 1 + (2 + ar if ar > 1 else 0)  # past frames, temperature, [visible current frame, known mask, stage one-hot]
        if rf_mode == 'depth':
            L = [nn.Conv2d(cin, hidden, 3, padding=1, padding_mode='circular'), nn.SiLU()]
            for _ in range((rf - 1) // 2 - 1):
                L += [nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode='circular'), nn.SiLU()]
        elif rf_mode == 'kernel':
            L = [nn.Conv2d(cin, hidden, rf, padding=rf // 2, padding_mode='circular'), nn.SiLU()]
        elif rf_mode == 'fixeddepth':
            n3 = (rf - 1) // 2
            if n3 > depth:
                raise ValueError('fixeddepth needs depth >= (rf-1)/2')
            L = []
            for k in range(depth):
                ci = cin if k == 0 else hidden
                L += [nn.Conv2d(ci, hidden, 3, padding=1, padding_mode='circular') if k < n3 else nn.Conv2d(ci, hidden, 1), nn.SiLU()]
        else:
            raise ValueError(rf_mode)
        L += [nn.Conv2d(hidden, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, NCLS, 1)]
        s.net = nn.Sequential(*L)

    @property
    def name(s):
        return struct_name(s.hist, s.rf, s.ar, s.rf_mode, s.hidden, s.depth)

    def n_params(s):
        return sum(p.numel() for p in s.parameters())

    # ----- logits (identical arithmetic to p2.Emu.raw / forward) -----
    def raw(s, ys, T, vis, known, stg):
        B, _, l, _ = ys.shape
        t = ((1 / T - 1 / TC) * 8)[:, None, None, None].expand(-1, 1, l, l)
        x = [ys, t]
        if s.ar > 1:
            x += [vis[:, None], known[:, None].expand(B, 1, l, l), stg[None].expand(B, -1, l, l)]
        return s.net(torch.cat(x, 1))

    def forward(s, ys, T, vis=None, known=None, stg=None):
        """ys: [B, hist, l, l] past frames newest first; T: [B]; for ar>1 also vis [B,l,l] (already sampled values of the current
        frame, 0 elsewhere), known [1,l,l] mask of sampled sites, stg [ar,1,1] stage one-hot. Returns logits [B, 5, l, l]."""
        return .5 * (s.raw(ys, T, vis, known, stg) + s.raw(-ys, T, None if vis is None else -vis, known, stg).flip(1))

    def stages(s, l, device=None):
        """List of (mask [1,l,l], known-before-this-stage [1,l,l], one-hot [ar,1,1]) in sampling order."""
        device = device if device is not None else next(s.parameters()).device
        lab = stage_labels(l, s.ar, device)
        out, known = [], torch.zeros(1, l, l, device=device)
        for k in range(s.ar):
            m = (lab == k).float()[None]
            oh = torch.zeros(s.ar, 1, 1, device=device)
            oh[k] = 1
            out.append((m, known.clone(), oh))
            known = known + m
        return out

    # ----- likelihood -----
    def nll(s, ys, T, tgt):
        """Mean per-site NLL of class targets tgt [B,l,l] (exact joint likelihood of the staged model). Same formula as p2."""
        if s.ar == 1:
            return nn.functional.cross_entropy(s(ys, T), tgt)
        yn = (tgt.float() - 2) / 2
        tot = 0.
        for m, known, oh in s.stages(ys.shape[-1], ys.device):
            ce = nn.functional.cross_entropy(s(ys, T, yn * known, known, oh), tgt, reduction='none')
            tot = tot + (ce * m).mean()
        return tot

    def nll_per_chain(s, ys, T, tgt):
        """Per-sample mean per-site NLL [B] (held-out evaluation)."""
        if s.ar == 1:
            return nn.functional.cross_entropy(s(ys, T), tgt, reduction='none').mean((1, 2))
        yn = (tgt.float() - 2) / 2
        tot = 0.
        for m, known, oh in s.stages(ys.shape[-1], ys.device):
            tot = tot + (nn.functional.cross_entropy(s(ys, T, yn * known, known, oh), tgt, reduction='none') * m).mean((1, 2))
        return tot

    def logp(s, ys, T, y):
        """Joint log-probability (sum over sites) of the next frame y [B,l,l] (values in {-1..1}) given ys. Returns [B].
        Teacher forcing: stage k sees exactly the values of y on the sites of stages < k, as during sampling."""
        tgt = (y * 2 + 2).round().long()
        if s.ar == 1:
            return torch.log_softmax(s(ys, T), 1).gather(1, tgt[:, None]).squeeze(1).sum((1, 2))
        tot = 0.
        for m, known, oh in s.stages(ys.shape[-1], ys.device):
            lp = torch.log_softmax(s(ys, T, y * known, known, oh), 1).gather(1, tgt[:, None]).squeeze(1)
            tot = tot + (lp * m).sum((1, 2))
        return tot

    # ----- sampling (identical random-number consumption to p2.Emu.step) -----
    @torch.no_grad()
    def step(s, ys, T, g):
        def samp(lg):
            p = torch.softmax(lg, 1).permute(0, 2, 3, 1)
            return (torch.multinomial(p.reshape(-1, NCLS), 1, generator=g).view(p.shape[:3]).float() - 2) / 2
        if s.ar == 1:
            return samp(s(ys, T))
        y = torch.zeros_like(ys[:, 0])
        for m, known, oh in s.stages(ys.shape[-1], ys.device):
            y = y + samp(s(ys, T, y, known, oh)) * m
        return y


def from_p2(name, state_dict=None, device='cpu'):
    """Build the FEmu equivalent of an output-structure pilot variant name (optionally loading a p2 checkpoint, strict)."""
    net = FEmu(**P2_VARIANTS[name]).to(device)
    if state_dict is not None:
        net.load_state_dict(state_dict, strict=True)
    return net


def build(spec, device='cpu'):
    """spec: dict with keys hist, rf, ar, [hidden, rf_mode, depth]."""
    return FEmu(hist=spec['hist'], rf=spec['rf'], ar=spec['ar'], hidden=spec.get('hidden', 64), rf_mode=spec.get('rf_mode', 'depth'),
                depth=spec.get('depth', 4)).to(device)


def width_for_params(spec, target):
    """Smallest hidden width whose parameter count is >= target (matched-parameter control)."""
    for w in range(4, 1025):
        if FEmu(**{**dict(hist=spec['hist'], rf=spec['rf'], ar=spec['ar'], rf_mode=spec.get('rf_mode', 'depth'),
                          depth=spec.get('depth', 4)), 'hidden': w}).n_params() >= target:
            return w
    raise ValueError('target too large')
