"""Alternative learned coarse emulators (ML baselines) behind the frozen matched-comparison kernel interface (h2hlib.kernels.Staged).

Both families subclass the FROZEN h2hlib.kernels.Staged, so likelihood (nll / nll_per_chain), the staged sampler (step),
training (train_kernel), selection (select_and_train, criterion rollout_val) and every rollout engine (eq_curve,
quench_curve, proto.run_protocol) are the unchanged frozen code paths used for our emulator (C4r5). A family only
defines raw(x) -> logits [B, 5, l, l] from the SAME input map as C4r5:
    x = [ys (hist = 1 frame), t = 8 (1/T - 1/TC_NN) (h2hlib.kernels.tfeat), vis, known, stage one-hot (ar = 4)]  (8 ch)
and inherits the SAME controlled factors (preregistration):
  * output: per-site 5-way categorical, 4-colour staged autoregression (the output structure the output-structure pilot found necessary;
    a factorised output would be a known-weak straw man);
  * exact Z2 symmetrisation forward = (raw(y) + flip(raw(-y))) / 2, as coarse_emulator.Emu / h2hlib.kernels.FieldEmu;
  * periodic (torus) boundary at every lattice size, translation-equivariant (even shifts, because of the 4 colours);
  * parameter count within +-25 % of C4r5 (46,085 parameters; tests/learned_backbones/test_models.py).
What differs (the point of the baselines): backbone, receptive field / global context, and training-noise injection.

DilResKernel  ('dilres') - Dil-ResNet in the style of Stachenfeld et al. ICLR 2022 (learned coarse turbulence models):
    1x1 encoder -> 7 residual dilated 3x3 convolutions, dilations (1, 2, 4, 8, 4, 2, 1), h <- h + SiLU(conv_d(h)) ->
    1x1 SiLU 1x1 decoder; width 28. Receptive field: Chebyshev radius 22 coarse sites (diameter 45 coarse = 90 micro
    sites), i.e. LARGER than every training lattice (l = 8, 12): at training size it sees the whole (wrapped) lattice,
    at L128 (l = 64) it is local. Circular padding is done by index wrapping so any l >= 1 works (torch's circular pad
    needs pad <= size).
MPNNKernel   ('mpnn') - message-passing simulator in the GNS encode-process-decode form (Sanchez-Gonzalez et al. ICML
    2020) with the MP-PDE message form (Brandstetter et al. ICLR 2022; no persistent edge latents): graph = coarse torus,
    8 neighbours (NN + diagonal), static edge features e_d = (dx, dy, |d|). Encoder MLP + LayerNorm; S unshared
    processor steps (default 7)
        m_i = W2 sum_d SiLU(A h_i + B h_{i+d} + E e_d)          (2-layer edge MLP, sum aggregation; W2 applied after the
                                                                 sum - exactly equal to summing per-edge outputs, the
                                                                 bias being a free parameter)
        h_i <- h_i + LN(MLP_v([h_i, m_i]))                       (per-site LayerNorm over channels; never over space)
    decoder MLP -> 5 logits. Receptive field: Chebyshev radius S.
    EXECUTION (cost only; same function): eager PyTorch launches ~6 memory passes per edge; at the protocol L128 shape the eager
    step costs 16-19x C4r5 (measured). With compile=True (main config) every processor step is wrapped
    in torch.compile (TorchInductor fuses the 8-edge loop; 6.3x faster, measured) and is used for EVERYTHING
    - training, validation NLL, rollout_val selection and all rollouts - so a model is never trained with one numerical
    implementation and evaluated with another. Compiled and eager logits agree to ~2e-3 (TF32 / fusion order; tests).
    Processor steps (eager or compiled) use activation checkpointing while training (memory; deterministic recompute).
Training-noise injection (GNS; Stachenfeld et al.): attribute `noise` p. While model.training, Staged.nll inputs are
corrupted: each input history site is replaced, with probability p, by a level drawn uniformly from {-1,-.5,0,.5,1}
(discrete analogue of GNS random-walk input noise). The current-frame teacher-forced values (vis) are not corrupted.
Validation / rollout (eval mode) never corrupt. The noise uses the global torch RNG, which train_candidate seeds with
torch.manual_seed(seed) before the factory, so training is deterministic.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from h2hlib.kernels import Staged, tfeat
from h2hlib.sim import DEV

C4R5_PARAMS = 46085   # coarse_emulator.Emu(ar=4, rf=5, hidden=64) parameter count (checked in the tests against lib/coarse_emulator.py)
LEVELS = (-1., -.5, 0., .5, 1.)


def cpad(x, p):
    """Circular (torus) padding of the last two dims by p for any lattice side (index wrapping)."""
    if p == 0:
        return x
    l1, l2 = x.shape[-2], x.shape[-1]
    if p <= min(l1, l2):   # fast path, identical values (tests/learned_backbones/test_models.py)
        return nn.functional.pad(x, (p, p, p, p), mode='circular')
    i = torch.arange(-p, l1 + p, device=x.device) % l1; j = torch.arange(-p, l2 + p, device=x.device) % l2
    return x[..., i, :][..., j]


def site_ln(x, w, b, eps=1e-5):
    """LayerNorm over the channel dim of [B, C, l, l] separately at every site (size-independent)."""
    mu = x.mean(1, keepdim=True); var = x.var(1, unbiased=False, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * w[None, :, None, None] + b[None, :, None, None]


class _Base(Staged):
    """Common input construction, Z2 symmetrisation and training-noise injection; subclasses define body(x)."""
    hist = 1

    def __init__(s, ar=4, noise=0.):
        super().__init__()
        if ar not in (1, 4):
            raise ValueError('ar must be 1 or 4')
        s.ar = ar; s.noise = float(noise)
        s.cin = s.hist + 1 + (2 + ar if ar > 1 else 0)

    @property
    def n_params(s):
        return sum(p.numel() for p in s.parameters())

    def raw(s, ys, T, vis, known, stg):
        B, _, l, _ = ys.shape
        x = [ys, tfeat(T, B, l)]
        if s.ar > 1:
            x += [vis[:, None], known[:, None].expand(B, 1, l, l), stg[None].expand(B, -1, l, l)]
        return s.body(torch.cat(x, 1))

    fwd_chunk = 0   # execution option (not architecture): see forward

    def _sym(s, ys, T, vis, known, stg):
        return .5 * (s.raw(ys, T, vis, known, stg) + s.raw(-ys, T, None if vis is None else -vis, known, stg).flip(1))

    def forward(s, ys, T, vis=None, known=None, stg=None):
        """Z2-symmetrised logits. fwd_chunk = c > 0 (cfg exec.fwd_chunk): the batch
        dimension is evaluated in consecutive chunks of c chains and the logits are concatenated IN THE ORIGINAL ORDER.
        Every chain's logits depend only on that chain (no batch statistics anywhere in either family), so the function
        is unchanged; only the peak activation memory and the kernel shapes change. Sampling (Staged.step: softmax +
        one multinomial call over the full batch) and the training-noise corruption (once, full batch, in nll) are not
        chunked, so the random-number consumption is unchanged. Applied identically in training, validation NLL,
        rollout_val selection and every rollout (same backend everywhere)."""
        c = int(s.fwd_chunk or 0); B = ys.shape[0]
        if c <= 0 or B <= c:
            return s._sym(ys, T, vis, known, stg)
        return torch.cat([s._sym(ys[i:i + c], T[i:i + c], None if vis is None else vis[i:i + c], known, stg) for i in range(0, B, c)], 0)

    def corrupt(s, ys):
        if not (s.training and s.noise > 0):
            return ys
        m = torch.rand(ys.shape, device=ys.device) < s.noise
        r = (torch.randint(0, 5, ys.shape, device=ys.device).float() - 2) / 2
        return torch.where(m, r, ys)

    def nll(s, ys, T, tgt):
        return super().nll(s.corrupt(ys), T, tgt)


class DilResKernel(_Base):
    family = 'dilres'

    def __init__(s, width=28, dilations=(1, 2, 4, 8, 4, 2, 1), ar=4, noise=0.):
        super().__init__(ar, noise)
        s.width, s.dilations = int(width), tuple(int(d) for d in dilations)
        s.enc = nn.Conv2d(s.cin, width, 1)
        s.convs = nn.ModuleList([nn.Conv2d(width, width, 3, dilation=d) for d in s.dilations])
        s.dec = nn.Sequential(nn.Conv2d(width, width, 1), nn.SiLU(), nn.Conv2d(width, 5, 1))

    @property
    def radius(s):
        return sum(s.dilations)

    def body(s, x):
        h = s.enc(x)
        for d, c in zip(s.dilations, s.convs):
            h = h + nn.functional.silu(c(cpad(h, d)))
        return s.dec(h)

    def arch(s):
        return dict(family='dilres', width=s.width, dilations=list(s.dilations), ar=s.ar, noise=s.noise)


OFFSETS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


class _MPStep(nn.Module):
    def __init__(s, w):
        super().__init__()
        s.A = nn.Conv2d(w, w, 1); s.Bn = nn.Conv2d(w, w, 1, bias=False); s.E = nn.Linear(3, w, bias=False)
        s.W2 = nn.Conv2d(w, w, 1)
        s.v1 = nn.Conv2d(2 * w, w, 1); s.v2 = nn.Conv2d(w, w, 1)
        s.ln_w = nn.Parameter(torch.ones(w)); s.ln_b = nn.Parameter(torch.zeros(w))
        s.register_buffer('ef', torch.tensor([[dx, dy, (dx * dx + dy * dy) ** .5] for dx, dy in OFFSETS], dtype=torch.float32), persistent=False)

    def forward(s, h):
        a, b = s.A(h), s.Bn(h); e = s.E(s.ef)           # [8, w]
        acc = 0.
        for k, (dx, dy) in enumerate(OFFSETS):           # neighbour j = i + d: roll by -d brings h_{i+d} to site i
            acc = acc + nn.functional.silu(a + torch.roll(b, (-dx, -dy), (2, 3)) + e[k][None, :, None, None])
        m = s.W2(acc)
        u = s.v2(nn.functional.silu(s.v1(torch.cat([h, m], 1))))
        return h + site_ln(u, s.ln_w, s.ln_b)


class MPNNKernel(_Base):
    family = 'mpnn'

    def __init__(s, width=32, steps=7, ar=4, noise=0., ckpt=True, compile=False):
        super().__init__(ar, noise)
        s.width, s.steps, s.ckpt, s.compile = int(width), int(steps), bool(ckpt), bool(compile)
        s.enc1 = nn.Conv2d(s.cin, width, 1); s.enc2 = nn.Conv2d(width, width, 1)
        s.enc_ln_w = nn.Parameter(torch.ones(width)); s.enc_ln_b = nn.Parameter(torch.zeros(width))
        s.proc = nn.ModuleList([_MPStep(width) for _ in range(steps)])
        s.dec = nn.Sequential(nn.Conv2d(width, width, 1), nn.SiLU(), nn.Conv2d(width, 5, 1))

    @property
    def radius(s):
        return s.steps

    def _steps(s):
        """Processor steps: the modules themselves, or (compile=True) one torch.compile'd wrapper per step, kept as a
        plain attribute (not a submodule) so that state_dict is identical to the eager model."""
        if not s.compile:
            return list(s.proc)
        if '_csteps' not in s.__dict__:
            _dynamo_limits(); s.__dict__['_csteps'] = [torch.compile(st) for st in s.proc]
        return s.__dict__['_csteps']

    def body(s, x):
        h = site_ln(s.enc2(nn.functional.silu(s.enc1(x))), s.enc_ln_w, s.enc_ln_b)
        for st in s._steps():   # activation checkpointing per step while training (also around compiled steps:
            #                     without it compiled training at the L24 batch needs > 32 GB)
            h = checkpoint(st, h, use_reentrant=False) if (s.ckpt and torch.is_grad_enabled() and h.requires_grad) else st(h)
        return s.dec(h)

    def arch(s):
        return dict(family='mpnn', width=s.width, steps=s.steps, ar=s.ar, noise=s.noise, compile=s.compile)


def _dynamo_limits():
    """Many distinct shapes (training sizes, batch sizes, rollout sizes): raise the recompile limit so a compiled model
    never silently falls back to eager (mixed numerics)."""
    import torch._dynamo as dy
    for k in ('recompile_limit', 'cache_size_limit'):
        if hasattr(dy.config, k):
            setattr(dy.config, k, 256)
    if hasattr(dy.config, 'accumulated_recompile_limit'):
        dy.config.accumulated_recompile_limit = 4096


FAMILIES = {'dilres': DilResKernel, 'mpnn': MPNNKernel}


def build(arch):
    """Model from an arch dict (family + constructor kwargs), on DEV."""
    a = dict(arch); fam = a.pop('family')
    return FAMILIES[fam](**a).to(DEV)
