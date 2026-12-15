"""N18 models: the methods of Gao et al. 2026 (G family) and Tan et al. 2026 (D family) moved to our setting (PLAN.md s3).

Both are coarse-lattice kernels with the h2hlib KERNEL INTERFACE (studies/headtohead/h2hlib/kernels.py):
  hist = 1;  step(ys, T, g, clamp=None) -> y_next [B, l, l] with values in {-1, -.5, 0, .5, 1};
  T is [B] (one temperature per chain) or a per-site field [B, l, l]; ALL sampling randomness comes from the
  torch.Generator g (torch.rand / torch.randn with generator=g), so a run is reproducible from g's state (dxi checkpoints
  store it). The temperature enters as the emulator's feature map t = 8 (1/T - 1/TC_NN) (h2hlib.kernels.tfeat).

G (Gao type). GaoKernel: 2 input channels (y, t), Conv2d k x k (64, ReLU, circular padding) -> 1x1 (64, ReLU) -> 1x1 (5);
  softmax over the 5 block values, independent categorical sampling per site (one stage, 'AR1'). Fully convolutional,
  translation equivariant, receptive field k x k; the same weights run at any lattice size. nll / nll_per_chain are the
  exact per-site likelihood (frozen h2hlib validation_nll works on it). No Z2 device (none in the original).

D (Tan type). ScoreUNet + DiffusionKernel: the increment psi = (y_{t+1} - y_t) / A_res is diffused by the VE SDE
      d psi_s = g(s) dW_s,  g(s) = sigma^s,  Sigma^2(s) = (sigma^{2s} - 1) / (2 log sigma),  s in [s_eps, 1]
  (Tan S2 Eq. S3, S3C Eq. S13); the condition (phi = y_t / A_cond, temperature feature t) is an unperturbed input. The
  network output is scaled by 1/Sigma (score = out / Sigma; NCSN++ 'scale_by_sigma' for VE), so the DSM loss of Eq. S4,
  || Sigma s_theta + eta ||^2, is || out + eta ||^2. Samplers (one physical step):
    * 'em'     reverse-SDE Euler-Maruyama (Eq. S5), n steps log-spaced in s from 1 to s_eps (Tan: n = 2000),
               psi_1 ~ N(0, Sigma^2(1)); the last step returns the noise-free mean (score_sde convention);
    * 'dpmpp2m' DPM-Solver++(2M) on the probability-flow ODE in the EDM noise coordinate (Tan S5 Eq. S23 uses this
               coordinate for DPM-Solver-v3): n steps uniform in lambda = -log Sigma between Sigma(1) and Sigma(s_eps),
               one network evaluation per step (n NFE), first step first order; deterministic given the initial noise.
  After sampling, y_{t+1} = proj(y_t + A_res psi): the nearest allowed block value (clipped to [-1, 1], ties half away
  from zero, so proj(-x) = -proj(x)). This discretisation is our minimal change (the original works on continuous
  fields and projects only the conserved zero mode); it is listed in the PLAN mapping table.
  ScoreUNet: 3 resolution levels with stride-2 circular convolutions (coarse side l -> l/2 -> l/4; l must be a multiple
  of 4: 8, 12, 64 are), encoder-to-decoder skip connections (concatenation), NO internal residual connections, no
  attention, noise-level embedding (Gaussian Fourier features of log Sigma, NCSN++ style, fixed random frequencies drawn
  from the model seed and stored as a buffer) added after the first convolution of every block. Normalisation is a
  per-site channel LayerNorm (statistics over channels at each site only): NCSN++'s GroupNorm pools over the whole
  lattice, which would make the kernel non-local and lattice-size dependent (PLAN mapping table). All convolutions are
  circular. The same weights run at any l divisible by 4; translation equivariance holds for shifts by multiples of 4
  (the stride-2 grid), not for single-site shifts (tests).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from . import frozen  # noqa: F401
from h2hlib.kernels import tfeat  # noqa: E402  (frozen; t = 8 (1/T - 1/TC_NN), [B] or [B, l, l])

VALUES = (-1., -.5, 0., .5, 1.)


class NonFinite(RuntimeError):
    """Non-finite network output / sampler state BEFORE sampling or projection (GPU fault policy: the job fails, nothing
    is published; Audit N18-02). A RuntimeError, so the frozen workers record it as a failure of this card."""


def check_finite(where, *ts):
    """Raise NonFinite if any tensor holds NaN or +-inf (one device sync for all of them)."""
    ok = torch.stack([torch.isfinite(t).all() for t in ts]).all()
    if not bool(ok):
        raise NonFinite(f'non-finite {where} (GPU fault policy: failure, no result published)')


def project5(x):
    """Nearest block value in {-1, -.5, 0, .5, 1}: clip to [-1, 1], round 2x half away from zero (odd: proj(-x) = -proj(x)).
    Deterministic. Callers check finiteness BEFORE projecting (the clip would turn +-inf into a valid end value)."""
    z = torch.clamp(x, -1., 1.) * 2
    return torch.sign(z) * torch.floor(z.abs() + .5) / 2


def _tf(T, B, l, like):
    T = T.to(like.device, like.dtype) if torch.is_tensor(T) else torch.as_tensor(T, dtype=like.dtype, device=like.device)
    return tfeat(T, B, l)


def sample_categorical(logits, g):
    """Inverse-CDF sample of the 5 classes per site (same construction as lklib LocalKernel.step): [B, 5, l, l] -> values."""
    p = torch.softmax(logits.float(), 1); c = p.cumsum(1)
    check_finite('G logits / probabilities before sampling', logits, p)       # NaN would make u > cdf false -> class 0
    u = torch.rand((p.shape[0], 1) + p.shape[2:], generator=g, device=p.device, dtype=p.dtype)
    idx = (u > c[:, :4]).sum(1)
    return (idx.to(torch.float32) - 2) / 2


def _fix(y, clamp):
    return y if clamp is None else torch.where(clamp[0][None], torch.full_like(y, float(clamp[1])), y)


# ---------------------------------------------------------------------------------------------------- G (Gao type)

class GaoKernel(nn.Module):
    hist = 1
    ar = 1

    def __init__(s, k=3, width=64):
        super().__init__()
        if k % 2 != 1:
            raise ValueError('odd kernel size')
        s.k, s.width = int(k), int(width)
        s.net = nn.Sequential(nn.Conv2d(2, s.width, s.k, padding=s.k // 2, padding_mode='circular'), nn.ReLU(),
                              nn.Conv2d(s.width, s.width, 1), nn.ReLU(), nn.Conv2d(s.width, 5, 1))

    @property
    def n_params(s):
        return int(sum(p.numel() for p in s.parameters()))

    def describe(s):
        return dict(kind='gao', k=s.k, width=s.width, n_params=s.n_params, receptive_field=f'{s.k}x{s.k}', output='independent categorical (5 values) per site')

    def forward(s, ys, T):
        y = ys[:, 0]; B, l, _ = y.shape
        return s.net(torch.cat([y[:, None], _tf(T, B, l, y)], 1))

    def nll_per_chain(s, ys, T, tgt):
        return F.cross_entropy(s(ys, T), tgt, reduction='none').mean((1, 2))

    def nll(s, ys, T, tgt):
        return s.nll_per_chain(ys, T, tgt).mean()

    @torch.no_grad()
    def step(s, ys, T, g, clamp=None):
        return _fix(sample_categorical(s(ys, T), g), clamp)


# ---------------------------------------------------------------------------------------------------- D (Tan type)

def Sigma(s, sig):
    """Sigma(s) = sqrt((sig^{2s} - 1) / (2 log sig)) (Tan Eq. S13); s tensor or float; computed in float64."""
    s = torch.as_tensor(s, dtype=torch.float64)
    return torch.sqrt((sig ** (2 * s) - 1) / (2 * math.log(sig)))


def gdiff(s, sig):
    """g(s) = sig^s (Tan Eq. S13)."""
    return sig ** torch.as_tensor(s, dtype=torch.float64)


class SiteNorm(nn.Module):
    """LayerNorm over the channel dimension at each site (local; no spatial pooling)."""

    def __init__(s, c):
        super().__init__()
        s.ln = nn.LayerNorm(c)

    def forward(s, x):
        return s.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def up2(x):
    """Nearest-neighbour upsampling by 2 as expand + reshape (its backward is a plain sum: deterministic on CUDA)."""
    B, C, h, w = x.shape
    return x[:, :, :, None, :, None].expand(B, C, h, 2, w, 2).reshape(B, C, 2 * h, 2 * w)


def cconv(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, padding_mode='circular')


class Block(nn.Module):
    """conv -> norm -> SiLU -> + dense(temb) -> conv -> norm -> SiLU. No residual connection (Tan: internal residual
    connections of NCSN++ omitted)."""

    def __init__(s, cin, cout, tdim):
        super().__init__()
        s.c1, s.n1, s.c2, s.n2, s.t = cconv(cin, cout), SiteNorm(cout), cconv(cout, cout), SiteNorm(cout), nn.Linear(tdim, cout)

    def forward(s, x, te):
        h = F.silu(s.n1(s.c1(x))) + s.t(te)[:, :, None, None]
        return F.silu(s.n2(s.c2(h)))


class ScoreUNet(nn.Module):
    """Score network out(psi_s, phi, t, Sigma) [B, 1, l, l]; score = out / Sigma. Inputs: noisy increment, condition
    phi, temperature-feature map, noise level (Fourier embedding of log Sigma)."""

    def __init__(s, nf=32, mult=(1, 2, 2), fourier_scale=16.):
        super().__init__()
        if len(mult) != 3:
            raise ValueError('three resolution levels')
        s.nf, s.mult = int(nf), tuple(int(m) for m in mult); c0, c1, c2 = (s.nf * m for m in s.mult); td = 4 * s.nf
        s.register_buffer('W', torch.randn(s.nf // 2) * fourier_scale)          # fixed random frequencies (model seed)
        s.temb = nn.Sequential(nn.Linear(s.nf, td), nn.SiLU(), nn.Linear(td, td))
        s.inp = cconv(3, c0)
        s.e0, s.d0 = Block(c0, c0, td), cconv(c0, c0, 2)
        s.e1, s.d1 = Block(c0, c1, td), cconv(c1, c1, 2)
        s.m1, s.m2 = Block(c1, c2, td), Block(c2, c2, td)
        s.u1 = Block(c2 + c1, c1, td)
        s.u0 = Block(c1 + c0, c0, td)
        s.on, s.out = SiteNorm(c0), cconv(c0, 1)

    @property
    def n_params(s):
        return int(sum(p.numel() for p in s.parameters()))

    def forward(s, psi, phi, tf, sig):
        """psi, phi, tf: [B, 1, l, l]; sig: [B] (float). Returns out [B, 1, l, l]."""
        l = psi.shape[-1]
        if l % 4:
            raise ValueError(f'coarse side {l} must be a multiple of 4 (three resolution levels)')
        z = torch.log(sig.to(psi.dtype))[:, None] * s.W[None] * (2 * math.pi)
        te = s.temb(torch.cat([torch.sin(z), torch.cos(z)], 1))
        h0 = s.e0(s.inp(torch.cat([psi, phi, tf], 1)), te)
        h1 = s.e1(s.d0(h0), te)
        h = s.m2(s.m1(s.d1(h1), te), te)
        h = s.u1(torch.cat([up2(h), h1], 1), te)
        h = s.u0(torch.cat([up2(h), h0], 1), te)
        return s.out(F.silu(s.on(h)))


def sampler_name(kind, n):
    return f'{kind}{int(n)}'


def parse_sampler(name):
    for k in ('dpmpp2m', 'em'):
        if name.startswith(k) and name[len(k):].isdigit():
            return k, int(name[len(k):])
    raise ValueError(f'unknown sampler {name!r} (em<N> or dpmpp2m<N>)')


class DiffusionKernel(nn.Module):
    """Tan-type transition kernel: ScoreUNet + VE SDE + sampler + projection. The weights used for sampling are the EMA
    weights (Tan S3C); the trainer stores them as this module's state."""
    hist = 1
    ar = 1

    def __init__(s, nf=32, mult=(1, 2, 2), sigma=250., s_eps=1e-5, A_res=2., A_cond=1., sampler='dpmpp2m32', chunk=0):
        super().__init__()
        s.net = ScoreUNet(nf, mult)
        s.sigma, s.s_eps, s.A_res, s.A_cond = float(sigma), float(s_eps), float(A_res), float(A_cond)
        s.sampler = sampler; parse_sampler(sampler); s.chunk = int(chunk)
        s.nfe = 0                                                  # network evaluations (chains x calls / chains), for benchmarks

    @property
    def n_params(s):
        return s.net.n_params

    def describe(s):
        return dict(kind='diffusion', nf=s.net.nf, mult=list(s.net.mult), n_params=s.n_params, sigma=s.sigma, s_eps=s.s_eps, A_res=s.A_res, A_cond=s.A_cond,
                    sampler=s.sampler, chunk=s.chunk, sde='VE: g(s)=sigma^s, Sigma^2(s)=(sigma^(2s)-1)/(2 log sigma)')

    def cond(s, ys, T):
        y = ys[:, 0]; B, l, _ = y.shape
        return (y / s.A_cond)[:, None], _tf(T, B, l, y)

    def out(s, psi, phi, tf, sig):
        """Network output, evaluated in chunks of chains (cfg chunk; 0 = all at once). sig: [B] float32."""
        if not s.chunk or psi.shape[0] <= s.chunk:
            return s.net(psi, phi, tf, sig)
        return torch.cat([s.net(psi[i:i + s.chunk], phi[i:i + s.chunk], tf[i:i + s.chunk], sig[i:i + s.chunk]) for i in range(0, psi.shape[0], s.chunk)])

    def dsm(s, psi, phi, tf, gen):
        """Denoising score matching loss (Tan Eq. S4) per sample [B]: mean over sites of (out + eta)^2 with
        s ~ U[s_eps, 1], eta ~ N(0, 1) from `gen` (on the device of psi)."""
        B = psi.shape[0]
        su = s.s_eps + (1 - s.s_eps) * torch.rand(B, generator=gen, device=psi.device, dtype=torch.float64)
        sg = Sigma(su, s.sigma).to(psi.dtype); eta = torch.randn(psi.shape, generator=gen, device=psi.device, dtype=psi.dtype)
        o = s.net(psi + sg[:, None, None, None] * eta, phi, tf, sg)
        return ((o + eta) ** 2).mean((1, 2, 3))

    @torch.no_grad()
    def sample_increment(s, phi, tf, g, sampler=None, score_fn=None):
        """psi_0 by the configured sampler. score_fn(x, sig [B]) -> out (tests: an analytic score replaces the network)."""
        kind, n = parse_sampler(sampler or s.sampler); B = phi.shape[0]; dev = phi.device
        f0 = score_fn or (lambda x, sg: s.out(x, phi, tf, sg)); ok = []

        def f(x, sg):                                   # finiteness of every network output, collected without a sync
            o = f0(x, sg); ok.append(torch.isfinite(o).all()); return o
        x = (sample_em if kind == 'em' else sample_dpmpp2m)(f, phi.shape, B, s.sigma, s.s_eps, n, g, dev, s)
        if not bool(torch.stack(ok + [torch.isfinite(x).all()]).all()):
            raise NonFinite('non-finite D score output or sampler state (GPU fault policy: failure, no result published)')
        return x

    @torch.no_grad()
    def step(s, ys, T, g, clamp=None):
        phi, tf = s.cond(ys, T)
        psi = s.sample_increment(phi, tf, g); v = ys[:, 0] + s.A_res * psi[:, 0]
        check_finite('D state before projection', v)
        return _fix(project5(v), clamp)


def sample_em(f, shape, B, sig, s_eps, n, g, dev, counter=None):
    """Reverse-time SDE (Tan Eq. S5), Euler-Maruyama, n steps on s_i = s_eps^(i/n) (log-spaced from 1 to s_eps).
    psi_{i+1} = psi_i + g(s_i)^2 score(psi_i, s_i) ds_i + g(s_i) sqrt(ds_i) z_i (z_i ~ N(0,1) from g); the last step
    returns the mean. score = out / Sigma(s_i)."""
    s = torch.logspace(0., math.log10(s_eps), n + 1, dtype=torch.float64); sg = Sigma(s, sig); gg = gdiff(s, sig)
    x = torch.randn(shape, generator=g, device=dev, dtype=torch.float32) * float(sg[0])
    for i in range(n):
        ds = float(s[i] - s[i + 1]); si = float(sg[i]); gi = float(gg[i])
        o = f(x, torch.full((B,), si, device=dev, dtype=torch.float32))
        if counter is not None:
            counter.nfe += 1
        x_mean = x + (gi * gi * ds / si) * o
        x = x_mean + (gi * math.sqrt(ds)) * torch.randn(shape, generator=g, device=dev, dtype=torch.float32) if i < n - 1 else x_mean
    return x


def sample_dpmpp2m(f, shape, B, sig, s_eps, n, g, dev, counter=None):
    """DPM-Solver++(2M) on the probability-flow ODE, EDM noise coordinate (alpha = 1, sigma = Sigma): data prediction
    D(x, sigma) = x + sigma out(x, sigma) (out = sigma score), lambda = -log sigma uniform in n steps from Sigma(1) to
    Sigma(s_eps); x_{i+1} = (sigma_{i+1}/sigma_i) x_i + (1 - sigma_{i+1}/sigma_i) D', D' = D_i (i = 0) else
    (1 + 1/(2r)) D_i - 1/(2r) D_{i-1}, r = h_{i-1}/h_i. The only randomness is x_0 ~ N(0, Sigma(1)^2) from g."""
    lo, hi = float(Sigma(1., sig)), float(Sigma(s_eps, sig))
    lam = torch.linspace(-math.log(lo), -math.log(hi), n + 1, dtype=torch.float64); sg = torch.exp(-lam)
    x = torch.randn(shape, generator=g, device=dev, dtype=torch.float32) * float(sg[0]); Dp = hp = None
    for i in range(n):
        si, sn = float(sg[i]), float(sg[i + 1]); h = float(lam[i + 1] - lam[i])
        D = x + si * f(x, torch.full((B,), si, device=dev, dtype=torch.float32))
        if counter is not None:
            counter.nfe += 1
        Dd = D if Dp is None else (1 + 1 / (2 * hp / h)) * D - (1 / (2 * hp / h)) * Dp
        x = (sn / si) * x + (1 - sn / si) * Dd
        Dp, hp = D, h
    return x


# ---------------------------------------------------------------------------------------------------- build / load

def build(fc):
    """Model from a family cfg entry (cfg_pw.json families.<F>)."""
    if fc['type'] == 'gao':
        return GaoKernel(fc['k'], fc.get('width', 64))
    if fc['type'] == 'diffusion':
        return DiffusionKernel(fc['nf'], tuple(fc['mult']), fc['sigma'], fc['s_eps'], fc['A_res'], fc['A_cond'], (fc.get('sampler_candidates') or ['dpmpp2m32'])[0], fc.get('chunk', 0))
    raise ValueError(fc['type'])


def load(pt, rec, device, sampler=None):
    """Rebuild a trained kernel from its state dict and record / manifest (keys: type, arch). D: sampler from the
    argument, else the record's 'sampler' (the one fixed by the sampler check), else the family default."""
    a = rec['arch']
    if rec['type'] == 'gao':
        m = GaoKernel(a['k'], a['width'])
    elif rec['type'] == 'diffusion':
        m = DiffusionKernel(a['nf'], tuple(a['mult']), a['sigma'], a['s_eps'], a['A_res'], a['A_cond'], sampler or rec.get('sampler') or a['sampler'], a.get('chunk', 0))
    else:
        raise ValueError(rec['type'])
    m.load_state_dict(torch.load(pt, map_location=device)); return m.to(device).eval()


def arch_of(m):
    if isinstance(m, GaoKernel):
        return dict(k=m.k, width=m.width)
    return dict(nf=m.net.nf, mult=list(m.net.mult), sigma=m.sigma, s_eps=m.s_eps, A_res=m.A_res, A_cond=m.A_cond, sampler=m.sampler, chunk=m.chunk)
