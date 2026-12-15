"""N16 local_kernel: non-neural local autoregressive kernels on the coarse (2x2-block) lattice (PLAN.md).

Model. One step maps the previous coarse frame y (values v_k = (k - 2) / 2, k = 0..4) and the temperature to the next
frame. ar = 4: the same 4-colour staged sampler as C4 / C4r5 / M3c4 (colour (i % 2, j % 2), stage s = 2 (i % 2) + j % 2,
stages in order 0..3; sites of one stage are conditionally independent); ar = 1: factorized (one stage, all sites).
For a site of stage s the 5 logits are LINEAR in fixed, hand-specified features psi_f of
  * the previous frame inside the 5 x 5 window centred on the site (offsets |di|, |dj| <= 2), and
  * the already-sampled NEW values of the window sites that belong to earlier stages (ar = 4 only),
each multiplied by a polynomial basis 1, t, ..., t^deg_f of the temperature feature t = 8 (1/T - 1/TC_NN) of the site
(the emulator's feature; T may be [B] or a per-site field [B, l, l]):
    logit_k = sum_f sum_{d <= deg_f} t^d psi_f [ E_k . W_s[f, d] if psi_f even else O_k . W_s[f, d] ],
    E = rows (1,0) (0,1) (0,0) (0,1) (1,0),   O = rows (-1,0) (0,-1) (0,0) (0,1) (1,0)      (k = 0..4).
Every feature has a definite parity under the spin flip (y, new) -> (-y, -new): odd features (odd total degree in
c, m, vb, o, v atoms) multiply an antisymmetric class vector, even ones a symmetric class vector with the class-0 entry
fixed at 0 (gauge). Hence logit_k(-X) = logit_{4-k}(X) EXACTLY (Z2 equivariance by construction; the emulator obtains the
same property by symmetrising its logits), and the model is a multinomial logistic regression: the per-site NLL is
convex in W. Each stage has its own coefficient block W_s (stage-separate coefficients; the stage fixes which window
offsets are already sampled, so the geometry of the known set is part of the stage).

Feature atoms (window value at offset o = (di, dj) of the previous frame: y_o; of the new frame: n_o, only for offsets
whose colour precedes the site's stage; normalisations are FIXED constants, never data-dependent):
  c        y at the site itself                                   (odd)
  m<s>     sum_{o in shell s} y_o / |s|                           (odd)   shells s = r^2 in {1, 2, 4, 5, 8}
  q<s>     sum_{o in shell s} y_o^2 / |s|                         (even)
  vb<s>    sum_{o in shell s, o known} n_o / |s|                  (odd)   (|s| = full shell size, as M3c4's n_new, d_new)
  vq<s>    sum_{o in shell s, o known} n_o^2 / |s|                (even)
  o[di,dj] y at offset (di, dj)                                   (odd)
  v[di,dj] n at offset (di, dj) (only if that offset is known)    (odd)
  1        constant                                               (even)
A feature is a product of atoms with integer powers, e.g. 'c^2*m1'. A feature containing a vb/vq/v atom that has no
known offset at a stage is absent at that stage (shells 4 and 8 never contain an earlier colour). Future colours never
enter: vb/vq/v read the new frame only at known offsets (tests: perturbing not-yet-sampled values changes nothing).

KERNEL INTERFACE (studies/headtohead/h2hlib/kernels.py): hist = 1, step(ys, T, g, clamp=None), nll(ys, T, tgt),
plus nll_per_chain (used by the frozen h2hlib.kernels.heldout_nll / validation_nll). All sampling randomness comes from
the torch.Generator g (inverse-CDF sampling with torch.rand(generator=g)). Clamp semantics are those of
h2hlib.kernels.Staged.step: clamped sites are re-imposed after every stage and become visible only once their stage is
passed.
"""
import math
import re
from functools import lru_cache

import torch
from torch import nn

TC_NN = 2 / math.log(1 + math.sqrt(2))   # same constant as h2hlib.sim.TC_NN (feature centre only)
SHELLS = {1: ((1, 0), (-1, 0), (0, 1), (0, -1)), 2: ((1, 1), (1, -1), (-1, 1), (-1, -1)), 4: ((2, 0), (-2, 0), (0, 2), (0, -2)),
          5: ((2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2)), 8: ((2, 2), (2, -2), (-2, 2), (-2, -2))}
OFFSETS = tuple((di, dj) for di in range(-2, 3) for dj in range(-2, 3) if (di, dj) != (0, 0))
E_MAT = ((1., 0.), (0., 1.), (0., 0.), (0., 1.), (1., 0.))
O_MAT = ((-1., 0.), (0., -1.), (0., 0.), (0., 1.), (1., 0.))
ATOM = re.compile(r'^(c|1|m[12458]|q[12458]|vb[12458]|vq[12458]|o\[-?[0-2],-?[0-2]\]|v\[-?[0-2],-?[0-2]\])(\^([1-9]))?$')


def stage_origins(ar):
    """(a, b, stride) of each stage: stage s = 2 a + b covers sites (a + 2i, b + 2j); ar = 1: one stage, stride 1."""
    if ar == 1:
        return ((0, 0, 1),)
    if ar == 4:
        return ((0, 0, 2), (0, 1, 2), (1, 0, 2), (1, 1, 2))
    raise ValueError('ar must be 1 or 4')


def known_offsets(stage, ar):
    """Window offsets whose site belongs to an EARLIER stage than `stage` (identical to Staged's `known` mask)."""
    if ar == 1:
        return frozenset()
    a, b, _ = stage_origins(ar)[stage]
    return frozenset(o for o in OFFSETS if 2 * ((a + o[0]) % 2) + (b + o[1]) % 2 < stage)


def parse_atom(tok):
    m = ATOM.match(tok)
    if not m:
        raise ValueError(f'bad feature atom {tok!r}')
    name, p = m.group(1), int(m.group(3) or 1)
    return name, p


@lru_cache(maxsize=None)
def parse_feature(f):
    """'c^2*m1' -> ((('c', 2), ('m1', 1)), parity) with parity 1 = odd, 0 = even."""
    atoms = tuple(parse_atom(t) for t in f.split('*'))
    par = 0
    for name, p in atoms:
        if name[0] in 'cmo' or name.startswith('vb') or name.startswith('v['):
            par += p
    return atoms, par % 2


def _off(name):
    i, j = name[2:-1].split(','); return int(i), int(j)


def atom_active(name, known):
    if name.startswith('vb') or name.startswith('vq'):
        return any(o in known for o in SHELLS[int(name[2:])])
    if name.startswith('v['):
        return _off(name) in known
    return True


def feature_active(f, known):
    return all(atom_active(n, known) for n, _ in parse_feature(f)[0])


def stage_features(spec, stage, ar):
    """Active (feature, degree, parity) list of a stage, in spec order."""
    kn = known_offsets(stage, ar); out = []
    for f, deg in spec:
        if feature_active(f, kn):
            out.append((f, int(deg), parse_feature(f)[1]))
    return out


def tfeat_sites(T, B, a, b, st, h, device, dtype):
    """Temperature feature t = 8 (1/T - 1/TC_NN) at the sites of one stage: [B, h, h] (or [B, 1, 1] for T [B])."""
    if T.dim() == 1:
        return ((1 / T.to(device, dtype) - 1 / TC_NN) * 8)[:, None, None]
    t = (1 / T.to(device, dtype) - 1 / TC_NN) * 8
    return t[:, a::st, b::st]


class Window:
    """Lazy views y_o of a [B, l, l] field at offset o for the sites (a + st i, b + st j) of one stage."""

    def __init__(s, y, a, b, st):
        s.l = y.shape[-1]; s.a, s.b, s.st = a, b, st
        s.yp = torch.cat([y[:, -2:], y, y[:, :2]], 1); s.yp = torch.cat([s.yp[:, :, -2:], s.yp, s.yp[:, :, :2]], 2)

    def __call__(s, o):
        i0 = 2 + s.a + o[0]; j0 = 2 + s.b + o[1]
        return s.yp[:, i0:i0 + s.l:s.st, j0:j0 + s.l:s.st]


def atom_value(name, Wy, Wn, known, cache):
    if name in cache:
        return cache[name]
    if name == 'c':
        v = Wy((0, 0))
    elif name == '1':
        v = torch.ones_like(Wy((0, 0)))
    elif name[0] in 'mq' and name[1:].isdigit():
        sh = SHELLS[int(name[1:])]; v = 0
        for o in sh:
            v = v + (Wy(o) if name[0] == 'm' else Wy(o) * Wy(o))
        v = v / len(sh)
    elif name.startswith('vb') or name.startswith('vq'):
        sh = SHELLS[int(name[2:])]; v = 0
        for o in sh:
            if o in known:
                v = v + (Wn(o) if name[1] == 'b' else Wn(o) * Wn(o))
        v = v / len(sh)
    elif name.startswith('o['):
        v = Wy(_off(name))
    elif name.startswith('v['):
        if _off(name) not in known:
            raise RuntimeError(f'{name} is not a known offset (future colour)')
        v = Wn(_off(name))
    else:
        raise ValueError(name)
    cache[name] = v
    return v


def feature_maps(feats, Wy, Wn, known):
    """[B, nF, h, w] feature tensor for a list of (feature, deg, parity)."""
    cache = {}; out = []
    for f, _, _ in feats:
        v = None
        for name, p in parse_feature(f)[0]:
            a = atom_value(name, Wy, Wn, known, cache)
            a = a if p == 1 else a ** p
            v = a if v is None else v * a
        out.append(v)
    return torch.stack(out, 1)


class LocalKernel(nn.Module):
    """Linear-in-features staged (ar=4) or factorized (ar=1) categorical kernel. spec = [(feature, t-degree), ...]."""
    hist = 1

    def __init__(s, spec, ar=4, name='lk', dtype=torch.float32):
        super().__init__()
        s.ar = ar; s.name = name; s.spec = [(str(f), int(d)) for f, d in spec]
        for f, d in s.spec:
            parse_feature(f)
            if d < 0:
                raise ValueError(f'negative degree for {f}')
        if len({f for f, _ in s.spec}) != len(s.spec):
            raise ValueError('duplicate feature in spec')
        s.stage_feats = [stage_features(s.spec, k, ar) for k in range(len(stage_origins(ar)))]
        s.known = [known_offsets(k, ar) for k in range(len(stage_origins(ar)))]
        s.dmax = max(d for _, d in s.spec)
        s.W = nn.ParameterList()
        for k, fs in enumerate(s.stage_feats):
            s.W.append(nn.Parameter(torch.zeros(len(fs), s.dmax + 1, 2, dtype=dtype)))
            mask = torch.zeros(len(fs), s.dmax + 1, 1, dtype=dtype)
            for i, (_, d, _) in enumerate(fs):
                mask[i, :d + 1] = 1
            s.register_buffer(f'mask{k}', mask)
            s.register_buffer(f'par{k}', torch.tensor([p for _, _, p in fs], dtype=torch.bool))
        s.register_buffer('Emat', torch.tensor(E_MAT, dtype=dtype)); s.register_buffer('Omat', torch.tensor(O_MAT, dtype=dtype))

    # ------------------------------------------------------------------ bookkeeping
    @property
    def n_params(s):
        """Free parameters (masked-out degree slots excluded)."""
        return int(sum(2 * getattr(s, f'mask{k}').sum().item() for k in range(len(s.W))))

    def weights(s, k):
        return s.W[k] * getattr(s, f'mask{k}')

    def describe(s):
        return dict(name=s.name, ar=s.ar, spec=s.spec, n_params=s.n_params, dmax=s.dmax,
                    stage_features=[[f for f, _, _ in fs] for fs in s.stage_feats], known_offsets=[sorted(k) for k in s.known])

    # ------------------------------------------------------------------ logits
    def stage_logits(s, y, T, new, k):
        """Logits [B, 5, h, w] at the sites of stage k. y: previous frame [B, l, l]; new: new frame [B, l, l] (only its
        values at the stage's known offsets are read; None allowed for stage 0 / ar 1)."""
        a, b, st = stage_origins(s.ar)[k]; B, l, _ = y.shape
        if st == 2 and l % 2:
            raise ValueError('staged sampling needs an even coarse side')
        W = s.weights(k); par = getattr(s, f'par{k}'); fs = s.stage_feats[k]
        Wy = Window(y, a, b, st); Wn = Window(new, a, b, st) if (new is not None and s.known[k]) else None
        F = feature_maps(fs, Wy, Wn, s.known[k])                                    # [B, nF, h, w]
        t = tfeat_sites(T, B, a, b, st, F.shape[-1], y.device, y.dtype)             # [B, h, w] or [B, 1, 1]
        tp = [torch.ones_like(t)]
        for _ in range(s.dmax):
            tp.append(tp[-1] * t)
        lg = 0
        for sel, M in ((~par, s.Emat), (par, s.Omat)):                              # even part, odd part
            if not bool(sel.any()):
                continue
            A = torch.einsum('bfhw,fdj->bdjhw', F[:, sel], W[sel])                  # [B, D, 2, h, w]
            z = 0
            for d in range(s.dmax + 1):
                z = z + A[:, d] * tp[d][:, None]
            lg = lg + torch.einsum('kj,bjhw->bkhw', M, z)
        return lg

    @torch.no_grad()
    def feature_sq_sums(s, y, T, new, k):
        """Sum over chains and stage-k sites of (t^d psi_f)^2, float64 [nF, dmax + 1], and the number of terms. Used only
        by the fit (lklib/fit.py: coordinate scaling of the optimiser and of the ridge penalty); the model itself has no
        data-dependent normalisation."""
        a, b, st = stage_origins(s.ar)[k]; B = y.shape[0]
        Wy = Window(y, a, b, st); Wn = Window(new, a, b, st) if (new is not None and s.known[k]) else None
        F = feature_maps(s.stage_feats[k], Wy, Wn, s.known[k]).double() ** 2
        t2 = tfeat_sites(T, B, a, b, st, F.shape[-1], y.device, torch.float64) ** 2
        out = []; tp = torch.ones_like(t2)
        for d in range(s.dmax + 1):
            out.append((F * tp[:, None]).sum((0, 2, 3))); tp = tp * t2
        return torch.stack(out, 1), B * F.shape[-1] * F.shape[-2]

    @torch.no_grad()
    def regressors(s, y, T, new, k):
        """Design columns t^d psi_f at the sites of stage k, by parity: {0 (even), 1 (odd): (matrix [n, n_cols], [(f, d)])}.
        The logits are E (even columns . coefficients) + O (odd columns . coefficients), so two specs span the same
        models iff their column spaces agree per parity (span-inclusion test)."""
        a, b, st = stage_origins(s.ar)[k]
        F = feature_maps(s.stage_feats[k], Window(y, a, b, st), Window(new, a, b, st) if (new is not None and s.known[k]) else None, s.known[k])
        t = tfeat_sites(T, y.shape[0], a, b, st, F.shape[-1], y.device, y.dtype).expand(F.shape[0], F.shape[2], F.shape[3])
        cols = {0: [], 1: []}; names = {0: [], 1: []}
        for i, (f, d, par) in enumerate(s.stage_feats[k]):
            for e in range(d + 1):
                cols[par].append((F[:, i] * t ** e).reshape(-1)); names[par].append((f, e))
        return {p: (torch.stack(cols[p], 1) if cols[p] else torch.zeros(F[:, 0].numel(), 0, dtype=y.dtype, device=y.device), names[p]) for p in (0, 1)}

    def full_logits(s, ys, T, tgt=None):
        """Teacher-forced logits on the full lattice [B, 5, l, l] (tests / diagnostics)."""
        y = ys[:, 0]; new = None if tgt is None else (tgt.to(y.dtype) - 2) / 2
        out = torch.zeros(y.shape[0], 5, *y.shape[1:], dtype=y.dtype, device=y.device)
        for k, (a, b, st) in enumerate(stage_origins(s.ar)):
            out[:, :, a::st, b::st] = s.stage_logits(y, T, new, k)
        return out

    # ------------------------------------------------------------------ likelihood
    def nll_sum_per_chain(s, ys, T, tgt):
        """Sum over sites of the per-site NLL (exact joint likelihood of the staged model, teacher forcing), [B]."""
        y = ys[:, 0]; new = (tgt.to(y.dtype) - 2) / 2; tot = 0
        for k, (a, b, st) in enumerate(stage_origins(s.ar)):
            lg = s.stage_logits(y, T, new, k)
            ce = nn.functional.cross_entropy(lg, tgt[:, a::st, b::st], reduction='none')
            tot = tot + ce.sum((1, 2))
        return tot

    def nll_per_chain(s, ys, T, tgt):
        l = ys.shape[-1]; return s.nll_sum_per_chain(ys, T, tgt) / (l * l)

    def nll(s, ys, T, tgt):
        """Mean per-site NLL (same normalisation as Staged.nll)."""
        return s.nll_per_chain(ys, T, tgt).mean()

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def step(s, ys, T, g, clamp=None):
        y0 = ys[:, 0]; y = torch.zeros_like(y0)

        def fix(z):
            return z if clamp is None else torch.where(clamp[0][None], torch.full_like(z, float(clamp[1])), z)
        for k, (a, b, st) in enumerate(stage_origins(s.ar)):
            lg = s.stage_logits(y0, T, y, k)                       # reads y only at offsets of earlier stages
            p = torch.softmax(lg.float(), 1); c = p.cumsum(1)
            u = torch.rand((p.shape[0], 1) + p.shape[2:], generator=g, device=p.device, dtype=p.dtype)
            idx = (u > c[:, :4]).sum(1)
            y[:, a::st, b::st] = (idx.to(y.dtype) - 2) / 2
            y = fix(y)
        return y


# ---------------------------------------------------------------------------------------------- B0 <-> LocalKernel

B0_SPEC = (('1', 1), ('c', 1), ('m1', 1), ('m2', 1), ('vb1', 1), ('vb2', 1), ('c^2', 1), ('m1^2', 1), ('m2^2', 1), ('c*m1', 1))


def from_paramkernel(pk, spec=None):
    """LocalKernel whose logits equal those of h2hlib.kernels.ParamKernel(ar=4) `pk` up to a per-site constant
    (B0 special case; spec must contain the B0 features with degree >= 1). Used by the tests."""
    spec = list(spec or B0_SPEC); lk = LocalKernel(spec, ar=4, name='B0map', dtype=torch.float64)
    al = pk.alpha.detach().double(); wH = pk.wH.detach().double(); wG = pk.wG.detach().double()
    odd = {'c': wH[0], 'm1': wH[1], 'm2': wH[2], 'vb1': wH[3], 'vb2': wH[4]}       # v_k H: class vector (-1,-.5,0,.5,1) w
    even = {'c^2': wG[0], 'm1^2': wG[1], 'm2^2': wG[2], 'c*m1': wG[3]}            # v_k^2 G: (1,.25,0,.25,1) u
    with torch.no_grad():
        for k, fs in enumerate(lk.stage_feats):
            W = lk.W[k]
            for i, (f, _, _) in enumerate(fs):
                if f == '1':
                    W[i, 0] = torch.stack([al[0, 0], al[1, 0]]); W[i, 1] = torch.stack([al[0, 1], al[1, 1]])
                elif f in odd:
                    W[i, 0] = torch.stack([odd[f][0], .5 * odd[f][0]]); W[i, 1] = torch.stack([odd[f][1], .5 * odd[f][1]])
                elif f in even:
                    W[i, 0] = torch.stack([even[f][0], .25 * even[f][0]]); W[i, 1] = torch.stack([even[f][1], .25 * even[f][1]])
    return lk
