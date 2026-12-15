"""E3 colour_resample: sampling-time interventions on a staged (colour-autoregressive) kernel. No retraining.

A staged kernel (h2hlib.kernels.Staged: FieldEmu = AR4-RF5, and every other ar > 1 model) samples one step in `ar`
colour stages. Stage k draws all sites of colour k from logits f(past frame, T, vis, known_k, onehot_k), where
vis = (values of THIS step already drawn at colours < k) and known_k is the mask of those colours. `vis` is the ONLY
channel through which a stage depends on the random outcome of the earlier stages of the same step (known_k and
onehot_k are fixed patterns). The interventions act on that channel and on nothing else: weights, temperature feature,
Z2 symmetrisation, stage order, masks and the 5-way sampling rule are the base kernel's.

ColourCut(base, mode, assign)
  'keep'  dependence kept: the generic sampler below with a single replica. Reproduces base.step bit for bit
          (same operations, same order of generator draws; tests_crs.py, and selfcheck() at load on the run device).
  'rep'   independent-colour resampling (the MAIN intervention). `assign[k]` = index of the replica that supplies
          colour k (default 0, 1, ..., ar-1: every colour from its own replica). A replica is an independent intact
          draw of the next frame from the SAME past frame (run only up to the last stage it has to supply). Hence
            - every colour sublattice keeps exactly the base model's one-step law given the past, including all
              single-site marginals and all correlations between sites of that colour;
            - colours with different replica indices are exactly independent given the past: all within-step
              correlations between those colour sublattices are removed;
            - the network only ever sees self-consistent inputs (vis is a genuine partial draw of the model).
          Cost: sum over replicas of (last supplied stage + 1) forward passes; 10 instead of 4 for ar = 4.
  'prev'  stale conditioning (SECONDARY): vis := past frame restricted to the known colours. Every site is then drawn
          independently given the past (fully factorised step, like an AR1 model), 4 passes. The marginals are NOT the
          base model's (the conditioning channel is fed the previous-step values), and those inputs differ in
          distribution from training.
A clamp (fixed boundary) is not supported by the interventions; dxi.run_driven never passes one.
"""
import torch

MODES = ('keep', 'rep', 'prev')


def canonical(assign, ar):
    """Replica labels in first-appearance order (0, then 1, ...): one spelling per partition, so the order of
    generator draws is a function of the partition only."""
    a = tuple(int(x) for x in assign)
    if len(a) != ar:
        raise ValueError(f'assign needs {ar} entries, got {a}')
    seen = []
    for x in a:
        if x not in seen:
            seen.append(x)
    if seen != list(range(len(seen))):
        raise ValueError(f'assign {a} is not canonical (labels must appear in the order 0, 1, 2, ...)')
    return a


class ColourCut:
    """Kernel interface of h2hlib.kernels (attribute hist, method step) around a staged base kernel. Stateless: every
    step depends on (ys, T, generator state) only, so dxi.run_driven's segments and checkpoints stay exact."""
    hist = 1

    def __init__(s, base, mode, assign=None):
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        if getattr(base, 'hist', None) != 1 or getattr(base, 'ar', 1) < 2:
            raise ValueError('ColourCut needs a staged base kernel with hist == 1 and ar > 1')
        s.base, s.ar, s.mode = base, int(base.ar), mode
        if mode == 'rep':
            s.assign = canonical(range(s.ar) if assign is None else assign, s.ar)
        elif assign is not None:
            raise ValueError("assign is only for mode 'rep'")
        else:
            s.assign = (0,) * s.ar if mode == 'keep' else None
        s.last = None if s.assign is None else [max(k for k, a in enumerate(s.assign) if a == r) for r in range(max(s.assign) + 1)]
        s.passes = s.ar if s.assign is None else sum(k + 1 for k in s.last)

    def eval(s):
        return s

    def _draw(s, lg, g):
        """Identical to the closure `samp` of h2hlib.kernels.Staged.step (and p2.Emu.step)."""
        p = torch.softmax(lg, 1).permute(0, 2, 3, 1)
        return (torch.multinomial(p.reshape(-1, 5), 1, generator=g).view(p.shape[:3]).float() - 2) / 2

    @torch.no_grad()
    def step(s, ys, T, g, clamp=None):
        if clamp is not None:
            raise NotImplementedError('ColourCut: clamp is not supported')
        st = s.base.stages(ys.shape[-1])
        if s.mode == 'prev':
            y = torch.zeros_like(ys[:, 0]); src = ys[:, 0]
            for m, known, oh in st:
                y = y + s._draw(s.base(ys, T, src * known, known, oh), g) * m
            return y
        out = None
        for r, kmax in enumerate(s.last):
            y = torch.zeros_like(ys[:, 0])
            for m, known, oh in st[:kmax + 1]:
                y = y + s._draw(s.base(ys, T, y * known, known, oh), g) * m      # the intact stage, verbatim
            if len(s.last) == 1:
                return y
            sel = sum(st[k][0] for k in range(s.ar) if s.assign[k] == r)
            out = y * sel if out is None else out + y * sel
        return out


def describe(cut):
    """Human-readable record of an intervention spec (cfg kernels[*].cut) for tables and manifests."""
    if not cut:
        return 'intact (frozen sampler)'
    if cut['mode'] == 'rep':
        return f"independent-colour resampling, replica per stage {list(cut.get('assign') or 'default')}"
    return dict(keep='dependence kept (generic sampler, one replica)', prev='stale conditioning (vis := past frame on known colours)')[cut['mode']]


@torch.no_grad()
def selfcheck(base, B=6, l=8, steps=3, seed=20261127):
    """On the device of `base`: ColourCut(base, 'keep') and base.step give identical frames for `steps` steps from the
    same generator state (raises otherwise). Called when a cut kernel is built (crs_dxi.kernel_of), so a run never
    starts on a device where the generic sampler is not the intact sampler bit for bit."""
    dev = next(base.parameters()).device
    g1 = torch.Generator(device=dev); g1.manual_seed(seed); g2 = torch.Generator(device=dev); g2.manual_seed(seed)
    y = (torch.randint(0, 5, (B, l, l), device=dev, generator=g1).float() - 2) / 2; torch.randint(0, 5, (B, l, l), device=dev, generator=g2)
    T = torch.linspace(2.0, 2.6, B, device=dev); k = ColourCut(base, 'keep'); a = b = y
    for i in range(steps):
        a = base.step(a[:, None], T, g1); b = k.step(b[:, None], T, g2)
        if not torch.equal(a, b):
            raise RuntimeError(f'selfcheck failed at step {i}: the generic sampler with the dependence kept differs from the intact sampler')
    return True
