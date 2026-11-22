"""Local stochastic kernels on the coarse (2x2-block) lattice behind one stepping interface.

KERNEL INTERFACE (what every emulator-like method must provide; external models implement it)
  attribute  hist : int                number of past coarse frames consumed (newest first)
  method     step(ys, T, g, clamp=None) -> y_next [B, l, l]
             ys    [B, hist, l, l] float, values in {-1, -.5, 0, .5, 1}
             T     [B] (one temperature per chain) OR [B, l, l] (per-coarse-site temperature field)
             g     torch.Generator (all randomness must come from it -> deterministic)
             clamp optional (mask [l, l] bool, value): sites held at value (fixed boundary)
  method     nll(ys, T, tgt) -> mean per-site NLL (training/validation; tgt int64 in 0..4)
  The kernel sees ONLY coarse frames and temperatures. It never sees microscopic spins or truth curves.

FieldEmu wraps a trained coarse_emulator.Emu (e.g. C4r5) WITHOUT touching its weights (`p2` in identifiers and in the
kernel type 'p2' = lib/coarse_emulator.py). coarse_emulator.Emu broadcasts one
temperature per chain into a constant feature map t = 8 (1/T - 1/TC_NN); FieldEmu builds the same feature from a per-site
temperature field, so the trained first convolution reads a map instead of a constant. For a uniform field the logits and
the samples are bitwise identical to coarse_emulator.Emu (tests/matched_comparison/test_kernels.py). With a non-uniform field the network is used
outside its training distribution (it never saw temperature gradients) - that is the point of the temperature-gradient and driven-protocol studies.

Temperature feature. t = 8 (1/T - 1/TC_NN) uses the exact NN Tc only as a fixed centring constant: replacing TC_NN by
any other constant c (e.g. the contract's truth-free pilot centre c0) changes t by the constant 8 (1/c - 1/TC_NN), which
the first layer absorbs exactly into its bias (a linear map of an input channel plus a constant). No Tc information is
carried by the choice; TC_NN is kept so that pilot checkpoints load unchanged.

ParamKernel is the parametric baseline. ar=1 is exactly the quench study's 18-parameter kernel M3
(isingemu/reference/diag_quench/quench_study/kernels.py::LocalLogistic,
18 parameters, re-implemented here with a field-valued temperature): independent per-site 5-way logits from the site value c,
the mean of its 4 NN n and of its 4 diagonal neighbours d, linear in t = 8 (1/T - 1/TC_NN). ar=4 ("M3c4") adds the same
4-colour staged sampling as C4 / C4r5 and 4 parameters for the already-sampled new values of the 4 NN and 4 diagonal
neighbours (n_new, d_new, each linear in t), 22 parameters. Both are exactly Z2-equivariant and convex in the parameters.
M3c4 exists so that the parametric baseline is not handicapped by the output-independence defect that the
output-structure pilot showed
to be the dominant error; it is an addition, not part of the quench study.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .sim import DEV, TC_NN

import isingemu

P2_DIR = isingemu.path('lib')


def import_p2():
    """Import lib/coarse_emulator.py read-only (module import has no side effects; it hard-codes DEV='cuda')."""
    if str(P2_DIR) not in sys.path:
        sys.path.insert(0, str(P2_DIR))
    import coarse_emulator as p2
    return p2


def tfeat(T, B, l):
    """Temperature feature map [B, 1, l, l]: 8 (1/T - 1/TC_NN), same expression as coarse_emulator.Emu.raw."""
    if T.dim() == 1:
        return ((1 / T - 1 / TC_NN) * 8)[:, None, None, None].expand(-1, 1, l, l)
    if tuple(T.shape) != (B, l, l):
        raise ValueError(f'temperature field must be [B, l, l]=({B},{l},{l}); got {tuple(T.shape)}')
    return ((1 / T - 1 / TC_NN) * 8)[:, None]


def stage_masks(l, ar):
    """Same colouring as coarse_emulator.stage_masks (ar 1: one stage; 2: checkerboard; 4: (i%2, j%2))."""
    if ar > 1 and l % 2:
        raise ValueError('staged sampling needs an even coarse side')
    ii, jj = torch.meshgrid(torch.arange(l, device=DEV), torch.arange(l, device=DEV), indexing='ij')
    if ar == 1:
        lab = torch.zeros_like(ii)
    elif ar == 2:
        lab = (ii + jj) % 2
    else:
        lab = (ii % 2) * 2 + (jj % 2)
    return [(lab == s).float()[None] for s in range(ar)]


class Staged(nn.Module):
    """Shared staged likelihood / sampler (same logic as coarse_emulator.Emu.nll/step). Subclasses define
    forward(ys, T, vis, known, stg) -> logits [B, 5, l, l] and attributes hist, ar."""

    def stages(s, l):
        ms = stage_masks(l, s.ar); out = []; known = torch.zeros_like(ms[0])
        for k, m in enumerate(ms):
            oh = torch.zeros(s.ar, 1, 1, device=DEV); oh[k] = 1
            out.append((m, known.clone(), oh)); known = known + m
        return out

    def nll(s, ys, T, tgt):
        if s.ar == 1:
            return nn.functional.cross_entropy(s(ys, T), tgt)
        yn = (tgt.float() - 2) / 2; tot = 0.
        for m, known, oh in s.stages(ys.shape[-1]):
            ce = nn.functional.cross_entropy(s(ys, T, yn * known, known, oh), tgt, reduction='none'); tot = tot + (ce * m).mean()
        return tot

    def nll_per_chain(s, ys, T, tgt):
        if s.ar == 1:
            return nn.functional.cross_entropy(s(ys, T), tgt, reduction='none').mean((1, 2))
        yn = (tgt.float() - 2) / 2; tot = 0.
        for m, known, oh in s.stages(ys.shape[-1]):
            tot = tot + (nn.functional.cross_entropy(s(ys, T, yn * known, known, oh), tgt, reduction='none') * m).mean((1, 2))
        return tot

    @torch.no_grad()
    def step(s, ys, T, g, clamp=None):
        def samp(lg):
            p = torch.softmax(lg, 1).permute(0, 2, 3, 1)
            return (torch.multinomial(p.reshape(-1, 5), 1, generator=g).view(p.shape[:3]).float() - 2) / 2

        def fix(y):
            return y if clamp is None else torch.where(clamp[0][None], torch.full_like(y, float(clamp[1])), y)
        if s.ar == 1:
            return fix(samp(s(ys, T)))
        y = torch.zeros_like(ys[:, 0])
        for m, known, oh in s.stages(ys.shape[-1]):
            # coarse_emulator: y = y + samp(s(ys, T, y, known, oh)) * m. The visible input is y * known: without a clamp this equals
            # y exactly (y is 0 on not-yet-sampled sites), so coarse_emulator is reproduced bitwise; with a clamp, clamped sites that
            # belong to a later stage are already set in y but stay invisible (vis = 0 where known = 0), so the sampler
            # never sees inputs outside its training distribution. A clamped site becomes visible, with
            # its clamp value, once its stage has been passed.
            y = fix(y + samp(s(ys, T, y * known, known, oh)) * m)
        return y


class FieldEmu(Staged):
    """coarse_emulator.Emu with a per-site temperature feature. The wrapped module's parameters are the trained ones, unchanged."""

    def __init__(s, emu):
        super().__init__()
        s.emu = emu; s.hist = emu.hist; s.ar = emu.ar

    def raw(s, ys, T, vis, known, stg):
        B, _, l, _ = ys.shape
        x = [ys, tfeat(T, B, l)]
        if s.ar > 1:
            x += [vis[:, None], known[:, None].expand(B, 1, l, l), stg[None].expand(B, -1, l, l)]
        return s.emu.net(torch.cat(x, 1))

    def forward(s, ys, T, vis=None, known=None, stg=None):
        return .5 * (s.raw(ys, T, vis, known, stg) + s.raw(-ys, T, None if vis is None else -vis, known, stg).flip(1))


def new_p2_emu(variant='C4r5'):
    p2 = import_p2()
    return p2.Emu(**p2.VARS[variant]).to(DEV)


def load_p2_emu(path, variant='C4r5'):
    """Load a trained coarse-emulator state dict (e.g. net_C4r5_s1.pt) into a FieldEmu (read-only)."""
    emu = new_p2_emu(variant)
    emu.load_state_dict(torch.load(path, map_location=DEV))
    emu.eval()
    return FieldEmu(emu)


V5 = (-1., -.5, 0., .5, 1.)


class ParamKernel(Staged):
    """The local-logistic M3 (ar=1, 18 params) or its staged 4-colour extension M3c4 (ar=4, 22 params). See module docstring.
    logit_k = alpha_k(t) + v_k H + v_k^2 G, v_k = (k-2)/2, alpha = (a0, a1, 0, a1, a0), a_i = p_i0 + p_i1 t
    H = sum_{f in (c, n, d[, n_new, d_new])} (w_f0 + w_f1 t) f,   G = sum_{g in (c^2, n^2, d^2, c n)} (u_g0 + u_g1 t) g."""
    hist = 1

    def __init__(s, ar=1):
        super().__init__()
        if ar not in (1, 4):
            raise ValueError('ar must be 1 (M3) or 4 (M3c4)')
        s.ar = ar
        s.alpha = nn.Parameter(torch.zeros(2, 2))
        s.wH = nn.Parameter(torch.zeros(3 if ar == 1 else 5, 2))
        s.wG = nn.Parameter(torch.zeros(4, 2))

    @property
    def n_params(s):
        return sum(p.numel() for p in s.parameters())

    def forward(s, ys, T, vis=None, known=None, stg=None):
        y = ys[:, 0]; B, l, _ = y.shape
        t = tfeat(T, B, l)[:, 0]
        r = lambda f, a, b: torch.roll(f, (a, b), (1, 2))
        nn4 = lambda f: (r(f, 1, 0) + r(f, -1, 0) + r(f, 0, 1) + r(f, 0, -1)) / 4
        dd4 = lambda f: (r(f, 1, 1) + r(f, 1, -1) + r(f, -1, 1) + r(f, -1, -1)) / 4
        lin = lambda w, f: (w[0] + w[1] * t) * f
        n, d = nn4(y), dd4(y)
        H = lin(s.wH[0], y) + lin(s.wH[1], n) + lin(s.wH[2], d)
        if s.ar == 4:
            v = torch.zeros_like(y) if vis is None else vis   # vis is zero on not-yet-sampled sites
            H = H + lin(s.wH[3], nn4(v)) + lin(s.wH[4], dd4(v))
        G = lin(s.wG[0], y * y) + lin(s.wG[1], n * n) + lin(s.wG[2], d * d) + lin(s.wG[3], y * n)
        a0 = s.alpha[0, 0] + s.alpha[0, 1] * t; a1 = s.alpha[1, 0] + s.alpha[1, 1] * t
        z = torch.zeros_like(a0)
        al = torch.stack([a0, a1, z, a1, a0], 1)
        vv = torch.tensor(V5, device=y.device)[None, :, None, None]
        return al + vv * H[:, None] + vv * vv * G[:, None]


# ------------------------------------------------------------------------------------------------ training

def to_inputs(fr, t, hist):
    """ys [B, hist, l, l] (newest first) for target frame index t of int8 frames fr [nf, B, l, l] (values 0..4)."""
    return torch.stack([(fr[t - 1 - h].to(DEV).float() - 2) / 2 for h in range(hist)], 1)


def train_kernel(model, data, iters, seed, lr=2e-3, first_target=2, log_every=0, quench_fraction=.25, callback=None, eval_every=0):
    """Same optimiser and schedule as coarse_emulator.train (Adam lr 2e-3, cosine over `iters`, full-batch frames: every chain at one
    target frame index per iteration). data: list of (frames int8 [nf, B, l, l] on cpu, T [B][, kind]) entries;
    kind 'eq' (default) or 'quench'.
    Entry schedule: without quench entries, iteration it uses eq entry it % n_eq (one size: exactly coarse_emulator.train's order).
    With quench entries, a separate RandomState(seed + 7919) marks a fraction `quench_fraction` of iterations as quench
    iterations (cycling over quench entries); the others cycle over eq entries. Target indices are drawn from
    RandomState(seed), one sequence per entry in list order (eq entries first, so their sequences are unchanged).
    first_target=2 keeps the target set independent of hist<=2, as in coarse_emulator.
    The caller seeds torch (torch.manual_seed(seed)) BEFORE constructing `model` to reproduce coarse_emulator's initialisation.
    Returns the per-iteration training loss list."""
    data = [d if len(d) == 3 else (d[0], d[1], 'eq') for d in data]
    eq = [i for i, d in enumerate(data) if d[2] == 'eq']; qu = [i for i, d in enumerate(data) if d[2] == 'quench']
    if not eq:
        raise ValueError('at least one equilibrium entry is required')
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    rs = np.random.RandomState(seed)
    orders = [rs.randint(first_target, fr.shape[0], size=iters) for fr, _, _ in data]
    isq = (np.random.RandomState(seed + 7919).rand(iters) < quench_fraction) if qu else np.zeros(iters, bool)
    Ts = [torch.as_tensor(T, dtype=torch.float32, device=DEV) for _, T, _ in data]
    hist = []; ne = nq = 0
    model.train()
    for it in range(iters):
        if isq[it]:
            k = qu[nq % len(qu)]; nq += 1
        else:
            k = eq[ne % len(eq)]; ne += 1
        fr = data[k][0]; t = orders[k][it]
        ys = to_inputs(fr, t, model.hist)
        loss = model.nll(ys, Ts[k], fr[t].to(DEV).long())
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        hist.append(float(loss.detach()))
        if log_every and (it + 1) % log_every == 0:
            print(f'  iter {it + 1}/{iters} loss {np.mean(hist[-log_every:]):.4f}', flush=True)
        if callback is not None and eval_every and ((it + 1) % eval_every == 0 or it + 1 == iters):
            model.eval(); callback(it + 1, model); model.train()
    model.eval()
    return hist


@torch.no_grad()
def heldout_nll(model, fr, T, stride=3, first_target=2):
    """Per-chain mean NLL on held-out frames (coarse_emulator.train's validation protocol). Returns numpy [B]."""
    T = torch.as_tensor(T, dtype=torch.float32, device=DEV); acc = []
    for t in range(first_target, fr.shape[0], stride):
        acc.append(model.nll_per_chain(to_inputs(fr, t, model.hist), T, fr[t].to(DEV).long()))
    return torch.stack(acc).mean(0).cpu().numpy()


# ------------------------------------------------------------------------------------------------ temperature channel

T_VARIANTS = ('original', 'centred', 'uniform', 'null')


def temperature_variant(fe, kind, seed=0, eps=.5):
    """New FieldEmu whose first-layer temperature-channel kernel W_T [hidden, 3, 3] (input channel index = hist) is
      'original' unchanged;
      'centred'  every hidden unit's whole sum moved to the centre tap (first-layer POINTWISE temperature input; the
                 primary, prespecified extension). Overall the temperature receptive field is then Chebyshev
                 radius 1 (second 3x3 conv), not 0: a site does not see only its own temperature;
      'uniform'  the sum spread evenly over the 9 taps;
      'null'     original + a seeded zero-sum perturbation (per hidden unit) of Frobenius norm eps * ||W_T||_F.
    Training data only ever contain spatially uniform temperatures, for which the first layer sees t * sum(W_T); every
    variant keeps that sum per hidden unit, so every homogeneous prediction and NLL is preserved (up to float summation
    order; tests check this in float64) while spatial-field predictions may differ: the spatial response is NOT
    identified by the training data and is a prior choice. Weights of the given kernel are not modified."""
    import copy
    if kind not in T_VARIANTS:
        raise ValueError(kind)
    out = copy.deepcopy(fe); w = out.emu.net[0].weight; c = out.hist
    with torch.no_grad():
        W = w[:, c].clone(); S = W.sum((1, 2))
        if kind == 'centred':
            W = torch.zeros_like(W); W[:, 1, 1] = S
        elif kind == 'uniform':
            W = (S / 9)[:, None, None].expand_as(W).clone()
        elif kind == 'null':
            g = torch.Generator(device='cpu'); g.manual_seed(int(seed))
            D = torch.randn(W.shape, generator=g, dtype=torch.float64).to(W.device, W.dtype)
            D = D - D.mean((1, 2), keepdim=True)
            D = D * (eps * W.norm() / D.norm())
            W = W + D
        w[:, c] = W
    out.t_variant = dict(kind=kind, seed=seed, eps=eps if kind == 'null' else None)
    return out


# ------------------------------------------------------------------------------------------------ held-out selection

def chain_split(data, val_frac=.25, seed=20261020):
    """Chain-level train/validation split of training entries [(frames [nf, B, l, l], T [B], kind)]. Strata: temperature
    x initial-condition group (position within that temperature's chains % 3) for 'eq' entries, temperature only for
    'quench' entries. In each stratum round(val_frac n) (at least 1 if n >= 2) chains go to validation, chosen by
    RandomState(seed + entry index). Whole chains move (no frame of a validation chain is ever trained on).
    Returns (train entries, validation entries, manifest)."""
    import hashlib
    tr, va, man = [], [], []
    for e, (fr, T, kind) in enumerate(data):
        Tn = np.asarray(T, float); rs = np.random.RandomState(seed + e); val = []
        for t in np.unique(Tn):
            idx = np.flatnonzero(Tn == t)
            groups = [idx[np.arange(len(idx)) % 3 == g] for g in range(3)] if kind == 'eq' else [idx]
            for gi in groups:
                k = int(round(val_frac * len(gi))); k = max(k, 1) if len(gi) >= 2 else 0
                val += rs.choice(gi, k, replace=False).tolist() if k else []
        val = np.array(sorted(val), int); trn = np.setdiff1d(np.arange(len(Tn)), val)
        tr.append((fr[:, trn], torch.as_tensor(Tn[trn], dtype=torch.float32), kind))
        va.append((fr[:, val], torch.as_tensor(Tn[val], dtype=torch.float32), kind))
        man.append(dict(entry=e, kind=kind, n_train=int(len(trn)), n_val=int(len(val)), overlap=int(len(set(trn) & set(val))),
                        val_idx_sha256=hashlib.sha256(val.tobytes()).hexdigest()))
    return tr, va, man


def validation_nll(model, val, per_chain=False):
    """Mean of per-entry held-out NLL (every 3rd frame, all validation chains), plus the per-entry values.
    per_chain=True also returns the concatenated per-chain NLL vector (entries in order) for PAIRED comparisons."""
    chains = [heldout_nll(model, fr, T) for fr, T, _ in val if fr.shape[1] > 0]
    per = [float(c.mean()) for c in chains]
    if per_chain:
        return float(np.mean(per)), per, np.concatenate(chains)
    return float(np.mean(per)), per


def paired_nll_table(cands, chain_nll):
    """Paired validation-NLL differences between candidate checkpoints on the SAME validation chains.
    chain_nll: {cand_name: per-chain NLL vector}. Relative to the minimum-mean candidate c*, for every candidate c:
    d_i = NLL_c(i) - NLL_c*(i) over chains i, delta = mean d, se = SD(d)/sqrt(n) (chains are independent MCMC chains; the
    per-chain value is a mean over frames, so frame correlation is inside each chain). Returns (best name, table)."""
    names = [c['name'] for c in cands]; means = {c['name']: float(chain_nll[c['name']].mean()) for c in cands}
    best = min(names, key=lambda n: means[n]); table = {}
    for n in names:
        d = chain_nll[n] - chain_nll[best]; se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan')
        table[n] = dict(mean_val_nll=means[n], delta_vs_min=float(d.mean()), se=se, z=float(d.mean() / se) if se > 0 else None, n_chains=int(len(d)))
    return best, table


def tie_rule_choice(cands, table, best, rule='min', k_se=1.0):
    """Deterministic choice among candidates. rule 'min': the minimum-mean candidate. rule 'one_se' (configurable
    k_se): among candidates whose paired delta vs the minimum is <= k_se * SE of that delta, choose the SIMPLEST, defined
    deterministically as (fewest iterations, then smallest lr, then name) - the earliest / least-trained checkpoint."""
    if rule == 'min':
        return best, [best]
    if rule != 'one_se':
        raise ValueError(rule)
    tied = [c for c in cands if table[c['name']]['delta_vs_min'] <= k_se * (table[c['name']]['se'] if np.isfinite(table[c['name']]['se']) else 0.)]
    tied = sorted(tied, key=lambda c: (c['iters'], c['lr'], c['name']))
    return tied[0]['name'], [c['name'] for c in tied]


def _cand_name(lr, iters):
    return f'cand_lr{lr:g}_it{int(iters)}'


def train_candidate(factory, tr, va, lr, iters, seed, quench_fraction, eval_every, cache=None):
    """One selection candidate (same initialisation for all: torch.manual_seed(seed) before factory()). With a cache
    directory the trained state and its record are stored as <cache>/cand_lr<lr>_it<iters>.{pt,json} and re-used, so
    every candidate can run as its own job."""
    import json as _json
    from pathlib import Path as _P
    if cache is not None:   # explicit names: lr values contain dots, so Path.with_suffix would truncate them
        fpt, fjs = _P(cache) / (_cand_name(lr, iters) + '.pt'), _P(cache) / (_cand_name(lr, iters) + '.json')
        if fjs.exists() and fpt.exists():
            torch.manual_seed(seed); m = factory(); m.load_state_dict(torch.load(fpt, map_location=DEV)); m.eval()
            return m, _json.loads(fjs.read_text())
    torch.manual_seed(seed); m = factory(); curve = []
    cb = lambda it, mm: curve.append([it, validation_nll(mm, va)[0]])
    t0 = __import__('time').time()
    hist = train_kernel(m, tr, iters, seed, lr=lr, quench_fraction=quench_fraction, callback=cb, eval_every=eval_every or max(iters // 4, 1))
    v, per, chains = validation_nll(m, va, per_chain=True)
    rec = dict(lr=lr, iters=int(iters), val_nll=v, val_nll_per_entry=per, val_nll_per_chain=chains.tolist(), val_curve=curve,
               train_loss_last100=float(np.mean(hist[-100:])), train_s=__import__('time').time() - t0, name=_cand_name(lr, iters))
    if cache is not None:
        _P(cache).mkdir(parents=True, exist_ok=True); torch.save(m.state_dict(), fpt)
        fjs.write_text(_json.dumps(rec, indent=1))
    return m, rec


def _edges(lrs, its, lr, it):
    """Edge flags of a chosen candidate on the prespecified grid (only for dimensions with more than one value)."""
    e = []
    if len(lrs) > 1 and lr == max(lrs):
        e.append('lr_max')
    if len(lrs) > 1 and lr == min(lrs):
        e.append('lr_min')
    if len(its) > 1 and it == max(its):
        e.append('iters_max')
    return e


def select_and_train(factory, data, sel, seed, quench_fraction=.25, cache=None, only=None):
    """Prespecified candidate grid sel = dict(lr=[...], iters=[...], val_frac, eval_every, split_seed, expand_on_edge):
    every (lr, iters) candidate is trained from the same initialisation on the TRAIN chains only, with its held-out NLL
    curve recorded; the lowest final validation NLL wins (no refit on validation chains). EDGE POLICY: if
    the winner lies on the edge of a grid dimension with more than one value (largest/smallest lr, largest iters), it
    is flagged and - with expand_on_edge (default True) - ONE prespecified expansion round is run (lr x4 or /4, iters x2,
    from the winner) and the selection repeated over all candidates; flags remain in the record.
    only=(lr, iters): train/cache that single candidate and return (None, record) - a per-candidate job.
    Returns (model, record)."""
    tr, va, man = chain_split(data, sel.get('val_frac', .25), sel.get('split_seed', 20261020)); ee = sel.get('eval_every')
    if only is not None:
        m, rec = train_candidate(factory, tr, va, only[0], only[1], seed, quench_fraction, ee, cache); return None, rec
    cands, models = [], {}
    for lr in sel['lr']:
        for iters in sel['iters']:
            m, rec = train_candidate(factory, tr, va, lr, iters, seed, quench_fraction, ee, cache); cands.append(rec); models[(lr, iters)] = m
    for c in cands:   # cached records without per-chain values: recompute from the cached model
        c.setdefault('name', _cand_name(c['lr'], c['iters']))
        if 'val_nll_per_chain' not in c:
            c['val_nll_per_chain'] = validation_nll(models[(c['lr'], c['iters'])], va, per_chain=True)[2].tolist()
    rule = sel.get('criterion', 'val_nll'); k_se = sel.get('k_se', 1.0); roll = {}

    def choose(cs):
        """Winner of candidate list cs by the ACTIVE criterion (also used for the edge check)."""
        for c in cs:
            c.setdefault('name', _cand_name(c['lr'], c['iters']))
            if 'val_nll_per_chain' not in c:
                c['val_nll_per_chain'] = validation_nll(models[(c['lr'], c['iters'])], va, per_chain=True)[2].tolist()
        chain_nll = {c['name']: np.asarray(c['val_nll_per_chain'], float) for c in cs}
        best_name, table = paired_nll_table(cs, chain_nll)   # chain-level mean (the unit of the paired SE)
        if rule == 'val_nll':
            name, tied = tie_rule_choice(cs, table, best_name, 'min')
        elif rule == 'val_nll_one_se':
            name, tied = tie_rule_choice(cs, table, best_name, 'one_se', k_se)
        elif rule == 'rollout_val':
            for c in cs:
                if c['name'] not in roll:
                    rf = None if cache is None else __import__('pathlib').Path(cache) / (c['name'] + f".roll_{sel['rollout']['chains']}_{sel['rollout']['burn']}_{sel['rollout']['nrec']}.json")
                    if rf is not None and rf.exists():
                        roll[c['name']] = __import__('json').loads(rf.read_text())
                    else:
                        roll[c['name']] = rollout_val_score(models[(c['lr'], c['iters'])], va, sel['rollout'], seed)
                        if rf is not None:
                            rf.write_text(__import__('json').dumps(roll[c['name']], indent=1))
            order = sorted(cs, key=lambda c: (roll[c['name']]['score'], c['iters'], c['lr'], c['name']))   # deterministic tie-break
            name = order[0]['name']; tied = [c['name'] for c in order if roll[c['name']]['score'] == roll[name]['score']]
        else:
            raise ValueError(f'unknown selection criterion {rule}')
        return name, tied, table, best_name
    init_name, _, _, _ = choose(cands); init = [c for c in cands if c['name'] == init_name][0]
    edges = _edges(sel['lr'], sel['iters'], init['lr'], init['iters']); expansion = []
    if edges and sel.get('expand_on_edge', True):
        new = set()
        if 'lr_max' in edges: new.add((init['lr'] * 4, init['iters']))
        if 'lr_min' in edges: new.add((init['lr'] / 4, init['iters']))
        if 'iters_max' in edges: new.add((init['lr'], init['iters'] * 2))
        for lr, iters in sorted(new):
            m, rec = train_candidate(factory, tr, va, lr, iters, seed, quench_fraction, ee, cache); rec['expansion'] = True
            cands.append(rec); models[(lr, iters)] = m; expansion.append([lr, iters])
    chosen_name, tied, table, best_name = choose(cands)
    roll = roll or None
    bc = [c for c in cands if c['name'] == chosen_name][0]
    final_edges = _edges(sorted({c['lr'] for c in cands}), sorted({c['iters'] for c in cands}), bc['lr'], bc['iters'])
    return models[(bc['lr'], bc['iters'])], dict(candidates=cands, chosen=dict(lr=bc['lr'], iters=bc['iters'], val_nll=bc['val_nll'], name=chosen_name),
                                                 initial_winner=dict(name=init_name, lr=init['lr'], iters=init['iters'], criterion=rule),
                                                 min_val_nll_candidate=best_name, paired_val_nll_vs_min=table, tied_within_k_se=tied, k_se=k_se,
                                                 criterion=rule, rollout_val=roll,
                                                 edge_flags_initial=edges, expansion=expansion, edge_flags_final=final_edges,
                                                 rule={'val_nll': 'min mean validation NLL over the prespecified grid (+ one edge expansion); train chains only; no refit',
                                                       'val_nll_one_se': f'among candidates with paired delta <= {k_se} SE of the min-NLL candidate (same validation chains), the simplest = fewest iters, then smallest lr',
                                                       'rollout_val': 'min small-L rollout error against the VALIDATION chains\' own equilibrium moments (contract data only; no target truth)'}[rule],
                                                 split=man)


def rollout_val_score(model, va, rcfg, seed):
    """Within-contract rollout selection criterion. DEFINITION (preregistered):
      * entries: every EQUILIBRIUM validation entry (one per contract size L = 2 l, wide + fine grids concatenated);
        quench entries are not scored;
      * reference: for each distinct temperature T of the entry (rounded to 1e-7), <m2>_val(T), <m4>_val(T) = time- and
        chain-average of the VALIDATION chains' stored coarse frames (all frames), U4_val = 1 - <m4>/(3 <m2>^2);
      * candidate rollout: eq_curve('emu', model, L, Ts, rcfg['chains'], rcfg['burn'], rcfg['nrec'], tag) with the RNG label
        ('selroll', 'selroll|<model seed>|<entry index>', L) - identical for every candidate, so all candidates see the
        same random stream; moments are chain means over rcfg['chains'] per temperature;
      * per-entry error: E_U4 = RMS over T of (U4_roll - U4_val), E_m2 = mean over T of |<m2>_roll / <m2>_val - 1|;
        entry score = E_U4 + E_m2;  candidate score = mean over entries;
      * choice: the smallest score; exact ties broken by (fewest iters, smallest lr, candidate name).
    Uses contract data only (validation chains of the contract); the target truth is never read."""
    from .rollout import eq_curve
    scores, detail = [], {}
    for e, (fr, T, kind) in enumerate(va):
        if kind != 'eq' or fr.shape[1] == 0:
            continue
        l = fr.shape[-1]; Tn = np.asarray(T, float); grid = np.unique(np.round(Tn, 7))
        y = (fr.float() - 2) / 2; m = y.mean((2, 3)).numpy()                      # [nf, B]
        m2v = np.array([(m[:, np.isclose(Tn, t)] ** 2).mean() for t in grid]); m4v = np.array([(m[:, np.isclose(Tn, t)] ** 4).mean() for t in grid])
        U4v = 1 - m4v / (3 * m2v ** 2)
        c = eq_curve('emu', model, 2 * l, grid, rcfg['chains'], rcfg['burn'], rcfg['nrec'], f'selroll|{seed}|{e}', label='selroll')
        m2r, m4r = c['m2'].mean(1), c['m4'].mean(1); U4r = 1 - m4r / (3 * m2r ** 2)
        eu = float(np.sqrt(np.mean((U4r - U4v) ** 2))); em = float(np.mean(np.abs(m2r / m2v - 1)))
        scores.append(eu + em); detail[f'entry{e}_L{2 * l}'] = dict(E_U4=eu, E_m2=em)
    return dict(score=float(np.mean(scores)), detail=detail)
