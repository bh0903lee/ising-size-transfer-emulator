"""Code tests of N18 prior_work (PLAN.md s10). CPU by default (H2H_DEVICE=cpu unless given).

  python -B tests_pw.py        writes nothing outside a temporary directory under PW_TMP or /tmp

  1 interface     G and D: hist = 1, step values in the 5 block values, shapes; frozen h2hlib kernel_run with a uniform
                  per-site T field == per-chain T (bitwise); clamp held; frozen heldout_nll / validation_nll (G);
                  rollout_val_score and lklib.gate.run_gate (tiny settings) finite; frozen dxi.run_driven segmented ==
                  unsegmented (bitwise) for G and D
  2 generator     all randomness from the torch.Generator: same seed -> identical step / eq_curve / quench_curve, other
                  seed -> different; the global torch RNG neither changes the output nor is consumed
  3 size          circular padding and size independence: the SAME weights run at L = 16 and L = 128; on an 8-fold tiled
                  periodic input the L = 128 output equals the tiled L = 16 output (G logits, D network output); G exactly
                  translation equivariant for every shift, D for shifts by 4 (stride-2 grid); D refuses l % 4 != 0
  4 wbce          context codes == brute-force window codes; counts, K, S, w_c = S / (K n_c) recomputed by loops; mean
                  weight over sites = 1; two computations identical; weight maps of the trainer match the table
  5 project       projection to {-1, -.5, 0, .5, 1}: nearest value, clip, ties half away from zero, odd symmetry
  6 flip          sign-flip augmentation: (y, dy) -> (-y, -dy), T unchanged; D training inputs psi = dy / A_res
  7 ve-sde        Tan Eq. S13: dSigma^2/ds = g^2 (finite differences), Sigma(0) = 0, Sigma^2(1) closed form, EM grid
                  log-spaced from 1 to s_eps with n steps, DPM grid uniform in -log Sigma; DSM loss 0 for the exact noise
                  predictor and = E||eta||^2 for a zero output
  8 sampler toy   exact conditional known: per-site 5-atom mixture (atoms = allowed increments, weights pi) with its
                  analytic VE score; EM-2000 and DPM-Solver++(2M)-32 samples, projected, reproduce pi (chi-square);
                  Gaussian data: mean / variance reproduced
  9 likelihood G  nll == -log softmax of the target class; step frequencies == softmax probabilities
  10 training     G training deterministic (two runs bitwise equal, best-loss parameters kept, early stopping); D training
                  resumed from a checkpoint == uninterrupted (bitwise); EMA weights stored
  11 adapter      pw_dxi.kernel_of loads pw_gao / pw_diff nets with a valid manifest; refuses a wrong sha256, contract
                  id, family, sampler; the C4r5 type falls through to dxi; EXTRA_LIBS in dxi.LIBS; lock_code adds the
                  selection and sampler-check records; non-finite check = lk_dxi.run_job; pw_post renames, keeps numbers
                  and does not flag pw kernels as reference models
  12 jobs/select  prerequisites (dpart after dtrain of the check seed, dcheck after every dpart, dgate after dcheck), visible
                  list; a check record for another candidate list refused; select refuses without references, chooses min
                  V_eq among passing seeds, reference rule; dxicfg refuses run B when the sampler decision is none
  13 worker       the frozen lk_worker loop through pw_worker (shim): references first, prerequisite order (the visible
                  list grows as prerequisites finish); a given-up prerequisite stops the worker (exit 2) and its dependants
                  never run; the real lk module is restored
  15 main model  C4r5 net_emu_s1..s3 of contract 0 (cfg main_model; user decision 2026-12-05, DESIGN_BRIEF s1): pw.load_ref =
                  h2h.load_trained (pinned hashes, hist 1; wrong hash / seed file / contract refused); frozen heldout_nll and
                  run_gate; templates A and B carry emu_s7-9 = C4r5_s1..s3 (type p2) consistent with main_model; dxi.kernel_of
                  loads each, nets + manifests locked; pooling group; hist-1 adapter run == frozen dxi bitwise
  16 scheck      sampler check arrays reproduce the frozen gate; paired rule; smallest agreeing NFE
  17 switch       main model = one cfg entry: on copies, editing it to AR4-RF5-H2 (N13 loader) alone is refused; + pw_main.py sync
                  gives a consistent re-hashed set that loads through the N13 loader; hist-2 dispatch == dstr.run_driven_h ==
                  frozen dxi unsegmented bitwise; editing back to C4r5 + sync restores the files byte for byte
  18 fault        NaN / +-inf in G logits, D scores, D sampler state, D state before projection -> NonFinite (GPU fault
                  policy) before sampling / projection; NaN-weight candidates: no gate record or check part published
  14 freeze       required set of 'sel' from the import scan contains pw / pwlib / lk / lklib / h2hlib / h2h.py /
                  pilot2/p2.py / contract.json / reference nets; a manifest missing a file, a changed file, a changed file
                  inside a referenced manifest are refused; dxiA/dxiB add the adapter, post and cfg files
  19 card pin    Audit code re-audit 12-05: R01 pw_worker.launch_job gives the job child CUDA_VISIBLE_DEVICES=<UUID> (index 4,
                  UUID GPU-aaaa: was '4'), R02 H2H_DEVICE=cuda over an inherited cpu; no UUID or a failed CUDA preflight -> exit 3
                  before the frozen loop (no claim); the real preflight fails here (no CUDA), i.e. no CPU fallback; the
                  launchers run with a fake nvidia-smi (nodeA: index 3 dead, -i <UUID> rc 255): pw_sel_worker.sh and
                  pw_dxi_worker.sh pin by UUID, read it by index, start nothing without it, exit 3 -> wait; R04 a busy query
                  with rc 255 and empty stdout starts no A/B worker, and the frozen selection busy check (lk_worker.gpu_busy)
                  counts it as busy; the card gate is keyed by the UUID so dxi's host:<UUID> fail records still quarantine
  20 nodeC     user decision 2026-12-05: run_sel.sh / run_n18.sh accept nodeC GPUs 4-7 from the mirror /home/user/mirror only
                  (other hosts, other cards, other copies refused before ssh / freeze check); pw_copy accepts the mirror root
"""
import copy
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault('H2H_DEVICE', 'cpu')
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


class Skip(Exception):
    """Raised by a test that needs a file that is not part of the public release (reported as SKIP, not as a failure)."""
sys.path.insert(0, str(HERE))
from pwlib import frozen  # noqa: E402,F401
from pwlib import data as PD  # noqa: E402
from pwlib import models as PM  # noqa: E402
from pwlib import train as PT  # noqa: E402
from h2hlib.kernels import heldout_nll, rollout_val_score, validation_nll  # noqa: E402
from h2hlib.rollout import eq_curve, kernel_init_eq, kernel_run, quench_curve  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402

torch.set_num_threads(min(8, torch.get_num_threads()))
KEY = json.loads((HERE / 'cfg_pw.json').read_text())['main_model']['key']        # main model (cfg_pw.json main_model)


def G(seed=0, k=3):
    torch.manual_seed(seed); m = PM.GaoKernel(k).to(DEV)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(3.)
    return m.eval()


def Dm(seed=0, sampler='dpmpp2m4', nf=4):
    torch.manual_seed(seed); return PM.DiffusionKernel(nf=nf, sampler=sampler).to(DEV).eval()


def frames(B, l, seed):
    g = torch.Generator().manual_seed(seed)
    return ((torch.randint(0, 5, (B, l, l), generator=g) - 2) / 2).float().to(DEV)


def toy_entries(seed, sizes=((8, 12, 6), (12, 9, 6))):
    """[(frames int8 [nf, B, l, l], T [B], 'eq')] random frames (structure irrelevant for interface tests)."""
    out = []
    for i, (l, B, nf) in enumerate(sizes):
        g = torch.Generator().manual_seed(seed + i)
        out.append((torch.randint(0, 5, (nf, B, l, l), generator=g).to(torch.int8), torch.as_tensor(np.repeat([2.1, 2.3, 2.5], B // 3), dtype=torch.float32), 'eq'))
    return out


# ------------------------------------------------------------------------------------------------ 1
def test_interface(tmp):
    import lk_dxi
    msgs = []
    for name, m in (('G', G()), ('D', Dm())):
        B, l = 6, 8; y0 = kernel_init_eq(B, l, torch.Generator(device=DEV).manual_seed(1))
        assert m.hist == 1
        yn = m.step(y0[:, None], torch.full((B,), 2.3), torch.Generator(device=DEV).manual_seed(2))
        assert yn.shape == (B, l, l) and set(yn.unique().tolist()) <= {-1., -.5, 0., .5, 1.}
        r1, r2 = [], []
        kernel_run(m, y0, 5, lambda k: torch.full((B,), 2.3), torch.Generator(device=DEV).manual_seed(3), lambda k, y: r1.append(y.clone()))
        kernel_run(m, y0, 5, lambda k: torch.full((B, l, l), 2.3), torch.Generator(device=DEV).manual_seed(3), lambda k, y: r2.append(y.clone()))
        assert all(torch.equal(a, b) for a, b in zip(r1, r2)), f'{name}: uniform field != per-chain T'
        mask = torch.zeros(l, l, dtype=torch.bool, device=DEV); mask[:, :2] = True; r3 = []
        kernel_run(m, y0, 4, lambda k: torch.full((B,), 2.3), torch.Generator(device=DEV).manual_seed(5), lambda k, y: r3.append(y.clone()), clamp=(mask, 1.))
        assert all(bool((y[:, mask] == 1).all()) for y in r3)
        ent = toy_entries(3)
        if name == 'G':
            hv = heldout_nll(m, ent[0][0], ent[0][1]); v = validation_nll(m, ent, per_chain=True); assert hv.shape == (12,) and np.isfinite(v[0])
        rv = rollout_val_score(m, [(ent[0][0], ent[0][1], 'eq')], dict(chains=2, burn=3, nrec=4), 1); assert np.isfinite(rv['score'])
        from lklib.gate import run_gate
        va = [(ent[0][0], ent[0][1], 'eq'), (ent[1][0], ent[1][1], 'eq')]
        gg = run_gate(m, va, [2.1, 2.3, 2.5], 2.27, [2, 4], dict(chains=2, burn=3, nrec=4), 1, dict(n_halfsplit=2, quench_chains=4, tau_chains=2, tau_burn=3, tau_frames=6))
        assert np.isfinite(gg['V_eq']) and set(gg['checks']) == {'L16', 'L24'}
        dxi = lk_dxi.dxi
        p = dict(name='t', kind='periodic', T_mid=2.27, amp=.25, period=8, n_periods=2, rec_every=2, burn=4, window_start=1)
        a = dxi.run_driven('emu', m, 16, p, 3, 4, ('pw_test', 'emu_s1', 'P8', 16), segmented=False)
        b = dxi.run_driven('emu', m, 16, p, 3, 4, ('pw_test', 'emu_s1', 'P8', 16), segmented=True, seg_max=3)
        assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in ('t', 'T') + dxi.REC + ('Sk', 'SkA')), name
        msgs.append(f'{name}: V_eq(tiny) {gg["V_eq"]:.3f}')
    return '; '.join(msgs) + '; per-site T field == per-chain T; clamp; frozen NLL / rollout_val / run_gate; dxi.run_driven segmented == unsegmented (bitwise)'


# ------------------------------------------------------------------------------------------------ 2
def test_generator():
    out = []
    for m in (G(), Dm(sampler='em6')):
        ys = frames(5, 8, 1)[:, None]; T = torch.full((5,), 2.27)
        s = lambda seed: m.step(ys, T, torch.Generator(device=DEV).manual_seed(seed))
        torch.manual_seed(123); st = torch.get_rng_state(); a = s(1); assert torch.equal(torch.get_rng_state(), st), 'global RNG consumed'
        torch.manual_seed(999); b = s(1)
        assert torch.equal(a, b) and not torch.equal(a, s(2))
        e1 = eq_curve('emu', m, 16, [2.2, 2.4], 3, 3, 4, 'det'); e2 = eq_curve('emu', m, 16, [2.2, 2.4], 3, 3, 4, 'det'); e3 = eq_curve('emu', m, 16, [2.2, 2.4], 3, 3, 4, 'det2')
        assert all(np.array_equal(e1[k], e2[k]) for k in e1) and not np.array_equal(e1['m2'], e3['m2'])
        q1 = quench_curve('emu', m, 16, 2.27, 3, [2, 4], 'q'); q2 = quench_curve('emu', m, 16, 2.27, 3, [2, 4], 'q'); assert np.array_equal(q1['m'], q2['m'])
        out.append(type(m).__name__)
    return f'{out}: same generator seed -> identical, other seed -> different, global RNG neither used nor consumed'


# ------------------------------------------------------------------------------------------------ 3
def test_size():
    T = torch.full((3,), 2.3); msgs = []
    g = G(1, 3); g5 = G(1, 5); d = Dm(1)
    y8 = frames(3, 8, 4); y64 = y8.repeat(1, 8, 8)
    for m in (g, g5):
        a = m(y8[:, None], T); b = m(y64[:, None], T)
        assert torch.allclose(b, a.repeat(1, 1, 8, 8), atol=1e-5), 'G tiled'
        sh = m(torch.roll(y8, (3, 5), (1, 2))[:, None], T); assert torch.allclose(sh, torch.roll(a, (3, 5), (2, 3)), atol=1e-5), 'G shift'
    phi8, tf8 = d.cond(y8[:, None], T); phi64, tf64 = d.cond(y64[:, None], T); sg = torch.full((3,), 0.7)
    x8 = frames(3, 8, 9)[:, None] * .3; x64 = x8.repeat(1, 1, 8, 8)
    o8 = d.net(x8, phi8, tf8, sg); o64 = d.net(x64, phi64, tf64, sg)
    err = float((o64 - o8.repeat(1, 1, 8, 8)).abs().max()); assert err < 1e-4, err
    r4 = d.net(torch.roll(x8, (4, 4), (2, 3)), torch.roll(phi8, (4, 4), (2, 3)), tf8, sg); assert torch.allclose(r4, torch.roll(o8, (4, 4), (2, 3)), atol=1e-5)
    r1 = d.net(torch.roll(x8, (1, 0), (2, 3)), torch.roll(phi8, (1, 0), (2, 3)), tf8, sg)
    msgs.append(f'D shift-by-1 deviation {float((r1 - torch.roll(o8, (1, 0), (2, 3))).abs().max()):.2e} (not equivariant, expected)')
    try:
        d.net(x8[..., :6, :6], phi8[..., :6, :6], tf8[..., :6, :6], sg); raise AssertionError('l=6 accepted')
    except ValueError:
        pass
    # receptive field (architecture property): output site (48, 48) at l = 96, sites whose input changes its value
    x = torch.zeros(1, 1, 96, 96, requires_grad=True); ph = torch.zeros(1, 1, 96, 96, requires_grad=True)
    o = d.net(x, ph, torch.zeros(1, 1, 96, 96), torch.full((1,), .5)); o[0, 0, 48, 48].backward()
    nz = ((x.grad[0, 0].abs() + ph.grad[0, 0].abs()) > 0).nonzero(); rf = int((nz - 48).abs().max())
    xg = torch.zeros(1, 2, 96, 96); xg.requires_grad_(True); og = g5.net(xg); og[0, :, 48, 48].sum().backward(); rfg = int(((xg.grad[0].abs().sum(0) > 0).nonzero() - 48).abs().max())
    msgs.append(f'receptive field radius (coarse sites): D {rf} (window {2 * rf + 1}), G-k5 {rfg}')
    yb = frames(2, 64, 5)[:, None]; assert g.step(yb, torch.full((2,), 2.3), torch.Generator().manual_seed(0)).shape == (2, 64, 64)
    assert d.step(yb, torch.full((2,), 2.3), torch.Generator().manual_seed(0)).shape == (2, 64, 64)
    return f'same weights at L=16 and L=128; tiled-input output == tiled output (G exact up to 1e-5, D max err {err:.1e}); G any shift, D shifts by 4; ' + '; '.join(msgs)


# ------------------------------------------------------------------------------------------------ 4
def test_wbce():
    g = torch.Generator().manual_seed(3)
    pool = [dict(prev=torch.randint(0, 3, (40, 4, 4), generator=g).to(torch.int8), n=40), dict(prev=torch.randint(0, 2, (30, 6, 6), generator=g).to(torch.int8), n=30)]
    for d in pool:
        d.update(tgt=d['prev'].clone(), T=torch.full((d['n'],), 2.3))
    c = PD.context_codes(pool[0]['prev'][:2])
    for b in range(2):
        for i in range(4):
            for j in range(4):
                v = 0; p = 1
                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        v += int(pool[0]['prev'][b, (i + di) % 4, (j + dj) % 4]) * p; p *= 5
                assert int(c[b, i, j]) == v
    w, st = PD.wbce_table(pool); w2, st2 = PD.wbce_table(pool); assert np.array_equal(w, w2) and st == st2
    from collections import Counter
    cnt = Counter()
    for d in pool:
        cnt.update(PD.context_codes(d['prev']).reshape(-1).tolist())
    S = sum(cnt.values()); K = len(cnt)
    assert st['K'] == K and st['S'] == S and all(abs(w[k] - S / (K * n)) < 1e-12 * S for k, n in cnt.items()) and abs(st['w_mean_over_sites'] - 1) < 1e-12
    assert np.count_nonzero(w) == K
    P = PT.pool_to(pool, 'cpu', w)
    assert all(torch.allclose(P[e]['w'], torch.as_tensor(w, dtype=torch.float32)[PD.context_codes(pool[e]['prev'])]) for e in range(2))
    return f'codes == brute force; K {K}, S {S}, w = S/(K n_c) exact, site-mean weight 1, deterministic; trainer weight maps match'


# ------------------------------------------------------------------------------------------------ 5
def test_project():
    x = torch.linspace(-1.6, 1.6, 6401, dtype=torch.float64).float(); p = PM.project5(x); V = torch.tensor([-1, -.5, 0, .5, 1.])
    assert set(p.unique().tolist()) <= set(V.tolist())
    d = (x[:, None].clamp(-1, 1) - V[None]).abs(); best = d.min(1).values
    assert torch.allclose((x.clamp(-1, 1) - p).abs(), best, atol=1e-6)
    ties = torch.tensor([-.75, -.25, .25, .75]); assert PM.project5(ties).tolist() == [-1., -.5, .5, 1.]
    assert torch.equal(PM.project5(-x), -PM.project5(x)) and PM.project5(torch.tensor([7., -7.])).tolist() == [1., -1.]
    return 'nearest allowed value, clip to [-1, 1], ties half away from zero, odd symmetry'


# ------------------------------------------------------------------------------------------------ 6
def test_flip():
    y = frames(4, 8, 1); yn = frames(4, 8, 2); T = torch.tensor([2., 2.1, 2.2, 2.3])
    a, b, c = PD.flip_augment(y, yn, T)
    assert torch.equal(a, torch.cat([y, -y])) and torch.equal(b, torch.cat([yn, -yn])) and torch.equal(c, torch.cat([T, T]))
    m = Dm(); tg = (yn * 2 + 2).round().long()
    psi, phi, tf = PT.diff_inputs(m, y, tg, T)
    assert torch.allclose(psi[:4, 0], (yn - y) / 2) and torch.allclose(psi[4:], -psi[:4]) and torch.allclose(phi[4:], -phi[:4]) and torch.equal(tf[4:], tf[:4])
    psi0, _, _ = PT.diff_inputs(m, y, tg, T, flip=False); assert psi0.shape[0] == 4
    return '(y, dy) -> (-y, -dy), temperature unchanged, original first; psi = dy / A_res'


# ------------------------------------------------------------------------------------------------ 7
def test_vesde():
    sig = 250.; s = torch.linspace(.01, 1, 50, dtype=torch.float64); h = 1e-6
    d = (PM.Sigma(s + h, sig) ** 2 - PM.Sigma(s - h, sig) ** 2) / (2 * h)
    assert torch.allclose(d, PM.gdiff(s, sig) ** 2, rtol=1e-6), 'dSigma^2/ds != g^2'
    assert float(PM.Sigma(0., sig)) == 0. and abs(float(PM.Sigma(1., sig)) ** 2 - (sig ** 2 - 1) / (2 * math.log(sig))) < 1e-9
    ss = []
    class R:
        nfe = 0
    PM.sample_em(lambda x, sg: (ss.append(float(sg[0])), torch.zeros_like(x))[1], (2, 1, 4, 4), 2, sig, 1e-5, 7, torch.Generator().manual_seed(0), 'cpu', R)
    grid = torch.logspace(0, -5, 8, dtype=torch.float64)
    assert len(ss) == 7 and R.nfe == 7 and np.allclose(ss, PM.Sigma(grid[:-1], sig).numpy(), rtol=1e-6) and abs(float(grid[-1]) - 1e-5) < 1e-15
    sd = []
    PM.sample_dpmpp2m(lambda x, sg: (sd.append(float(sg[0])), torch.zeros_like(x))[1], (2, 1, 4, 4), 2, sig, 1e-5, 5, torch.Generator().manual_seed(0), 'cpu')
    lam = -np.log(sd); assert len(sd) == 5 and np.allclose(np.diff(lam), np.diff(lam)[0]) and abs(sd[0] - float(PM.Sigma(1., sig))) < 1e-3
    m = Dm(); B = 3; psi = frames(B, 8, 1)[:, None] / 2; phi, tf = m.cond(frames(B, 8, 2)[:, None], torch.full((B,), 2.3))
    store = {}

    class Exact(torch.nn.Module):
        def forward(s_, x, p, t, sg):
            return -(x - psi) / sg[:, None, None, None]
    real = m.net; m.net = Exact(); l0 = m.dsm(psi, phi, tf, torch.Generator().manual_seed(1)); m.net = real
    class Zero(torch.nn.Module):
        def forward(s_, x, p, t, sg):
            return torch.zeros_like(x)
    m.net = Zero(); lz = m.dsm(psi.repeat(200, 1, 1, 1), phi.repeat(200, 1, 1, 1), tf.repeat(200, 1, 1, 1), torch.Generator().manual_seed(1)); m.net = real
    assert float(l0.abs().max()) < 1e-6 and abs(float(lz.mean()) - 1) < .02, (l0, lz.mean())
    return 'dSigma^2/ds = g^2, Sigma(0) = 0, Sigma^2(1) closed form; EM grid log-spaced (n NFE), DPM grid uniform in -log Sigma; DSM 0 for the exact noise predictor, 1 for zero output'


# ------------------------------------------------------------------------------------------------ 8
def mixture_out(atoms, pi):
    """out(x, sigma) = sigma * score of the VE-perturbed per-site mixture sum_k pi_k delta(x - a_k)."""
    a = torch.tensor(atoms); lp = torch.log(torch.tensor(pi))

    def f(x, sg):
        s = sg[:, None, None, None].double(); xd = x.double()[..., None]
        logw = lp - (xd - a) ** 2 / (2 * s[..., None] ** 2); w = torch.softmax(logw, -1)
        return ((w * (a - xd)).sum(-1) / s).float()          # sigma * (sum w (a - x) / sigma^2)
    return f


def test_sampler_toy():
    m = Dm(); y = torch.zeros(4000, 1, 4, 4); pi = [.1, .15, .3, .25, .2]; atoms = [(v - 0.) / 2 for v in (-1., -.5, 0., .5, 1.)]   # psi atoms for y_t = 0
    f = mixture_out(atoms, pi); res = {}
    for smp in ('em2000', 'dpmpp2m32'):
        psi = m.sample_increment(y, y, torch.Generator().manual_seed(11), sampler=smp, score_fn=f)
        yn = PM.project5(y[:, 0] + m.A_res * psi[:, 0]); n = torch.stack([(yn == v).sum() for v in (-1., -.5, 0., .5, 1.)]).double(); N = n.sum()
        chi2 = float(((n - N * torch.tensor(pi)) ** 2 / (N * torch.tensor(pi))).sum()); res[smp] = chi2
        assert chi2 < 20.5, (smp, chi2, (n / N).tolist())       # 4 dof, p ~ 4e-4
    yb = torch.full((3000, 1, 4, 4), .5)
    psi = m.sample_increment(yb, yb, torch.Generator().manual_seed(12), sampler='em2000', score_fn=mixture_out([-.75, -.5, -.25, 0., .25], [.2, .2, .2, .2, .2]))
    yn = PM.project5(yb[:, 0] + m.A_res * psi[:, 0]); fr = [float((yn == v).float().mean()) for v in (-1., -.5, 0., .5, 1.)]
    assert max(abs(x - .2) for x in fr) < .02, fr
    mu, s0 = .3, .2

    def gauss(x, sg):
        s = sg[:, None, None, None]; return s * (mu - x) / (s0 ** 2 + s ** 2)
    out = {}
    for smp in ('em2000', 'dpmpp2m32'):
        x = m.sample_increment(torch.zeros(4000, 1, 4, 4), None, torch.Generator().manual_seed(13), sampler=smp, score_fn=gauss)
        out[smp] = (float(x.mean()), float(x.std())); assert abs(out[smp][0] - mu) < .01 and abs(out[smp][1] - s0) < .01, (smp, out[smp])
    return f'5-atom mixture (y_t = 0 and y_t = 0.5) recovered after projection: chi2 {json.dumps({k: round(v, 2) for k, v in res.items()})} (4 dof); Gaussian mean/sd {out}'


# ------------------------------------------------------------------------------------------------ 9
def test_likelihood_g():
    m = G(2); ys = frames(4, 8, 1)[:, None]; T = torch.full((4,), 2.4); tg = torch.randint(0, 5, (4, 8, 8), generator=torch.Generator().manual_seed(1))
    lp = torch.log_softmax(m(ys, T), 1); ref = -lp.gather(1, tg[:, None])[:, 0].mean((1, 2))
    assert torch.allclose(m.nll_per_chain(ys, T, tg), ref, atol=1e-6)
    y1 = frames(1, 8, 3)[:, None].repeat(20000, 1, 1, 1); T1 = torch.full((20000,), 2.4)
    p = torch.softmax(m(y1[:1], T1[:1]), 1)[0, :, 2, 3]; s = m.step(y1, T1, torch.Generator().manual_seed(0))[:, 2, 3]
    f = torch.stack([(s == v).float().mean() for v in (-1., -.5, 0., .5, 1.)])
    assert float((f - p).abs().max()) < .015, (f, p)
    return f'nll == -log softmax(target); sampled frequencies match softmax (max dev {float((f - p).abs().max()):.4f})'


# ------------------------------------------------------------------------------------------------ 10
def tiny_pool(seed=0):
    ent = toy_entries(seed, sizes=((8, 12, 8), (12, 9, 8)))
    q = (torch.randint(0, 5, (8, 6, 8, 8), generator=torch.Generator().manual_seed(seed + 5)).to(torch.int8), torch.full((6,), 2.27), 'quench')
    return PD.draw_pairs(ent + [q], 96, .25, 7)


def test_training(tmp):
    pool = tiny_pool(); w, _ = PD.wbce_table(pool)
    assert [p['n'] for p in pool] == [36, 36, 24] and PD.pool_digest(pool) == PD.pool_digest(tiny_pool())
    tc = dict(lr=1e-2, batch=8, max_epochs=6, plateau_factor=.5, plateau_patience=1, min_lr=1e-6, early_patience=2)
    rs = []
    for _ in range(2):
        torch.manual_seed(1); m = PM.GaoKernel(3); r = PT.train_gao(m, pool, tc, 1, 'cpu', w, log=lambda s: None); rs.append((r, copy.deepcopy(m.state_dict())))
    assert all(torch.equal(rs[0][1][k], rs[1][1][k]) for k in rs[0][1]) and rs[0][0]['history'] == rs[1][0]['history']
    h = rs[0][0]['history']; assert rs[0][0]['train_loss_best'] == min(x['loss'] for x in h) and rs[0][0]['best_epoch'] == int(np.argmin([x['loss'] for x in h]))
    tc2 = dict(lr=1e-3, batch=8, ema=.9, iters=8, flip=True, log_every=2, ckpt_every=3)
    torch.manual_seed(2); a = PM.DiffusionKernel(nf=4); PT.train_diff(a, pool, tc2, 1, 'cpu', ckpt=None, log=lambda s: None)
    torch.manual_seed(2); b = PM.DiffusionKernel(nf=4); ck = tmp / 'd.ckpt.pt'
    r1 = PT.train_diff(b, pool, tc2, 1, 'cpu', ckpt=ck, log=lambda s: None, stop_at=5); assert not r1['finished'] and ck.exists()
    torch.manual_seed(77); c = PM.DiffusionKernel(nf=4); r2 = PT.train_diff(c, pool, tc2, 1, 'cpu', ckpt=ck, log=lambda s: None)
    sa, sc = a.state_dict(), c.state_dict(); assert r2['finished'] and all(torch.equal(sa[k], sc[k]) for k in sa), 'resumed != uninterrupted'
    if not (HERE / 'resume_check.py').exists():                                     # the extended resume check script is not released
        return (f'G training bitwise reproducible, best-loss epoch kept ({rs[0][0]["stop"]}, {len(h)} epochs); D resumed at iteration 5 of 8 == uninterrupted (bitwise); '
                'pool deterministic (resume_check part skipped: resume_check.py not released)')
    import resume_check
    rc = resume_check.run('cpu'); assert rc['all_bitwise'], rc                      # params, Adam, EMA, generator state
    return (f'G training bitwise reproducible, best-loss epoch kept ({rs[0][0]["stop"]}, {len(h)} epochs); D resumed at iteration 5 of 8 == uninterrupted (bitwise); '
            'resume_check (CPU): G restart and D resume at 5 of 12 equal the uninterrupted runs in parameters, Adam state, EMA and generator state; pool deterministic')


# ------------------------------------------------------------------------------------------------ 11
def test_adapter(tmp):
    import pw_dxi
    import pw_post
    from h2hlib import lock
    dxi = pw_dxi.install()
    cfg = json.loads((HERE / 'cfg_pw.json').read_text()); C = (HERE / '..' / 'local_kernel' / cfg['contract']).resolve()
    nets = {}
    for fam, typ, m in (('G-wbce', 'pw_gao', G()), ('D', 'pw_diff', Dm(sampler='dpmpp2m3'))):
        net = tmp / f'net_{fam}.pt'; torch.save(m.state_dict(), net)
        man = dict(type=typ, family=fam, model_type='gao' if typ == 'pw_gao' else 'diffusion', arch=PM.arch_of(m), sampler=None if typ == 'pw_gao' else 'dpmpp2m3',
                   n_params=m.n_params, net_sha256=lock.sha256(net), contract_id=cfg['contract_id'], contract_J2=0.0, train_sizes=[16, 24])
        (tmp / f'net_{fam}.manifest.json').write_text(json.dumps(man)); nets[fam] = (net, typ, m)
    dcfg = dict(contract=str(C), contract_id=cfg['contract_id'], J2=0.0,
                kernels=dict(emu_s1=dict(type='pw_gao', family='G-wbce', net=str(nets['G-wbce'][0]), sha256=lock.sha256(nets['G-wbce'][0])),
                             emu_s2=dict(type='pw_diff', family='D', net=str(nets['D'][0]), sha256=lock.sha256(nets['D'][0]), sampler='dpmpp2m3')))
    for role, fam in (('emu_s1', 'G-wbce'), ('emu_s2', 'D')):
        dxi._KERNELS.clear(); k, sha = dxi.kernel_of(dcfg, role); m = nets[fam][2]
        y = frames(2, 8, 1)[:, None]; T = torch.full((2,), 2.3)
        assert torch.equal(k.step(y, T, torch.Generator().manual_seed(4)), m.step(y, T, torch.Generator().manual_seed(4))) and k.hist == 1
    bad = 0
    for role, mod in (('emu_s1', lambda c: c['kernels']['emu_s1'].update(sha256='0' * 64)), ('emu_s1', lambda c: c.update(contract_id='f' * 64)),
                      ('emu_s1', lambda c: c['kernels']['emu_s1'].update(family='G-ce')), ('emu_s2', lambda c: c['kernels']['emu_s2'].update(sampler='em2000')),
                      ('emu_s2', lambda c: c['kernels']['emu_s2'].update(type='pw_gao'))):
        c = json.loads(json.dumps(dcfg)); mod(c); dxi._KERNELS.clear()
        try:
            dxi.kernel_of(c, role)
        except RuntimeError:
            bad += 1
    dxi._KERNELS.clear(); assert bad == 5, bad
    assert all(p in dxi.LIBS for p in pw_dxi.EXTRA_LIBS) and dxi.run_job is pw_dxi.lk_dxi.run_job and dxi.kernel_of is pw_dxi.kernel_of
    sd = tmp / 'SELOUT'; (sd / 'sel').mkdir(parents=True); (sd / 'ref').mkdir(); (sd / 'check').mkdir()
    for f in ('SELECTION.json', 'GATE_TABLE.md', 'sel/D_s1.json', 'sel/D_s1.gate.json', 'sel/D_samplercheck.json', 'ref/emu_s1.gate.json', 'check/D_s1.em2000.tau.npz'):
        (sd / f).write_text('{"x": 1}')
    (sd / 'check' / 'D_s1.em2000.eq.npz.tmp.npz').write_text('partial')
    c = dict(dcfg, selection_dir=str(sd), selection_sha256=lock.sha256(sd / 'SELECTION.json')); files = sorted(Path(x).name for x in map(str, pw_dxi.selection_files(c)))
    assert files == sorted(['SELECTION.json', 'GATE_TABLE.md', 'D_s1.json', 'D_s1.gate.json', 'D_samplercheck.json', 'emu_s1.gate.json', 'D_s1.em2000.tau.npz']), files
    try:
        pw_dxi.selection_files(dcfg); raise AssertionError('pw kernels without selection_dir accepted')
    except RuntimeError:
        pass
    (sd / 'SELECTION.json').write_text('{"x": 2}')
    try:
        pw_dxi.selection_files(c); raise AssertionError('changed SELECTION accepted')
    except RuntimeError:
        pass
    num = dict(point=.25, ci95=[.1, .4]); sc = dict(P={'200': dict(seed_range=dict(emu=dict(r=[0, 1])), s={},
               models={'emu_s1_L128': dict(r=num, family='emu', stationarity=dict(passed=True), E_m2=num, m2_ratio=num), 'emu_s9_L128': dict(r=num, family='emu', stationarity=dict(passed=True), E_m2=num, m2_ratio=num)},
               baselines={'128': dict(fss_t=dict(paired={'emu_s1_L128': dict(dE_m2=num)}))}, truth={'128': dict(stationarity=dict(passed=True))})})
    pc = dict(role_map=dict(emu_s1='G-wbce', emu_s9='C4r5'), kernels=dict(emu_s1=dict(type='pw_gao', candidate='G-wbce_s1', gate_passed=True, best_attempted=False), emu_s9=dict(type='p2', sha256='a' * 64)))
    o = pw_post.convert(json.loads(json.dumps(sc)), pc); r = o['P']['200']
    assert set(r['models']) == {'G-wbce_L128', 'C4r5_L128'} and 'seed_range' not in r and r['models']['G-wbce_L128']['r'] == num and 'n18' in o and 'n16' not in o
    assert r['models']['G-wbce_L128']['reference_model'] is False and r['models']['C4r5_L128']['reference_model'] is True and pc['kernels']['emu_s1']['type'] == 'pw_gao'
    tab = pw_post.table(o); assert tab.startswith('# N18') and 'emu_s' not in tab
    return 'pw_gao / pw_diff loaded through dxi.kernel_of (same samples as the saved model); wrong sha / contract / family / sampler / type refused; libraries in dxi.LIBS; selection + sampler-check records locked, changed SELECTION refused; non-finite check installed; pw_post renames, keeps numbers, pw kernels not reference'


# ------------------------------------------------------------------------------------------------ 12
def synth_cfg(tmp, fams=('G-wbce', 'D')):
    cfg = json.loads((HERE / 'cfg_pw.json').read_text())
    cfg['families'] = {f: dict(cfg['families'][f], seeds=[1, 2]) for f in fams}
    refd = tmp / 'refs'; refd.mkdir(exist_ok=True); cfg['refs'] = {}
    for n in ('emu_s1', 'emu_s2'):
        (refd / f'{n}.pt').write_bytes(n.encode()); cfg['refs'][n] = str(refd / f'{n}.pt')
    return cfg


def grec(V, passed=True, comp=None):
    comp = comp or {}; ch = {}; ps = {}
    for L in ('L16', 'L24'):
        p = {c: comp.get((L, c), passed) for c in ('E_U4', 'E_m2', 'E_q', 'E_tau')}
        ch[L] = dict(values={c: .01 for c in p}, passed=p, thresholds={c: .02 for c in p}, all=all(p.values()))
        ps[L] = dict(eq=dict(E_U4=.01, E_m2=.01, floor=dict(E_U4=.005, E_m2=.01)), quench=dict(E_q=.01, floor=.02), tau=dict(E_tau=.01, floor=.05))
    return dict(V_eq=V, checks=ch, passed=all(c['all'] for c in ch.values()), per_size=ps)


def write_ref(cfg, out, n, rec):
    from h2hlib import lock
    from lklib import aio
    (out / 'ref').mkdir(parents=True, exist_ok=True); aio.put_json(out / 'ref' / f'{n}.gate.json', dict(rec, net_sha256=lock.sha256(cfg['refs'][n]), val_nll=1.0, val_nll_per_chain=[1.] * 6, n_params=1))


def write_cand(cfg, out, fam, seed, V=None, passed=True, sampler=None, gate=True):
    from h2hlib import lock
    from lklib import aio
    import pw
    n = pw.cname(fam, seed); d = out / 'sel'; d.mkdir(parents=True, exist_ok=True); (d / f'{n}.pt').write_bytes(f'{n}'.encode())
    rec = dict(name=n, family=fam, type=cfg['families'][fam]['type'], seed=seed, arch={}, n_params=10, net_sha256=lock.sha256(d / f'{n}.pt'), contract_id='x', pool_sha256='p',
               train={'train_loss_best': .5, 'dsm_history': [[1, .3]]}, train_sizes=[16, 24], train_on_quench=True, quench_fraction=.25)
    if rec['type'] == 'gao':
        rec.update(val_nll=1.1, val_nll_per_chain=[1.1] * 6, val_nll_chain_counts=[3, 3])
    else:
        rec.update(val_dsm=.2)
    aio.put_json(d / f'{n}.json', rec)
    if gate:
        aio.put_json(d / f'{n}.gate.json', dict(grec(V, passed), net_sha256=rec['net_sha256'], sampler=sampler))


def write_part(out, fam, seed, smp, part):
    from pwlib import scheck
    import pw
    t = json.loads((out / 'sel' / f'{pw.cname(fam, seed)}.json').read_text()); (out / 'check').mkdir(parents=True, exist_ok=True)
    scheck.save(pw.part_file(out, fam, seed, smp, part), {'L16': {part: dict(x=np.zeros(2))}}, dict(net_sha256=t['net_sha256'], sampler=smp, part=part, wall_s=0.))


def write_check(cfg, out, decision):
    from lklib import aio
    fc = cfg['families']['D']; none = decision == 'none'
    aio.put_json(out / 'sel' / 'D_samplercheck.json', dict(family='D', seed=1, net_sha256=json.loads((out / 'sel' / 'D_s1.json').read_text())['net_sha256'], sampler_ref=fc['sampler_ref'],
                 candidates=fc['sampler_candidates'], decision=decision, sampler=fc['sampler_ref'] if none else decision, run_B=not none, rule='r',
                 comparisons={c: dict(agree=c == decision, rows=[]) for c in fc['sampler_candidates']}))


def test_select(tmp):
    import pw
    from lklib import aio
    out = tmp / 'S'; out.mkdir(); cfg = synth_cfg(tmp)
    J = pw.job_list(cfg, out); vis = {j['id'] for j in pw.job_list(cfg, out, visible=True)}
    assert [j['kind'] for j in J][:2] == ['ref', 'ref'] and 'dcheck_D' not in vis and 'dgate_D_s1' not in vis and 'dtrain_D_s2' in vis
    assert pw.cmd_select(cfg, out) == 2
    for n in cfg['refs']:
        write_ref(cfg, out, n, grec(.2, comp={('L24', 'E_tau'): False} if n == 'emu_s2' else None))
    write_cand(cfg, out, 'D', 1, gate=False)
    vis = {j['id'] for j in pw.job_list(cfg, out, visible=True)}; assert 'dpart_D_s1_em2000_tau' in vis and 'dcheck_D' not in vis
    for smp in ['em2000'] + cfg['families']['D']['sampler_candidates']:
        for pt in ('eq', 'tau', 'quench'):
            write_part(out, 'D', 1, smp, pt)
    vis = {j['id'] for j in pw.job_list(cfg, out, visible=True)}; assert 'dcheck_D' in vis and 'dgate_D_s1' not in vis
    write_check(cfg, out, 'dpmpp2m64')
    vis = {j['id'] for j in pw.job_list(cfg, out, visible=True)}; assert 'dgate_D_s1' in vis and 'dgate_D_s2' not in vis
    c = json.loads((out / 'sel' / 'D_samplercheck.json').read_text()); c['candidates'] = ['dpmpp2m32']; aio.put_json(out / 'sel' / 'D_samplercheck.json', c)
    assert pw.check_status(cfg, out, 'D') == 'corrupt'                   # a record for another candidate list is not this check
    write_check(cfg, out, 'dpmpp2m64')
    assert pw.cmd_select(cfg, out) == 2
    write_cand(cfg, out, 'D', 1, .30, sampler='dpmpp2m64'); write_cand(cfg, out, 'D', 2, .10, sampler='dpmpp2m64')
    write_cand(cfg, out, 'G-wbce', 1, .5, passed=True); g2 = grec(.1, comp={('L24', 'E_tau'): False})
    write_cand(cfg, out, 'G-wbce', 2, .1); aio.put_json(out / 'sel' / 'G-wbce_s2.gate.json', dict(g2, net_sha256=json.loads((out / 'sel' / 'G-wbce_s2.json').read_text())['net_sha256'], sampler=None))
    assert all(j['status'] == 'done' for j in pw.job_list(cfg, out))
    assert pw.cmd_select(cfg, out) == 0
    sel = json.loads((out / 'SELECTION.json').read_text())
    assert sel['families']['D']['chosen']['name'] == 'D_s2' and sel['active_components']['L24']['E_tau'] is False
    assert sel['families']['G-wbce']['chosen']['name'] == 'G-wbce_s2'           # its only failure (L24 E_tau) is not an active criterion
    man = json.loads((out / 'nets' / 'net_D.manifest.json').read_text()); assert man['type'] == 'pw_diff' and man['sampler'] == 'dpmpp2m64'
    assert 'Sampler check D' in (out / 'GATE_TABLE.md').read_text()
    # dxicfg: run B refused when no candidate agrees
    t = json.loads((HERE / 'cfg_dxi_B_template.json').read_text()); tp = tmp / 'tB.json'; tp.write_text(json.dumps(dict(t, emulators=[], pw_groups={})))
    pw.cmd_dxicfg(cfg, out, tp, tmp / 'dB.json'); assert json.loads((tmp / 'dB.json').read_text())['kernels']['emu_s1']['sampler'] == 'dpmpp2m64'
    sel = json.loads((out / 'SELECTION.json').read_text()); sel['samplercheck']['D']['run_B'] = False; (out / 'SELECTION.json').write_text(json.dumps(sel))
    try:
        pw.cmd_dxicfg(cfg, out, tp, tmp / 'dB2.json'); raise AssertionError('run B accepted with decision none')
    except SystemExit as e:
        assert 'run B is not done' in str(e)
    return ('prerequisites (dpart after dtrain of the check seed, dcheck after every part, dgate after dcheck; a check record for another candidate list is refused); '
            'select refuses without references / with missing jobs; min V_eq among passing seeds under the reference rule; D manifest carries the checked sampler; dxicfg refuses run B when the decision is none')


# ------------------------------------------------------------------------------------------------ 13
class FakeChild:
    def __init__(s, fn):
        s.fn = fn; s.rc = None

    def poll(s):
        if s.rc is None:
            s.rc = s.fn()
        return s.rc

    def wait(s):
        return s.poll()

    def terminate(s):
        pass


def test_worker(tmp):
    import pw
    import pw_worker
    import lk
    from lklib import aio
    out = tmp / 'W'; out.mkdir(); cfg = synth_cfg(tmp, ('G-wbce', 'D')); cp = tmp / 'cfg_w.json'; cp.write_text(json.dumps(cfg)); order = []

    def run_job(job):
        order.append(job['id']); k = job['kind']
        if k == 'ref':
            write_ref(cfg, out, job['a'], grec(.2))
        elif k == 'cand':
            write_cand(cfg, out, job['a'], int(job['b']), .3)
        elif k == 'dtrain':
            write_cand(cfg, out, job['a'], int(job['b']), gate=False)
        elif k == 'dpart':
            smp, pt = job['b'].split(':'); write_part(out, job['a'], 1, smp, pt)
        elif k == 'dcheck':
            write_check(cfg, out, 'dpmpp2m32')
        elif k == 'dgate':
            n = pw.cname(job['a'], job['b']); aio.put_json(out / 'sel' / f'{n}.gate.json', dict(grec(.2), net_sha256=json.loads((out / 'sel' / f'{n}.json').read_text())['net_sha256'], sampler='dpmpp2m32'))
        return 0
    launch = lambda job, claim: FakeChild(lambda: run_job(job))
    card = dict(host='t', gpu='0', uuid='GPU-test')
    rcs = []
    for _ in range(4):
        rcs.append(pw_worker.run(cp, out, None, test=True, opts=dict(poll_s=0, hb_s=1, wait_s=0), launch=launch, sleep=lambda s: None, card=card))
        if all(j['status'] == 'done' for j in pw.job_list(cfg, out)):
            break
    assert sys.modules['lk'] is lk, 'real lk not restored'
    assert order[:2] == ['ref_emu_s1', 'ref_emu_s2'] and order.index('dcheck_D') > max(i for i, x in enumerate(order) if x.startswith('dpart_')) \
        and min(i for i, x in enumerate(order) if x.startswith('dpart_')) > order.index('dtrain_D_s1') and order.index('dgate_D_s1') > order.index('dcheck_D')
    assert rcs == [0] and all(j['status'] == 'done' for j in pw.job_list(cfg, out)) and not list((out / 'fail').iterdir()), (rcs, order)
    # a hidden job whose prerequisite was given up (failed on 3 distinct cards): the worker stops (exit 2), never runs it
    n1 = len(order); out2 = tmp / 'W2'; out2.mkdir(); (out2 / 'fail').mkdir(); order.clear()
    for i in range(3):
        aio.put_json(out2 / 'fail' / f'dtrain_D_s1.fail.{i}', dict(job='dtrain_D_s1', host='t', uuid=f'GPU-{i}', rc=1))
    out_saved = out
    def run_job2(job):
        nonlocal out
        out = out2; r = run_job(job); out = out_saved; return r
    rc2 = pw_worker.run(cp, out2, None, test=True, opts=dict(poll_s=0, hb_s=1, wait_s=0), launch=lambda job, claim: FakeChild(lambda: run_job2(job)), sleep=lambda s: None, card=card)
    assert rc2 == 2 and 'dcheck_D' not in order and 'dtrain_D_s1' not in order, (rc2, order)
    return f'frozen lk_worker loop via the shim runs every job in prerequisite order ({n1} jobs); the visible list grows as prerequisites finish (one worker call, exit 0); a given-up prerequisite -> exit 2, its dependants never run; real lk restored'


# ------------------------------------------------------------------------------------------------ 14
def test_freeze(tmp):
    import pw_freeze_check as F
    need = F.required('sel')
    must = ['studies/prior_work/pw.py', 'studies/prior_work/pwlib/models.py', 'studies/prior_work/pwlib/train.py', 'studies/prior_work/pwlib/data.py',
            'studies/prior_work/pw_worker.py', 'studies/local_kernel/lk.py', 'studies/local_kernel/lk_worker.py', 'studies/local_kernel/lklib/gate.py',
            'studies/local_kernel/lklib/claims.py', 'studies/local_kernel/lklib/fit.py', 'studies/headtohead/h2hlib/kernels.py', 'studies/headtohead/h2hlib/sim.py',
            'studies/headtohead/h2hlib/rollout.py', 'studies/headtohead/h2hlib/stats.py', 'studies/headtohead/h2h.py', 'studies/pilot2/p2.py',
            'studies/headtohead/MAIN_OUT/s0/contract/contract.json', 'shared/fss/fss.py', 'studies/drive_structure/dstr.py', 'studies/factorial/fmodel.py', 'studies/driven_addons/eligibility.py',
            'studies/headtohead/MAIN_OUT/s0/pred/net_emu_s1.pt', 'studies/headtohead/MAIN_OUT/s0/pred/net_emu_s3.manifest.json',
            'studies/prior_work/pwlib/scheck.py', 'studies/prior_work/pwlib/mainmodel.py', 'studies/drive_structure/FREEZE_MANIFEST.json', 'studies/local_kernel/freeze_check.py', 'studies/prior_work/PLAN.md', 'studies/prior_work/cfg_pw.json', 'studies/headtohead/FREEZE_MANIFEST.json']
    miss = [x for x in must if x not in need]; assert not miss, miss
    assert not any('bench_probe' in x for x in need) and not any(f'net_emu_s{i}' in x for x in need for i in (4, 5, 6))   # seeds 4-6 not used
    assert not any('drive_structure/OUT/' in x for x in need)                         # no N13 net while the main model is C4r5
    p3 = tmp / 'P3'; here = p3 / 'studies' / 'prior_work'; here.mkdir(parents=True); scanned = [str(p3 / 'a.py'), str(here / 'pw.py')]
    (p3 / 'a.py').write_text('a'); (here / 'pw.py').write_text('b')
    refm = p3 / 'studies' / 'headtohead'; refm.mkdir(parents=True); (refm / 'x.py').write_text('x')
    (refm / 'FREEZE_MANIFEST.json').write_text(json.dumps(dict(files={'studies/headtohead/x.py': F.sha(refm / 'x.py')})))
    req = F.required('sel', here, p3, scanned)
    for f in req:
        if not (p3 / f).exists():
            (p3 / f).parent.mkdir(parents=True, exist_ok=True); (p3 / f).write_text('{"files": {}}' if f.endswith('FREEZE_MANIFEST.json') else f)
    man = here / 'FREEZE_MANIFEST.json'; man.write_text(json.dumps(dict(files={f: F.sha(p3 / f) for f in req})))
    assert F.check('sel', man, here, p3, scanned) == []
    m = json.loads(man.read_text()); m['files'].pop('a.py'); man.write_text(json.dumps(m)); assert any('not in FREEZE' in b for b in F.check('sel', man, here, p3, scanned))
    man.write_text(json.dumps(dict(files={f: F.sha(p3 / f) for f in req}))); (p3 / 'a.py').write_text('changed'); assert any('differs' in b for b in F.check('sel', man, here, p3, scanned))
    (p3 / 'a.py').write_text('a'); (refm / 'x.py').write_text('y'); assert any('another hash' in b for b in F.check('sel', man, here, p3, scanned))
    da = F.required('dxiA', here, p3, scanned); assert all(x in da for x in ('studies/prior_work/pw_dxi.py', 'studies/prior_work/pw_post.py', 'studies/prior_work/cfg_dxi_A.json',
                                                                              'studies/prior_work/OUT/SELECTION.json', 'studies/driven_xi/FREEZE_MANIFEST.json', 'studies/prior_work/run_n18.sh'))
    assert 'studies/prior_work/cfg_dxi_B.json' not in da and 'studies/prior_work/cfg_dxi_B.json' in F.required('dxiB', here, p3, scanned)
    return f'sel set from the import scan ({len(need)} files) contains pw, pwlib, lk, lklib, h2hlib, h2h.py, p2.py, fss.py, N13 dstr.py + fmodel + eligibility (imported by the kept n13 loader), contract.json, the C4r5 seed 1-3 reference nets + manifests (no seed 4-6, no N13 net); missing / changed / referenced-manifest change refused; dxiA/dxiB add adapter, post, cfg, selection'


# ------------------------------------------------------------------------------------------------ 15
def frozen_mm_check(cfg, t):
    from pwlib import mainmodel
    return mainmodel.check(cfg, t)


def test_main_model(tmp):
    """Main model = cfg main_model, now C4r5 net_emu_s1..s3 of contract 0 (user decision 2026-12-05, DESIGN_BRIEF s1):
    reference loader (h2h.load_trained, as lk.cmd_ref_gate), frozen gate functions, the three emulator roles of runs A and
    B through dxi's own kernel_of, lock list, pooling, and the hist-1 runner path (dispatch passes through)."""
    import types
    import lk
    import pw
    from h2hlib import lock
    import pw_dxi
    import h2h
    from h2hlib.contract import Contract
    from lklib.gate import run_gate
    dxi = pw_dxi.install(); cfg = json.loads((HERE / 'cfg_pw.json').read_text()); mm = cfg['main_model']; ks = {}
    assert mm['loader'] == 'h2h' and KEY == 'C4r5' and sorted(cfg['refs']) == [f'{KEY}_s{i}' for i in (1, 2, 3)] and set(cfg['refs']) == set(cfg['ref_spec'])
    C = Contract(lk.resolve(cfg['contract']), verify=False); ctx = types.SimpleNamespace(C=C, cid=cfg['contract_id'])
    for name, sp in cfg['ref_spec'].items():
        net = lk.resolve(cfg['refs'][name]).resolve()
        assert net == (frozen.H2H / 'MAIN_OUT' / 's0' / 'pred' / f"net_emu_s{sp['seed']}.pt").resolve() and lock.sha256(net) == sp['sha256'] == mm['sha256'][str(sp['seed'])]
        k, prov = pw.load_ref(ctx, cfg, name); ks[name] = k
        assert k.hist == 1 and prov['loader'] == 'h2h' and prov['net_sha256'] == sp['sha256'] and prov['h2h']
    bad = 0
    for mod in (dict(sha256='0' * 64), dict(seed=2)):
        c2 = json.loads(json.dumps(cfg)); c2['ref_spec'][f'{KEY}_s1'].update(mod)
        c2['refs'][f'{KEY}_s1'] = cfg['refs'][f'{KEY}_s2'] if 'seed' in mod else cfg['refs'][f'{KEY}_s1']
        if 'seed' in mod:
            c2['ref_spec'][f'{KEY}_s1']['sha256'] = cfg['ref_spec'][f'{KEY}_s1']['sha256']
        try:
            pw.load_ref(ctx, c2, f'{KEY}_s1')
        except RuntimeError:
            bad += 1
    other = lk.resolve('../headtohead/MAIN_OUT/s1/contract')
    if (other / 'contract.json').exists():                                           # contract of data set 2 (not released: case skipped)
        try:
            h2h.load_trained(dict(type='p2', variant='C4r5'), lk.resolve(cfg['refs'][f'{KEY}_s1']), Contract(other, verify=False))
        except h2h.ProvenanceError:
            bad += 1
    else:
        bad += 1
    assert bad == 3, bad
    k = ks[f'{KEY}_s1']; ent = toy_entries(5)
    hv = heldout_nll(k, ent[0][0], ent[0][1]); assert hv.shape == (12,) and np.isfinite(hv).all()
    va = [(ent[0][0], ent[0][1], 'eq'), (ent[1][0], ent[1][1], 'eq')]
    gg = run_gate(k, va, [2.1, 2.3, 2.5], 2.27, [2, 4], dict(chains=2, burn=3, nrec=4), 1, dict(n_halfsplit=2, quench_chains=4, tau_chains=2, tau_burn=3, tau_frames=6))
    assert np.isfinite(gg['V_eq'])
    for tn in ('A', 'B'):
        t = json.loads((HERE / f'cfg_dxi_{tn}_template.json').read_text()); ems = t['emulators']
        assert 'emulator' not in t and [(e['role'], e['family'], e['type'], e['variant']) for e in ems] == [(f'emu_s{6 + i}', f'{KEY}_s{i}', 'p2', 'C4r5') for i in (1, 2, 3)]
        assert [p['P'] for p in t['periods']] == [200, 400, 1600] and t['pw_groups'] == {KEY: [f'{KEY}_s1', f'{KEY}_s2', f'{KEY}_s3']}
        assert all(e['sha256'] == cfg['ref_spec'][e['family']]['sha256'] for e in ems) and not frozen_mm_check(cfg, {f'cfg_dxi_{tn}_template.json': t})
    TA, TB = (json.loads((HERE / f'cfg_dxi_{x}_template.json').read_text()) for x in 'AB')
    assert (TA['rng_root'], TB['rng_root']) == ('prior_work_c0_A', 'prior_work_c0_B')                         # independent replicates (N18-05)
    bA, bB = TA['estimated_budget_operator_stop'], TB['estimated_budget_operator_stop']
    assert bA['gpu_h'] == TA['stop_rule']['max_gpu_h'] and bA['gpu_h'] >= bA['estimate_gpu_h'] and TA['stop_rule']['bench'] is None and TB['stop_rule']['bench'] is None
    assert all(bB['by_sampler'][k] >= bB['estimate_gpu_h'][k] + 18 for k in bB['by_sampler']) and 'not an automatic kill switch' in bB['note'].lower().replace('NOT', 'not')
    dcfg = dict(contract=t['contract'], contract_id=t['contract_id'], J2=t['J2'], kernels={e['role']: {q: v for q, v in e.items() if q not in ('role', 'note')} for e in ems})
    for e in ems:
        dxi._KERNELS.clear(); kk, sha = dxi.kernel_of(dcfg, e['role']); assert kk.hist == 1 and sha == e['sha256']
    lc = pw_dxi.lock_code(dict(dcfg, stop_rule=dict(bench=None)), HERE / 'cfg_dxi_B_template.json')
    for e in ems:
        n = dxi.inh.resolve_from(dxi.HERE, e['net']); assert str(n) in lc and str(n.with_name(n.stem + '.manifest.json')) in lc, 'emulator net / manifest not locked'
    import pw_post
    per, pool = pw_post.expand(dict(pw_pairs=[['G-wbce', KEY], ['G-wbce', 'G-ce']], pw_groups=t['pw_groups']))
    assert per == [['G-wbce', f'{KEY}_s1'], ['G-wbce', f'{KEY}_s2'], ['G-wbce', f'{KEY}_s3'], ['G-wbce', 'G-ce']] and pool == [('G-wbce', KEY)]
    bad_em = dict(dcfg, kernels={'emu_s9': dict(dcfg['kernels']['emu_s9'], sha256='0' * 64)}); dxi._KERNELS.clear()
    try:
        dxi.kernel_of(bad_em, 'emu_s9'); raise AssertionError('wrong emulator hash accepted')
    except Exception as ex:   # dxi's own kernel_of
        assert 'AssertionError' not in type(ex).__name__
    dxi._KERNELS.clear()
    p = dict(name='t', kind='periodic', T_mid=2.27, amp=.25, period=8, n_periods=2, rec_every=2, burn=4, window_start=1)
    lab = ('pw_test', 'emu_s9', 'P8', 16); keys = ('t', 'T') + dxi.REC + ('Sk', 'SkA')
    a1 = dxi.run_driven('emu', kk, 16, p, 3, 4, lab, segmented=True, seg_max=3); c1 = pw_dxi._orig_run_driven('emu', kk, 16, p, 3, 4, lab, segmented=True, seg_max=3)
    assert all(np.array_equal(a1[q], c1[q], equal_nan=True) for q in keys)
    return (f'main model {KEY} (h2h loader) seeds 1-3: refs = headtohead MAIN_OUT/s0/pred/net_emu_s1..3 with pinned hashes, pw.load_ref = h2h.load_trained '
            '(hist 1; wrong hash / wrong seed file / other contract refused); frozen heldout_nll and run_gate run; templates A and B carry emu_s7-9 = C4r5_s1..s3 (type p2, '
            'hashes = cfg_pw), P = 200/400/1600, pooling group, consistent with main_model; dxi.kernel_of loads each (wrong hash refused); nets + manifests locked; '
            'pw_post expands the group; hist-1 run through the adapter == frozen dxi.run_driven (bitwise, segmented)')


# ------------------------------------------------------------------------------------------------ 16
def test_scheck(tmp):
    """Sampler check (pwlib/scheck.py): its arrays reproduce the frozen gate's values exactly; parts compose; the paired
    rule and the smallest-NFE decision."""
    from pwlib import scheck
    from lklib.gate import run_gate
    ent = toy_entries(7); g = torch.Generator().manual_seed(3)
    q = (torch.randint(0, 5, (4, 16, 8, 8), generator=g).to(torch.int8), torch.full((16,), 2.27), 'quench')
    va = [(ent[0][0], ent[0][1], 'eq'), q, (ent[1][0], ent[1][1], 'eq')]
    ga = dict(T_fine=[2.1, 2.3, 2.5], Tq=2.27, t_quench=[2, 4, 6], rcfg=dict(chains=3, burn=3, nrec=4), seed=1,
              gcfg=dict(n_halfsplit=2, quench_chains=6, tau_chains=3, tau_burn=3, tau_frames=6))
    for name, m in (('D', Dm(sampler='dpmpp2m3')), ('G', G())):
        gg = run_gate(m, va, **ga); arr = scheck.run(m, va, **ga); comp = scheck.components(arr)
        for Lk, ch in gg['checks'].items():
            for c in ('E_U4', 'E_m2', 'E_q', 'E_tau'):
                a, b = ch['values'].get(c), comp[Lk].get(c)
                assert (a is None and b is None) or (a == b) or (np.isnan(a) and np.isnan(b)), (name, Lk, c, a, b)
            assert comp[Lk]['n_roll_unclosed_at_closed_val'] == gg['per_size'][Lk]['tau']['n_roll_unclosed_at_closed_val']
        parts = scheck.merge(*[scheck.run(m, va, parts=(pt,), **ga) for pt in scheck.PARTS])
        f = tmp / f'sc_{name}.npz'; scheck.save(f, parts, dict(sampler='x')); back, meta = scheck.load(f)
        cb = scheck.components(back); same = lambda x, y: x == y or (isinstance(x, float) and np.isnan(x) and np.isnan(y))
        assert meta['sampler'] == 'x' and scheck.same_layout(arr, back) and all(same(comp[L][k], cb[L][k]) for L in comp for k in comp[L]), (comp, cb)
    sc = dict(n_boot=50, boot_seed=1, z=2.0, margin_frac=0.5)
    ref = scheck.run(Dm(sampler='dpmpp2m3'), va, **ga); r0 = scheck.compare(ref, ref, sc, ga['gcfg'])
    assert r0['agree'] and all(r['diff'] == 0 and r['se'] == 0 and r['status'] == 'pass' for r in r0['rows'] if r['status'] != 'not_verifiable')   # paired: identical -> SE 0
    assert all(r['component'] == 'tau' for r in r0['rows'] if r['status'] == 'not_verifiable')
    assert {r['component'] for r in r0['rows']} == {'m2', 'U4', 'q', 'tau'}
    cp = lambda a: {Lk: {pt: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in qq.items()} for pt, qq in d.items()} for Lk, d in a.items()}
    big = cp(ref); big['L16']['eq']['m2c'] = ref['L16']['eq']['m2c'] * 1.5
    r1 = scheck.compare(ref, big, sc, ga['gcfg']); bad = {(r['size'], r['component']) for r in r1['rows'] if r['status'] == 'fail'}
    assert not r1['agree'] and ('L16', 'm2') in bad and bad <= {('L16', 'm2'), ('L16', 'U4')} and r1['components']['L16/m2'] == 'fail'
    small = cp(ref); small['L16']['eq']['m2c'] = ref['L16']['eq']['m2c'] * 1.00001
    assert scheck.compare(ref, small, sc, ga['gcfg'])['agree']                                   # tiny constant shift: CI inside the margin
    # equivalence, not "within z SE": a noisy candidate whose CI straddles the margin FAILS even if |d| < z SE (old rule passed it)
    noisy = cp(ref); q = noisy['L16']['eq']; sh = np.array([1., -1., 0.]) * .05 * q['m2v'][:, None]   # per-chain +-5 % of validation, mean shift 0
    q['m2c'] = ref['L16']['eq']['m2c'] + sh
    rn = scheck.compare(ref, noisy, sc, ga['gcfg']); fl = [r for r in rn['rows'] if r['size'] == 'L16' and r['component'] == 'm2' and r['status'] == 'fail']
    assert fl and all(abs(r['diff']) < 1e-4 for r in fl) and all(r['ci95'][0] < -r['margin'] or r['ci95'][1] > r['margin'] for r in fl)
    # signed differences (Audit example): EM 0.8, candidate 1.2 of a validation 1.0 differ by 0.4 although their |relative errors| match
    sym = cp(ref); q = sym['L16']['eq']; q['m2v'] = q['m2c'].mean(1) * 1.25; q2 = cp(sym); q2['L16']['eq']['m2c'] = sym['L16']['eq']['m2c'] * 1.5
    pr, pc = scheck.components(sym), scheck.components(q2)
    rr = scheck.compare(sym, q2, dict(sc, margin_frac=7.), ga['gcfg']); m2r = [r for r in rr['rows'] if r['size'] == 'L16' and r['component'] == 'm2']
    assert abs(pr['L16']['E_m2'] - pc['L16']['E_m2']) < 1e-5 and all(abs(r['diff'] - .4) < 1e-5 for r in m2r)        # same error score, signed diff 0.4
    assert all(r['status'] == 'fail' for r in m2r)                                                            # 0.4 > 7 x 0.05 = 0.35 (old rule: error-score diff 0 -> agree)
    # non-finite raw arrays / points are refused, also on saving a part
    for part, key in (('eq', 'm2c'), ('quench', 'm'), ('tau', 'm')):
        nb = cp(ref); Lk = next(k for k in nb if part in nb[k]); nb[Lk][part][key] = nb[Lk][part][key].astype(float); nb[Lk][part][key].flat[0] = np.inf
        for f in (lambda: scheck.compare(ref, nb, sc, ga['gcfg']), lambda: scheck.save(tmp / 'bad.npz', nb, {})):
            try:
                f(); raise AssertionError(f'non-finite {part}/{key} accepted')
            except ValueError:
                pass
    assert not (tmp / 'bad.npz').exists()
    # tau: EM unclosed -> not_verifiable (never agreement evidence); EM closed, candidate unclosed -> fail
    from h2hlib.stats import tau_int
    rg = np.random.RandomState(1); n, ch = 2000, 3; e = rg.normal(0, 1, (n, ch)); ar = np.zeros((n, ch))
    for t in range(1, n):
        ar[t] = .8 * ar[t - 1] + e[t]
    walk = np.repeat(np.linspace(-1, 1, n)[:, None], ch, 1) * 3 + .1 * rg.normal(0, 1, (n, ch))   # drift: the tail never closes
    mk = lambda m: {'L16': {'tau': dict(Ts=np.array([2.3]), m=1. + .05 * m, chains=ch, tau_val=np.array([1.]), closed_val=np.array([True]))}}
    A, W = mk(ar), mk(walk / walk.std()); assert tau_int((A['L16']['tau']['m']) ** 2)[1] and not tau_int((W['L16']['tau']['m']) ** 2)[1]
    rt = scheck.compare(W, A, sc, ga['gcfg'])                                                     # EM unclosed -> not verifiable
    assert [r['status'] for r in rt['rows']] == ['not_verifiable'] and rt['agree'] and rt['not_verifiable'] == ['L16/tau']
    rf = scheck.compare(A, W, sc, ga['gcfg'])                                                     # EM closed, candidate not -> fail
    assert [r['status'] for r in rf['rows']] == ['fail'] and not rf['agree'] and 'not closed' in rf['rows'][0]['reason']
    ra = scheck.compare(A, A, sc, ga['gcfg']); assert [r['status'] for r in ra['rows']] == ['pass'] and ra['rows'][0]['diff'] == 0
    assert scheck.decide({'a': dict(agree=False), 'b': dict(agree=True), 'c': dict(agree=True)}, ['a', 'b', 'c']) == 'b'
    assert scheck.decide({'a': dict(agree=False), 'b': dict(agree=False)}, ['a', 'b']) is None
    other = scheck.run(Dm(sampler='dpmpp2m3'), va, **dict(ga, rcfg=dict(chains=4, burn=3, nrec=4)))
    try:
        scheck.compare(ref, other, sc, ga['gcfg']); raise AssertionError('unpaired layouts accepted')
    except ValueError:
        pass
    return ('scheck arrays reproduce the frozen run_gate values exactly (E_U4, E_m2, E_q, E_tau, unclosed-tau count; D and G); parts compose and survive '
            'save/load; equivalence rule (r5): identical rollouts -> diff 0, SE 0, pass; m2 x 1.5 at L16 -> fail on L16 m2 (U4) only; x 1.00001 passes; a noisy '
            'candidate with d = 0 but CI wider than the margin fails (the old max(margin, 2 SE) rule passed it); signed difference 0.4 where the error scores are equal (Audit example) -> fail; '
            'non-finite raw arrays refused by compare and save (no file); EM-unclosed tau -> not_verifiable; smallest passing candidate chosen, none -> None; unpaired refused')


# ------------------------------------------------------------------------------------------------ 17
def test_switch(tmp):
    """The main model is one cfg entry: on COPIES of cfg_pw.json and the two templates, editing main_model to the N13
    structure AR4-RF5-H2 (loader n13) without sync is refused; after sync the set is consistent (re-hashed, structure from
    the N13 manifests, pairs renamed), loads through N13's loader and runs through the hist-2 dispatch (== dstr.run_driven_h
    == frozen dxi unsegmented); editing back to C4r5 + sync restores the files byte for byte; production files untouched."""
    import shutil as sh
    import pw_dxi
    from pwlib import mainmodel as MM, n13
    import pw_main
    if not (HERE.parent / 'drive_structure' / 'OUT' / 'pred' / 'models' / 'AR4-RF5-H2_s1' / 'net.pt').exists():
        raise Skip('AR4-RF5-H2 checkpoints of drive_structure not released')
    d = tmp / 'switch'; d.mkdir(); cp = d / 'cfg_pw.json'; sh.copy(HERE / 'cfg_pw.json', cp)
    orig = MM.TEMPLATES; MM.TEMPLATES = [d / p.name for p in orig]
    before = {p: p.read_bytes() for p in [HERE / 'cfg_pw.json'] + orig}
    try:
        for p in orig:
            sh.copy(p, d / p.name)
        assert pw_main.main(['check', '--cfg', str(cp)]) == 0
        c = json.loads(cp.read_text()); old_mm = dict(c['main_model'])
        c['main_model'] = dict(key='AR4-RF5-H2', loader='n13', n13_out='../drive_structure/OUT', seeds=[1, 2, 3], roles=old_mm['roles'], sha256={}, note=old_mm['note'])
        cp.write_text(json.dumps(c, indent=1) + '\n')
        try:
            bad = MM.check(c, MM.load_templates())
        except KeyError:
            bad = ['no hashes']
        assert bad                                                                   # edit alone: refused (stale)
        assert pw_main.main(['sync', '--cfg', str(cp)]) == 0
        c = json.loads(cp.read_text()); T = MM.load_templates(); NEW = 'AR4-RF5-H2'
        assert sorted(c['refs']) == [f'{NEW}_s1', f'{NEW}_s2', f'{NEW}_s3'] and not MM.check(c, T)
        assert all(sp['struct'] == dict(ar=4, rf=5, hist=2) and sp['loader'] == 'n13' for sp in c['ref_spec'].values())
        for t in T.values():
            assert t['pw_groups'] == {NEW: [f'{NEW}_s1', f'{NEW}_s2', f'{NEW}_s3']} and all(e['family'].startswith(f'{NEW}_s') and e['type'] == 'n13' for e in t['emulators'])
            assert any(NEW in pr for pr in t['pw_pairs']) and not any(KEY in pr for pr in t['pw_pairs'])
        k, sha = n13.load(c['ref_spec'][f'{NEW}_s1'], c['contract_id'], 0.0, Path(__file__).resolve().parent.parent / 'local_kernel')
        assert k.hist == 2 and (k.emu.ar, k.emu.rf) == (4, 5) and sha == c['main_model']['sha256']['1']
        T['cfg_dxi_A_template.json']['emulators'][0]['sha256'] = '0' * 64; assert MM.check(c, T)
        dxi = pw_dxi.install()
        p = dict(name='t', kind='periodic', T_mid=2.27, amp=.25, period=8, n_periods=2, rec_every=2, burn=4, window_start=1)
        lab = ('pw_test', 'emu_s9', 'P8', 16); keys = ('t', 'T') + dxi.REC + ('Sk', 'SkA')
        a = dxi.run_driven('emu', k, 16, p, 3, 4, lab, segmented=True, seg_max=3)
        b = n13.dstr().run_driven_h('emu', k, 16, p, 3, 4, lab, segmented=False)
        cc = pw_dxi._orig_run_driven('emu', k, 16, p, 3, 4, lab, segmented=False)
        assert all(np.array_equal(a[q], b[q], equal_nan=True) and np.array_equal(a[q], cc[q], equal_nan=True) for q in keys)
        try:
            pw_dxi._orig_run_driven('emu', k, 16, p, 3, 4, lab, segmented=True, seg_max=3); raise AssertionError('frozen dxi accepted segmented hist 2')
        except RuntimeError:
            pass
        c['main_model'] = old_mm; cp.write_text(json.dumps(c, indent=1) + '\n')
        assert pw_main.main(['sync', '--cfg', str(cp)]) == 0
        assert cp.read_bytes() == before[HERE / 'cfg_pw.json'] and all((d / q.name).read_bytes() == before[q] for q in orig), 'switch back is not byte-identical'
    finally:
        MM.TEMPLATES = orig
    assert all(p.read_bytes() == b for p, b in before.items()), 'production cfg touched'
    return (f'main model = cfg_pw.json main_model ({KEY}); on copies: edit to AR4-RF5-H2 (loader n13) alone is refused; sync re-hashes and rewrites refs, '
            'ref_spec (struct ar 4, rf 5, hist 2 from the N13 manifests), emulators (type n13), pw_groups, pw_pairs -> consistent, loads through N13 '
            'dstr.model_kernel; a stale template hash is refused; hist-2 dispatch: segmented run == dstr.run_driven_h == frozen dxi unsegmented (bitwise), '
            'frozen dxi refuses segmented hist 2; edit back to C4r5 + sync restores cfg and templates byte for byte; production files untouched')


# ------------------------------------------------------------------------------------------------ 18
def test_fault(tmp):
    """Audit N18-02: NaN / +inf / -inf in G logits, D scores, D sampler state or the D state before projection raise
    models.NonFinite (a RuntimeError -> GPU fault policy) BEFORE sampling / projection; through the selection-stage
    commands no gate record or sampler-check part is published. (The dxi path: smoke_pw.py fault injection.)"""
    import types
    import pw
    from lklib import aio
    from h2hlib import lock
    y = frames(2, 8, 1)[:, None]; T = torch.full((2,), 2.3); n = 0
    for bad in (float('nan'), float('inf'), -float('inf')):
        lg = torch.zeros(2, 5, 4, 4); lg[0, 2, 1, 1] = bad
        for f in (lambda: PM.sample_categorical(lg, torch.Generator().manual_seed(1)),
                  lambda: Dm().sample_increment(y, y, torch.Generator().manual_seed(1), sampler='dpmpp2m3', score_fn=lambda x, sg: torch.full_like(x, bad)),
                  lambda: Dm().sample_increment(y, y, torch.Generator().manual_seed(1), sampler='em5', score_fn=lambda x, sg: torch.full_like(x, bad))):
            try:
                f(); raise AssertionError(f'non-finite {bad} accepted')
            except PM.NonFinite:
                n += 1
    try:                                                                      # finite scores whose state overflows to inf
        Dm().sample_increment(y, y, torch.Generator().manual_seed(1), sampler='em5', score_fn=lambda x, sg: torch.full_like(x, 3e38)); raise AssertionError('overflow accepted')
    except PM.NonFinite:
        n += 1
    d = Dm(); d.sample_increment = lambda phi, tf, g, **k: torch.full_like(phi, float('inf'))       # state before projection
    try:
        d.step(y, T, torch.Generator().manual_seed(1)); raise AssertionError('inf before projection accepted')
    except PM.NonFinite:
        n += 1
    assert PM.project5(torch.tensor([float('inf')])).item() == 1.            # what the clip alone would have done
    assert issubclass(PM.NonFinite, RuntimeError) and n == 11, n
    # selection stage: a G candidate and the D check seed with NaN weights -> the gate / dpart command raises, nothing published
    cfg = synth_cfg(tmp, ('G-wbce', 'D')); out = tmp / 'FOUT'; (out / 'sel').mkdir(parents=True)
    cfg.update(rollout=dict(chains=2, burn=3, nrec=4), gate=dict(n_halfsplit=2, quench_chains=4, tau_chains=2, tau_burn=3, tau_frames=6), gate_quench_t=[2, 4], seed=1)
    cfg['samplercheck'] = dict(cfg['samplercheck'], overrides=None); cfg['families']['D'] = dict(cfg['families']['D'], check_seed=1, sampler_ref='em5', sampler_candidates=['dpmpp2m3'])
    for fam, m in (('G-wbce', G()), ('D', Dm(sampler='dpmpp2m3'))):
        sd = {k: torch.full_like(v, float('nan')) if v.is_floating_point() else v for k, v in m.state_dict().items()}
        nm = pw.cname(fam, 1); torch.save(sd, out / 'sel' / f'{nm}.pt')
        aio.put_json(out / 'sel' / f'{nm}.json', dict(name=nm, family=fam, type=cfg['families'][fam]['type'], seed=1, arch=PM.arch_of(m), n_params=m.n_params,
                                                       net_sha256=lock.sha256(out / 'sel' / f'{nm}.pt'), contract_id='x', pool_sha256='p'))
        assert pw.train_status(out, fam, 1) == 'trained'
    ent = toy_entries(5); ctx = types.SimpleNamespace(T_fine=[2.1, 2.3, 2.5], Tq=2.27, va=[(ent[0][0], ent[0][1], 'eq'), (ent[1][0], ent[1][1], 'eq')])
    for f in (lambda: pw.cmd_gate(ctx, cfg, out, 'G-wbce', 1), lambda: pw.cmd_dpart(ctx, cfg, out, 'D', 'em5', 'eq'), lambda: pw.cmd_gate(ctx, cfg, out, 'D', 1, sampler='dpmpp2m3')):
        try:
            f(); raise AssertionError('NaN candidate published')
        except PM.NonFinite:
            pass
    assert not (out / 'sel' / 'G-wbce_s1.gate.json').exists() and not (out / 'sel' / 'D_s1.gate.json').exists() and pw.gate_status(out, 'G-wbce', 1) != 'done'
    assert not any((out / 'check').glob('*.npz')) if (out / 'check').exists() else True
    assert pw.part_status(out, 'D', 1, 'em5', 'eq') == 'todo'
    return ('NaN / +inf / -inf in G logits and D scores (EM and DPM++), an overflowing D sampler state and an inf D state before projection raise '
            'NonFinite before sampling / projection (the clip alone would map inf to 1); NaN-weight G and D candidates: cmd_gate and cmd_dpart raise, '
            'no gate record, no check part published (status stays todo)')


# ------------------------------------------------------------------------------------------------ 19
def _fake_bin(d, busy_rc=0, stop_dir=None):
    """Fake nvidia-smi (nodeA: -i 3 dead and -i <UUID> rc 255; -i N --query-gpu=uuid -> GPU-fake-N; busy query: no PID or
    rc busy_rc with EMPTY stdout), fake python (logs CVD / H2H_DEVICE / LK_CARD_UUID / args; pw_worker.py exits 3 once if
    rc3_once exists), fake sleep (no wait). stop_dir: where a dead-card or failed busy query writes STOP (ends the loop)."""
    b = d / 'bin'; b.mkdir(parents=True, exist_ok=True)
    (b / 'nvidia-smi').write_text(f"""#!/usr/bin/env bash
echo "$*" >> {d}/nvsmi.log
case " $* " in *" -i GPU-"*) echo "No devices were found" >&2; exit 255;; esac
case " $* " in *" -i 3 "*) echo "Unable to determine the device handle" >&2; touch {stop_dir}/STOP; exit 255;; esac
case " $* " in *"--query-compute-apps"*) if [ {busy_rc} -ne 0 ]; then touch {stop_dir}/STOP; exit {busy_rc}; fi; exit 0;; esac
case " $* " in *"--query-gpu=uuid"*) i=$(echo "$*" | sed -E 's/.*-i ([0-9]+).*/\\1/'); echo "GPU-fake-$i"; exit 0;; esac
exit 0
""")
    (b / 'fakepy').write_text(f"""#!/usr/bin/env bash
echo "CVD=$CUDA_VISIBLE_DEVICES DEV=${{H2H_DEVICE-unset}} LKU=${{LK_CARD_UUID-unset}} ARGS=$*" >> {d}/py.log
case "$*" in *pw_worker.py*) if [ -e {d}/rc3_once ]; then rm {d}/rc3_once; exit 3; fi;; esac
exit 0
""")
    (b / 'sleep').write_text('#!/usr/bin/env bash\nexit 0\n')
    for f in ('nvidia-smi', 'fakepy', 'sleep'):
        (b / f).chmod(0o755)
    return b


def _run_launcher(tmp, tag, script, args, busy_rc=0, rc3_once=False):
    import subprocess
    d = tmp / 'cardpin' / tag; repo = d / 'repo'; pwd = repo / 'studies' / 'prior_work'; (repo / 'studies' / 'local_kernel').mkdir(parents=True)
    pwd.mkdir(parents=True)
    out = pwd / ('OUT' if 'sel' in script else 'OUT_dxi_A'); (out / 'logs').mkdir(parents=True)
    if rc3_once:
        (d / 'rc3_once').write_text('')
    b = _fake_bin(d, busy_rc, out)
    env = dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", P3_REPO=str(repo), PW_PY=str(b / 'fakepy'), H2H_DEVICE='cpu')
    env.pop('PW_SMOKE_DIR', None); env.pop('LK_CARD_UUID', None)
    r = subprocess.run(['bash', str(HERE / script)] + args, env=env, capture_output=True, text=True, timeout=120)
    rd = lambda f: f.read_text().splitlines() if f.exists() else []
    logs = '\n'.join(x for f in sorted((out / 'logs').glob('*.log')) for x in rd(f))
    return r, rd(d / 'py.log'), rd(d / 'nvsmi.log'), logs


def test_cardpin(tmp):
    import subprocess
    import types
    from unittest import mock
    import pw_worker
    import lk_worker
    (tmp / 'cp_out' / 'logs').mkdir(parents=True)
    claim = types.SimpleNamespace(dir=tmp / 'claim', token='tok'); job = dict(id='ref_emu_s1', kind='ref', a='emu_s1')
    card = dict(host='h', gpu='4', uuid='GPU-aaaa'); seen = []
    with mock.patch.object(pw_worker.subprocess, 'Popen', lambda cmd, **kw: seen.append(kw['env'])), mock.patch.dict(os.environ, {'H2H_DEVICE': 'cpu'}):
        pw_worker.launch_job(job, claim, 'cfg.json', tmp / 'cp_out', '4', card)
        pw_worker.launch_job(job, claim, 'cfg.json', tmp / 'cp_out', None, card)
    e4, e0 = seen
    assert (e4['CUDA_VISIBLE_DEVICES'], e4['H2H_DEVICE'], e4['LK_CARD_UUID']) == ('GPU-aaaa', 'cuda', 'GPU-aaaa'), e4.get('CUDA_VISIBLE_DEVICES')
    assert e0.get('H2H_DEVICE') == pw_worker.ORIG_DEVICE and e0.get('CUDA_VISIBLE_DEVICES') == os.environ.get('CUDA_VISIBLE_DEVICES'), 'gpu None (CPU tests): environment unchanged'
    try:
        pw_worker.launch_job(job, claim, 'cfg.json', tmp / 'cp_out', '4', dict(host='h', gpu='4', uuid='unknown-h-g4')); raise AssertionError('launched without UUID')
    except RuntimeError:
        pass
    # run(): no UUID / failed preflight -> exit 3, the frozen loop (and so any claim) never starts
    calls = []
    with mock.patch.object(lk_worker, 'run', lambda *a, **k: calls.append(k) or 0):
        r1 = pw_worker.run('cfg.json', tmp / 'cp_out', '4', card=dict(host='h', gpu='4', uuid='unknown-h-g4'), preflight=lambda c: None)
        r2 = pw_worker.run('cfg.json', tmp / 'cp_out', '4', card=card, preflight=lambda c: 'CUDA preflight failed (test)')
        r3 = pw_worker.run('cfg.json', tmp / 'cp_out', '4', card=card, preflight=lambda c: None)
        r4 = pw_worker.run('cfg.json', tmp / 'cp_out', None, test=True, card=card)
    assert (r1, r2, r3, r4) == (3, 3, 0, 0) and len(calls) == 2, (r1, r2, r3, r4, len(calls))
    why = pw_worker.cuda_preflight(dict(uuid='GPU-00000000-0000-0000-0000-000000000000'))
    assert why is not None, 'CUDA preflight passed without a usable card'
    launchers = (HERE / 'pw_sel_worker.sh').exists() and (HERE / 'pw_dxi_worker.sh').exists()
    if launchers:
        _cardpin_launchers(tmp)
    # selection busy check (frozen lk_worker.gpu_busy): rc 255 + empty stdout = busy
    b = _fake_bin(tmp / 'cardpin' / 'busy', 255, tmp / 'cardpin' / 'busy')
    with mock.patch.dict(os.environ, {'PATH': f"{b}:{os.environ['PATH']}"}):
        assert lk_worker.gpu_busy('4') is True
    # the frozen card gate with dxi fail records keyed host:<UUID> (UUID pinning): --gpu <UUID> quarantines, --gpu <index> would not
    import socket
    o = tmp / 'cardpin' / 'gate'; (o / 'fail').mkdir(parents=True); host = socket.gethostname()
    for jid in ('emu_s7_P200_L128', 'emu_s8_P200_L128'):
        (o / 'fail' / f'{jid}.ab12cd34.json').write_text(json.dumps(dict(host=host, gpu='GPU-fake-4', card=f'{host}:GPU-fake-4', error='x')))
    gate = lambda gpu: subprocess.run([sys.executable, '-B', str(HERE.parent / 'local_kernel' / 'lk_cards.py'), 'dxi_gate', '--out', str(o), '--gpu', gpu],
                                      env=dict(os.environ, LK_CARD_UUID='GPU-fake-4', CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True).returncode
    old, new = gate('4'), gate('GPU-fake-4')
    assert (old, new) == (0, 6) and (o / f'QUARANTINE_{host}_GPU-fake-4').exists(), (old, new)
    return ('launch_job: CUDA_VISIBLE_DEVICES=<UUID> + H2H_DEVICE=cuda (index 4 / GPU-aaaa; was "4"); no UUID or failed preflight -> exit 3 before the frozen loop; '
            'real preflight fails without a usable card (no CPU fallback); '
            + ('sel/dxi launchers pin by UUID read by index, nothing without UUID, exit 3 -> restart; busy query rc 255 -> no worker (A/B) and ' if launchers else
               'launcher part skipped (launch scripts not released); ')
            + 'busy (frozen selection check); card gate keyed by UUID quarantines on host:<UUID> records (index key would not)')


def _cardpin_launchers(tmp):
    """Launcher part of test 19 (needs pw_sel_worker.sh / pw_dxi_worker.sh)."""
    # pw_sel_worker.sh: UUID by index, exit 3 -> wait and restart; dead index 3 -> no worker
    r, py, nv, logs = _run_launcher(tmp, 'sel4', 'pw_sel_worker.sh', ['4'], rc3_once=True)
    w = [l for l in py if 'pw_worker.py' in l]
    assert r.returncode == 0 and len(w) == 2 and all(l.startswith('CVD=GPU-fake-4 ') and '--gpu 4 ' in l for l in w) and 'worker exit 3' in logs, (r.returncode, py, logs[-300:])
    assert not any('-i GPU-' in l for l in nv), nv
    r, py, nv, logs = _run_launcher(tmp, 'sel3', 'pw_sel_worker.sh', ['3'])
    assert r.returncode == 4 and not any('pw_worker.py' in l for l in py) and 'GPU 3: no UUID' in logs, (r.returncode, py, logs[-300:])
    # pw_dxi_worker.sh: idle card -> worker with UUID + cuda, card gate keyed by the UUID; busy query rc 255 -> no worker; dead 3 -> no worker
    r, py, nv, logs = _run_launcher(tmp, 'dxi4', 'pw_dxi_worker.sh', ['A', '4'])
    w = [l for l in py if 'pw_dxi.py worker' in l]; g = [l for l in py if 'dxi_gate' in l]
    assert len(w) == 1 and w[0].startswith('CVD=GPU-fake-4 DEV=cuda ') and g and all('LKU=GPU-fake-4 ' in l and '--gpu GPU-fake-4' in l for l in g), py
    assert any(l.startswith('-i 4 --query-compute-apps') for l in nv) and not any('-i GPU-' in l for l in nv) and 'nvidia-smi index 4 = GPU-fake-4' in logs, nv
    r, py, nv, logs = _run_launcher(tmp, 'dxi4rc', 'pw_dxi_worker.sh', ['A', '4'], busy_rc=255)
    assert not any('pw_dxi.py worker' in l for l in py) and 'GPU 4 busy query failed (rc 255)' in logs, (py, logs[-300:])
    r, py, nv, logs = _run_launcher(tmp, 'dxi3', 'pw_dxi_worker.sh', ['A', '3'])
    assert not any('pw_dxi.py worker' in l for l in py) and 'GPU 3: no UUID' in logs, (py, logs[-300:])


# ------------------------------------------------------------------------------------------------ 20
def test_nodeC(tmp):
    """User decision 2026-12-05: production device = nodeC GPUs 4-7, repository mirror /home/user/mirror (one card type).
    run_sel.sh (fake ssh / hostname / tmux first in PATH, nothing contacted): other hosts, GPUs outside 4-7, mixed hosts and a
    production root other than /home/user/mirror are refused before any ssh; 'nodeC:4..7' starts one window per card
    on nodeC with P3_REPO=/home/user/mirror; smoke mode keeps its /home/user/copy18[_*] copies. pw_copy accepts the
    mirror root. run_n18.sh (A/B, later): nodeA, GPUs outside 4-7 and copies other than the mirror are refused before the
    freeze check; the workers get the launcher's own repository root."""
    import subprocess
    if not all((HERE / f).exists() for f in ('pw_copy.py', 'run_sel.sh', 'run_n18.sh')):
        raise Skip('cluster operations code not released (pw_copy.py, run_sel.sh, run_n18.sh)')
    import pw_copy
    d = tmp / 'rtx'; b = d / 'bin'; b.mkdir(parents=True)
    for n in ('ssh', 'tmux'):
        (b / n).write_text(f'#!/usr/bin/env bash\necho "{n} $*" >> {d}/calls.log\nexit 0\n')
    (b / 'hostname').write_text('#!/usr/bin/env bash\necho "$FAKE_HOST"\n')
    for n in ('ssh', 'tmux', 'hostname'):
        (b / n).chmod(0o755)
    calls = lambda: (d / 'calls.log').read_text().splitlines() if (d / 'calls.log').exists() else []
    def sh(script, args, host='nodeA', **env):
        e = {k: v for k, v in os.environ.items() if k not in ('PW_SMOKE_DIR', 'P3N18_ROOT', 'P3_REPO')}
        e.update(PATH=f"{b}:{os.environ['PATH']}", FAKE_HOST=host, **env)
        if (d / 'calls.log').exists():
            (d / 'calls.log').unlink()
        return subprocess.run(['bash', str(HERE / script)] + args, env=e, capture_output=True, text=True, timeout=120)
    for cards, env, msg in (('nodeA:4', {}, 'production device is nodeC only'), ('nodeB:0 nodeB:1', {}, 'production device is nodeC only'),
                            ('nodeC:3', {}, 'GPUs 4-7 only'), ('nodeC:4 nodeC:0', {}, 'GPUs 4-7 only'), ('nodeC:4 nodeA:5', {}, 'do not mix'),
                            ('nodeC:4', dict(P3N18_ROOT='/home/user/copy18'), 'root must be the mirror /home/user/mirror')):
        r = sh('run_sel.sh', [cards], **env)
        assert r.returncode == 1 and msg in r.stdout and not calls(), (cards, env, r.stdout, r.stderr, calls())
    r = sh('run_sel.sh', ['nodeC:4 nodeC:5 nodeC:6 nodeC:7']); c = calls()
    assert r.returncode == 0 and len(c) == 4 and all(x.startswith('ssh -o BatchMode=yes -p 2222 user@198.51.100.119 ') for x in c), (r.stdout, r.stderr, c)
    for g, x in zip((4, 5, 6, 7), c):
        assert f"-n g{g} 'P3_REPO=/home/user/mirror bash /home/user/mirror/studies/prior_work/pw_sel_worker.sh {g}'" in x and 'PW_SMOKE_DIR' not in x, x
    r = sh('run_sel.sh', ['nodeC:4'], PW_SMOKE_DIR='/home/user/copy18_t/smoke_x', P3N18_ROOT='/home/user/copy18_t'); c = calls()
    assert r.returncode == 0 and len(c) == 1 and 'P3_REPO=/home/user/copy18_t PW_SMOKE_DIR=/home/user/copy18_t/smoke_x bash /home/user/copy18_t/' in c[0], c
    r = sh('run_sel.sh', ['nodeC:4'], PW_SMOKE_DIR='/home/user/copy18_t/smoke_x', P3N18_ROOT='/home/user/mirror')
    assert r.returncode == 1 and 'smoke: nodeC root' in r.stdout and not calls(), r.stdout
    for root in ('/home/user/mirror', '/home/user/mirror/', '/home/user/copy18', '/home/user/copy18_x'):
        assert pw_copy.check_root(root) == root.rstrip('/')
    for root in ('/home/user/mirror_run', '/home/user/mirror/..', '/tmp/mirror', '/home/user'):
        try:
            pw_copy.check_root(root); raise AssertionError(f'root accepted: {root}')
        except SystemExit:
            pass
    nas = os.path.realpath(HERE.parents[1])
    for host, gpus, env, msg in (('nodeA', '4 5 6 7', {}, 'run on nodeC'), ('nodeC', '3 4', {}, 'GPUs 4-7 only'), ('nodeC', '4 0', {}, 'GPUs 4-7 only'),
                                 ('nodeC', '4 5 6 7', {}, f'mirror /home/user/mirror (this copy: {nas})'),
                                 ('nodeC', '4 5 6 7', dict(P3_REPO=str(d / 'other')), f'this copy: {d / "other"}')):
        r = sh('run_n18.sh', ['A', gpus], host=host, **env)
        assert r.returncode == 1 and msg in r.stdout and not calls(), (host, gpus, env, r.stdout, r.stderr, calls())
    txt = (HERE / 'run_n18.sh').read_text(); sel = (HERE / 'run_sel.sh').read_text()
    assert 'P3_REPO=$REPO PW_SMOKE_DIR=$SMK bash $HERE/pw_dxi_worker.sh' in txt and '/nas' not in txt and 'REPO=$NAS' not in sel
    return ('run_sel.sh: nodeA / nodeB / GPUs outside 4-7 / mixed hosts / production root != /home/user/mirror refused before any ssh; nodeC:4..7 -> '
            'four windows on nodeC with P3_REPO=/home/user/mirror; smoke keeps copy18_*; pw_copy accepts /home/user/mirror only besides copy18[_*]; '
            'run_n18.sh: nodeA, GPUs outside 4-7, NAS copy and other copies refused before the freeze check; workers get the launcher root')


def main():
    base = os.environ.get('PW_TMP') or None
    tmp = Path(tempfile.mkdtemp(prefix='pw_test_', dir=base)); res = []; nskip = 0; t00 = time.time()
    print(f'device {DEV}; torch {torch.__version__}; tmp {tmp}', flush=True)
    only = set(sys.argv[1:])
    for i, (name, fn) in enumerate((('interface (frozen runners, gate, dxi)', lambda: test_interface(tmp)), ('generator-only randomness', test_generator),
                                    ('circular padding / size independence', test_size), ('WBCE weights', test_wbce), ('projection', test_project),
                                    ('sign-flip augmentation', test_flip), ('VE-SDE formulas (Tan S13)', test_vesde), ('sampler toy (exact conditional)', test_sampler_toy),
                                    ('G likelihood / sampling', test_likelihood_g), ('training determinism / resumption', lambda: test_training(tmp)),
                                    ('dxi adapter, lock list, post', lambda: test_adapter(tmp)), ('job prerequisites / select / sampler rule', lambda: test_select(tmp)),
                                    ('worker (frozen lk_worker via shim)', lambda: test_worker(tmp)), ('freeze lists', lambda: test_freeze(tmp)),
                                    ('main model C4r5 (h2h loader, gate, emulator roles, runner)', lambda: test_main_model(tmp)),
                                    ('D sampler check (gate-identical arrays, paired rule, decision)', lambda: test_scheck(tmp)),
                                    ('main-model switch (one cfg entry + re-hash)', lambda: test_switch(tmp)),
                                    ('fault injection (non-finite before sampling / projection)', lambda: test_fault(tmp)),
                                    ('card pinning by UUID, CUDA forced, busy-query failure (Audit re-audit 12-05)', lambda: test_cardpin(tmp)),
                                    ('nodeC production device: launch guards, mirror root (user decision 2026-12-05)', lambda: test_nodeC(tmp))), 1):
        if only and str(i) not in only:
            continue
        t0 = time.time()
        try:
            msg = fn(); ok = True
        except Skip as e:
            print(f'SKIP  test {i} {name}: {e}', flush=True); nskip += 1; continue
        except Exception:
            msg = traceback.format_exc(); ok = False
        res.append(ok); print(f"{'PASS' if ok else 'FAIL'}  test {i} {name}  ({time.time() - t0:.1f} s)\n      {msg}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'ALL PASS' if all(res) else 'FAILURES'}: {sum(res)}/{len(res)} passed, {nskip} skipped, in {time.time() - t00:.0f} s", flush=True)
    return 0 if all(res) else 1


if __name__ == '__main__':
    sys.exit(main())
