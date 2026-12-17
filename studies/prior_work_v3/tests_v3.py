"""CPU tests of prior_work_v3 (PLAN.md s6). Run: H2H_DEVICE=cpu python -B tests_v3.py [names...] > tests_v3_cpu.log
  1 gauss_exact     Gaussian toy, per-dimension EMS: v3 reproduces the exact probability-flow ODE solution (linear part
                    exact -> only the trapezoid error of the EMS grid remains); scalar (site-pooled) EMS also converges
  2 order           convergence on a non-Gaussian toy (per-site Gaussian mixture, analytic score) against RK4: observed
                    order with smooth (degenerated) coefficients; estimated EMS: 3-5x smaller error at NFE 8-16, floor < 1e-3
  3 em_agree        v3 (NFE 32) samples agree with EM-2000 (frozen sample_em) and with the exact law: Gaussian toy
                    (mean / variance per dimension) and the 5-atom mixture after projection (frozen test's toy) through
                    V3Kernel.sample_increment
  4 ve_vp           change of variables: EMS and v3 in VP coordinates (x~ = x / sqrt(1 + Sigma^2)) give the VE result
  5 ems_estimator   Hutchinson l vs the analytic diagonal; jvp total derivative eps_d vs a finite difference along the
                    ODE; s, b reproduce the official closed form on synthetic moments; variance guard
  6 degenerate      EMS l = 1, s = b = 0, order 1 = DDIM = the frozen DPM-Solver++(2M) single step (NFE 1)
  7 kernel          V3Kernel: EM path bitwise = frozen DiffusionKernel; generator consumed once per v3 step; NFE count;
                    non-finite network output -> NonFinite; EMS range mismatch refused; forward-mode AD through ScoreUNet
  8 split           size-split sampler-check parts with a new rng root = the unsplit run (bitwise); new root != old root;
                    same root -> identical start states for every sampler (paired)
  9 pipeline        end-to-end on a synthetic workspace (tiny net, toy contract slices): verify, job list (26 jobs),
                    ems, parts, convergence report (summaries, D_s1-style context from synthetic arrays), gate with v3
                    (no decision needed); stale outputs refused; wrong net hash refused
 10 freeze          v3_freeze: required list covers the frozen imports (dxi, pw_dxi, lk_pair, pw_post) and bound
                    inputs (run A reference files, D_s1 arrays, EM-2000 gate record); a changed file is refused
 11 dxi_adapter     stage C: cfg_dxi_v3.json = make_cfg(run A) and differs from run A only in the allowed keys (a change
                    elsewhere refused); kernel_of gives a V3Kernel (dpmv3_32, EMS loaded) through the frozen provenance
                    checks; wrong sha256 / missing EMS refused; truth and score stages refused; a tiny driven run through
                    the frozen dxi worker publishes finite predictions; the frozen dxi lock holds them plus the EMS and
                    the v3 code; lock.preflight ok
 12 score           stage C scoring on the REAL run A files (CPU): replay reproduces every run A score.json P block and
                    every score_families period block (within the stated tolerance |a - b| <= 1e-9 max(1, |b|), exact
                    types; largest deviation reported) with run A's lock relocated (nodeC root -> this root) and
                    re-verified (only the itemised unreturned ledger exempt); with run A's G-wbce predictions locked as a
                    stand-in D-v3 role, its point estimates equal G-wbce's and its pooled contrast against C4r5 equals run
                    A's G-wbce one (bootstrap keys differ by role by design; P = 200 only, CPU time); run A units still
                    reproduced; the published score_v3.json bytes hash to the families record and SCORE_DONE verifies
                    (Audit r1 V2), a changed byte is detected, a second publication is refused
 13 integrity       Audit r1 + pre-freeze audit regression fixtures (fast): B1 gate state recorded, not required; V2 publish / score_status; V3 relocated lock verification (path
                    relocation only; changed code, wrong ledger entry, missing unlisted ledger, truth older than the lock,
                    path outside the roots refused); V4 push-check (differing mirror file refused) and the return merge
                    (single host / card provenance; missing / empty / foreign ems_used receipts, done records not bound to
                    file / net / rng label, partial EMS, NAS-differing file, earlier return of another host, NAS-only file
                    refused; diagnostics kept apart); V5 content-based status (drive done record sha mismatch, empty plan);
                    V6 card assignment (pinned nodeC GPU 4 UUID; other host / card / double assignment / UUID mismatch /
                    missing file refused), launcher refuses off-host and other cards, the tmux command keeps the worker's
                    exit code (pipefail), mirror refuses nodeD and the EMS relay; V7 V3_DRIVE_P (16000, duplicates, junk
                    refused), single-worker pick (stale claim / stale output -> blocked, never waits); V9 exact types in deq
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

os.environ.setdefault('H2H_DEVICE', 'cpu'); os.environ['V3_NO_FREEZE'] = '1'
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v3lib import frozen  # noqa: E402,F401
from v3lib import ems as EMS  # noqa: E402
from v3lib import kernel as VK  # noqa: E402
from v3lib.solver import DPMSolverV3, VE, VP  # noqa: E402
from pwlib import models as PM  # noqa: E402  (frozen)

torch.set_num_threads(min(8, torch.get_num_threads()))
LT, L0 = VK.lam_range(250., 1e-5)


# ------------------------------------------------------------------------------------------------ toys

class Gauss:
    """x0 ~ N(mu, c^2) per dimension (float64). VE: eps(x, Sigma) = Sigma (x - mu) / (c^2 + Sigma^2); exact PF-ODE map."""

    def __init__(s, D=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        s.c = (0.15 + 1.4 * torch.rand(D, generator=g, dtype=torch.float64)); s.mu = torch.randn(D, generator=g, dtype=torch.float64) * .4

    def eps(s, x, lam):
        sg = torch.exp(-lam)[:, None] if torch.is_tensor(lam) else math.exp(-lam)
        return sg * (x - s.mu) / (s.c ** 2 + sg ** 2)

    def exact(s, xT, sT, s0):
        return s.mu + (xT - s.mu) * torch.sqrt((s.c ** 2 + s0 ** 2) / (s.c ** 2 + sT ** 2))

    def data(s, n, seed):
        return s.mu + s.c * torch.randn(n, len(s.c), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


class Mix:
    """Per-site Gaussian mixture sum_k pi_k N(a_k, w^2) (float64): eps = -Sigma * score of the VE-perturbed mixture."""

    def __init__(s, atoms=(-1., -.5, 0., .5, 1.), pi=(.1, .15, .3, .25, .2), w=0.08):
        s.a = torch.tensor(atoms, dtype=torch.float64); s.lp = torch.log(torch.tensor(pi, dtype=torch.float64)); s.w = w; s.pi = torch.tensor(pi, dtype=torch.float64)

    def eps(s, x, lam):
        sg = torch.exp(-lam).reshape((-1,) + (1,) * (x.dim() - 1)) if torch.is_tensor(lam) else torch.tensor(math.exp(-lam), dtype=x.dtype)
        v = s.w ** 2 + sg ** 2; xd = x[..., None]; vv = v[..., None] if torch.is_tensor(v) and v.dim() else v
        lw = s.lp - (xd - s.a) ** 2 / (2 * vv); w = torch.softmax(lw, -1)
        score = (w * (s.a - xd)).sum(-1) / v
        return (-sg * score).to(x.dtype)

    def data(s, n, D, seed):
        g = torch.Generator().manual_seed(seed); k = torch.multinomial(s.pi, n * D, replacement=True, generator=g).reshape(n, D)
        return s.a[k] + s.w * torch.randn(n, D, generator=g, dtype=torch.float64)


def ems_of(eps, x0, n=480, reduce='sites', sched=VE, lT=LT, l0=L0, seed=1):
    return EMS.compute(lambda k: eps, [('t', x0)], EMS.lam_grid(lT, l0, n), sched=sched, seed=seed, reduce=reduce)


def rk4_ref(eps, xT, lT, l0, n=4000):
    """dx/dlambda = -sigma eps (VE PF-ODE), classical RK4 in lambda (float64)."""
    lam = np.linspace(lT, l0, n + 1); x = xT.clone()
    f = lambda x, l: -math.exp(-l) * eps(x, l)
    for i in range(n):
        h = lam[i + 1] - lam[i]; l = lam[i]
        k1 = f(x, l); k2 = f(x + h / 2 * k1, l + h / 2); k3 = f(x + h / 2 * k2, l + h / 2); k4 = f(x + h * k3, l + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


# ------------------------------------------------------------------------------------------------ 1
def test_gauss_exact():
    G = Gauss(); x0 = G.data(2048, 0); sT, s0 = math.exp(-LT), math.exp(-L0)
    xT = G.mu + sT * torch.randn(500, len(G.c), generator=torch.Generator().manual_seed(5), dtype=torch.float64); ex = G.exact(xT, sT, s0)
    ep = ems_of(G.eps, x0, n=960, reduce='none'); err = {}
    for n in (8, 32):
        err[n] = float((DPMSolverV3(ep, VE, steps=n).sample(G.eps, xT.clone(), order=3) - ex).abs().max())
    assert err[32] < 2e-3 and ep['n_var_guard'] > 0, (err, ep['n_var_guard'])          # residual = trapezoid error of the grid
    es = ems_of(G.eps, x0, n=960, reduce='sites'); e2 = {}
    for n in (8, 16, 32, 64):
        e2[n] = float((DPMSolverV3(es, VE, steps=n).sample(G.eps, xT.clone(), order=3) - ex).abs().max())
    assert e2[64] < e2[8] and e2[64] < 5e-3, e2
    return f'per-dimension EMS max|x - exact| {json.dumps({k: float(f"{v:.2e}") for k, v in err.items()})} (var guard on {ep["n_var_guard"]} entries: constant residual); site-pooled EMS NFE 8/16/32/64 {[float(f"{v:.2e}") for v in e2.values()]}'


# ------------------------------------------------------------------------------------------------ 2
def test_order():
    """Observed order against RK4 (exact to 1e-13 here). (i) smooth coefficients (degenerated EMS l = 1, s = b = 0):
    the multistep orders 1, 2, 3 show their order; (ii) estimated EMS (site-pooled, Monte Carlo): much more accurate than
    (i) at NFE 8-16, but with an error FLOOR at large NFE set by the EMS noise on the lambda grid (a 4x finer grid lowers
    it; diagnostic in READY) - the high-order derivative estimates see the roughness of s, b in lambda."""
    M = Mix(w=0.15); D = 16; x0 = M.data(2048, D, 0); es = ems_of(M.eps, x0, n=1920)
    lT, l0 = es['lam'][0], es['lam'][-1]
    xT = math.exp(-lT) * torch.randn(200, D, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    ref = rk4_ref(M.eps, xT, lT, l0, n=6000); out = {}; NF = (8, 16, 32, 64)
    err = lambda deg, o: [float((DPMSolverV3(es, VE, steps=n, degenerated=deg).sample(M.eps, xT.clone(), order=o) - ref).abs().mean()) for n in NF]
    for o in (1, 2, 3):
        e = err(True, o); sl = [math.log2(e[i] / e[i + 1]) for i in range(3)]; out[f'deg{o}'] = (e, sl)
        assert sl[-1] > min(o, 2) - 0.4, (o, e, sl)            # order 3 multistep with exact integrals: at least 2 in this range
    for o in (2, 3):
        e = err(False, o); out[f'ems{o}'] = (e, [math.log2(e[i] / e[i + 1]) for i in range(3)])
        d = out[f'deg{o}'][0]; assert e[0] < d[0] / 5 and e[1] < d[1] / 3 and e[-1] < 1e-3, (o, e, d)   # gain at few steps; floor
    out['note'] = ([], [])
    out.pop('note')
    return ('mean |x - RK4| at NFE 8/16/32/64 (slopes): ' + '; '.join(f'{k}: {[float(f"{x:.1e}") for x in v[0]]} ({[round(x, 2) for x in v[1]]})' for k, v in out.items())
            + ' | note: at NFE 64 the estimated-EMS error is above degenerated order 3 (EMS noise floor; PLAN s9-7)')


# ------------------------------------------------------------------------------------------------ 3
def test_em_agree():
    G = Gauss(D=4, seed=3); x0 = G.data(4096, 1); es = ems_of(G.eps, x0, n=960)
    m = PM.DiffusionKernel(nf=4); n = 20000; s0 = math.exp(-L0); res = {}
    fout = lambda x, sg: -G.eps(x.double(), -torch.log(sg.double())).float()          # out = -eps (score_fn convention)
    sh = (n, 4)
    xe = PM.sample_em(lambda x, sg: fout(x, sg[:1].expand(x.shape[0])), sh, n, 250., 1e-5, 2000, torch.Generator().manual_seed(11), 'cpu')
    sol = DPMSolverV3(es, VE, steps=32)
    xv = sol.sample(lambda x, l: G.eps(x.double(), l).float(), torch.randn(sh, generator=torch.Generator().manual_seed(12)) * math.exp(-LT), order=3)
    var_ex = G.c ** 2 + s0 ** 2
    for nm, x in (('em2000', xe.double()), ('dpmv3_32', xv.double())):
        mu, var = x.mean(0), x.var(0); se_mu = torch.sqrt(var_ex / n); se_var = var_ex * math.sqrt(2 / (n - 1))
        zm, zv = float(((mu - G.mu) / se_mu).abs().max()), float(((var - var_ex) / se_var).abs().max()); res[nm] = (round(zm, 2), round(zv, 2))
        assert zm < 4.5 and zv < 4.5, (nm, zm, zv)
    dz = float(((xv.double().mean(0) - xe.double().mean(0)) / torch.sqrt(2 * var_ex / n)).abs().max()); assert dz < 4.5, dz
    # 5-atom mixture through the kernel (frozen test_sampler_toy's toy: atoms of psi for y_t = 0), projected
    pi = [.1, .15, .3, .25, .2]; atoms = [v / 2 for v in (-1., -.5, 0., .5, 1.)]; Mx = Mix(atoms, pi, w=1e-3)
    xm = Mx.data(2048, 16, 2); em_ = ems_of(lambda x, l: Mx.eps(x, l), xm, n=960)
    k = VK.V3Kernel(nf=4); k.set_v3('dpmv3_32', em_); y = torch.zeros(4000, 1, 4, 4); chi = {}
    f = lambda x, sg: -Mx.eps(x.double(), -torch.log(sg.double())).float()
    for smp in ('em2000', 'dpmv3_32'):
        psi = k.sample_increment(y, y, torch.Generator().manual_seed(13), sampler=smp, score_fn=f)
        yn = PM.project5(y[:, 0] + k.A_res * psi[:, 0]); cnt = torch.stack([(yn == v).sum() for v in (-1., -.5, 0., .5, 1.)]).double(); N = cnt.sum()
        chi[smp] = float(((cnt - N * torch.tensor(pi)) ** 2 / (N * torch.tensor(pi))).sum()); assert chi[smp] < 20.5, (smp, chi[smp], (cnt / N).tolist())
    return f'Gaussian toy, {n} samples x 4 dims: max |z| of mean / variance vs exact {res}, v3 vs EM mean max |z| {dz:.2f}; 5-atom mixture after projection chi2 (4 dof) {json.dumps({a: round(b, 2) for a, b in chi.items()})}'


# ------------------------------------------------------------------------------------------------ 4
def test_ve_vp():
    M = Mix(w=0.15); D = 8; x0 = M.data(1024, D, 4); n = 960
    e_ve = ems_of(M.eps, x0, n=n, seed=3)
    a = lambda l: float(VP.alpha(l)); sg = lambda l: float(VP.sigma(l))

    def eps_vp(xt, lam):                 # eps~(x~, lambda) = eps(x~ / alpha, lambda): the same noise prediction
        al = torch.sqrt(torch.sigmoid(2 * lam))[:, None] if torch.is_tensor(lam) else float(VP.alpha(lam))   # differentiable in lambda (forward AD)
        return M.eps(xt / al, lam)
    e_vp = EMS.compute(lambda k: eps_vp, [('t', x0 * 1.0)], EMS.lam_grid(LT, L0, n), sched=VP, seed=3, reduce='sites')
    dl, ds, db = (float(np.abs(e_ve[k] - e_vp[k]).max() / (np.abs(e_ve[k]).max() + 1e-300)) for k in ('l', 's', 'b'))
    xT = math.exp(-LT) * torch.randn(100, D, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    x_ve = DPMSolverV3(e_ve, VE, steps=32).sample(M.eps, xT.clone(), order=3)
    x_vp = DPMSolverV3(e_vp, VP, steps=32).sample(eps_vp, xT.clone() * a(LT), order=3) / a(L0)
    d = float((x_ve - x_vp).abs().max())
    assert max(dl, ds, db) < 1e-3 and d < 1e-4, (dl, ds, db, d)
    return f'EMS VE vs VP relative max diff l {dl:.1e} s {ds:.1e} b {db:.1e} (alpha enters x0 scaling only through x/alpha; same z draws); v3 NFE 32 VE vs VP/alpha max|dx| {d:.1e}'


# ------------------------------------------------------------------------------------------------ 5
def test_ems_estimator():
    G = Gauss(D=6, seed=2); x0 = G.data(8192, 3); lam = EMS.lam_grid(LT, L0, 60)
    e = EMS.compute(lambda k: G.eps, [('t', x0)], lam, seed=4, reduce='none')
    sgm = np.exp(-lam)[:, None]; l_exact = sgm ** 2 / (G.c.numpy() ** 2 + sgm ** 2)
    dl = float(np.abs(e['l'] - l_exact).max()); assert dl < 1e-10, dl              # linear eps: Hutchinson is exact (v*v = 1)
    M = Mix(w=0.15); x = M.data(64, 8, 1) + 0.7 * torch.randn(64, 8, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    lv = 0.3; lt = torch.full((64,), lv, dtype=torch.float64); eps, ed = EMS.eps_and_total_derivative(M.eps, x, lt, VE)
    h = 1e-5; vx = -math.exp(-lv) * eps
    fd = (M.eps(x + h * vx, torch.full((64,), lv + h, dtype=torch.float64)) - M.eps(x - h * vx, torch.full((64,), lv - h, dtype=torch.float64))) / (2 * h)
    dfd = float((ed - fd).abs().max() / fd.abs().max()); assert dfd < 1e-6, dfd
    mom = dict(a=np.array([1., 2.]), b=np.array([3., 1.]), aa=np.array([1. + 4., 4.]), ab=np.array([3. + 2., 2.]))
    s, ng = EMS.s_of(mom); assert ng == 1 and s[0] == 0.5 and s[1] == 0., (s, ng)                 # Var(a) = 0 at index 1 -> guard
    l = np.sin(np.linspace(0, 3, 50)); lg = np.linspace(0, 3, 50); d = EMS.smooth_derivative(l, lg, 5)
    assert np.abs(d[10:-10] - np.cos(lg[10:-10])).max() < 2e-2
    return f'Hutchinson l exact on a linear model (max err {dl:.1e}); jvp total derivative vs central difference rel {dfd:.1e}; s = Cov/Var with the Var(a) = 0 guard; smoothed l_d (official window 5)'


# ------------------------------------------------------------------------------------------------ 6
def test_degenerate():
    M = Mix(w=0.15); D = 8; x0 = M.data(512, D, 1); es = ems_of(M.eps, x0, n=1920)
    xT = math.exp(-LT) * torch.randn(50, D, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    v = DPMSolverV3(es, VE, steps=1, degenerated=True).sample(M.eps, xT.clone(), order=1)
    sT, s0 = math.exp(-LT), math.exp(-L0); D0 = xT - sT * M.eps(xT, LT)                    # DDIM / DPM-Solver++ first order step
    ddim = (s0 / sT) * xT + (1 - s0 / sT) * D0
    d = float(((v - ddim).abs() / (ddim.abs() + 1e-3)).max()); assert d < 1e-5, d
    # the frozen DPM-Solver++(2M) with one step is the same first-order step (its first step is first order)
    g = torch.Generator().manual_seed(4); xT32 = torch.randn((50, D), generator=torch.Generator().manual_seed(4)) * float(PM.Sigma(1., 250.))
    fr = PM.sample_dpmpp2m(lambda x, sg: -M.eps(x.double(), -torch.log(sg.double())).float(), (50, D), 50, 250., 1e-5, 1, g, 'cpu')
    v32 = DPMSolverV3(es, VE, steps=1, degenerated=True).sample(lambda x, l: M.eps(x.double(), l).float(), xT32.clone(), order=1)
    d2 = float((fr - v32).abs().max()); assert d2 < 1e-3, d2           # float32: x ~ Sigma(1) = 75 cancels to O(1) data (75 x 6e-8 x few)
    return f'degenerated v3 order 1 = DDIM step (rel {d:.1e}; trapezoid error of the exponential integral) = frozen dpmpp2m1 (float32, max abs {d2:.1e})'


# ------------------------------------------------------------------------------------------------ 7
def test_kernel():
    torch.manual_seed(0); fz = PM.DiffusionKernel(nf=4, sampler='em5').eval(); k = VK.V3Kernel(nf=4, sampler='em5').eval(); k.load_state_dict(fz.state_dict())
    ys = ((torch.randint(0, 5, (6, 1, 8, 8)) - 2) / 2).float(); T = torch.full((6,), 2.3)
    a = fz.step(ys, T, torch.Generator().manual_seed(3)); b = k.step(ys, T, torch.Generator().manual_seed(3)); assert torch.equal(a, b)
    lam = EMS.lam_grid(LT, L0, 64); z = np.zeros_like(lam); ems = dict(lam=lam, l=np.ones_like(lam), s=z, b=z)
    k.set_v3('dpmv3_8', ems); g = torch.Generator().manual_seed(5); k.nfe = 0; y1 = k.step(ys, T, g); after = torch.rand(3, generator=g)
    g2 = torch.Generator().manual_seed(5); torch.randn((6, 1, 8, 8), generator=g2); assert torch.equal(after, torch.rand(3, generator=g2)) and k.nfe == 8
    assert set(torch.unique(y1).tolist()) <= {-1., -.5, 0., .5, 1.}
    try:
        k.set_v3('dpmv3_8', dict(ems, lam=lam + 0.1)); raise AssertionError('range mismatch accepted')
    except ValueError:
        pass
    bad = VK.V3Kernel(nf=4).eval(); bad.load_state_dict(fz.state_dict()); bad.set_v3('dpmv3_8', ems)
    with torch.no_grad():
        bad.net.out.bias.fill_(float('nan'))
    try:
        bad.step(ys, T, torch.Generator().manual_seed(1)); raise AssertionError('NaN accepted')
    except PM.NonFinite:
        pass
    # forward-mode AD through the real network type (circular conv, SiteNorm, SiLU, Fourier embedding) vs central differences.
    # float64 copy and h = 1e-5: the Fourier embedding (scale 16) oscillates in lambda on scales ~ 1 / (2 pi 50), far
    # below a float32-usable difference step (a property of the network, reported in PLAN s3.2 / READY).
    kd = copy.deepcopy(k).double(); phi, tf = kd.cond(ys.double(), T.double()); f = kd.eps_fn(phi, tf)
    x = torch.randn(6, 1, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(8)); lt = torch.full((6,), 0.4, dtype=torch.float64)
    with torch.no_grad():
        e, ed = EMS.eps_and_total_derivative(f, x, lt, VE); h = 1e-5; vx = -math.exp(-0.4) * e
        fd = (f(x + h * vx, lt + h) - f(x - h * vx, lt - h)) / (2 * h); r = float((ed - fd).abs().max() / fd.abs().max()); assert r < 1e-3, r
        v = torch.randint(0, 2, x.shape, generator=torch.Generator().manual_seed(9)).double() * 2 - 1; _, jv = EMS.eps_and_jvp_x(f, x, lt, v)
        fd2 = (f(x + h * v, lt) - f(x - h * v, lt)) / (2 * h); r2 = float((jv - fd2).abs().max() / fd2.abs().max()); assert r2 < 1e-5, r2
    return f'EM path bitwise = frozen kernel; v3 step consumes exactly one randn of the increment shape; NFE 8 counted; values in the 5-value set; EMS range mismatch and NaN refused; ScoreUNet forward-AD vs finite differences rel {r:.1e} (total), {r2:.1e} (J v)'


# ------------------------------------------------------------------------------------------------ 8
def toy_va(seed=7):
    out = []
    for i, (l, B, nf) in enumerate(((8, 12, 6), (12, 9, 6))):
        g = torch.Generator().manual_seed(seed + i)
        out.append((torch.randint(0, 5, (nf, B, l, l), generator=g).to(torch.int8), torch.as_tensor(np.repeat([2.1, 2.3, 2.5], B // 3), dtype=torch.float32), 'eq'))
    g = torch.Generator().manual_seed(3)
    q = (torch.randint(0, 5, (4, 16, 8, 8), generator=g).to(torch.int8), torch.full((16,), 2.27), 'quench')
    q2 = (torch.randint(0, 5, (4, 16, 12, 12), generator=g).to(torch.int8), torch.full((16,), 2.27), 'quench')
    return [out[0], q, out[1], q2]


GA = dict(T_fine=[2.1, 2.3, 2.5], Tq=2.27, t_quench=[2, 4, 6], rcfg=dict(chains=3, burn=3, nrec=4),
          gcfg=dict(n_halfsplit=2, quench_chains=6, tau_chains=3, tau_burn=3, tau_frames=6))


def test_split():
    import v3
    from pwlib import scheck
    torch.manual_seed(1); k = VK.V3Kernel(nf=4, sampler='em3').eval(); va = toy_va(); ga = dict(GA, seed='v3c1')
    full = scheck.run(k, va, **ga)
    parts = scheck.merge(*[scheck.run(k, v3.mask_va(va, L), parts=(pt,), **ga) for L in (16, 24) for pt in scheck.PARTS])
    assert scheck.same_layout(full, parts)
    for Lk in full:
        for pt in full[Lk]:
            for nm, x in full[Lk][pt].items():
                assert np.array_equal(np.asarray(x), np.asarray(parts[Lk][pt][nm])), (Lk, pt, nm)
    old = scheck.run(k, va, **dict(GA, seed=1)); assert not np.array_equal(old['L16']['eq']['m2c'], full['L16']['eq']['m2c'])
    from h2hlib.rollout import kernel_init_eq
    from h2hlib.sim import gen
    s1 = kernel_init_eq(9, 8, gen('selroll', 'selroll|v3c1|0', 16)); s2 = kernel_init_eq(9, 8, gen('selroll', 'selroll|v3c1|0', 16)); assert torch.equal(s1, s2)
    lam = EMS.lam_grid(LT, L0, 64); z = np.zeros_like(lam); k.set_v3('dpmv3_4', dict(lam=lam, l=np.ones_like(lam), s=z, b=z))
    cand = scheck.run(k, va, **ga); r = scheck.compare(full, cand, dict(n_boot=20, boot_seed=1, z=2., margin_frac=.5), ga['gcfg'])
    return f'size-split parts (rng root v3c1) == unsplit run, every array bitwise; root 1 differs; same label -> same start states; v3 candidate layout paired with EM (compare ran: {len(r["rows"])} points)'


# ------------------------------------------------------------------------------------------------ 9
def make_ws(tmp):
    """Synthetic workspace: tiny net + record + manifest + selection + cfg_pw copy; cfg_v3 pointing at them with hashes."""
    import v3
    d = tmp / 'ws'; d.mkdir(); torch.manual_seed(2); m = PM.DiffusionKernel(nf=4).eval(); torch.save(m.state_dict(), d / 'net.pt'); sh = v3.sha256(d / 'net.pt')
    rec = dict(type='diffusion', net_sha256=sh, arch=PM.arch_of(m)); (d / 'rec.json').write_text(json.dumps(rec)); (d / 'man.json').write_text('{}')
    (d / 'sel.json').write_text(json.dumps(dict(nets=dict(D=dict(sha256=sh)), families=dict(D=dict(chosen=dict(name='D_s2'))))))
    shutil.copy(HERE / '../prior_work/cfg_pw.json', d / 'cfg_pw.json')
    cfg = json.loads((HERE / 'cfg_v3.json').read_text())
    cfg['net'].update(path=str(d / 'net.pt'), sha256=sh, record=str(d / 'rec.json'), record_sha256=v3.sha256(d / 'rec.json'), manifest=str(d / 'man.json'),
                      manifest_sha256=v3.sha256(d / 'man.json'), selection=str(d / 'sel.json'), selection_sha256=v3.sha256(d / 'sel.json'))
    cfg['pw_cfg'] = str(d / 'cfg_pw.json'); cfg['pw_cfg_sha256'] = v3.sha256(d / 'cfg_pw.json')
    cfg['ems'] = dict(cfg['ems'], grid=64, n_pairs=16, batch=8)
    cfg['convergence'] = dict(cfg['convergence'], n_boot=20, reference='dpmpp2m8', candidates=['dpmv3_4', 'dpmv3_8'],
                              pairs=[['dpmpp2m8', 'dpmv3_4'], ['dpmpp2m8', 'dpmv3_8'], ['dpmv3_8', 'dpmv3_4']],
                              odelimit_reference=dict(cfg['convergence']['odelimit_reference'], dir=str(d / 'ref'), pairs=[['dpmpp2m8', 'dpmpp2m4'], ['em5', 'dpmpp2m8']]))
    from pwlib import scheck                                  # synthetic 'D_s1' arrays (prior_work layout: one file per sampler x part, all sizes)
    (d / 'ref').mkdir(); torch.manual_seed(3); k = VK.V3Kernel(nf=4, sampler='em5').eval()
    for smp in ('dpmpp2m8', 'dpmpp2m4', 'em5'):
        k.sampler = smp
        for pt in scheck.PARTS:
            scheck.save(d / 'ref' / f'D_s1.{smp}.{pt}.npz', scheck.run(k, toy_va(), parts=(pt,), **dict(GA, seed=1)), dict(sampler=smp, part=pt))
    (d / 'em_gate.json').write_text(json.dumps(dict(net_sha256=sh, sampler='em2000', V_eq=0.07, passed=False, checks={})))
    cfg['gate'] = dict(cfg['gate'], sampler='dpmv3_4', em2000_record=str(d / 'em_gate.json'))
    (d / 'cfg_v3.json').write_text(json.dumps(cfg)); return d, cfg, rec


class ToyCtx:
    """Stands in for pw.Ctx: the toy validation entries and a toy training pool (same dict layout as pwlib.data)."""
    cid = 'toy'

    def __init__(s):
        s.va = toy_va(); s.T_fine = GA['T_fine']; s.Tq = GA['Tq']
        from pwlib import data as PD
        s._pool = PD.draw_pairs([(fr, T, k) for fr, T, k in s.va], 40, 0.25, 5)

    def pool(s):
        return s._pool


def test_pipeline(tmp):
    import v3
    import lk
    d, cfg, rec = make_ws(tmp); out = d / 'OUT'; cfgp = d / 'cfg_v3.json'
    cfg, pwc = v3.load_cfg(cfgp); rec = v3.verify(cfg); ctx = ToyCtx()
    orig = lk.gate_args
    lk.gate_args = lambda c, p: dict(GA, seed=p['seed'])            # toy gate arguments (production: contract values)
    try:
        J = v3.job_list(cfg, out); ids = [j['id'] for j in J]
        assert ids[:4] == ['ems', 'drive_1', 'drive_2', 'drive_3'] and ids[-4:] == ['gate', 'convergence', 'lock', 'score'] and len(J) == 1 + 3 + 3 * 2 * 3 + 4, ids
        assert not any(i.startswith('part_em') for i in ids) and next(j for j in J if j['id'] == 'part_dpmpp2m8_eq_L16')['pre'] == []
        v3.cmd_ems(cfg, pwc, rec, out, ctx=ctx); assert v3.ems_status(cfg, out) == 'done'
        for smp in v3.samplers(cfg):
            for L in (16, 24):
                for pt in ('eq', 'tau', 'quench'):
                    v3.cmd_part(cfg, pwc, rec, out, smp, pt, L, ctx=ctx)
        assert all(j['status'] == 'done' for j in v3.job_list(cfg, out) if j['id'].startswith('part_'))
        v3.cmd_convergence(cfg, pwc, out); r = json.loads((out / 'V3_CONVERGENCE.json').read_text())
        assert set(r['summaries']) == {'dpmv3_4_vs_dpmpp2m8', 'dpmv3_8_vs_dpmpp2m8', 'dpmv3_4_vs_dpmv3_8'} and 'decision' not in r
        assert set(r['odelimit_D_s1']['summaries']) == {'dpmpp2m4_vs_dpmpp2m8', 'dpmpp2m8_vs_em5'} and len(r['odelimit_D_s1']['files']) == 9
        c = r['summaries']['dpmv3_4_vs_dpmpp2m8']; n = sum(x['n'] for x in c['components'].values()); assert n == c['total']['n'] == len(r['comparisons']['dpmv3_4_vs_dpmpp2m8']['rows'])
        assert '| dpmv3_4_vs_dpmpp2m8 |' in (out / 'V3_CONVERGENCE.md').read_text()
        v3.cmd_gate(cfg, pwc, rec, out, ctx=ctx); g = json.loads(v3.gate_file(cfg, out).read_text())
        assert g['sampler'] == 'dpmv3_4' and 'passed' in g and g['comparison_em2000']['V_eq'] == 0.07 and g['nfe'] > 0
        # V5: completion by content (schema / digests), never by existence
        st = {j['id']: j['status'] for j in v3.job_list(cfg, out)}
        assert st['ems'] == st['gate'] == st['convergence'] == 'done' and st['lock'] == st['score'] == 'todo' and st['drive_1'] == 'todo', st
        rows = [x for k in r['comparisons'] for x in r['comparisons'][k]['rows'] if x.get('reason')]       # V8 wording of the reasons
        assert rows and not any('EM-2000' in x['reason'] for x in rows) and any('EM-2000' in x['reason_frozen'] for x in rows)
        md = (out / 'V3_CONVERGENCE.md').read_text(); assert 'finite-resolution reference' in md and 'of which tau open' in md
        cj = out / 'V3_CONVERGENCE.json'; keep = cj.read_bytes(); j = json.loads(keep); j['ems_sha256'] = '0' * 64; cj.write_text(json.dumps(j))
        assert v3.convergence_status(cfg, out) == 'stale'; cj.write_text('{"trunc'); assert v3.convergence_status(cfg, out) == 'corrupt'; cj.write_bytes(keep)
        gf = v3.gate_file(cfg, out); gk = gf.read_bytes(); gf.write_text('{'); assert v3.gate_status(cfg, out) == 'corrupt'; gf.write_bytes(gk)
        sd = v3.ems_side(out); sk = sd.read_bytes(); sd.unlink(); assert v3.ems_status(cfg, out) == 'partial' and v3.gate_status(cfg, out) == 'stale'
        st = {j['id']: j['status'] for j in v3.job_list(cfg, out)}; assert st['ems'] == 'partial' and st['part_dpmv3_4_eq_L16'] == 'stale', st
        sd.write_text(json.dumps(dict(json.loads(sk), sha256='0' * 64))); assert v3.ems_status(cfg, out) == 'corrupt'
        sd.write_bytes(sk); assert v3.ems_status(cfg, out) == 'done' and v3.gate_status(cfg, out) == 'done' and v3.convergence_status(cfg, out) == 'done'
        try:
            v3.cmd_convergence(cfg, pwc, out); v3.cmd_gate(cfg, pwc, rec, out, ctx=ctx)          # done: cached, not recomputed
        except SystemExit:
            raise AssertionError('done outputs refused')
        # stale output is refused, never overwritten
        from pwlib import scheck
        f = v3.part_file(out, 'dpmpp2m8', 'eq', 16); arr, meta = scheck.load(f)
        scheck.save(f, arr, dict(meta, rng_root='other')); assert v3.part_status(cfg, out, 'dpmpp2m8', 'eq', 16) == 'stale'
        try:
            v3.cmd_part(cfg, pwc, rec, out, 'dpmpp2m8', 'eq', 16, ctx=ctx); raise AssertionError('stale overwritten')
        except SystemExit:
            pass
        bad = json.loads(cfgp.read_text()); bad['net']['sha256'] = '0' * 64; (d / 'bad.json').write_text(json.dumps(bad))
        try:
            v3.verify(v3.load_cfg(d / 'bad.json')[0]); raise AssertionError('hash mismatch accepted')
        except SystemExit:
            pass
    finally:
        lk.gate_args = orig
    tot = {k: v['total'] for k, v in r['summaries'].items()}
    return (f'synthetic workspace: verify, 26 jobs, EMS, 18 parts, convergence report without decision {json.dumps(tot)}; D_s1 context (9 files hashed); '
            f'gate with dpmv3_4 V_eq {g["V_eq"]:.3f} (random tiny net) + EM-2000 record; stale part refused; wrong net hash refused; status by content '
            '(convergence with another EMS digest stale, truncated corrupt; gate truncated corrupt; EMS without sidecar partial -> parts / gate stale; '
            'sidecar sha mismatch corrupt); reasons name the pair reference (frozen string kept); table separates |d| > margin, fail status, tau open, not verifiable')


# ------------------------------------------------------------------------------------------------ 10
def test_freeze(tmp):
    import v3_freeze as F
    req = F.required()
    need = ['studies/prior_work/pwlib/scheck.py', 'studies/prior_work/pwlib/models.py', 'studies/prior_work/pw.py', 'studies/prior_work_v3/v3lib/solver.py',
            'studies/prior_work_v3/v3lib/ems.py', 'studies/prior_work/OUT/nets/net_D.pt', 'studies/prior_work/OUT/sel/D_s2.json', 'studies/prior_work/FREEZE_MANIFEST.json',
            'studies/headtohead/h2hlib/rollout.py', 'studies/local_kernel/lklib/gate.py', 'studies/prior_work_v3/cfg_v3.json',
            'studies/driven_xi/dxi.py', 'studies/prior_work/pw_dxi.py', 'studies/prior_work/pw_post.py', 'studies/local_kernel/lk_pair.py',
            'studies/local_kernel/lk_post.py', 'studies/prior_work_v3/v3_dxi.py', 'studies/prior_work_v3/v3_score.py', 'studies/prior_work_v3/cfg_dxi_v3.json',
            'studies/prior_work/OUT_dxi_A/LOCK.json', 'studies/prior_work/OUT_dxi_A/truth/TRUTH_MANIFEST.json', 'studies/prior_work/OUT/sel/D_s2.gate.json',
            'studies/prior_work/OUT/check/D_s1.em2000.tau.npz']
    miss = [x for x in need if x not in req]; assert not miss, miss
    man = tmp / 'M.json'; fl = {k: F.sha(F.P3 / k) for k in req}; fl['studies/prior_work_v3/cfg_v3.json'] = '0' * 64
    man.write_text(json.dumps(dict(files=fl))); bad = F.check(man); assert any('changed: studies/prior_work_v3/cfg_v3.json' in b for b in bad), bad[:5]
    del fl['studies/prior_work_v3/v3lib/solver.py']; man.write_text(json.dumps(dict(files=fl))); assert any('not listed' in b for b in F.check(man))
    return f'required list {len(req)} files (frozen imports, inputs, referenced manifest); changed and unlisted files refused; referenced prior_work manifest entries match: {not F.inner_ok()}'


# ------------------------------------------------------------------------------------------------ 11
CARD = dict(host='nodeC', gpu='GPU-056b8434-d8a2-3bbb-f697-ae3e7b6aebde', uuid='GPU-056b8434-d8a2-3bbb-f697-ae3e7b6aebde')


def syn_ems(cfg, out):
    """EMS file with l = 1, s = b = 0 on the production grid, the production meta keys and the sidecar (status 'done')."""
    import v3
    lam = EMS.lam_grid(LT, L0, cfg['ems']['grid']); z = np.zeros_like(lam); meta = dict(net_sha256=cfg['net']['sha256'], ems_cfg=cfg['ems'], card=CARD, synthetic=True)
    (out / 'ems').mkdir(parents=True, exist_ok=True)
    EMS.save(v3.ems_file(out), dict(lam=lam, l=np.ones_like(lam), l_d=z, s=z, b=z, per_entry={}, moments={}), meta)
    (out / 'ems' / 'ems_D_s2.json').write_text(json.dumps(dict(meta, sha256=v3.sha256(v3.ems_file(out)))))
    assert v3.ems_status(cfg, out) == 'done'


def syn_gate(cfg, out):
    """A gate record of this net / sampler / EMS / solver (status 'done'; numbers synthetic)."""
    import v3
    v3.put(v3.gate_file(cfg, out), json.dumps(dict(V_eq=0.5, passed=False, card=CARD, net_sha256=cfg['net']['sha256'], sampler=cfg['gate']['sampler'],
                                                   ems_sha256=v3.sha256(v3.ems_file(out)), solver=cfg['solver'], synthetic=True)))
    assert v3.gate_status(cfg, out) == 'done'


def tiny_run_cfg(tmp):
    import v3_dxi
    import v3
    c3, _ = v3.load_cfg(HERE / 'cfg_v3.json'); cfg = json.loads((HERE / 'cfg_dxi_v3.json').read_text())
    v3o = tmp / 'v3OUT'; syn_ems(c3, v3o)
    cfg = copy.deepcopy(cfg); cfg['v3'] = dict(cfg['v3'], out=str(v3o))
    cfg.update(periods=[dict(P=8, n=2, window_start=1, rec_every=2)], burn=2, chains=2, emu=dict(cfg['emu'], L=16))
    cfg['jobs'] = dict(cfg['jobs'], ckpt_min_s=10 ** 6)
    return v3_dxi, c3, cfg, v3o


def test_dxi_adapter(tmp):
    import v3_dxi
    import v3
    c3, _ = v3.load_cfg(HERE / 'cfg_v3.json'); A = v3_dxi.reference_cfg(c3); run = json.loads((HERE / 'cfg_dxi_v3.json').read_text())
    v3_dxi.check_cfg(run, c3, A); assert run == v3_dxi.make_cfg(c3, A)
    same = sorted(k for k in A if k not in v3_dxi.CHANGED); assert all(run[k] == A[k] for k in same) and {'drive', 'periods', 'burn', 'chains', 'thresholds', 'nboot', 'boot_label', 'contract_id'} <= set(same)
    for k, v in (('burn', 5000), ('rng_root', 'x')):
        try:
            v3_dxi.check_cfg(dict(run, **{k: v}), c3, A); raise AssertionError(f'changed {k} accepted')
        except SystemExit:
            pass
    _, _, cfg, v3o = tiny_run_cfg(tmp); dxi = v3_dxi.install(); dxi._KERNELS.clear()
    k, sh = dxi.kernel_of(cfg, 'emu_s4')
    assert isinstance(k, VK.V3Kernel) and k.v3 == 'dpmv3_32' and sh == c3['net']['sha256'] and k.opts == {kk: vv for kk, vv in c3['solver'].items() if kk != 'note'}
    dxi._KERNELS.clear(); bad = copy.deepcopy(cfg); bad['kernels']['emu_s4']['sha256'] = '0' * 64
    try:
        dxi.kernel_of(bad, 'emu_s4'); raise AssertionError('wrong sha accepted')
    except RuntimeError:
        pass
    dxi._KERNELS.clear(); noems = copy.deepcopy(cfg); noems['v3'] = dict(cfg['v3'], out=str(tmp / 'empty'))
    try:
        dxi.kernel_of(noems, 'emu_s4'); raise AssertionError('missing EMS accepted')
    except RuntimeError:
        pass
    for f in (dxi.truth_go, dxi.stage_score):
        try:
            f(tmp); raise AssertionError('truth / score stage ran')
        except RuntimeError:
            pass
    dxi._KERNELS.clear(); out = tmp / 'dxi'; out.mkdir(); cp = tmp / 'cfg_run.json'; cp.write_text(json.dumps(cfg))
    import h2h
    cfg2, cfg_path = h2h.effective_cfg(cp, out); t0 = time.time(); rc = dxi.worker(cfg2, out, ['emu'], wait=False)
    J = dxi.jobs(cfg2, dxi.dropped(cfg2, out)); assert rc == 0 and len(J) == 1 and dxi.is_done(out, J[0]), rc
    z = dict(np.load(out / J[0]['file'])); assert np.isfinite(z['m']).all() and np.isfinite(z['ec']).all() and z['m'].shape[1] == 2
    meta = json.loads(str(z['meta'])); assert meta['net_sha256'] == c3['net']['sha256'] and 'prior_work_v3_c0_B' in meta['rng_label']
    dxi.stage_lock(cfg2, out, cfg_path, str(cp)); from h2hlib import lock
    rec = json.loads((out / 'LOCK.json').read_text()); code = '\n'.join(rec['code'])
    for need in ('ems_D_s2.npz', 'ems_D_s2.json', 'v3_dxi.py', 'v3_score.py', 'v3lib/solver.py', 'cfg_v3.json', 'net_D.pt', 'net_D.manifest.json', 'D_s2.json', 'driven_xi/dxi.py', 'pw_dxi.py'):
        assert need in code, need
    v = lock.preflight(out / 'LOCK.json', out); assert not v['changed_predictions'] and sorted(rec['predictions']) == sorted([J[0]['file'], 'pred/DROPPED.json'])
    return f'run cfg = make_cfg(run A), {len(same)} keys identical to run A, changed burn / rng root refused; kernel_of -> V3Kernel dpmv3_32 (frozen provenance checks); wrong sha / missing EMS refused; truth / score refused; tiny driven job through the frozen dxi worker ({time.time() - t0:.0f} s) finite; dxi lock holds prediction + DROPPED, code includes EMS and v3 files; preflight ok'


# ------------------------------------------------------------------------------------------------ 12
def test_score(tmp):
    import v3_score
    import v3
    from h2hlib import lock
    c3, _ = v3.load_cfg(HERE / 'cfg_v3.json'); A = v3.rel(c3['drive']['reference_dir']).resolve(); t0 = time.time()
    res, fr = v3_score.run(None, A, replay=True, log=lambda *a: None); t1 = time.time() - t0
    assert res['run_A_reproduced']['score_json'] and fr['run_A_reproduced']['model_pairs']
    # stand-in: run A's G-wbce predictions (role emu_s1) locked as our D-v3 role (emu_s4)
    v3o = tmp / 'standin_v3'; o = v3o / 'dxi'; (o / 'pred').mkdir(parents=True); run = json.loads((HERE / 'cfg_dxi_v3.json').read_text())
    syn_ems(c3, v3o); syn_gate(c3, v3o)
    for P in (200, 400, 1600):
        os.symlink(A / 'pred' / f'emu_s1_P{P}_L128.npz', o / 'pred' / f'emu_s4_P{P}_L128.npz')
    shutil.copy(A / 'pred' / 'DROPPED.json', o / 'pred' / 'DROPPED.json'); (o / 'cfg_effective.json').write_text(json.dumps(run, indent=1))
    lock.create(o / 'LOCK.json', o, ['pred/**'], [str(HERE / 'v3_score.py')], o / 'cfg_effective.json', ['truth/**'])
    res2, fr2 = v3_score.run(o, A, log=lambda *a: None, periods=[200], v3out=v3o)          # one period (CPU time)
    for P in ('200',):
        a, b = res2['P'][P]['models']['emu_s4_L128'], res2['P'][P]['models']['emu_s1_L128']
        for q in ('E_m2', 'r', 'm2w'):
            assert a[q]['point'] == b[q]['point'], (P, q)
        pa, pb = fr2['P'][P]['model_pairs']['D-v3_vs_C4r5 (pooled)'], fr2['P'][P]['model_pairs']['G-wbce_vs_C4r5 (pooled)']
        assert pa['dE_m2']['point'] == pb['dE_m2']['point'] and pa['d_abs_r']['point'] == pb['d_abs_r']['point'], P
        assert 'D-v3_vs_C4r5_s1' in fr2['P'][P]['model_pairs']
    assert (o / 'score_families_v3.md').exists() and 'D-v3' in (o / 'score_families_v3.md').read_text()
    # V2: the bytes on disk are the hashed bytes; the completion marker verifies; a changed byte / a second publication refused
    assert v3.sha256(o / 'score_v3.json') == fr2['n18']['score_json_sha256'] == json.loads((o / 'SCORE_DONE.json').read_text())['files']['score_v3.json']
    md2 = (o / 'score_families_v3.md').read_text()
    assert v3.score_status(None, None, o) == 'done' and fr2['gate_v3']['status'] == 'done' and 'stated numerical tolerance' in md2 and 'Stage B gate (same net' in md2
    try:
        v3_score.run(o, A, log=lambda *a: None, periods=[200], v3out=v3o); raise AssertionError('second publication accepted')
    except SystemExit:
        pass
    b = bytearray((o / 'score_v3.json').read_bytes()); b[-2] = ord(' ') if b[-2] != ord(' ') else ord('\n'); (o / 'score_v3.json').write_bytes(bytes(b))
    assert v3.score_status(None, None, o) == 'corrupt'
    # V3: run A's lock relocated and re-verified (no blanket exemption)
    rl = res['reference_lock_relocation']; ex = [x['ledger'] for x in rl['allowed_exemptions']]
    assert rl['checked']['code'] > 100 and rl['checked']['config'] == 1 and rl['checked']['ledgers'] >= 1 and ex == ['/home/user/mirror/studies/prior_work/LOCK_LEDGER_GLOBAL.txt'], rl
    return (f'replay of run A on the real files reproduced score.json and every score_families period block within the stated tolerance (|a - b| <= 1e-9 max(1, |b|), exact types; '
            f'score.json deviation {json.dumps(res["run_A_reproduced"]["deviation"])}, families {json.dumps(fr["run_A_reproduced"]["deviation"])}; {t1:.0f} s); '
            f'run A lock relocated {rl["src_root"]} -> {rl["dst_root"]} and re-verified {json.dumps(rl["checked"])}, exemptions {ex}; '
            f'stand-in (P = 200) D-v3 = G-wbce predictions: gate state recorded (done), points equal G-wbce, pooled contrast vs C4r5 = run A value, per-seed pairs present; '
            f'run A still reproduced; score_v3.json sha256 on disk = families record = SCORE_DONE, a changed byte -> corrupt, second publication refused ({time.time() - t0 - t1:.0f} s)')


# ------------------------------------------------------------------------------------------------ 13
def _refused(f, *a, exc=(SystemExit,), want=None, **k):
    try:
        f(*a, **k)
    except exc as e:
        assert want is None or want in str(e), (want, str(e)[:300]); return str(e)
    raise AssertionError(f'accepted: {getattr(f, "__name__", f)} {want}')


def t13_publish(tmp):
    """V2: publish writes the hashed bytes; SCORE_DONE verifies; tamper / partial / second publication."""
    import v3
    import v3_score
    o = tmp / 'pub'; o.mkdir(); (o / 'LOCK.json').write_text('{"lock": 1}')
    raw = json.dumps(dict(P={}, wall_s_score_P=1.5), indent=1).encode(); fr = dict(n18=dict(score_json_sha256=v3.sha256(o / 'LOCK.json')), P={})
    _refused(v3_score.publish, o, raw, fr, 'md', v3.sha256(o / 'LOCK.json'), want='sha256 of the score_v3.json bytes')
    assert v3.score_status(None, None, o) == 'todo'
    import hashlib
    fr['n18']['score_json_sha256'] = hashlib.sha256(raw).hexdigest(); v3_score.publish(o, raw, fr, 'md', v3.sha256(o / 'LOCK.json'))
    assert (o / 'score_v3.json').read_bytes() == raw and v3.score_status(None, None, o) == 'done'
    _refused(v3_score.publish, o, raw, fr, 'md', v3.sha256(o / 'LOCK.json'), want='exist already')
    (o / 'LOCK.json').write_text('{"lock": 2}'); assert v3.score_status(None, None, o) == 'corrupt'; (o / 'LOCK.json').write_text('{"lock": 1}')
    (o / 'SCORE_DONE.json').unlink(); assert v3.score_status(None, None, o) == 'partial'


def t13_gate_state(tmp):
    """Audit B1: the gate is not a prerequisite of scoring; its state is recorded in every case."""
    import v3
    import v3_score
    c3, _ = v3.load_cfg(HERE / 'cfg_v3.json'); J = {j['id']: j for j in v3.job_list(c3, tmp / 'gs_empty')}
    assert J['score']['pre'] == ['lock'] and 'gate' not in J['score']['pre'], J['score']
    o3 = tmp / 'gs'; g = v3_score.gate_state(c3, o3); md = v3_score.gate_md(g)
    assert g['status'] == 'todo' and 'Stage B: not available (status todo' in md and 'scored regardless' in md, md
    (o3 / 'claim' / 'gate').mkdir(parents=True); (o3 / 'claim' / 'gate' / 'by').write_text(f"nodeC {CARD['uuid']} t\n")
    (o3 / 'fail').mkdir(); (o3 / 'fail' / f"gate.nodeC.{CARD['uuid']}.log").write_text('NonFinite')
    g = v3_score.gate_state(c3, o3); md = v3_score.gate_md(g)
    assert g['claim'].startswith('nodeC') and g['fail_logs'] == [f"fail/gate.nodeC.{CARD['uuid']}.log"] and 'failure log fail/gate.nodeC' in md, md
    o4 = tmp / 'gs_nas'; (o4 / 'returned' / 'nodeC_T' / 'fail').mkdir(parents=True); (o4 / 'returned' / 'nodeC_T' / 'fail' / 'gate.x.log').write_text('x')
    assert v3_score.gate_state(c3, o4)['fail_logs'] == ['returned/nodeC_T/fail/gate.x.log']          # on the NAS after the return
    syn_ems(c3, o3); v3.put(v3.gate_file(c3, o3), '{"trunc'); g = v3_score.gate_state(c3, o3)
    assert g['status'] == 'corrupt' and 'sha256' in g and 'status corrupt' in v3_score.gate_md(g)
    syn_gate(c3, o3); g = v3_score.gate_state(c3, o3); md = v3_score.gate_md(g)
    assert g['status'] == 'done' and g['V_eq'] == 0.5 and g['passed'] is False and g['sha256'] == v3.sha256(v3.gate_file(c3, o3)) and 'V_eq 0.5, passed False' in md, md


def t13_reloc(tmp):
    """V3: run A's lock relocated root -> root; only relocation and listed unreturned ledgers are exempt."""
    import v3_score
    from h2hlib import lock
    src = tmp / 'rtxroot'; A = src / 'studies' / 'x' / 'OUT_A'; (A / 'pred').mkdir(parents=True); (src / 'studies' / 'x' / 'code.py').write_text('print(1)\n')
    (A / 'pred' / 'p.npz').write_bytes(b'pred'); (A / 'cfg_effective.json').write_text('{}')
    lock.create(A / 'LOCK.json', A, ['pred/**'], [str(src / 'studies' / 'x' / 'code.py')], A / 'cfg_effective.json', ['truth/**'],
                task_ledger=A.parent / 'LOCK_LEDGER_GLOBAL.txt')
    d = lock.sha256(A / 'LOCK.json'); time.sleep(0.05); (A / 'truth').mkdir()
    np.savez(A / 'truth' / 't.npz', x=np.zeros(2), lock_sha=np.array(d)); lock.write_truth_manifest(A, ['truth/t.npz'], d)
    dst = tmp / 'nasroot'; shutil.copytree(src, dst, copy_function=shutil.copy2); B = dst / 'studies' / 'x' / 'OUT_A'
    (dst / 'studies' / 'x' / 'LOCK_LEDGER_GLOBAL.txt').unlink()                                   # never returned
    led = ('studies/x/LOCK_LEDGER_GLOBAL.txt',)
    v, r = v3_score.verify_reference_lock(B, src, dst, led)
    assert r['checked'] == dict(code=1, config=1, artifacts=0, ledgers=1, relocated=4) and len(r['allowed_exemptions']) == 1, r
    _refused(v3_score.verify_reference_lock, B, src, dst, (), want='ledger')                                    # missing, not listed
    c = dst / 'studies' / 'x' / 'code.py'; c.write_text('print(2)\n')
    _refused(v3_score.verify_reference_lock, B, src, dst, led, want='code'); c.write_text('print(1)\n')
    lg = B / 'LOCK_LEDGER.txt'; k = lg.read_text(); lg.write_text(k.replace(d, '0' * 64))
    _refused(v3_score.verify_reference_lock, B, src, dst, led, want='ledger'); lg.write_text(k)
    t = B / 'truth' / 't.npz'; st = os.stat(t); os.utime(t, (st.st_atime, 1000.))
    _refused(v3_score.verify_reference_lock, B, src, dst, led, want='truth_not_after_lock'); os.utime(t, (st.st_atime, st.st_mtime))
    _refused(v3_score.verify_reference_lock, B, tmp / 'elsewhere', dst / 'studies', led, want='outside')
    (B / 'pred' / 'p.npz').write_bytes(b'PRED'); _refused(v3_score.verify_reference_lock, B, src, dst, led, want='changed_predictions')


def t13_push_merge(tmp):
    """V1 / V4: push-check; return merge with single host / card provenance and bound receipts."""
    import v3
    import v3_return as R
    a, b = tmp / 'l.sha256', tmp / 'r.sha256'
    a.write_text(f"{'1' * 64}  studies/a.py\n{'2' * 64}  studies/b.py\n"); b.write_text(f"{'1' * 64}  studies/a.py\n")
    assert R.push_check(a, b) == []
    b.write_text(f"{'1' * 64}  studies/a.py\n{'3' * 64}  studies/b.py\n"); assert R.push_check(a, b) == ['studies/b.py']
    c3, _ = v3.load_cfg(HERE / 'cfg_v3.json'); cd = json.loads((HERE / 'cfg_dxi_v3.json').read_text()); U = CARD['uuid']

    def stage(name):
        st = tmp / name; syn_ems(c3, st); (st / 'dxi' / 'pred').mkdir(parents=True); (st / 'dxi' / 'done').mkdir(); (st / 'dxi' / 'ems_used').mkdir()
        (st / 'HOST.json').write_text(json.dumps(dict(host='nodeC', smi='4', uuid=U))); (st / 'claim' / 'drive_1').mkdir(parents=True)
        (st / 'claim' / 'drive_1' / 'by').write_text(f'nodeC {U} 2026-12-14T00:00:00Z\n'); (st / 'logs').mkdir(); (st / 'logs' / 'drive_1.log').write_text('log\n')
        es = v3.sha256(v3.ems_file(st))
        (st / 'dxi' / 'ems_used' / 'nodeC_1.json').write_text(json.dumps(dict(host='nodeC', utc='2026-12-14 00:00:01', pid=1, ems_sha256=es, net_sha256=c3['net']['sha256'],
                                                                                  periods=None, cuda_visible_devices=U)))
        for P in (200, 400, 1600):
            jid = f'emu_s4_P{P}_L128'; f = st / 'dxi' / 'pred' / f'{jid}.npz'; f.write_bytes(f'pred {P}'.encode())
            (st / 'dxi' / 'done' / f'{jid}.json').write_text(json.dumps(dict(job=jid, net_sha256=c3['net']['sha256'], rng_label=repr(('prior_work_v3_c0_B', 'emu_s4', f'P{P}', 128)),
                                                                                host='nodeC', gpu=U, sha256=v3.sha256(f), done_utc='2026-12-16 00:00:00')))
        (st / 'dxi' / 'done' / 'emu_s4_P200_L128.pending.abc.json').write_text('{}'); (st / 'dxi' / 'cards').mkdir(); (st / 'dxi' / 'cards' / f'nodeC_g{U}.json').write_text('{}')
        return st
    st = stage('st_ok'); nas = tmp / 'nasOUT'; nas.mkdir(); r = R.merge(st, nas, 'L', 'nodeC', c3, cd, log=lambda *a: None)
    assert r['new'] == 10 and r['diagnostics'] == 4 and (nas / 'dxi' / 'pred' / 'emu_s4_P1600_L128.npz').exists() and not (nas / 'logs').exists(), r
    assert (nas / r['diagnostics_dir'] / 'logs' / 'drive_1.log').exists() and (nas / r['diagnostics_dir'] / 'claim' / 'drive_1' / 'by').exists()
    assert R.merge(st, nas, 'L2', 'nodeC', c3, cd, log=lambda *a: None)['identical'] == 10          # a repeated return of the same files
    cases = []

    def case(name, mut, want, host='nodeC', nasdir=None):
        s = stage(name); mut(s); n = nasdir or (tmp / f'nas_{name}'); n.mkdir(exist_ok=True)
        _refused(R.merge, s, n, 'L', host, c3, cd, log=lambda *a: None, want=want); cases.append(name)
        assert not (n / 'dxi').exists() or nasdir is not None
    case('no_receipt', lambda s: [p.unlink() for p in (s / 'dxi' / 'ems_used').glob('*')], 'without any ems_used receipt')
    case('empty_receipt', lambda s: (s / 'dxi' / 'ems_used' / 'nodeC_1.json').write_text(''), 'nodeC_1.json: unreadable')
    case('receipt_other_ems', lambda s: (s / 'dxi' / 'ems_used' / 'nodeC_1.json').write_text(json.dumps(dict(json.loads((s / 'dxi' / 'ems_used' / 'nodeC_1.json').read_text()), ems_sha256='0' * 64))), 'not bound')
    case('receipt_split', lambda s: (s / 'dxi' / 'ems_used' / 'nodeC_1.json').write_text(json.dumps(dict(json.loads((s / 'dxi' / 'ems_used' / 'nodeC_1.json').read_text()), periods=[200]))), 'not bound')
    case('receipt_g9', lambda s: (s / 'dxi' / 'ems_used' / 'nodeD_2.json').write_text(json.dumps(dict(json.loads((s / 'dxi' / 'ems_used' / 'nodeC_1.json').read_text()), host='nodeD'))), 'not bound')
    case('done_other_gpu', lambda s: (s / 'dxi' / 'done' / 'emu_s4_P400_L128.json').write_text(json.dumps(dict(json.loads((s / 'dxi' / 'done' / 'emu_s4_P400_L128.json').read_text()), gpu='GPU-x'))), 'computed on')
    case('done_sha', lambda s: (s / 'dxi' / 'pred' / 'emu_s4_P400_L128.npz').write_bytes(b'other'), 'not bound to this file')
    case('done_label', lambda s: (s / 'dxi' / 'done' / 'emu_s4_P400_L128.json').write_text(json.dumps(dict(json.loads((s / 'dxi' / 'done' / 'emu_s4_P400_L128.json').read_text()), rng_label='x'))), 'not bound')
    case('pred_no_done', lambda s: (s / 'dxi' / 'done' / 'emu_s4_P400_L128.json').unlink(), 'no done record')
    case('claim_g9', lambda s: (s / 'claim' / 'drive_1' / 'by').write_text(f'nodeD {U} t\n'), 'claimed by')
    case('partial_ems', lambda s: v3.ems_side(s).unlink(), 'partial EMS')
    case('host_json', lambda s: (s / 'HOST.json').write_text(json.dumps(dict(host='nodeC', smi='5', uuid=U))), 'not the pinned card')
    case('nas_only', lambda s: (s / 'dxi' / 'LOCK.json').write_text('{}'), 'NAS-only')
    case('fatal', lambda s: [(s / 'dxi' / 'conflict').mkdir(), (s / 'dxi' / 'conflict' / 'x.FATAL.1.json').write_text('{}')], 'FATAL')
    case('other_host', lambda s: None, 'nodeC only', host='nodeD')
    n2 = tmp / 'nas_differs'; n2.mkdir(); (n2 / 'dxi' / 'pred').mkdir(parents=True); (n2 / 'dxi' / 'pred' / 'DROPPED.json').write_text('{"P": [1]}')
    case('differs', lambda s: (s / 'dxi' / 'pred' / 'DROPPED.json').write_text('{"P": []}'), 'differs from the NAS OUT', nasdir=n2)
    n3 = tmp / 'nas_prev'; n3.mkdir(); (n3 / 'RETURN_nodeD_x.json').write_text(json.dumps(dict(host='nodeD')))
    case('earlier_g9', lambda s: None, 'earlier return came from nodeD', nasdir=n3)
    return cases


def t13_status_pick(tmp):
    """V5 drive status; V7 V3_DRIVE_P, empty plan, single-worker pick."""
    import v3
    import v3_dxi
    c3, _ = v3.load_cfg(HERE / 'cfg_v3.json'); out = tmp / 'v3OUT'; o = out / 'dxi'; (o / 'pred').mkdir(parents=True); (o / 'done').mkdir()
    assert v3.drive_status(c3, out) == 'todo'
    shutil.copy(HERE / '../prior_work/OUT_dxi_A/pred/DROPPED.json', o / 'pred' / 'DROPPED.json'); (o / 'cfg_effective.json').write_text('{}')
    want, _ = v3.planned_drive(c3); assert sorted(want) == ['emu_s4_P1600_L128', 'emu_s4_P200_L128', 'emu_s4_P400_L128']
    for jid in want:
        f = o / 'pred' / f'{jid}.npz'; f.write_bytes(jid.encode()); (o / 'done' / f'{jid}.json').write_text(json.dumps(dict(sha256=v3.sha256(f))))
    assert v3.drive_status(c3, out) == 'done'
    (o / 'pred' / 'emu_s4_P400_L128.npz').write_bytes(b'x'); assert v3.drive_status(c3, out) == 'corrupt'
    (o / 'done' / 'emu_s4_P400_L128.json').unlink(); assert v3.drive_status(c3, out) == 'todo'          # published file without done record: dxi adopts it on the rerun
    (o / 'pred' / 'emu_s4_P400_L128.npz').unlink(); assert v3.drive_status(c3, out) == 'todo'
    d = json.loads((o / 'pred' / 'DROPPED.json').read_text()); d['P'] = [400]; (o / 'pred' / 'DROPPED.json').write_text(json.dumps(d)); assert v3.drive_status(c3, out) == 'stale'
    cd = json.loads((HERE / 'cfg_dxi_v3.json').read_text()); cd['periods'] = []; (tmp / 'cfg_dxi_empty.json').write_text(json.dumps(cd))
    _refused(v3.drive_status, dict(c3, drive=dict(c3['drive'], cfg=str(tmp / 'cfg_dxi_empty.json'))), out, want='empty set')
    old = os.environ.pop('V3_DRIVE_P', None)
    try:
        assert v3_dxi.only_periods() is None
        for bad in ('16000', '200 200', 'x', ' , '):
            os.environ['V3_DRIVE_P'] = bad; _refused(v3_dxi.only_periods)
        os.environ['V3_DRIVE_P'] = '1600,400'; assert v3_dxi.only_periods() == [400, 1600]
    finally:
        os.environ.pop('V3_DRIVE_P', None)
        if old is not None:
            os.environ['V3_DRIVE_P'] = old
    # pick: one worker, nothing waits
    real = v3.job_list; pk = tmp / 'pick'; pk.mkdir(); U = CARD['uuid']
    try:
        J = [dict(id='ems', status='done', pre=[]), dict(id='drive_1', status='todo', pre=['ems']), dict(id='part_a', status='todo', pre=[]),
             dict(id='gate', status='todo', pre=['ems']), dict(id='lock', status='todo', pre=['drive_1']), dict(id='score', status='todo', pre=['lock', 'gate'])]
        v3.job_list = lambda c, o: [dict(j) for j in J]
        assert v3.pick(c3, pk, 'nodeC', U) == 'drive_1' and (pk / 'claim' / 'drive_1' / 'by').read_text().startswith(f'nodeC {U}')
        assert v3.pick(c3, pk, 'nodeC', U) == 'part_a' and v3.pick(c3, pk, 'nodeC', U) == 'gate'
        e = _refused(v3.pick, c3, pk, 'nodeC', U, exc=(v3.Blocked,)); assert 'stale claim' in e and 'drive_1' in e and 'lock' not in e, e
        (pk / 'fail').mkdir(); (pk / 'fail' / f'gate.nodeC.{U}.log').write_text('x'); assert 'failure log gate' in _refused(v3.pick, c3, pk, 'nodeC', U, exc=(v3.Blocked,))
        J = [dict(id='ems', status='partial', pre=[]), dict(id='part_b', status='todo', pre=['ems'])]
        e = _refused(v3.pick, c3, tmp / 'pick2', 'nodeC', U, exc=(v3.Blocked,)); assert 'ems: output is partial' in e and 'part_b: waits for ems (partial)' in e, e
        J = [dict(id='ems', status='done', pre=[]), dict(id='lock', status='todo', pre=[]), dict(id='score', status='todo', pre=[])]
        assert v3.pick(c3, tmp / 'pick3', 'nodeC', U) is None                                           # lock / score: NAS steps
    finally:
        v3.job_list = real


def t13_cards_launch(tmp):
    """V6: card assignment (pinned UUID), launcher refusals, pipefail in the tmux command, mirror refusals."""
    import subprocess
    import v3_cards as C
    shared = HERE.parent / 'CARD_ASSIGNMENT_20261213.json'; assert not C.check([shared], C.HOST, C.SMI, C.UUID), C.check([shared], C.HOST, C.SMI, C.UUID)
    d = json.loads(shared.read_text())
    assert C.check([shared], 'nodeD', '4', C.UUID) and C.check([shared], C.HOST, '5', C.UUID) and C.check([shared], C.HOST, C.SMI, 'GPU-x') and C.check([tmp / 'none.json'], C.HOST, C.SMI, C.UUID)
    two = copy.deepcopy(d); two['nodeD']['0'] = 'prior_work_v3'; (tmp / 'two.json').write_text(json.dumps(two))
    assert any('exactly' in x for x in C.check([shared, tmp / 'two.json'], C.HOST, C.SMI, C.UUID))
    uu = copy.deepcopy(d); uu['_meta']['uuid']['nodeC']['4'] = 'GPU-other'; (tmp / 'uu.json').write_text(json.dumps(uu))
    assert any('_meta.uuid' in x for x in C.check([tmp / 'uu.json'], C.HOST, C.SMI, C.UUID))
    gone = copy.deepcopy(d); gone['nodeC']['4'] = 'potts_c12_ds2'; (tmp / 'gone.json').write_text(json.dumps(gone))
    assert C.check([tmp / 'gone.json'], C.HOST, C.SMI, C.UUID)
    env = {k: v for k, v in os.environ.items() if k not in ('V3_ONLY', 'V3_DRIVE_P')}
    for args in ([], ['5'], ['4 5']):
        r = subprocess.run(['bash', str(HERE / 'run_v3.sh')] + args, capture_output=True, text=True, env=env)
        assert r.returncode != 0 and 'refused' in r.stdout + r.stderr, (args, r.stdout, r.stderr)
    r = subprocess.run(['bash', str(HERE / 'run_v3.sh')], capture_output=True, text=True, env=dict(env, V3_DRIVE_P='200'))
    assert r.returncode != 0 and 'V3_DRIVE_P' in r.stdout, r.stdout
    fake = tmp / 'fake_worker.sh'; fake.write_text('echo working; exit 3\n'); log = tmp / 'w.log'
    cmd = subprocess.run(['bash', str(HERE / 'run_v3.sh'), '--emit-cmd', C.UUID, str(tmp / 'OUT'), str(log), str(fake)], capture_output=True, text=True, check=True).stdout
    assert 'set -o pipefail' in cmd and '| tee -a' in cmd; (tmp / 'cmd.sh').write_text(cmd)
    r = subprocess.run(['bash', str(tmp / 'cmd.sh')], capture_output=True, text=True); assert r.returncode == 3 and 'worker exit code 3' in log.read_text(), (r.returncode, log.read_text())
    r = subprocess.run(['bash', str(HERE / 'v3_worker.sh'), C.UUID, str(tmp / 'OUT')], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and 'refused' in r.stdout, r.stdout
    for args in (['push', 'g9'], ['pull', 'g9'], ['ems', 'rtx', 'g9']):
        r = subprocess.run(['bash', str(HERE / 'v3_mirror.sh')] + args, capture_output=True, text=True)
        assert r.returncode != 0 and ('refused' in r.stdout or 'nodeA' in r.stdout), (args, r.stdout)


def t13_deq():
    import v3_score as S
    assert S.deq(True, 1) and S.deq(1, 1.0) and S.deq(1, True) and not S.deq(1.0 + 1e-12, 1.0) and S.deq(1.0 + 1e-8, 1.0)
    assert not S.deq(float('nan'), float('nan')) and not S.deq(2e-10, 1e-10) and S.deq(3e-9, 1e-9)        # absolute 1e-9 below |b| = 1 (stated)
    dev = {}; S.deq({'a': [1.5, 2]}, {'a': [1.5 + 1e-13, 2]}, dev=dev); assert dev['max_abs'] > 0 and dev['n_float'] == 1


def test_integrity(tmp):
    t13_publish(tmp); t13_gate_state(tmp); t13_reloc(tmp); cases = t13_push_merge(tmp); t13_status_pick(tmp); t13_cards_launch(tmp); t13_deq()
    return ('B1 gate not a prerequisite of score; gate state recorded in every case (todo, claimed + failure log, failure log in the returned diagnostics, corrupt, done with digest); '
            'V2 publish: bytes on disk = hashed bytes, SCORE_DONE verifies, LOCK change / missing marker detected, second publication refused; '
            'V3 relocation: code + config + ledger re-verified after root relocation, listed unreturned ledger the only exemption, changed code / wrong ledger entry / '
            'unlisted missing ledger / truth older than the lock / path outside the roots / changed prediction refused; '
            f'V4 push-check refuses a differing mirror file; merge accepts one host / card (10 science files, diagnostics apart, repeat = identical) and refuses {len(cases)} cases {cases}; '
            'V5 drive status: done record sha = file, mismatch corrupt, file without record todo (dxi adopts), a drop stale, empty plan refused; '
            'V7 V3_DRIVE_P 16000 / duplicate / junk refused; pick claims in order, stale claim / failure / partial prerequisite -> blocked (no waiting), lock / score never taken; '
            'V6 pinned nodeC GPU 4 in the shared assignment; other host / card / UUID / double assignment / reassigned / missing file refused; run_v3.sh off-host, GPU 5, split env refused; '
            'tmux command with pipefail keeps worker rc 3; worker off-host refused; mirror g9 push / pull and the EMS relay refused; V9 deq exact types (True != 1, 1 != 1.0), absolute 1e-9 below 1 stated')


TESTS = [('gauss_exact', lambda t: test_gauss_exact()), ('order', lambda t: test_order()), ('em_agree', lambda t: test_em_agree()), ('ve_vp', lambda t: test_ve_vp()),
         ('ems_estimator', lambda t: test_ems_estimator()), ('degenerate', lambda t: test_degenerate()), ('kernel', lambda t: test_kernel()),
         ('split', lambda t: test_split()), ('pipeline', test_pipeline), ('freeze', test_freeze), ('dxi_adapter', test_dxi_adapter), ('score', test_score),
         ('integrity', test_integrity)]


def main(argv):
    want = set(argv) or {n for n, _ in TESTS}; tmp = Path(tempfile.mkdtemp(prefix='v3_test_')); fails = 0
    print(f'device {os.environ["H2H_DEVICE"]}; torch {torch.__version__}; tmp {tmp}', flush=True)
    for i, (n, f) in enumerate(TESTS, 1):
        if n not in want:
            continue
        t0 = time.time()
        try:
            msg = f(tmp); print(f'PASS  test {i} {n}  ({time.time() - t0:.1f} s)\n      {msg}', flush=True)
        except Exception:
            fails += 1; print(f'FAIL  test {i} {n}  ({time.time() - t0:.1f} s)\n' + traceback.format_exc(), flush=True)
    shutil.rmtree(tmp, ignore_errors=True); print(f'{"ALL PASS" if not fails else f"{fails} FAILED"}'); return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
