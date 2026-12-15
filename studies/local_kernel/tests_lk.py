"""Code tests of N16 local_kernel (PLAN.md section 9). CPU by default (H2H_DEVICE=cpu is set here unless given).

  python -B tests_lk.py         writes nothing outside a temporary directory under the scratch dir (LK_TMP) or /tmp

  1 z2          logit_k(-y, -new) == logit_{4-k}(y, new) bit-exactly for every rung incl. B4c (per-chain T and per-site T
                field; float64 and float32, on the test device); NLL invariant under the global flip (1e-13)
  2 future      stage-k logits do not change when not-yet-sampled values (own and later colours) are perturbed, and do
                change for an earlier colour; ar=1 never reads the new frame
  3 b0          ParamKernel(ar=4) (M3c4, random parameters) mapped into LocalKernel(B0 features): log-softmax and NLL equal
                (float64, 1e-12) at every stage -> B0 is a special case of the family (and of B1)
  4 gradient    objective gradient (fit.objective) == central finite differences (float64); J convex along random lines;
                gradient of the ridge term exact
  5 recovery    L-BFGS fit on data sampled from a known B1 teacher recovers the teacher's logits (fit machinery)
  6 sampling    step() uses exactly the teacher-forced conditional of nll() at every stage; empirical class frequencies
                of step() match softmax probabilities (ar=1 and stage 0 of ar=4)
  7 determinism same torch.Generator seed -> identical steps / eq_curve / quench_curve; different seed -> different
  8 interface   frozen h2hlib.rollout eq_curve, quench_curve, kernel_run with a per-site T field (uniform field ==
                per-chain T, bitwise), clamp semantics of Staged.step, frozen heldout_nll / validation_nll /
                rollout_val_score run on the kernel; frozen dxi.run_driven segmented == unsegmented (bitwise)
  9 adapter     lk_dxi.kernel_of loads a net with a valid manifest and refuses a wrong sha256 / contract id / family;
                lk_dxi.lock_code adds the selection records and refuses a changed SELECTION.json; lk_post renames roles
                to families and drops seed_range without touching numbers
  10 choose     selection rule: unconverged never chosen, gate-passing first, min V_eq, ties -> larger lam; reference
                rule (a component failed by a reference checkpoint is not a pass criterion)
  11 select     lk.cmd_select on synthetic records: refuses without reference gates, edge expansion (exit 3, lam x 10,
                once), refusal when a family has no converged fit (exit 4), hashes of fit / gate / net tied together
  12 floors     chain-count correction, half-split floors (zero for identical chains, right scale for iid chains,
                temperature-stratified), E_tau fails when the rollout tau is unclosed where the validation tau is closed
  13 quench idx contract quench frame index t / TAU == rollout record time t (E_q = 0 for an aligned clock kernel, > 0
                when shifted by one frame)
  14 weights    fit weights and frame sampling == the empirical entry / target-frame distribution of the frozen
                h2hlib.kernels.train_kernel schedule; standardised ridge: intercepts unpenalised, scale = regressor RMS,
                fit in scaled variables == minimiser of J in theta
  15 converge   acceptance rule: window criterion stops a slow fit as converged, maxiter leaves converged False, a
                warm start continues; unconverged status reported by lk.cand_status
  Audit r1 regression tests (AUDIT_R1_RESPONSE.md):
  16 nested     F02: per stage and parity, every regressor t^d psi_f of the lower rung lies in the span of the upper
                rung for B1 c B2 c B3 c B3p and B4c c B3; B4 c B4c exactly (shared coefficients); the r2 spec (offsets
                linear in t) is detected as NOT nested; control arm B4c never reads the new frame
  17 records    F03: atomic writes (a failed write leaves the previous record), truncated / mismatching fit, gate and
                reference records -> explicit 'corrupt' state, the job list is complete or an error (never partial)
  18 worker     F03: with a truncated record the worker does not stop while work is left and redoes that job; listing
                failure -> exit 3; references first; retry limit; exit 0 only when every job is done
  19 claims     F04: stale age on the NAS clock only (independent of the client clock), token-checked heartbeat,
                release and publish guard; a displaced worker terminates its job and releases nothing
  20 gap SE     F05: entry-stratified paired SE for the equal-weight entry-mean gap (Audit example: gap 0.5, SE 0)
  21 freeze     F07: required set derived from the imports contains h2hlib kernels / sim / contract / rollout / stats,
                h2h.py, pilot2/p2.py; a manifest without one of them, with a changed file, or referencing a manifest
                whose listed file changed is reported (public release: a warning, not a refusal)
  22 eligible   F08: steady-state scope only with reference AND model stationarity; finite-window units separated,
                their paired labels moved, numbers unchanged
  23 cards      GPU fault policy (docs/GPU_FAULT_POLICY.md): dxi-stage card gate (UUID record, quarantine after
                failures of 2 distinct jobs on a card), non-finite values refused (lk records, dxi rollouts); the
                selection-worker side is in test 18 (no rerun on a failing card, quarantine, 3 distinct cards)
"""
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
sys.path.insert(0, str(HERE))


class Skip(Exception):
    """Raised by a test that needs a file that is not part of the public release (reported as SKIP, not as a failure)."""
from lklib import frozen  # noqa: E402,F401
from lklib.fit import fit, fit_data, get_vec, objective, param_scales, penalty_mask, set_vec, weights_of, window_ok  # noqa: E402
from lklib import gate as G  # noqa: E402
from lklib.kernel import B0_SPEC, LocalKernel, from_paramkernel, known_offsets, stage_origins  # noqa: E402
from lklib.specs import LADDER  # noqa: E402
from h2hlib.kernels import ParamKernel, heldout_nll, rollout_val_score, train_kernel, validation_nll  # noqa: E402
from h2hlib.rollout import eq_curve, kernel_init_eq, kernel_run, quench_curve  # noqa: E402
from h2hlib.sim import DEV, TAU  # noqa: E402

D64 = torch.float64


def rnd_model(name, seed=0, dtype=D64, scale=.3):
    c = LADDER[name]; m = LocalKernel(c['spec'], c['ar'], name, dtype=dtype).to(DEV); g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=dtype) * scale)
    return m


def rnd_frames(B, l, seed, dtype=D64):
    g = torch.Generator().manual_seed(seed)
    return ((torch.randint(0, 5, (B, l, l), generator=g) - 2) / 2).to(DEV, dtype)


def test_z2():
    n = 0
    for name in LADDER:
        m = rnd_model(name); y = rnd_frames(5, 8, 1); new = rnd_frames(5, 8, 2)
        Ts = [torch.tensor([1.8, 2.1, 2.27, 2.5, 3.3], dtype=D64), 2 + torch.rand(5, 8, 8, generator=torch.Generator().manual_seed(3), dtype=D64)]
        for T in Ts:
            for k in range(len(stage_origins(m.ar))):
                a = m.stage_logits(y, T, new, k); b = m.stage_logits(-y, T, -new, k)
                assert torch.equal(b, a.flip(1)), (name, k, (b - a.flip(1)).abs().max())
                n += 1
            tg = (new * 2 + 2).long()
            n1, n2 = float(m.nll(y[:, None], T, tg).detach()), float(m.nll(-y[:, None], T, 4 - tg).detach())
            assert abs(n1 - n2) < 1e-13 * abs(n1), (name, n1 - n2)   # logits are bit-identical; the log-sum-exp over the reversed class order may round differently
    for name in ('B1', 'B3', 'B3p'):   # float32 too (the production dtype)
        m = rnd_model(name, dtype=torch.float32); y = rnd_frames(4, 12, 4, torch.float32); new = rnd_frames(4, 12, 5, torch.float32); T = torch.full((4,), 2.3)
        for k in range(4):
            assert torch.equal(m.stage_logits(-y, T, -new, k), m.stage_logits(y, T, new, k).flip(1))
    return f'{n} (model, stage, T-kind) cases bit-exact in float64, B1/B3/B3p also in float32 (device {DEV})'


def test_future():
    for name in ('B1', 'B2', 'B3', 'B3p'):
        m = rnd_model(name); y = rnd_frames(3, 8, 1); new = rnd_frames(3, 8, 2); T = torch.tensor([2., 2.3, 2.6], dtype=D64)
        ii, jj = torch.meshgrid(torch.arange(8), torch.arange(8), indexing='ij'); lab = (ii % 2) * 2 + jj % 2
        for k in range(4):
            ref = m.stage_logits(y, T, new, k)
            pert = torch.where((lab >= k)[None].to(DEV), rnd_frames(3, 8, 9), new)          # own + later colours changed
            assert torch.equal(m.stage_logits(y, T, pert, k), ref), (name, k)
            if k > 0:
                pe = torch.where((lab == k - 1)[None].to(DEV), -new + .5 * (new == 0), new)   # an earlier colour changed
                assert not torch.equal(m.stage_logits(y, T, pe, k), ref), (name, k)
    m = rnd_model('B4'); y = rnd_frames(3, 8, 1); T = torch.full((3,), 2.3, dtype=D64)
    assert torch.equal(m.stage_logits(y, T, None, 0), m.stage_logits(y, T, rnd_frames(3, 8, 7), 0))
    kn = [len(known_offsets(k, 4)) for k in range(4)]
    assert kn == [0, 6, 10, 16], kn
    return f'no future-colour dependence (B1-B3, B3p, all stages); known offsets per stage {kn}; B4 ignores the new frame'


def test_b0():
    for seed in range(3):
        torch.manual_seed(seed); pk = ParamKernel(4).to(DEV).double()
        with torch.no_grad():
            for p in pk.parameters():
                p.normal_(0, .7)
        lk = from_paramkernel(pk).to(DEV)
        y = rnd_frames(4, 8, seed + 10); tgt = (rnd_frames(4, 8, seed + 20) * 2 + 2).long(); T = torch.tensor([1.9, 2.2, 2.4, 3.], dtype=D64, device=DEV)   # the frozen ParamKernel needs T on its device
        yn = (tgt.double() - 2) / 2
        for k, (m, known, oh) in enumerate(pk.stages(8)):
            a = torch.log_softmax(pk(y[:, None], T, yn * known, known, oh), 1)
            a0, b0, st = stage_origins(4)[k]; a = a[:, :, a0::st, b0::st]
            b = torch.log_softmax(lk.stage_logits(y, T, yn, k), 1)
            assert (a - b).abs().max() < 1e-12, (seed, k, (a - b).abs().max())
        d = abs(float(pk.nll(y[:, None], T, tgt).detach()) - float(lk.nll(y[:, None], T, tgt).detach()))
        assert d < 1e-12, d
        # B0 features are inside B1 (degree >= 1 for each): the same mapping works with the B1 spec
        lk1 = from_paramkernel(pk, LADDER['B1']['spec']).to(DEV)
        assert abs(float(lk1.nll(y[:, None], T, tgt)) - float(pk.nll(y[:, None], T, tgt))) < 1e-12
    return 'M3c4 logits reproduced to 1e-12 by LocalKernel with the B0 spec and with the B1 spec (3 random parameter draws)'


def toy_entries(seed, teacher=None, sizes=((8, 24, 10), (12, 12, 8)), qsize=(8, 16, 10)):
    """Small (frames int8, T, kind) entries; teacher=None: random frames, else frames sampled from the teacher."""
    g = torch.Generator(device=DEV).manual_seed(seed); out = []
    for kind, (l, B, nf) in [('eq', s) for s in sizes] + [('quench', qsize)]:
        T = torch.as_tensor(np.random.RandomState(seed + l).uniform(1.8, 3.2, B), dtype=torch.float32)
        y = (torch.randint(0, 5, (B, l, l), device=DEV, generator=g).float() - 2) / 2; fr = [y]
        for _ in range(nf - 1):
            y = teacher.step(y[:, None].to(next(teacher.parameters()).dtype), T.to(DEV, next(teacher.parameters()).dtype), g).float() if teacher is not None else (torch.randint(0, 5, (B, l, l), device=DEV, generator=g).float() - 2) / 2
            fr.append(y)
        out.append(((torch.stack(fr) * 2 + 2).round().to(torch.int8).cpu(), T, kind))
    return out


def test_gradient():
    m = rnd_model('B2', scale=.2); data = fit_data(toy_entries(1), 6, 1, DEV)
    for lam in (0., 1e-2):
        f0, g0, _, _ = objective(m, data, lam, .25, 1e9)
        from lklib.fit import get_vec, set_vec
        x0 = get_vec(m); rs = np.random.RandomState(0); h = 1e-6
        idx = rs.choice(len(x0), 12, replace=False)
        for i in idx:
            x = x0.copy(); x[i] += h; set_vec(m, x); fp = objective(m, data, lam, .25, 1e9)[0]
            x[i] -= 2 * h; set_vec(m, x); fm = objective(m, data, lam, .25, 1e9)[0]
            fd = (fp - fm) / (2 * h); assert abs(fd - g0[i]) < 1e-7 + 1e-5 * abs(fd), (lam, i, fd, g0[i])
        for _ in range(3):   # convexity along random lines through x0 (second differences)
            d = rs.randn(len(x0)); d /= np.linalg.norm(d); vals = []
            for s in np.linspace(-2, 2, 9):
                set_vec(m, x0 + s * d); vals.append(objective(m, data, lam, .25, 1e9)[0])
            assert np.all(np.diff(vals, 2) > -1e-10), np.diff(vals, 2)
        set_vec(m, x0)
    # chunking does not change the objective
    a = objective(m, data, 0., .25, 1e9)[0]; b = objective(m, data, 0., .25, 50)[0]; assert abs(a - b) < 1e-12, (a, b)
    return f'{len(idx)} coordinates x 2 ridge values match central differences; J convex along 6 random lines; chunked == unchunked'


def test_recovery():
    teacher = rnd_model('B1', seed=5, dtype=D64, scale=.4)
    ent = toy_entries(2, teacher, sizes=((8, 120, 7), (12, 40, 7)), qsize=(8, 30, 7)); data = fit_data(ent, 5, 1, DEV)
    st = LocalKernel(LADDER['B1']['spec'], 4, 'B1', dtype=D64).to(DEV)
    rec = fit(st, data, 0., .25, dict(maxiter=5000), 1e9)
    assert rec['converged'], (rec['stop'], rec['nit'], rec['message'])
    Jt = objective(teacher, data, 0., .25, 1e9)[2]; assert rec['train_nll'] <= Jt + 1e-9, (rec['train_nll'], Jt)
    # fresh inputs: mean KL(teacher || fit) against the asymptotic excess risk p / (2 n) of a well-specified ML fit
    y = rnd_frames(256, 8, 77); new = rnd_frames(256, 8, 78); T = torch.as_tensor(np.random.RandomState(3).uniform(1.8, 3.2, 256), dtype=D64, device=DEV); kl = []
    with torch.no_grad():
        for k in range(4):
            la = torch.log_softmax(teacher.stage_logits(y, T, new, k), 1); lb = torch.log_softmax(st.stage_logits(y, T, new, k), 1)
            kl.append(float((la.exp() * (la - lb)).sum(1).mean()))
    n_sites = sum(d['prev'].numel() for d in data); bound = 5 * st.n_params / (2 * n_sites)
    assert 0 <= np.mean(kl) < bound, (np.mean(kl), bound)
    return f"converged ({rec['stop']}, nit {rec['nit']}); fit NLL {rec['train_nll']:.5f} <= teacher {Jt:.5f}; KL(teacher || fit) on fresh inputs {np.mean(kl):.2e} < 5 p/(2n) = {bound:.2e}"


def test_sampling():
    # (a) step uses the same conditional as nll (teacher forcing on the sampled frame), every stage, with and without clamp
    for name in ('B2', 'B3', 'B4'):
        m = rnd_model(name); rec = []; orig = m.stage_logits
        m.stage_logits = lambda y, T, new, k: (rec.append((k, orig(y, T, new, k))), rec[-1][1])[1]
        ys = rnd_frames(4, 8, 3)[:, None]; T = torch.tensor([2., 2.2, 2.4, 2.6], dtype=D64); g = torch.Generator(device=DEV).manual_seed(4)
        yn = m.step(ys, T, g); m.stage_logits = orig
        for k, lg in rec:
            assert torch.equal(lg, m.stage_logits(ys[:, 0], T, yn, k)), (name, k)
    # (b) empirical frequencies == softmax probabilities
    out = []
    for name, k in (('B4', 0), ('B3', 0)):
        m = rnd_model(name, scale=.5); B = 4000; y = rnd_frames(1, 8, 5).expand(B, 8, 8).contiguous(); T = torch.full((B,), 2.3, dtype=D64)
        p = torch.softmax(m.stage_logits(y[:1], T[:1], None, k), 1)[0]                          # [5, h, w]
        g = torch.Generator(device=DEV).manual_seed(6); s = m.step(y[:, None], T, g)
        a, b, st = stage_origins(m.ar)[k]; v = ((s[:, a::st, b::st] * 2 + 2).round().long())
        f = torch.stack([(v == c).double().mean(0) for c in range(5)])
        z = ((f - p).abs() / torch.sqrt(p * (1 - p) / B + 1e-12)).max()
        assert z < 5.5, (name, float(z)); out.append(float(z))
    return f'step == teacher-forced conditional at every stage (B2, B3, B4); frequency vs probability max |z| {max(out):.2f} over {2 * 5 * 64} cells'


def test_determinism():
    m = rnd_model('B3', dtype=torch.float32); ys = rnd_frames(6, 8, 1, torch.float32)[:, None]; T = torch.full((6,), 2.27)
    s = lambda seed: m.step(ys, T, torch.Generator(device=DEV).manual_seed(seed))
    assert torch.equal(s(1), s(1)) and not torch.equal(s(1), s(2))
    a = eq_curve('emu', m, 16, [2.2, 2.4], 4, 10, 20, 'det'); b = eq_curve('emu', m, 16, [2.2, 2.4], 4, 10, 20, 'det'); c = eq_curve('emu', m, 16, [2.2, 2.4], 4, 10, 20, 'det2')
    assert all(np.array_equal(a[k], b[k]) for k in a) and not np.array_equal(a['m2'], c['m2'])
    q1 = quench_curve('emu', m, 16, 2.27, 6, [2, 4, 10], 'q'); q2 = quench_curve('emu', m, 16, 2.27, 6, [2, 4, 10], 'q')
    assert np.array_equal(q1['m'], q2['m'])
    return 'step / eq_curve / quench_curve reproducible from the generator; other seeds differ'


def test_interface(tmp):
    m = rnd_model('B3', dtype=torch.float32, scale=.2); B, l = 6, 8
    g1 = torch.Generator(device=DEV).manual_seed(3); g2 = torch.Generator(device=DEV).manual_seed(3); y0 = kernel_init_eq(B, l, torch.Generator(device=DEV).manual_seed(1))
    Tc = torch.full((B,), 2.3); Tf = torch.full((B, l, l), 2.3)
    r1, r2 = [], []
    kernel_run(m, y0, 15, lambda k: Tc, g1, lambda k, y: r1.append(y.clone())); kernel_run(m, y0, 15, lambda k: Tf, g2, lambda k, y: r2.append(y.clone()))
    assert all(torch.equal(a, b) for a, b in zip(r1, r2)), 'uniform field != per-chain T'
    mask = torch.zeros(l, l, dtype=torch.bool, device=DEV); mask[:, :2] = True
    g = torch.Generator(device=DEV).manual_seed(5); r3 = []
    kernel_run(m, y0, 10, lambda k: Tc, g, lambda k, y: r3.append(y.clone()), clamp=(mask, 1.))
    assert all(bool((y[:, mask] == 1).all()) for y in r3)
    # clamped sites of later colours stay invisible until their stage: logits at stage 0 equal those without clamp
    rec = []; orig = m.stage_logits
    m.stage_logits = lambda y, T, new, k: (rec.append((k, new.clone())), orig(y, T, new, k))[1]
    m.step(y0[:, None], Tc, torch.Generator(device=DEV).manual_seed(7), clamp=(mask, 1.)); m.stage_logits = orig
    ii, jj = torch.meshgrid(torch.arange(l), torch.arange(l), indexing='ij'); lab = ((ii % 2) * 2 + jj % 2).to(DEV)
    for k, nw in rec:   # clamped sites of the current / later colours are set in y but invisible; earlier ones visible
        assert bool((nw[:, mask & (lab < k)] == 1).all())
        vis = nw * (lab < k)[None]
        assert torch.equal(orig(y0, Tc, nw, k), orig(y0, Tc, vis, k)), k
        if k > 0:
            assert bool((nw[:, mask & (lab >= k)] == 1).all())   # set in y (as in Staged.step) but not read
    # frozen likelihood / selection helpers
    ent = toy_entries(3); hv = heldout_nll(m, ent[0][0], ent[0][1]); v = validation_nll(m, ent, per_chain=True)
    assert hv.shape == (24,) and np.isfinite(v[0])
    rv = rollout_val_score(m, [(ent[0][0], ent[0][1], 'eq')], dict(chains=2, burn=5, nrec=10), 1); assert np.isfinite(rv['score'])
    # frozen dxi runner: segmented == unsegmented, bitwise
    import lk_dxi
    dxi = lk_dxi.install()
    p = dict(name='t', kind='periodic', T_mid=2.27, amp=.25, period=40, n_periods=3, rec_every=2, burn=30, window_start=1)
    a = dxi.run_driven('emu', m, 16, p, 6, 30, ('lk_test', 'emu_s1', 'P40', 16), segmented=False)
    b = dxi.run_driven('emu', m, 16, p, 6, 30, ('lk_test', 'emu_s1', 'P40', 16), segmented=True, seg_max=7)
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in ('t', 'T') + dxi.REC + ('Sk', 'SkA'))
    return f'uniform field == per-chain T (15 steps, bitwise); clamp held; heldout/validation NLL {v[0]:.3f}; rollout_val {rv["score"]:.3f}; dxi.run_driven segmented == unsegmented'


def test_adapter(tmp):
    import lk_dxi
    from h2hlib import lock
    dxi = lk_dxi.install()
    cfg = json.loads((HERE / 'cfg_lk.json').read_text()); C = HERE / cfg['contract']
    m = rnd_model('B1', dtype=torch.float32); net = tmp / 'net_B1.pt'; torch.save(m.state_dict(), net)
    man = dict(type='lk', family='B1', ar=4, spec=m.spec, lam=0., candidate='x', n_params=m.n_params, net_sha256=lock.sha256(net),
               contract_id=cfg['contract_id'], contract_J2=0.0, train_sizes=[16, 24], train_on_quench=True, quench_fraction=.25)
    (tmp / 'net_B1.manifest.json').write_text(json.dumps(man))
    dcfg = dict(contract=str(C), contract_id=cfg['contract_id'], J2=0.0, kernels=dict(emu_s1=dict(type='lk', family='B1', net=str(net), sha256=lock.sha256(net))))
    dxi._KERNELS.clear(); k, sha = dxi.kernel_of(dcfg, 'emu_s1'); assert sha == lock.sha256(net) and k.hist == 1 and k.n_params == m.n_params
    y = rnd_frames(2, 8, 1, torch.float32); assert torch.equal(k.stage_logits(y, torch.full((2,), 2.3), None, 0), m.stage_logits(y, torch.full((2,), 2.3), None, 0))
    bad = 0
    for mod in (lambda c: c['kernels']['emu_s1'].update(sha256='0' * 64), lambda c: c.update(contract_id='f' * 64), lambda c: c['kernels']['emu_s1'].update(family='B3')):
        c = json.loads(json.dumps(dcfg)); mod(c); dxi._KERNELS.clear()
        try:
            dxi.kernel_of(c, 'emu_s1')
        except RuntimeError:
            bad += 1
    dxi._KERNELS.clear()
    assert bad == 3
    assert all(str(p) in map(str, dxi.LIBS) for p in lk_dxi.EXTRA_LIBS)
    # selection records are locked directly, and a changed SELECTION.json is refused
    sd = tmp / 'SELOUT'; (sd / 'sel').mkdir(parents=True); (sd / 'ref').mkdir()
    for f in ('SELECTION.json', 'GATE_TABLE.md', 'EXPANSION.json', 'sel/B1_lam0.json', 'sel/B1_lam0.gate.json', 'ref/emu_s1.gate.json'):
        (sd / f).write_text('{"x": 1}')
    c = dict(dcfg, selection_dir=str(sd), selection_sha256=lock.sha256(sd / 'SELECTION.json')); files = [Path(x).name for x in map(str, lk_dxi.selection_files(c))]
    assert sorted(files) == sorted(['SELECTION.json', 'GATE_TABLE.md', 'EXPANSION.json', 'B1_lam0.json', 'B1_lam0.gate.json', 'emu_s1.gate.json']), files
    assert dxi.lock_code is lk_dxi.lock_code
    (sd / 'SELECTION.json').write_text('{"x": 2}')
    for cc in (c, dcfg):   # changed selection; lk kernels without a selection_dir
        try:
            lk_dxi.selection_files(cc); raise AssertionError('accepted')
        except RuntimeError:
            pass
    # post-processor
    import lk_post
    num = dict(point=.25, ci95=[.1, .4]); sc = dict(P={'200': dict(seed_range=dict(emu=dict(r=[0, 1])), s={'emu_s1_64_128': 1, '64_128': 2},
               models={'emu_s1_L128': dict(r=num, family='emu', stationarity=dict(passed=True), E_m2=num, m2_ratio=num), 'emu_s2_L128': dict(r=num, family='emu', stationarity=dict(passed=False), E_m2=num, m2_ratio=num)},
               baselines={'128': dict(fss_t=dict(paired={'emu_s1_L128': dict(dE_m2=num), 'emu_s2_L128': dict(dE_m2=num)}))})})
    pc = dict(role_map=dict(emu_s1='B3', emu_s2='B4'), kernels=dict(emu_s1=dict(candidate='B3_lam0', gate_passed=True, best_attempted=False), emu_s2=dict(candidate='B4_lam0', gate_passed=False, best_attempted=True)))
    o = lk_post.convert(json.loads(json.dumps(sc)), pc); r = o['P']['200']
    assert set(r['models']) == {'B3_L128', 'B4_L128'} and 'seed_range' not in r and set(r['s']) == {'B3_64_128', '64_128'} and set(r['baselines']['128']['fss_t']['paired']) == {'B3_L128', 'B4_L128'}
    assert r['models']['B3_L128']['family'] == 'B3' and r['models']['B3_L128']['role'] == 'emu_s1' and r['models']['B4_L128']['r'] == num and 'best attempted' in lk_post.table(o) and 'emu_s' not in lk_post.table(o)
    return 'net + manifest loaded through dxi.kernel_of; wrong sha / contract id / family refused; lklib files in the lock list; selection records locked, changed SELECTION refused; lk_post renames roles, drops seed_range'


def _grec(V, comp=None, sizes=('L16', 'L24')):
    """Synthetic gate record: comp = {(size, component): passed} overrides (default all pass)."""
    comp = comp or {}; ch = {}
    for L in sizes:
        p = {c: comp.get((L, c), True) for c in ('E_U4', 'E_m2', 'E_q', 'E_tau')}
        ch[L] = dict(values={c: .01 for c in p}, thresholds={c: .02 for c in p}, passed=p, all=all(p.values()))
    return dict(V_eq=V, checks=ch, passed=all(c['all'] for c in ch.values()))


def test_choose():
    import lk
    R = lambda n, lam, V, p, c=True: dict(name=n, lam=lam, V_eq=V, passed=p, converged=c)
    assert lk.choose([R('a', 0, .5, False), R('b', 1e-5, .3, False)])[0]['name'] == 'b' and lk.choose([R('a', 0, .5, False), R('b', 1e-5, .3, False)])[1] is False
    assert lk.choose([R('a', 0, .5, True), R('b', 1e-5, .3, False)]) == (R('a', 0, .5, True), True)                      # passing beats lower V_eq
    assert lk.choose([R('a', 0, .3, True), R('b', 1e-5, .3, True)])[0]['name'] == 'b'                                       # tie -> larger lam
    assert lk.choose([R('a', 0, .1, True, False), R('b', 1e-5, .3, False)])[0]['name'] == 'b'                               # unconverged never chosen
    assert lk.choose([R('a', 0, .1, True, False)]) == (None, False)
    assert lk.choose([R('a', 0, float('nan'), False), R('b', 1e-5, 9., False)])[0]['name'] == 'b'
    # reference rule
    refs = dict(e1=_grec(.01), e2=_grec(.01, {('L24', 'E_tau'): False})); act = lk.active_components(refs)
    assert act['L24']['E_tau'] is False and act['L16']['E_tau'] is True and all(act['L24'][c] for c in ('E_U4', 'E_m2', 'E_q'))
    assert lk.passed_active(_grec(.2, {('L24', 'E_tau'): False}), act) and not lk.passed_active(_grec(.2, {('L16', 'E_tau'): False}), act)
    assert not lk.passed_active(_grec(.2, {('L24', 'E_tau'): False}), None) and not lk.passed_active(_grec(float('nan')), act)
    assert lk.expansion_of(dict(lam=[0, 1e-6, 1e-4], expand_factor=10), [R('a', 1e-4, .1, True), R('b', 0, .2, True)]) == [1e-3]
    assert lk.expansion_of(dict(lam=[0, 1e-6, 1e-4]), [R('a', 1e-4, .3, True), R('b', 0, .2, True)]) == []
    g, se = lk.nll_gap([1., 2., 3.], [3], [[.5, 1.5, 2.5]]); assert abs(g - .5) < 1e-12 and se == 0 and lk.nll_gap([], [], [[1.]]) == (None, None)
    return 'choose / active_components / passed_active / expansion_of / nll_gap behave as PLAN section 6 states'


def test_select(tmp):
    import lk
    from h2hlib import lock
    out = tmp / 'SELTEST'; (out / 'sel').mkdir(parents=True)
    for n in ('x.pt', 'y.pt'):
        (tmp / n).write_bytes(n.encode())
    cfg = dict(families=dict(BX=dict(type='lk'), BY=dict(type='lk')), lam=[0.0, 1e-6, 1e-4], expand_factor=10, refs=dict(emu_s1=str(tmp / 'x.pt'), emu_s2=str(tmp / 'y.pt')), primary=dict(ar4=['BX', 'BY']),
               optimizer=dict(max_total_iter=30))

    def put(fam, lam, V, conv=True, comp=None, nit=None):
        """Production states (internal audit r3 M1): a converged fit has a gate record; an unconverged fit has NONE
        (cand stops before the gate); nit defaults to the budget for an unconverged fit (-> 'excluded')."""
        nit = nit if nit is not None else (10 if conv else 30)
        n = lk.cand_name(fam, lam); (out / 'sel' / f'{n}.pt').write_bytes(f'{n}'.encode()); sha = lock.sha256(out / 'sel' / f'{n}.pt')
        (out / 'sel' / f'{n}.json').write_text(json.dumps(dict(name=n, family=fam, type='lk', ar=4, spec=[['c', 1]], lam=lam, n_params=4, train_nll=.9, val_nll=.91 + V / 10, val_nll_per_chain=[.9, .92 + V / 5], val_nll_chain_counts=[1, 1],
                                                                 nit=nit, nfev=12, converged=conv, stop='window', net_sha256=sha, contract_id='c', train_sizes=[16, 24], train_on_quench=True, quench_fraction=.25)))
        g = out / 'sel' / f'{n}.gate.json'
        if conv:
            g.write_text(json.dumps(dict(_grec(V, comp), net_sha256=sha)))
        elif g.exists():
            g.unlink()
    for lam, V in ((0.0, .30), (1e-6, .25), (1e-4, .20)):
        put('BX', lam, V)
    for lam, V in ((0.0, .30), (1e-6, .10), (1e-4, .35)):
        put('BY', lam, V, comp={('L24', 'E_q'): False} if lam == 1e-6 else None)
    assert lk.cmd_select(cfg, out) == 2                                                    # reference gates missing
    (out / 'ref').mkdir()
    for n in cfg['refs']:
        (out / 'ref' / f'{n}.gate.json').write_text(json.dumps(dict(_grec(.015, {('L16', 'E_tau'): False} if n == 'emu_s2' else None), val_nll=.9, val_nll_per_chain=[.89, .91], val_nll_chain_counts=[1, 1],
                                                                  n_params=46000, net_sha256=lock.sha256(cfg['refs'][n]))))
    assert lk.cmd_select(cfg, out) == 3 and json.loads((out / 'EXPANSION.json').read_text()) == {'BX': [1e-3]}          # BX wins at the largest lam -> one expansion
    jl = _capture(lambda: lk.cmd_jobs(cfg, out)); assert [l.split()[1:] for l in jl if l.startswith('cand BX')][-1] == ['BX', '0.001', 'todo'] and jl[-1] == f'end {len(jl) - 1}' and jl[0] == 'ref emu_s1 - done'
    assert lk.cmd_select(cfg, out) == 2                                                    # expansion candidate missing
    put('BX', 1e-3, .15); assert lk.cmd_select(cfg, out) == 0
    sel = json.loads((out / 'SELECTION.json').read_text())
    assert sel['families']['BX']['chosen']['name'] == 'BX_lam0.001' and 'BX' not in sel['expansion_needed']              # no second expansion although it wins at the edge again
    assert sel['families']['BY']['chosen']['name'] == 'BY_lam0', sel['families']['BY']['chosen']['name']                  # lam 1e-6 has the lowest V_eq but fails an ACTIVE component
    assert sel['active_components']['L16']['E_tau'] is False and sel['primary']['ar4']['chosen'] == 'BX_lam0.001'
    assert abs(sel['families']['BX']['chosen']['val_nll_gap'] - (.91 + .015 - .9)) < 1e-12 and (out / 'GATE_TABLE.md').read_text().count('| B') == 7
    man = json.loads((out / 'nets' / 'net_BX.manifest.json').read_text()); assert man['net_sha256'] == lock.sha256(out / 'nets' / 'net_BX.pt') == lock.sha256(out / 'sel' / 'BX_lam0.001.pt') and man['fit_sha256'] == lock.sha256(out / 'sel' / 'BX_lam0.001.json')
    # a component failed by a reference is not a pass criterion: BY lam 1e-6 failing only (L16, E_tau) passes and wins
    put('BY', 1e-6, .05, comp={('L16', 'E_tau'): False}); assert lk.cmd_select(cfg, out) == 0 and json.loads((out / 'SELECTION.json').read_text())['families']['BY']['chosen']['name'] == 'BY_lam1e-06'
    # unconverged: excluded; family without any converged fit -> exit 4
    put('BY', 1e-6, .01, conv=False); assert lk.cmd_select(cfg, out) == 0
    sel = json.loads((out / 'SELECTION.json').read_text()); assert sel['families']['BY']['chosen']['name'] == 'BY_lam0' and sel['unconverged'] == ['BY_lam1e-06'] and lk.cand_status(out, 'BY', 1e-6, 30) == 'excluded'
    ex = [r for r in sel['families']['BY']['table'] if r['name'] == 'BY_lam1e-06'][0]; assert ex['status'] == 'excluded (unconverged)' and ex['gate_sha256'] is None and 'excluded (unconverged)' in (out / 'GATE_TABLE.md').read_text()
    # unconverged with budget left (the state after one production attempt): missing, select waits; worker continues it
    put('BY', 1e-6, .01, conv=False, nit=12); assert lk.cand_status(out, 'BY', 1e-6, 30) == 'unconverged' and lk.cmd_select(cfg, out) == 2
    put('BY', 1e-6, .01, conv=False)
    for lam in (0.0, 1e-4):
        put('BY', lam, .2, conv=False)
    assert lk.cmd_select(cfg, out) == 4
    # gate computed for another net -> not accepted
    put('BY', 1e-4, .2); g = json.loads((out / 'sel' / 'BY_lam0.0001.gate.json').read_text()); g['net_sha256'] = '0' * 64; (out / 'sel' / 'BY_lam0.0001.gate.json').write_text(json.dumps(g))
    assert lk.cmd_select(cfg, out) == 2 and lk.cand_status(out, 'BY', 1e-4) == 'fitted'
    return 'exit 2 without references / with missing or mismatched records; exit 3 once with lam x 10; active-component rule; unconverged without a gate record: excluded row at the iteration budget, missing before it; exit 4 when no converged fit'


def _capture(fn):
    import contextlib
    import io
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        fn()
    return b.getvalue().splitlines()


class _FakeTauKernel:
    """Deterministic 'kernel' for gate tests: every chain keeps a frozen configuration (m^2 constant -> tau_int open)."""
    hist = 1

    def step(s, ys, T, g, clamp=None):
        return ys[:, 0]


def test_floors():
    assert abs(G.corr(1., 100, 100) - 1 / math.sqrt(2)) < 1e-12 and abs(G.corr(1., 50, 100) - math.sqrt((1 / 50 + 1 / 100) / (4 / 100))) < 1e-12
    assert abs(G.corr(.5, 48, 96) - math.sqrt((.5 / 48 + 1 / 96) / (4 / 96))) < 1e-12
    rs = np.random.RandomState(0); nT, C, nf, l = 3, 40, 400, 4; T = np.repeat([2.0, 2.3, 2.6], C)
    one = torch.as_tensor(rs.randint(0, 5, (nf, 1, l, l)), dtype=torch.int8)
    f0 = G.eq_floor(one.expand(nf, nT * C, l, l).contiguous(), T, 10, 1, 48, 1.)                       # identical chains
    assert f0['E_U4_half'] == 0 and f0['E_m2_half'] == 0 and f0['B_val_per_T'] == C
    fr = torch.as_tensor(rs.randint(0, 5, (nf, nT * C, l, l)), dtype=torch.int8); f1 = G.eq_floor(fr, T, 40, 1, 48, 1.)
    # iid sites: m2 per chain has relative SD ~ sqrt(2 / nf); half-split relative difference ~ sqrt(2 / nf) * sqrt(2 / (C / 2)) * E|z|
    exp = math.sqrt(2 / nf) * math.sqrt(4 / C) * math.sqrt(2 / math.pi)
    assert .5 * exp < f1['E_m2_half'] < 2 * exp, (f1['E_m2_half'], exp)
    assert abs(f1['E_m2'] - f1['E_m2_half'] * G.corr(1., 48, C)) < 1e-12
    # stratification: a temperature-dependent offset must not enter the floor
    fr2 = fr.clone(); fr2[:, :C] = 4; f2 = G.eq_floor(fr2, T, 10, 1, 48, 1.); assert np.isfinite(f2['E_m2_half']) and f2['E_m2_half'] < 2 * exp
    # E_tau: validation chains with a closed tau, frozen rollout -> unclosed rollout tau -> component fails (S1)
    nf, C, l = 600, 12, 4; x = np.zeros((nf, 2 * C)); x[0] = rs.randn(2 * C)
    for i in range(1, nf):
        x[i] = .8 * x[i - 1] + rs.randn(2 * C)
    lvl = np.clip(np.round(2 + x / 2), 0, 4).astype(np.int8); frv = torch.as_tensor(lvl)[:, :, None, None].expand(nf, 2 * C, l, l).contiguous(); Tv = np.repeat([2.25, 2.27], C)
    cfgg = dict(G.DEFAULT, tau_chains=6, tau_burn=3, n_halfsplit=5)
    tg = G.tau_gate(_FakeTauKernel(), frv, Tv, [2.25, 2.27, 2.9], 2 * l, cfgg, 1)
    assert tg['n_T'] == 2 and tg['n_val_closed'] == 2 and tg['n_roll_unclosed_at_closed_val'] >= 1 and all(r['closed_val'] for r in tg['rows'])
    va = [(frv, torch.as_tensor(Tv, dtype=torch.float32), 'eq')]
    g = G.run_gate(_FakeTauKernel(), va, [2.25, 2.27], 2.27, [2, 4], dict(chains=3, burn=2, nrec=6), 1, gcfg=dict(tau_chains=6, tau_burn=3, n_halfsplit=5))
    assert g['checks'][f'L{2 * l}']['passed']['E_tau'] is False and g['passed'] is False and g['checks'][f'L{2 * l}']['thresholds']['E_q'] is None
    return f"corr formula; identical chains -> floor 0; iid chains -> E_m2 half-split {f1['E_m2_half']:.4f} (expected scale {exp:.4f}); unclosed rollout tau at closed validation tau fails E_tau"


class _ClockKernel:
    """step number n (0 = first call) returns the uniform field v_n = 1 (n even) or 0.5 (n odd)."""
    hist = 1

    def __init__(s):
        s.n = 0

    def step(s, ys, T, g, clamp=None):
        v = 1. if s.n % 2 == 0 else .5; s.n += 1
        return torch.full_like(ys[:, 0], v)


def test_quench_index():
    L, B, nfr = 8, 6, 12; t = [2, 4, 6, 10, 16]
    assert TAU == 2
    fr = torch.zeros(nfr, B, L // 2, L // 2, dtype=torch.int8)        # frame k = state at time TAU k; k >= 1 = after block k - 1 = v_{k-1}
    for k in range(1, nfr):
        fr[k] = 4 if (k - 1) % 2 == 0 else 3
    ok = G.quench_gate(_ClockKernel(), fr, L, 2.27, t, 4, 3, 1, 'tq')
    assert ok['E_q'] == 0 and ok['t'] == t, ok['E_q']
    bad = G.quench_gate(_ClockKernel(), torch.roll(fr, -1, 0), L, 2.27, t, 4, 3, 1, 'tq')
    assert abs(bad['E_q'] - math.log(4)) < 1e-6, bad['E_q']
    try:
        G.quench_gate(_ClockKernel(), fr, L, 2.27, [2, 2 * nfr], 4, 3, 1, 'tq'); raise AssertionError('time beyond the contract accepted')
    except ValueError:
        pass
    # the contract's own time axis: frame k is at t_sweeps[k] = TAU k
    from h2hlib.contract import run_quench
    q = run_quench(8, 2.27, 4, 5, 0.); assert q['t_sweeps'] == [0, 2, 4, 6, 8, 10] and q['frames'].shape[0] == 6
    return 'frame index t / TAU matches the rollout record at time t (E_q = 0 aligned, log 4 when shifted by one frame); out-of-range time refused'


class _Probe(torch.nn.Module):
    """Records which (coarse side, chains) entry and which target frame train_kernel feeds to nll."""
    hist = 1

    def __init__(s):
        super().__init__(); s.p = torch.nn.Parameter(torch.zeros(1)); s.seen = []

    def nll(s, ys, T, tgt):
        s.seen.append((ys.shape[-1], ys.shape[0], int(tgt[0, 0, 0]))); return (s.p * 0).sum()


def test_weights():
    nf = 30; mk = lambda B, l, kind: (torch.arange(nf, dtype=torch.int8)[:, None, None, None].expand(nf, B, l, l).contiguous(), torch.full((B,), 2.3), kind)   # frame value = frame index
    ent = [mk(3, 4, 'eq'), mk(2, 6, 'eq'), mk(5, 4, 'quench'), mk(4, 6, 'quench')]; qf = .25; iters = 20000
    pr = _Probe().to(DEV); train_kernel(pr, ent, iters, 1, quench_fraction=qf)
    key = [(e[0].shape[-1], e[0].shape[1]) for e in ent]; cnt = np.array([sum(1 for s in pr.seen if s[:2] == k) for k in key]) / iters
    data = fit_data(ent, 8, 1, DEV); w = np.array(weights_of(data, qf))
    assert abs(w.sum() - 1) < 1e-12 and np.allclose(w, [.375, .375, .125, .125])
    se = np.sqrt(w * (1 - w) / iters); assert np.all(np.abs(cnt - w) < 5 * se), (cnt, w)
    assert np.allclose(weights_of(data[:2], qf), [.5, .5])                                               # no quench entries -> eq only
    for d in data:   # frame subsample: sorted, unique, inside train_kernel's target range [first_target = 2, nf)
        assert d['idx'].min() >= 2 and d['idx'].max() < nf and len(set(d['idx'])) == len(d['idx']) == 8 and torch.equal(d['tgt'][:, 0, 0, 0].cpu(), ent[0][0][d['idx'], 0, 0, 0])
        assert torch.equal(d['prev'][:, 0, 0, 0].cpu(), ent[0][0][d['idx'] - 1, 0, 0, 0])
    assert data[0]['idx_sha256'] != data[1]['idx_sha256'] and fit_data(ent, 8, 1, DEV)[0]['idx_sha256'] == data[0]['idx_sha256']
    assert {s[2] for s in pr.seen} == set(range(2, nf))                                                  # train_kernel's targets: every index in [2, nf), nothing below 2
    # standardised ridge
    m = rnd_model('B2', scale=.2); d2 = fit_data(toy_entries(4), 5, 1, DEV); pm = penalty_mask(m); sc = param_scales(m, d2, qf, 1e9)
    i0 = 0; n_int = 0
    for k, W in enumerate(m.W):
        nF, D, _ = W.shape; blk = pm[i0:i0 + W.numel()].reshape(nF, D, 2); msk = getattr(m, f'mask{k}').cpu().numpy()
        for i, (f, deg, _) in enumerate(m.stage_feats[k]):
            if f == '1':
                assert np.all(blk[i, 0] == 0) and np.all(blk[i, 1:deg + 1] == 1); n_int += 2
            else:
                assert np.all(blk[i, :deg + 1] == 1)
            assert np.all(blk[i, deg + 1:] == 0)
        s1 = sc[i0:i0 + W.numel()].reshape(nF, D, 2); j = [f for f, _, _ in m.stage_feats[k]].index('1')
        assert abs(s1[j, 0, 0] - 1) < 1e-9, s1[j, 0, 0]                                                    # RMS of the constant regressor is 1
        i0 += W.numel()
    assert n_int == 8 and np.all(sc > 0) and sc.min() < .5
    pk = ParamKernel(4).to(DEV); assert penalty_mask(pk).sum() == 22 - 2 and np.all(param_scales(pk, d2, qf) == 1)
    lam = 1e-2; th = get_vec(m); a = objective(m, d2, lam, qf, 1e9, sc, pm); b = objective(m, d2, 0., qf, 1e9)
    assert abs(a[0] - (b[0] + lam * np.sum(pm * (sc * th) ** 2))) < 1e-12 and np.allclose(a[1], b[1] + 2 * lam * pm * sc ** 2 * th, atol=1e-12)
    return f'entry frequencies of train_kernel over {iters} iterations match weights_of within 5 SE {np.round(cnt, 4).tolist()}; frame subsample in range; intercepts unpenalised; constant-regressor scale 1; ridge value and gradient exact'


def test_converge():
    assert window_ok([1.] * 101, 100, 1e-6) and not window_ok([1.] * 100, 100, 1e-6) and not window_ok(list(np.linspace(1, 0, 101)), 100, 1e-6)
    ent = toy_entries(6, sizes=((8, 12, 6),), qsize=(8, 8, 6)); data = fit_data(ent, 4, 1, DEV)
    m = LocalKernel(LADDER['B1']['spec'], 4, 'B1', dtype=D64).to(DEV)
    r1 = fit(m, data, 1e-4, .25, dict(maxiter=6), 1e9); assert not r1['converged'] and r1['stop'] == 'maxiter' and r1['nit'] == 6
    x1 = get_vec(m); r2 = fit(m, data, 1e-4, .25, dict(maxiter=4000), 1e9, warm=dict(x=x1, nit=r1['nit'], nfev=r1['nfev']))
    assert r2['converged'] and r2['warm_start'] and r2['nit'] > 6 and r2['J'] < r1['J'], (r2['stop'], r2['nit'])
    m2 = LocalKernel(LADDER['B1']['spec'], 4, 'B1', dtype=D64).to(DEV); r3 = fit(m2, data, 1e-4, .25, dict(maxiter=4000), 1e9)
    assert r3['converged'] and abs(r3['J'] - r2['J']) < 1e-4, (r3['J'], r2['J'])                           # convex: cold and continued fits agree
    r4 = fit(LocalKernel(LADDER['B1']['spec'], 4, 'B1', dtype=D64).to(DEV), data, 1e-4, .25, dict(maxiter=4000, window=5, tol_window=1e9), 1e9)
    assert r4['converged'] and r4['stop'] == 'window' and r4['nit'] == 6
    return f"maxiter -> converged False; continued fit converges ({r2['stop']}, nit {r2['nit']}) to the cold-start optimum (|dJ| {abs(r3['J'] - r2['J']):.1e}); window rule stops as specified"


# ------------------------------------------------------------------------------------------ Audit r1 regression tests

def _span_resid(lo, hi, y, T, new, k):
    """Worst relative least-squares residual of a regressor of model `lo` in the column space of `hi` (stage k)."""
    A = lo.regressors(y, T, new, k); Bm = hi.regressors(y, T, new, k); worst = (0., None)
    for p in (0, 1):
        X, nx = A[p]; Y, _ = Bm[p]; X, Y = X.cpu(), Y.cpu()        # lstsq driver gelsd (rank-revealing) is CPU-only
        if X.shape[1] == 0:
            continue
        assert Y.shape[0] > 2 * Y.shape[1], 'too few rows for a meaningful span test'
        c = torch.linalg.lstsq(Y, X, driver='gelsd').solution; r = (X - Y @ c).norm(dim=0) / X.norm(dim=0); j = int(r.argmax())
        if float(r[j]) > worst[0]:
            worst = (float(r[j]), nx[j])
    return worst


def test_nested():
    from lklib.specs import NESTED, B3, OFFSET_DEG
    g = torch.Generator().manual_seed(0); B, l = 270, 8
    y = ((torch.randint(0, 5, (B, l, l), generator=g) - 2) / 2).to(DEV, D64); new = ((torch.randint(0, 5, (B, l, l), generator=g) - 2) / 2).to(DEV, D64)
    T = torch.as_tensor(np.repeat(np.linspace(1.7, 3.3, 9), B // 9), dtype=D64, device=DEV)
    mk = lambda n: LocalKernel(LADDER[n]['spec'], LADDER[n]['ar'], n, dtype=D64).to(DEV); M = {n: mk(n) for n in LADDER}; worst = 0.
    assert set(NESTED) == {('B1', 'B2'), ('B2', 'B3'), ('B3', 'B3p'), ('B4', 'B4c'), ('B4c', 'B3')} and OFFSET_DEG >= 2
    for lo, hi in NESTED:
        if M[lo].ar != M[hi].ar:
            continue
        for k in range(4):
            r, f = _span_resid(M[lo], M[hi], y, T, new, k); worst = max(worst, r)
            assert r < 1e-9, (lo, hi, k, r, f)
    # full column rank of every rung's design (internal audit r3 m1: B3p had exactly dependent columns), per stage and parity
    ranks = {}
    for n, mm in M.items():
        for k in range(len(mm.W)):
            for p_, (X, nx) in mm.regressors(y, T, new, k).items():
                if X.shape[1]:
                    sv = torch.linalg.svdvals(X.cpu()); rk = int((sv > sv[0] * 1e-10).sum())
                    assert rk == X.shape[1], (n, k, p_, rk, X.shape[1]); ranks[n] = ranks.get(n, 0) + rk
    from lklib.specs import B3P_DROPPED
    assert not any(f in B3P_DROPPED for f, _ in LADDER['B3p']['spec'])
    # the r2 specification (offsets linear in t) is NOT nested: the test must detect it (Audit counterexample t^2 m4)
    old = LocalKernel([(f, 1 if f[0] in 'ov' and f[1] == '[' else d) for f, d in B3], 4, 'B3_r2', dtype=D64).to(DEV)
    r, f = _span_resid(M['B2'], old, y, T, new, 0); assert r > .3 and f[1] == 2, (r, f)
    cx = torch.zeros(3, l, l, dtype=D64, device=DEV); cx[:, 2, 0] = torch.tensor([1., -1., 1.], dtype=D64); Tc = torch.tensor([1.8, 2.3, 3.2], dtype=D64, device=DEV)
    X = M['B2'].regressors(cx, Tc, cx, 0)[1]; j = X[1].index(('m4', 2)); xo = X[0][:, j:j + 1].cpu(); Yof = lambda mm: mm.regressors(cx, Tc, cx, 0)[1][0].cpu()
    fit_of = lambda mm: float((xo - Yof(mm) @ torch.linalg.lstsq(Yof(mm), xo, driver='gelsd').solution).norm() / xo.norm())
    assert fit_of(old) > .1 and fit_of(M['B3']) < 1e-9 and fit_of(M['B3p']) < 1e-9, (fit_of(old), fit_of(M['B3']), fit_of(M['B3p']))
    # B4 c B4c exactly: the per-colour model with equal coefficients IS B4
    b4 = rnd_model('B4', seed=3); b4c = mk('B4c')
    with torch.no_grad():
        for k in range(4):
            b4c.W[k].copy_(b4.W[0])
    ys = rnd_frames(5, 8, 11)[:, None]; Tt = torch.tensor([1.9, 2.2, 2.3, 2.6, 3.1], dtype=D64, device=DEV); tg = (rnd_frames(5, 8, 12) * 2 + 2).long()
    assert (b4.full_logits(ys, Tt, tg) - b4c.full_logits(ys, Tt, tg)).abs().max() < 1e-12 and [f for f, _, _ in b4c.stage_feats[3]] == [f for f, _, _ in b4.stage_feats[0]]
    # control arm: per-colour coefficients (4 different blocks), no new-frame feature at any stage -> factorized output
    c = rnd_model('B4c', seed=4); assert len(c.W) == 4 and c.n_params == 4 * b4.n_params and not any(a in f for fs in c.stage_feats for f, _, _ in fs for a in ('vb', 'vq', 'v['))
    for k in range(4):
        assert torch.equal(c.stage_logits(ys[:, 0], Tt, None, k), c.stage_logits(ys[:, 0], Tt, rnd_frames(5, 8, 13), k))
    assert not torch.equal(c.W[0], c.W[1])
    b3 = rnd_model('B3', seed=5); assert any(not torch.equal(b3.stage_logits(ys[:, 0], Tt, rnd_frames(5, 8, 14), k), b3.stage_logits(ys[:, 0], Tt, rnd_frames(5, 8, 15), k)) for k in (1, 2, 3))
    return (f'all rungs full column rank per stage and parity; B1 c B2 c B3 c B3p and B4c c B3 at every stage and parity (worst relative residual {worst:.1e}); r2 offsets-linear spec detected as not nested (residual {r:.2f} on {f}); '
            f'Audit counterexample: t^2 m4 residual {fit_of(old):.3f} (r2 spec) -> {fit_of(M["B3"]):.1e} (B3), {fit_of(M["B3p"]):.1e} (B3p); B4 = B4c with shared coefficients; B4c never reads the new frame')


def _fixture(tmp, name, fams=('BX', 'BY'), lams=(0.0, 1e-6)):
    """Synthetic selection directory: cfg, helpers that write VALID records (as a finished job would)."""
    import lk
    from h2hlib import lock
    out = tmp / name; (out / 'sel').mkdir(parents=True); (out / 'ref').mkdir()
    for n in ('rx.pt', 'ry.pt'):
        (out / n).write_bytes(n.encode())
    cfg = dict(families={f: dict(type='lk') for f in fams}, lam=list(lams), expand_factor=10, refs=dict(emu_s1=str(out / 'rx.pt'), emu_s2=str(out / 'ry.pt')), primary=dict(ar4=list(fams)),
               optimizer=dict(max_total_iter=30))
    (out / 'cfg.json').write_text(json.dumps(cfg))

    def put_fit(fam, lam, conv=True, nit=10):
        n = lk.cand_name(fam, lam); (out / 'sel' / f'{n}.pt').write_bytes(f'{n}{conv}{nit}'.encode()); sha = lock.sha256(out / 'sel' / f'{n}.pt')
        (out / 'sel' / f'{n}.json').write_text(json.dumps(dict(name=n, family=fam, type='lk', ar=4, spec=[['c', 1]], lam=lam, n_params=4, train_nll=.9, val_nll=.95, val_nll_per_chain=[.9, 1.], val_nll_chain_counts=[1, 1],
                                                                 nit=nit, nfev=12, converged=conv, stop='window', net_sha256=sha, contract_id='c', train_sizes=[16, 24], train_on_quench=True, quench_fraction=.25)))
        return sha

    def put_gate(fam, lam):
        n = lk.cand_name(fam, lam); (out / 'sel' / f'{n}.gate.json').write_text(json.dumps(dict(_grec(.2), net_sha256=lock.sha256(out / 'sel' / f'{n}.pt'))))

    def put_ref(n):
        (out / 'ref' / f'{n}.gate.json').write_text(json.dumps(dict(_grec(.015), val_nll=.9, val_nll_per_chain=[.89, .91], val_nll_chain_counts=[1, 1], n_params=46000, net_sha256=lock.sha256(cfg['refs'][n]))))
    return out, cfg, put_fit, put_gate, put_ref


def test_records(tmp):
    import lk
    from lklib import aio
    out, cfg, put_fit, put_gate, put_ref = _fixture(tmp, 'REC')
    # atomic write: a write that fails leaves the previous complete record and no temporary file
    f = out / 'a.json'; aio.put_json(f, dict(x=1))
    try:
        aio.put_json(f, dict(x=object())); raise AssertionError('unserialisable object accepted')
    except TypeError:
        pass
    assert json.loads(f.read_text()) == dict(x=1) and [p.name for p in out.iterdir() if '.tmp.' in p.name] == []
    aio.put_json(f, dict(x=2)); assert aio.read_json(f) == (dict(x=2), None) and aio.read_json(out / 'none.json') == (None, 'missing') and aio.read_json(f, need=('y',))[0] is None
    src = (HERE / 'lk.py').read_text(); assert '.write_text(json.dumps(' not in src and 'torch.save(' not in src, 'non-atomic record write in lk.py'
    # states
    assert lk.ref_status(cfg, out, 'emu_s1') == 'todo'; put_ref('emu_s1'); put_ref('emu_s2'); assert lk.ref_status(cfg, out, 'emu_s1') == 'done'
    (out / 'ref' / 'emu_s2.gate.json').write_text('{"V_eq": 0.01, "che'); assert lk.ref_status(cfg, out, 'emu_s2') == 'corrupt' and lk.refs_missing(cfg, out) == ['emu_s2']
    (out / 'ref' / 'emu_s2.gate.json').write_text('{}'); assert lk.ref_status(cfg, out, 'emu_s2') == 'corrupt'                  # exists but is not a record
    put_ref('emu_s2'); (out / 'ry.pt').write_bytes(b'other net'); assert lk.ref_status(cfg, out, 'emu_s2') == 'corrupt'       # gate of another net file
    (out / 'ry.pt').write_bytes(b'ry.pt'); assert lk.refs_missing(cfg, out) == []
    assert lk.cand_status(out, 'BX', 0.0) == 'todo'; put_fit('BX', 0.0); assert lk.cand_status(out, 'BX', 0.0) == 'fitted'; put_gate('BX', 0.0); assert lk.cand_status(out, 'BX', 0.0) == 'done'
    good = (out / 'sel' / 'BX_lam0.json').read_text()
    (out / 'sel' / 'BX_lam0.json').write_text(good[:len(good) // 2]); assert lk.cand_status(out, 'BX', 0.0) == 'corrupt' and lk.fit_status(out, 'BX', 0.0) == 'corrupt'   # truncated (the Audit case)
    (out / 'sel' / 'BX_lam0.json').write_text(good); (out / 'sel' / 'BX_lam0.pt').write_bytes(b'newer net'); assert lk.cand_status(out, 'BX', 0.0) == 'corrupt'           # interrupted between net and record
    put_fit('BX', 0.0); assert lk.cand_status(out, 'BX', 0.0) == 'done'
    (out / 'sel' / 'BX_lam0.gate.json').write_text('{"V_eq"'); assert lk.cand_status(out, 'BX', 0.0) == 'corrupt'
    put_gate('BX', 0.0); put_fit('BX', 1e-6, conv=False); assert lk.cand_status(out, 'BX', 1e-6) == 'unconverged'
    # the job list is complete (every expected job, damaged ones as 'corrupt') ...
    (out / 'sel' / 'BX_lam0.json').write_text(good[:20]); J = lk.job_list(cfg, out)
    assert [j['id'] for j in J] == ['ref_emu_s1', 'ref_emu_s2', 'cand_BX_lam0', 'cand_BX_lam1e-06', 'cand_BY_lam0', 'cand_BY_lam1e-06'] and [j['status'] for j in J] == ['done', 'done', 'corrupt', 'unconverged', 'todo', 'todo']
    lines = _capture(lambda: lk.cmd_jobs(cfg, out)); assert len(lines) == 7 and lines[-1] == 'end 6' and lines[2] == 'cand BX 0 corrupt'
    assert lk.cmd_select(cfg, out) == 2                                              # select refuses damaged records too
    # ... or an error: never a partial list
    (out / 'EXPANSION.json').write_text('{"BX": [0.0'); printed = []
    try:
        printed = _capture(lambda: lk.cmd_jobs(cfg, out)); raise AssertionError('job list built from an unreadable EXPANSION.json')
    except RuntimeError as e:
        assert 'EXPANSION.json' in str(e) and printed == []
    return "failed write keeps the old record; truncated / mismatching fit, gate, reference records -> 'corrupt'; job list complete ('end 6') or RuntimeError with nothing printed"


class _FakeChild:
    def __init__(s, rc=0, forever=False):
        s.rc = rc; s.forever = forever; s.terminated = False

    def poll(s):
        return None if (s.forever and not s.terminated) else s.rc

    def terminate(s):
        s.terminated = True; s.rc = -15

    def wait(s):
        return s.rc


def _wlog(out):
    return '\n'.join(p.read_text() for p in sorted((out / 'logs').glob('worker_*.log')))


def test_worker(tmp):
    import lk
    import lk_worker
    from lklib import claims
    opts = dict(wait_s=0, poll_s=0, hb_s=0, stale_s=900, maxtry=3, max_list_fail=3); nosleep = lambda s: None
    # (a) Audit F03 scenario: references done, FIRST candidate record truncated, nothing else run
    out, cfg, put_fit, put_gate, put_ref = _fixture(tmp, 'WA'); put_ref('emu_s1'); put_ref('emu_s2'); put_fit('BX', 0.0); put_gate('BX', 0.0)
    good = (out / 'sel' / 'BX_lam0.json').read_text(); (out / 'sel' / 'BX_lam0.json').write_text(good[:25]); ran = []

    def ok(job, claim):
        assert claims.owned(claim) and lk.refs_missing(cfg, out) == [] or job['kind'] == 'ref'
        ran.append((job['id'], job['status']))
        if job['kind'] == 'ref':
            put_ref(job['a'])
        else:
            put_fit(job['a'], job['lam']); put_gate(job['a'], job['lam'])
        return _FakeChild(0)
    rc = lk_worker.run(out / 'cfg.json', out, gpu='t', test=True, launch=ok, opts=opts, sleep=nosleep)
    assert rc == 0 and ran == [('cand_BX_lam0', 'corrupt'), ('cand_BX_lam1e-06', 'todo'), ('cand_BY_lam0', 'todo'), ('cand_BY_lam1e-06', 'todo')], (rc, ran)
    assert all(j['status'] == 'done' for j in lk.job_list(cfg, out)) and claims.live(out / 'claims') == [] and not list((out / 'fail').iterdir())
    # (b) the job list cannot be built: exit 3, never 0, nothing run
    out, cfg, put_fit, put_gate, put_ref = _fixture(tmp, 'WB'); put_ref('emu_s1'); put_ref('emu_s2'); (out / 'EXPANSION.json').write_text('{"BX": [0.0'); ran = []
    rc = lk_worker.run(out / 'cfg.json', out, gpu='t', test=True, launch=lambda j, c: ran.append(j) or _FakeChild(0), opts=opts, sleep=nosleep)
    assert rc == 3 and ran == [] and 'job listing failed (3/3)' in _wlog(out) and 'work may remain' in _wlog(out)
    # (c) references first; unconverged (rc 5) continued; rc 0 without a valid record is a failure. GPU fault policy: a job
    #     is never rerun on the card where it failed; failures of 2 distinct jobs quarantine the card (exit 6, file written,
    #     a restart on that card stops at once); a job is given up after failing on 3 DISTINCT cards
    out, cfg, put_fit, put_gate, put_ref = _fixture(tmp, 'WC'); order = []; tries = {}; host = __import__('socket').gethostname()
    cardA, cardB, cardC = (dict(host=host, gpu=str(g), uuid=f'GPU-test-{x}') for g, x in ((0, 'A'), (1, 'B'), (2, 'C')))

    def flaky(job, claim):
        order.append(job['id']); n = tries[job['id']] = tries.get(job['id'], 0) + 1
        if job['kind'] == 'ref':
            put_ref(job['a']); return _FakeChild(0)
        if job['id'] == 'cand_BX_lam0' and n == 1:
            put_fit('BX', 0.0, conv=False); return _FakeChild(5)                    # unconverged first (progress)
        if job['id'] == 'cand_BY_lam0':
            return _FakeChild(1)                                                    # always fails (e.g. CUDA error)
        if job['id'] == 'cand_BY_lam1e-06' and n == 1:
            return _FakeChild(0)                                                    # claims success but wrote nothing
        put_fit(job['a'], job['lam']); put_gate(job['a'], job['lam']); return _FakeChild(0)
    run_on = lambda c: lk_worker.run(out / 'cfg.json', out, gpu=c['gpu'], test=True, launch=flaky, opts=opts, sleep=nosleep, card=c)
    rc = run_on(cardA)
    assert rc == 6 and order[:2] == ['ref_emu_s1', 'ref_emu_s2'] and tries == {'ref_emu_s1': 1, 'ref_emu_s2': 1, 'cand_BX_lam0': 2, 'cand_BX_lam1e-06': 1, 'cand_BY_lam0': 1, 'cand_BY_lam1e-06': 1}, (rc, tries)
    q = out / f'QUARANTINE_{host}_GPU-test-A'; qa = json.loads(q.read_text()); assert qa['jobs'] == ['cand_BY_lam0', 'cand_BY_lam1e-06'] and qa['card']['uuid'] == 'GPU-test-A'
    assert run_on(cardA) == 6 and sum(tries.values()) == 7                                          # restart on the quarantined card: stops at once
    assert run_on(cardB) == 5 and tries['cand_BY_lam0'] == 2 and tries['cand_BY_lam1e-06'] == 2     # B: BY_lam1e-06 succeeds, BY_lam0 fails once, then nothing B may run
    assert not (out / f'QUARANTINE_{host}_GPU-test-B').exists()
    assert run_on(cardC) == 2 and tries['cand_BY_lam0'] == 3                                        # third distinct card -> given up
    f = lk_worker.fail_recs(out, 'cand_BY_lam0'); assert sorted(x['uuid'] for x in f) == ['GPU-test-A', 'GPU-test-B', 'GPU-test-C'] and all(x['host'] == host and x['gpu'] is not None for x in f)
    assert [x['uuid'] for x in lk_worker.fail_recs(out, 'cand_BY_lam1e-06')] == ['GPU-test-A'] and lk_worker.n_fail(out, 'cand_BX_lam0') == 0
    d = json.loads((out / 'done' / 'cand_BY_lam1e-06.json').read_text()); assert d['uuid'] == 'GPU-test-B' and d['host'] == host
    st = {j['id']: j['status'] for j in lk.job_list(cfg, out)}; assert st['cand_BY_lam0'] == 'todo' and all(v == 'done' for k, v in st.items() if k != 'cand_BY_lam0')
    # (d) a reference gate that keeps failing: both references fail on A and on B (quarantined), C gives up: exit 2, no candidate ran
    out, cfg, put_fit, put_gate, put_ref = _fixture(tmp, 'WD'); order = []
    runr = lambda c: lk_worker.run(out / 'cfg.json', out, gpu=c['gpu'], test=True, launch=lambda j, cl: order.append(j['id']) or _FakeChild(1), opts=opts, sleep=nosleep, card=c)
    assert runr(cardA) == 6 and runr(cardB) == 6 and runr(cardC) == 2 and set(order) <= {'ref_emu_s1', 'ref_emu_s2'} and order.count('ref_emu_s1') == 3
    # (e) production safety: --test is refused for the production OUT; the shell wrapper only delegates
    try:
        lk_worker.main(['--gpu', 'cpu', '--test', '--out', str(HERE / 'OUT')]); raise AssertionError('--test accepted for the production OUT')
    except SystemExit as e:
        assert 'production' in str(e)
    if (HERE / 'lk_sel_worker.sh').exists():                                             # launch script not released
        sh = (HERE / 'lk_sel_worker.sh').read_text(); assert 'mapfile' not in sh and 'freeze_check.py" sel || exit 1' in sh and 'lk_worker.py' in sh
    # (f) internal audit r3 M1: an unconverged fit that advances is progress (no failure) up to the budget, then 'excluded'
    #     (final): the worker ends with exit 0; a rerun (relaunch) exits 0 at once; an attempt that does not advance fails
    out, cfg, put_fit, put_gate, put_ref = _fixture(tmp, 'WF', fams=('BX',), lams=(0.0, 1e-6)); put_ref('emu_s1'); put_ref('emu_s2'); att = {}

    def slow(job, claim):
        n = att[job['id']] = att.get(job['id'], 0) + 1
        if job['id'] == 'cand_BX_lam0':
            put_fit('BX', 0.0, conv=False, nit=10 * n); return _FakeChild(0 if 10 * n >= 30 else 5)       # 10, 20, 30 = budget -> excluded
        put_fit('BX', 1e-6, conv=False, nit=10); return _FakeChild(5)                                    # never advances
    runs = lambda c: lk_worker.run(out / 'cfg.json', out, gpu=c['gpu'], test=True, launch=slow, opts=opts, sleep=nosleep, card=c)
    rcs = [runs(cardA), runs(cardB), runs(cardC)]; st = {j['id']: j['status'] for j in lk.job_list(cfg, out)}
    assert rcs == [5, 5, 2] and att['cand_BX_lam0'] == 3 and st['cand_BX_lam0'] == 'excluded' and lk_worker.n_fail(out, 'cand_BX_lam0') == 0, (rcs, att, st)
    assert lk_worker.n_fail(out, 'cand_BX_lam1e-06') == 3 and att['cand_BX_lam1e-06'] == 4 and st['cand_BX_lam1e-06'] == 'unconverged'   # advanced 0->10 once, then failed on 3 cards
    put_fit('BX', 1e-6, conv=False, nit=30); n0 = dict(att)
    assert runs(dict(cardA, uuid='GPU-test-D')) == 0 and att == n0                                      # relaunch: all final, nothing run
    assert lk.cmd_select(cfg, out) == 4                                                                  # the only family has no converged row
    # (g) internal audit r3 m4: STOP while work is left -> exit 4; STOP with nothing left -> exit 0
    out, cfg, put_fit, put_gate, put_ref = _fixture(tmp, 'WG', fams=('BX',), lams=(0.0,)); (out / 'STOP').write_text('')
    assert lk_worker.run(out / 'cfg.json', out, gpu='t', test=True, launch=ok, opts=opts, sleep=nosleep) == 4
    put_ref('emu_s1'); put_ref('emu_s2'); put_fit('BX', 0.0); put_gate('BX', 0.0)
    assert lk_worker.run(out / 'cfg.json', out, gpu='t', test=True, launch=ok, opts=opts, sleep=nosleep) == 0
    # (h) internal audit r3 m3: heartbeats that cannot read the claim are tolerated max_hb_unknown times, then the job stops
    out, cfg, put_fit, put_gate, put_ref = _fixture(tmp, 'WH', fams=('BX',), lams=(0.0,)); put_ref('emu_s1'); put_ref('emu_s2'); kids = []; real_beat = claims.beat
    claims.beat = lambda c, **k: None; cnt = dict(n=0)

    def sl(sec):
        cnt['n'] += 1
        if cnt['n'] > 40:
            (out / 'STOP').write_text('')
    try:
        rc = lk_worker.run(out / 'cfg.json', out, gpu='t', test=True, launch=lambda j, c: kids.append(_FakeChild(0, forever=True)) or kids[-1], opts=dict(opts, max_hb_unknown=3), sleep=sl)
    finally:
        claims.beat = real_beat
    assert kids and kids[0].terminated and rc == 4 and 'not touchable (3/3)' in _wlog(out), (rc, _wlog(out)[-300:])
    return ('truncated record: all 4 candidates run (corrupt one redone), exit 0 only then; unreadable job list -> exit 3; references first; unconverged continued; retry limit 3 -> exit 2; '
            'rc 0 without record = failure; GPU policy: no rerun on the failing card, quarantine after 2 distinct jobs (file, restart stops), given up after 3 distinct cards, card UUID in fail / done records; '
            'unconverged progress is not a failure, excluded at the budget, relaunch proceeds; STOP with work left -> 4; I/O-unreadable heartbeats tolerated 3 times')


def test_claims(tmp):
    import lk
    import lk_worker
    from lklib import claims
    root = tmp / 'CL'; root.mkdir(); off = claims.nas_now(HERE) - time.time()   # offset of the NAS that holds OUT (the test tmp may be on a local disk)

    def backdate(c, sec):
        t = claims.nas_now(root) - sec
        for p in list(c.dir.iterdir()) + [c.dir]:
            os.utime(p, (t, t))
    a = claims.acquire(root, 'j1', 900); assert a is not None and claims.owned(a) and claims.acquire(root, 'j1', 900) is None and claims.beat(a)
    assert abs(claims.age(a.dir)) < 30, claims.age(a.dir)                                   # fresh on the NAS clock whatever the client clock says
    real = time.time
    try:                                                                                    # the decision does not depend on the client clock
        for shift in (-31680., 31680.):
            time.time = lambda: real() + shift
            assert claims.acquire(root, 'j1', 900) is None and abs(claims.age(a.dir)) < 30
        backdate(a, 2000)
        for shift in (-31680., 31680.):
            time.time = lambda: real() + shift
            assert 1900 < claims.age(a.dir) < 2100
    finally:
        time.time = real
    msgs = []; b = claims.acquire(root, 'j1', 900, log=msgs.append)                         # stale -> taken over
    assert b is not None and b.token != a.token and claims.owned(b) and not claims.owned(a) and 'taken over' in msgs[0]
    assert claims.beat(a) is False and not (b.dir / f'hb.{a.token}').exists()               # old owner: heartbeat refused, nothing touched
    assert claims.release(a) is False and claims.owned(b) and b.dir.exists()                # old owner cannot release the new claim
    try:
        claims.verify(b.dir, a.token); raise AssertionError('old token verified')
    except claims.ClaimLost:
        pass
    claims.verify(b.dir, b.token); lk.GUARD[0] = (str(b.dir), a.token)
    try:
        lk.guard(); raise AssertionError('publish guard passed for a lost claim')
    except claims.ClaimLost:
        pass
    finally:
        lk.GUARD[0] = None
    lk.guard(); assert claims.release(b) is True and claims.live(root) == [] and claims.release(b) is False
    c1 = claims.acquire(root, 'j2', 900); backdate(c1, 800); assert claims.acquire(root, 'j2', 900) is None                # younger than stale_s: respected
    # the same on the NAS that holds OUT (its clock differs from the client's by `off`): a fresh claim is fresh, a silent one is stale
    nas = HERE / f'.tmp_claims_test_{os.getpid()}'
    try:
        n1 = claims.acquire(nas, 'j', 900); assert n1 is not None and abs(claims.age(n1.dir)) < 60 and claims.acquire(nas, 'j', 900) is None
        t = claims.nas_now(nas) - 1000
        for p in list(n1.dir.iterdir()) + [n1.dir]:
            os.utime(p, (t, t))
        n2 = claims.acquire(nas, 'j', 900); assert n2 is not None and not claims.owned(n1) and claims.release(n2)
        # internal audit r3 B1: real time passes, the heartbeat must lower the age ON THE NAS (an O_TRUNC rewrite of an empty
        # file does not change the NFS mtime)
        n3 = claims.acquire(nas, 'k', 900); time.sleep(3.5); a_before = claims.age(n3.dir)
        assert claims.beat(n3) is True; a_after = claims.age(n3.dir)
        assert a_before > 2.5 and a_after < 2., (a_before, a_after)
        p = n3.dir / f'hb.{n3.token}'; m0 = p.stat().st_mtime; time.sleep(2.5); p.write_bytes(b''); trunc = p.stat().st_mtime - m0   # documents the NFS behaviour
        nas_msg = f'NAS heartbeat: age {a_before:.1f} s -> {a_after:.1f} s after beat (O_TRUNC rewrite moved the mtime by {trunc:.1f} s)'
        # internal audit r3 m3: unreadable ownership is UNKNOWN (beat None, verify ClaimIOError), not LOST
        (n3.dir / 'owner.json').write_text('{"tok')
        assert claims.ownership(n3.dir, n3.token, tries=2, wait=0) == claims.UNKNOWN and claims.beat(n3, tries=2, wait=0) is None
        try:
            claims.verify(n3.dir, n3.token, tries=2, wait=0); raise AssertionError('unreadable owner verified')
        except claims.ClaimIOError:
            pass
        lk.GUARD[0] = (str(n3.dir), n3.token)
        try:
            lk.guard(); raise AssertionError('guard passed with unreadable ownership')
        except claims.ClaimIOError:
            pass
        finally:
            lk.GUARD[0] = None
    finally:
        shutil.rmtree(nas, ignore_errors=True)
    src = (HERE / 'lklib' / 'claims.py').read_text(); assert 'time.time' not in src
    if (HERE / 'lk_sel_worker.sh').exists():                                             # launch script not released
        assert 'date +%s' not in (HERE / 'lk_sel_worker.sh').read_text()
    # a worker displaced while its job runs: terminates ITS child, records no failure, releases nothing
    out, cfg, put_fit, put_gate, put_ref = _fixture(tmp, 'WE', fams=('BX',), lams=(0.0,)); put_ref('emu_s1'); put_ref('emu_s2'); kids = []; st = dict(n=0, thief=None)

    def launch(job, claim):
        st['claim'] = claim; kids.append(_FakeChild(0, forever=True)); return kids[-1]

    def sleep(sec):
        st['n'] += 1
        if st['n'] == 2:                                   # the job is running: its claim goes stale and another worker takes it
            backdate_dir(st['claim']); st['thief'] = claims.acquire(out / 'claims', st['claim'].dir.name, 900)
        if st['n'] == 6:
            (out / 'STOP').write_text('')

    def backdate_dir(c):
        t = claims.nas_now(out / 'claims') - 5000
        for p in list(c.dir.iterdir()) + [c.dir]:
            os.utime(p, (t, t))
    rc = lk_worker.run(out / 'cfg.json', out, gpu='t', test=True, launch=launch, opts=dict(wait_s=0, poll_s=0, hb_s=0, stale_s=900, maxtry=3, max_list_fail=3), sleep=sleep)
    assert rc == 4 and st['thief'] is not None and kids[0].terminated and claims.owned(st['thief']) and not list((out / 'fail').iterdir()) and 'nothing released' in _wlog(out)
    assert len(kids) == 1                                   # the job stays with the new owner; the displaced worker does not restart it
    return f'{nas_msg}; NAS clock minus client clock here: {off:.0f} s; age unaffected by +-31680 s client shifts; stale take-over; old token: beat / release / verify / publish guard refused; displaced worker terminated its child and released nothing'


def test_gap_se():
    import lk
    n = (1152, 1152, 256, 256); gap = (0., 0., 1., 1.)                                     # Audit example
    a = np.concatenate([np.full(k, 1. + d) for k, d in zip(n, gap)]); b = np.ones(sum(n))
    g, se = lk.nll_gap(a, n, [b]); assert abs(g - .5) < 1e-12 and se == 0., (g, se)
    old_se = float((a - b).std(ddof=1) / np.sqrt(len(a))); assert abs((a - b).mean() - .181818) < 1e-5 and abs(old_se - .0072695) < 1e-6   # what r2 reported
    rs = np.random.RandomState(0); cnt = [40, 30, 8, 6]; c = rs.randn(sum(cnt)) + np.repeat([0., 1., 5., -2.], cnt); refs = [rs.randn(sum(cnt)) for _ in range(3)]
    g, se = lk.nll_gap(c, cnt, refs); d = c - np.mean(refs, 0); parts = np.split(d, np.cumsum(cnt)[:-1])
    assert abs(g - np.mean([p.mean() for p in parts])) < 1e-12 and abs(se - np.sqrt(sum(p.var(ddof=1) / len(p) for p in parts)) / 4) < 1e-12
    em = lambda v: np.mean([p.mean() for p in np.split(np.asarray(v), np.cumsum(cnt)[:-1])])   # validation_nll's estimator: equal-weight mean of entry means
    assert abs(g - (em(c) - np.mean([em(r) for r in refs]))) < 1e-12
    sims = []                                                                                # calibration: SE matches the sampling SD of the estimator
    for _ in range(400):
        x = rs.randn(sum(cnt)) * np.repeat([1., 2., .5, 3.], cnt) + np.repeat([0., 1., 5., -2.], cnt); sims.append(lk.nll_gap(x, cnt, [np.zeros(sum(cnt))]))
    sd = np.std([s[0] for s in sims]); mse = np.mean([s[1] for s in sims]); assert .85 < mse / sd < 1.15, (mse, sd)
    assert lk.nll_gap(c, [10, 10], refs) == (None, None) and lk.nll_gap(c, cnt, []) == (None, None) and lk.nll_gap(c, cnt, [refs[0][:-1]]) == (None, None)
    return f'Audit example: gap 0.5, SE 0 (r2 formula gave mean 0.1818, SE {old_se:.5f}); estimator = equal-weight entry mean; stratified SE / simulated SD = {mse / sd:.2f}'


def test_freeze(tmp):
    import warnings
    import freeze_check as fc
    scanned = fc.scan('sel'); need = fc.required('sel', scanned=scanned); rel = lambda p: os.path.relpath(p, fc.P3)
    for f in ('studies/headtohead/h2hlib/kernels.py', 'studies/headtohead/h2hlib/sim.py', 'studies/headtohead/h2hlib/contract.py', 'studies/headtohead/h2hlib/rollout.py',
              'studies/headtohead/h2hlib/stats.py', 'studies/headtohead/h2hlib/lock.py', 'studies/headtohead/h2h.py', 'studies/pilot2/p2.py', 'studies/headtohead/MAIN_OUT/s0/contract/contract.json',
              'studies/headtohead/MAIN_OUT/s0/pred/net_emu_s1.pt', 'studies/headtohead/FREEZE_MANIFEST.json', 'studies/local_kernel/lk_worker.py', 'studies/local_kernel/lklib/claims.py',
              'studies/local_kernel/lklib/aio.py', 'studies/local_kernel/lklib/specs.py', 'studies/local_kernel/lk.py', 'studies/local_kernel/PLAN.md', 'studies/local_kernel/cfg_lk.json'):
        assert f in need, f
    unreleased = {'studies/local_kernel/PLAN.md', 'studies/local_kernel/run_sel.sh', 'studies/local_kernel/lk_sel_worker.sh', 'studies/headtohead/FREEZE_MANIFEST.json'}
    missing = [x for x in need if not (fc.P3 / x).is_file()]; assert set(missing) <= unreleased, missing     # only plan, launchers and manifests are not released
    need = [x for x in need if x not in missing]
    d = tmp / 'FRZ'; d.mkdir(); man = d / 'FREEZE_MANIFEST.json'
    assert fc.check('sel', manifest=man, scanned=scanned) == ['FREEZE_MANIFEST.json missing (independent audit and freeze first)']
    files = {x: fc.sha(fc.P3 / x) for x in need}; put = lambda f: man.write_text(json.dumps(dict(files=f)))
    put(files); base = fc.check('sel', manifest=man, scanned=scanned); assert base == [f'not in FREEZE_MANIFEST.json: {x}' for x in missing], base
    new = lambda: [x for x in fc.check('sel', manifest=man, scanned=scanned) if x not in base]
    for miss in ('studies/headtohead/h2hlib/kernels.py', 'studies/headtohead/h2hlib/sim.py', 'studies/headtohead/h2hlib/contract.py', 'studies/pilot2/p2.py'):   # the r2 manifest would have lacked these
        put({k: v for k, v in files.items() if k != miss}); bad = new(); assert bad == [f'not in FREEZE_MANIFEST.json: {miss}'], bad
    put(dict(files, **{'studies/headtohead/h2hlib/kernels.py': '0' * 64})); bad = new(); assert bad == ['differs from FREEZE_MANIFEST.json: studies/headtohead/h2hlib/kernels.py'], bad
    with warnings.catch_warnings(record=True) as w:                                         # public release: reported as a warning, not enforced
        warnings.simplefilter('always'); assert fc.main('sel', quiet=True, manifest=man, scanned=scanned) == 0
    assert any('not enforced' in str(x.message) for x in w), [str(x.message) for x in w]
    # a referenced manifest whose OWN entries no longer match is reported even though the manifest file itself is unchanged
    lib = d / 'lib.py'; lib.write_text('x = 1\n'); inner = d / 'inner' / 'FREEZE_MANIFEST.json'; inner.parent.mkdir(); inner.write_text(json.dumps(dict(files={rel(lib): fc.sha(lib)})))
    f2 = dict(files, **{rel(inner): fc.sha(inner)}); put(f2); assert new() == []
    lib.write_text('x = 2\n'); bad = new(); assert len(bad) == 1 and 'lists' in bad[0] and 'another hash' in bad[0], bad
    lib.write_text('x = 1\n'); inner.write_text(json.dumps(dict(code_files={str(lib): '1' * 64}))); put(dict(files, **{rel(inner): fc.sha(inner)}))               # absolute-path style (headtohead manifest)
    assert len(new()) == 1
    man.write_text('{"files": {'); assert 'unreadable' in fc.check('sel', manifest=man, scanned=scanned)[0]
    # dxi stage: its set cannot even be derived before cfg_dxi.json exists
    if not (HERE / 'cfg_dxi.json').exists():
        put(files); bad = fc.check('dxi', manifest=man); assert len(bad) == 1 and 'could not be derived' in bad[0], bad
    return (f'{len(need) + len(missing)} required files for the selection stage derived from the imports ({len([x for x in need if "local_kernel" not in x])} released ones outside this folder; '
            f'not released: {len(missing)}); missing dependency, changed file, stale referenced-manifest entry and unreadable manifest reported (warning, not enforced)')


def test_eligible():
    import lk_post
    num = lambda v: dict(point=v, ci95=[v - .1, v + .1]); stn = lambda p: dict(stationarity=dict(passed=p))
    mdl = lambda p, L=128: dict(r=num(.2), family='emu', L=L, E_m2=num(.1), m2_ratio=num(1.), **stn(p))
    con = lambda: dict(dE_m2=dict(num(.3), label='baseline worse'), d_abs_r=dict(num(-.1), label='baseline better'))
    sc = dict(P={'200': dict(truth={'128': stn(False), '64': stn(True)}, s={}, seed_range=dict(emu={}), models={'emu_s1_L128': mdl(True), 'emu_s2_L128': mdl(False)},
                              baselines={'128': dict(fss_t=dict(stationarity_m=True, paired={'emu_s1_L128': con(), 'emu_s2_L128': con()}))}),
                 '400': dict(truth={'128': stn(True)}, s={}, models={'emu_s1_L128': mdl(True), 'emu_s2_L128': mdl(False)},
                              baselines={'128': dict(fss_t=dict(stationarity_m=False, paired={'emu_s1_L128': con(), 'emu_s2_L128': con()}))}),
                 '1600': dict(s={}, models={'emu_s1_L128': mdl(True)}, baselines={})})
    cfg = dict(role_map=dict(emu_s1='B3', emu_s2='B4c'), kernels=dict(emu_s1=dict(candidate='B3_lam0', gate_passed=True, best_attempted=False), emu_s2=dict(candidate='B4c_lam0', gate_passed=False, best_attempted=True)))
    o = lk_post.convert(json.loads(json.dumps(sc)), cfg); r2, r4, r16 = o['P']['200'], o['P']['400'], o['P']['1600']
    e = r2['models']['B3_L128']['eligibility']                                              # the Audit case: reference not stationary, model stationary
    assert e == dict(model_stationary=True, truth_stationary=False, stationary_both=False, scope='finite_window', truth_L=128)
    assert r2['steady_state'] == dict(models=[], paired=[]) and r2['finite_window']['models'] == ['B3_L128', 'B4c_L128'] and len(r2['finite_window']['paired']) == 2
    c = r2['baselines']['128']['fss_t']['paired']['B3_L128']; assert c['dE_m2']['label'] == lk_post.NOT_SS and c['dE_m2']['label_finite_window'] == 'baseline worse' and c['dE_m2']['point'] == .3 and c['eligibility']['baseline_stationary'] is True
    assert r4['steady_state'] == dict(models=['B3_L128'], paired=[['128', 'fss_t', 'B3_L128']]) and r4['finite_window'] == dict(models=['B4c_L128'], paired=[['128', 'fss_t', 'B4c_L128']])
    c = r4['baselines']['128']['fss_t']['paired']['B3_L128']; assert c['dE_m2']['label'] == 'baseline worse' and 'label_finite_window' not in c['dE_m2'] and c['eligibility']['stationary_both'] and c['eligibility']['baseline_stationary'] is False
    assert r16['models']['B3_L128']['eligibility']['scope'] == 'finite_window' and r16['models']['B3_L128']['eligibility']['truth_stationary'] is False     # no reference stationarity record -> not established
    for P in sc['P']:                                                                       # numbers unchanged
        for nm, fam in (('emu_s1_L128', 'B3_L128'), ('emu_s2_L128', 'B4c_L128')):
            if nm in sc['P'][P]['models']:
                assert all(o['P'][P]['models'][fam][k] == sc['P'][P]['models'][nm][k] for k in ('r', 'E_m2', 'm2_ratio', 'stationarity'))
    t = lk_post.table(o); ss, rest = t.split('## Finite-window diagnostics')[0], t.split('## Finite-window diagnostics')[1]
    assert ss.count('| B3_L128 |') == 1 and '| 400 | B3_L128 |' in ss and '| 200 |' not in ss and 'B4c' not in ss and '| 200 | B3_L128 | B3_lam0 | pass | not established | established |' in rest
    pf = t.split('## Paired baseline contrasts, finite-window units')[1]; pss = t.split('## Paired baseline contrasts, steady-state units')[1].split('##')[0]
    assert '| 400 | 128 | fss_t | B3_L128 |' in pss and '| 200 |' not in pss and '| 200 | 128 | fss_t | B3_L128 |' in pf and 'seed_range' not in r2
    return 'reference not stationary + model stationary -> finite-window (label moved, numbers kept); steady-state only when both established; missing reference record -> not established; tables separated'


def test_cards(tmp):
    """GPU fault policy for the large-system stage: lk_cards.dxi_gate on dxi-style fail records; lk.finite_or_fail;
    lk_dxi.run_job refuses non-finite m / ec."""
    import lk
    import lk_cards
    from lklib import cards
    out = tmp / 'CARDS'; (out / 'fail').mkdir(parents=True); host = __import__('socket').gethostname(); os.environ['LK_CARD_UUID'] = 'GPU-test-Q'
    try:
        put = lambda job, g: (out / 'fail' / f'{job}.{uuid4()}.json').write_text(json.dumps(dict(host=host, gpu=str(g), card=f'{host}:{g}', error='x')))
        from uuid import uuid4
        put('emu_s1_P200_L128', 3); put('emu_s1_P200_L128', 4)                                # one job, two cards
        assert lk_cards.dxi_gate(out, 3) == 0 and json.loads((out / 'cards' / f'{host}_g3.json').read_text())['uuid'] == 'GPU-test-Q'
        put('emu_s2_P400_L128', 4); put('truth_P200_L64', 3)                                   # card 3: two distinct jobs now
        assert lk_cards.dxi_gate(out, 3) == 6 and (out / f'QUARANTINE_{host}_GPU-test-Q').exists() and lk_cards.dxi_gate(out, 3) == 6
        q = json.loads((out / f'QUARANTINE_{host}_GPU-test-Q').read_text()); assert len(q['jobs']) == 2 and q['card']['uuid'] == 'GPU-test-Q'
    finally:
        os.environ.pop('LK_CARD_UUID', None)
    out2 = tmp / 'CARDS2'; (out2 / 'fail').mkdir(parents=True); put2 = lambda job, g: (out2 / 'fail' / f'{job}.x{g}.json').write_text(json.dumps(dict(host=host, gpu=str(g), card=f'{host}:{g}')))
    put2('a', 5); put2('b', 6); c5 = dict(host=host, gpu='5', uuid='u5')
    assert not cards.should_quarantine(cards.dxi_fail_records(out2), c5)                       # different cards: no quarantine
    put2('c', 5); assert cards.should_quarantine(cards.dxi_fail_records(out2), c5)
    for bad in (float('nan'), float('inf'), None, np.array([1., np.nan])):
        try:
            lk.finite_or_fail('x', 1., bad); raise AssertionError('non-finite accepted')
        except RuntimeError as e:
            assert 'GPU fault policy' in str(e)
    lk.finite_or_fail('x', 1., np.ones(3))
    import lk_dxi
    dxi = lk_dxi.install(); orig = lk_dxi._orig_run_job
    try:
        lk_dxi._orig_run_job = lambda *a, **k: (dict(m=np.array([[0.1, np.nan]]), ec=np.zeros((1, 2)), S10=np.full((1, 2), np.nan)), {})
        try:
            lk_dxi.run_job({}, out, dict(id='emu_s1_P200_L128'), 't'); raise AssertionError('non-finite m accepted')
        except RuntimeError as e:
            assert 'non-finite' in str(e)
        lk_dxi._orig_run_job = lambda *a, **k: (dict(m=np.zeros((1, 2)), ec=np.zeros((1, 2)), S10=np.full((1, 2), np.nan)), {})
        assert lk_dxi.run_job({}, out, dict(id='j'), 't')[0]['m'].shape == (1, 2)               # NaN in S-modes is by design
    finally:
        lk_dxi._orig_run_job = orig
    if (HERE / 'lk_dxi_worker.sh').exists():                                             # launch script not released
        sh = (HERE / 'lk_dxi_worker.sh').read_text(); assert 'lk_cards.py" dxi_gate' in sh and 'exit 6' in sh
    return 'dxi stage: card UUID recorded, quarantine after 2 distinct failed jobs on one card (file; gate refuses again), not across cards; non-finite fit / gate / rollout values refused'


def main():
    base = os.environ.get('LK_TMP') or None
    tmp = Path(tempfile.mkdtemp(prefix='lk_test_', dir=base)); res = []; nskip = 0; t00 = time.time()
    print(f'device {DEV}; torch {torch.__version__}; tmp {tmp}', flush=True)
    for name, fn in (('1 Z2 equivariance', test_z2), ('2 no future colours', test_future), ('3 B0 special case', test_b0),
                     ('4 likelihood gradient / convexity', test_gradient), ('5 teacher recovery', test_recovery),
                     ('6 sampling == likelihood', test_sampling), ('7 determinism', test_determinism),
                     ('8 interface (frozen runners)', lambda: test_interface(tmp)), ('9 dxi adapter, lock list, post-processor', lambda: test_adapter(tmp)),
                     ('10 choose / reference rule', test_choose), ('11 select: expansion, refusals', lambda: test_select(tmp)), ('12 gate floors, tau closure', test_floors),
                     ('13 quench index alignment', test_quench_index), ('14 fit weights vs train_kernel, ridge', test_weights), ('15 convergence rule', test_converge),
                     ('16 F02 nested ladder, control arm B4c', test_nested), ('17 F03 atomic records, corrupt states, complete job list', lambda: test_records(tmp)),
                     ('18 F03 worker never stops on a partial list', lambda: test_worker(tmp)), ('19 F04 claims: NAS clock, ownership token', lambda: test_claims(tmp)),
                     ('20 F05 stratified gap SE', test_gap_se), ('21 F07 freeze set from imports', lambda: test_freeze(tmp)), ('22 F08 two-sided eligibility', test_eligible),
                     ('23 GPU fault policy: card gate, non-finite', lambda: test_cards(tmp))):
        t0 = time.time()
        try:
            msg = fn(); ok = True
        except Skip as e:
            print(f'SKIP  test {name}: {e}', flush=True); nskip += 1; continue
        except Exception:
            msg = traceback.format_exc(); ok = False
        res.append(ok); print(f"{'PASS' if ok else 'FAIL'}  test {name}  ({time.time() - t0:.1f} s)\n      {msg}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'ALL PASS' if all(res) else 'FAILURES'}: {sum(res)}/{len(res)} passed, {nskip} skipped, in {time.time() - t00:.0f} s", flush=True)
    return 0 if all(res) else 1


if __name__ == '__main__':
    sys.exit(main())
