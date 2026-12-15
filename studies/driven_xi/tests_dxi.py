"""Code tests of N8 driven_xi (PLAN.md r4 section 7, mandatory before GO) + end-to-end smoke test.

  python tests_dxi.py            (uses the visible GPU; writes nothing outside a temporary directory)

  1 bitwise      run_driven == proto.run_protocol for m, ec (microscopic and emulator kernel; segmented and not)
  2 resume       run cut at cycle / seg_max boundaries, killed and resumed from checkpoints == one uninterrupted run
  3 structure    <P_k> = coarse-field variance on random spins, S10 -> chi, s0/s1 == Q2Meter, xi_12 recovered from a
                 synthetic Ornstein-Zernike field, C(r) and R_half from a known correlation function
  4 nnls         nnls2 == scipy NNLS; baselines recover one-term synthetic data
  5 i9           the scorer's loop-area estimator applied to the frozen I9 files reproduces I9's published rel_A_m
  7 states       (PLAN r3 B1/S1) phase states on exact OZ / Gaussian / Porod spectra; no bound from undefined or
                 over-L/4 phases; low definition rate -> not valid
  8 races        (B3/S4) Audit's four interleavings, the r2 livelock, different duplicates, empty done, partial fail
                 record: result files unchanged, done sha == file sha, job completable (or a loud FATAL conflict)
  9 S3           a failed save keeps the checkpoint; the job resumes on another card
  10 paired      (B2/S2/M1, B1 r4) paired contrasts on shared replicates, labels by CI sign; s labels; simultaneous
                 band wording and its synthetic 'exceeds' rates (xi=23 null, xi=24 boundary, bump to 28)
  11 status      (S5/S7/S4/S3) per-job progress, monotonic stall and no-worker alarms, per-job threshold, statuscheck
                 exit codes, stop rule dropping MPNN jobs of a dropped period
  12 mpnn        run_driven == mlblib.resumable.run_protocol_resumable for N3's MPNN (bitwise), contract check
  6 smoke        all stages on a tiny configuration incl. MPNN (without it if its checkpoint is not released): plan, truth refusal, claims, killed attempt resumed,
                 small, emu, baseline, lock, truth, score; then the automatic driver in a second directory
"""
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dxi  # noqa: E402
from dxi import DEV, proto  # noqa: E402

CFG = json.loads((HERE / 'cfg.json').read_text())
HAVE_MPNN = all(dxi.inh.resolve_from(HERE, m['net']).exists() for m in CFG['kernels'].values() if m['type'] == 'mlb')


class Skip(Exception):
    """A test that needs an input which is not part of the code release (reported as SKIP, not as a failure)."""
PT = dict(name='hyst', kind='periodic', T_mid=2.27, amp=.25, period=40, n_periods=3, rec_every=2, burn=30, window_start=1)


def eq(a, b, keys):
    return all(np.array_equal(a[k], b[k], equal_nan=True) for k in keys)


def test_bitwise():
    k = dxi.kernel_of(CFG, 'emu_s1')[0]; assert k.hist == 1
    for kind, kern, tag, L, B in (('truth', None, 'truth|0123456789abcdef', 16, 12), ('emu', k, 'emu', 16, 12), ('truth', None, 'tierB_small', 8, 9), ('emu', k, 'emu_s2', 32, 6)):
        ref = proto.run_protocol(kind, kern, L, PT, B, PT['burn'], tag)
        for seg in (False, True):
            r = dxi.run_driven(kind, kern, L, PT, B, PT['burn'], ('protocol', tag, PT['name'], L), segmented=seg, seg_max=8)
            assert r['m'].dtype == ref['m'].dtype == np.float32 and eq(r, ref, ('t', 'T', 'm', 'ec')), (kind, L, seg)
        assert np.abs(ref['m']).max() > 0 and len(ref['t']) == 30
    return 'm, ec, t, T bit-identical to proto.run_protocol (micro L16/L8, emulator L16/L32; segmented and unsegmented)'


def test_resume(tmp):
    k = dxi.kernel_of(CFG, 'emu_s1')[0]; keys = ('t', 'T') + dxi.REC + ('Sk', 'SkA'); n = 0
    for kind, kern, L, B in (('truth', None, 16, 12), ('emu', k, 16, 12)):
        lab = ('driven_xi_test', kind, 'P40', L); ck = tmp / f'ck_{kind}.pt'
        one = dxi.run_driven(kind, kern, L, PT, B, PT['burn'], lab, segmented=False)
        for stop in (1, 2, 1, 1):      # killed after 1, 2, 1, 1 further segments (burn chunks and cycles), then to the end
            try:
                dxi.run_driven(kind, kern, L, PT, B, PT['burn'], lab, ckpt=ck, seg_max=12, stop_after=stop); raise AssertionError('not interrupted')
            except dxi.Interrupted:
                n += 1
            assert ck.exists()
        two = dxi.run_driven(kind, kern, L, PT, B, PT['burn'], lab, ckpt=ck, seg_max=12)
        assert eq(one, two, keys) and not ck.exists(), kind
        assert np.isfinite(one['S10']).all() and one['Sk'].shape == (30, 8, 5)
    return f'{n} interruptions; all records (m, ec, S10..S40, s0, s1, Sk, SkA) bit-identical to the uninterrupted run'


def test_structure():
    g = torch.Generator(device=DEV); g.manual_seed(1); L, B = 32, 3000; l = L // 2
    x = (torch.randint(0, 2, (B, L, L), device=DEV, generator=g) * 2 - 1).float(); y = dxi.coarse(x)
    o, sk, ska = dxi.SkMeter(L, B, chunk=256)(y); o1, sk1, _ = dxi.SkMeter(L, B, chunk=B)(y)
    var = float(y.double().var()); chi = float((l * l * y.mean((1, 2)).double() ** 2).mean())
    full = torch.cat([sk, sk[:, 1:l // 2].flip(1)], 1)            # rfft half -> full plane (mean over the conjugate pair)
    pk = float((full.double().sum() - full[0, 0].double()) / (l * l - 1)); s10 = float(o['S10'].double().mean())
    assert abs(var - .25) < .002 and abs(pk / var - 1) < .01 and abs(s10 / var - 1) < .05 and abs(chi / var - 1) < .08, (var, pk, s10, chi)
    sh, s0, s1 = dxi.Q2Meter(L, DEV)(y)
    bit = bool(torch.equal(s0, o['s0']) and torch.equal(s1, o['s1']))
    assert torch.allclose(s0, o['s0'], rtol=1e-6) and torch.allclose(s1, o['s1'], rtol=1e-6)
    assert torch.allclose(o['S10'], o1['S10'], rtol=1e-6) and torch.allclose(sk, sk1, rtol=1e-5)
    P = torch.fft.fft2(y.double()).abs() ** 2 / l ** 2          # independent check of mode indexing and of the half mean
    assert torch.allclose(o['S20'].double(), (P[:, 2, 0] + P[:, 0, 2]) / 2, rtol=1e-6) and torch.allclose(o['S11'].double(), (P[:, 1, 1] + P[:, 1, -1]) / 2, rtol=1e-6)
    assert torch.allclose(o['S40'].double(), (P[:, 4, 0] + P[:, 0, 4]) / 2, rtol=1e-6)
    half = (torch.arange(B, device=DEV) // 3) % 2 == 0
    assert torch.allclose(ska.double(), P[half][:, :, :l // 2 + 1].mean(0), rtol=1e-5) and torch.allclose(sk.double(), P[:, :, :l // 2 + 1].mean(0), rtol=1e-5)
    R = dxi.R_from_sums(s0.cpu().numpy(), s1.cpu().numpy()); assert 2 < R < L
    assert np.isnan(dxi.SkMeter(8, 6)(y[:6, :4, :4])[0]['S30'].cpu().numpy()).all()       # l = 4: n = 3 aliases -> NaN
    # synthetic Ornstein-Zernike field, S(k) = 1 / (1 + xi_c^2 khat^2) on the coarse lattice: xi = 2 xi_c in micro units
    rec = {}
    for L2, xc, B2 in ((128, 4., 20000), (128, 8., 20000), (64, 3., 20000)):
        l2 = L2 // 2; f = 2 * math.pi * torch.fft.fftfreq(l2, device=DEV, dtype=torch.float64)
        kh = 4 * torch.sin(f[:, None] / 2) ** 2 + 4 * torch.sin(f[None] / 2) ** 2; S = 1 / (1 + xc ** 2 * kh)
        z = torch.randn(B2, l2, l2, dtype=torch.float64, device=DEV, generator=g)
        yy = torch.fft.ifft2(torch.fft.fft2(z) * S.sqrt()).real.float()
        o2, sk2, _ = dxi.SkMeter(L2, B2)(yy); xi = float(dxi.xi12(o2['S10'].double().mean().item(), o2['S20'].double().mean().item(), l2))
        rec[f'L{L2} xi_true {2 * xc:g}'] = round(xi, 3); assert abs(xi / (2 * xc) - 1) < .05, (L2, xc, xi)
        C = np.fft.irfft2(sk2.double().cpu().numpy()[None], s=(l2, l2))[0]
        assert abs(C[0, 0] / float((yy.double() ** 2).mean()) - 1) < 1e-4 and abs(C[1, 0] / float((yy * yy.roll(1, 1)).double().mean()) - 1) < 1e-3
    assert np.isnan(dxi.xi12(1., 2., 32)) and np.isnan(dxi.xi12(100., 1., 32))               # undefined, not clipped
    # R_half from a known correlation function C(r) = exp(-r / a): half-height radius a ln 2 coarse = 2 a ln 2 micro
    l3 = 64; j, nn, J = dxi.shell_map(l3); a = 5.
    rh = dxi.r_half(np.fft.rfft2(np.exp(-nn / a))[None].real, l3)[0]; assert abs(rh / (2 * a * math.log(2)) - 1) < .05, rh
    assert np.isnan(dxi.r_half(np.fft.rfft2(np.ones((l3, l3)))[None].real, l3)[0])           # never falls to 1/2: undefined
    return f'var {var:.4f}, <P_k>/var {pk / var:.4f}, S10/var {s10 / var:.3f}, chi/var {chi / var:.3f}; s0, s1 vs Q2Meter bitwise {bit}; xi_12 recovered {rec}; R_half exp(-r/5): {rh:.3f} vs {2 * a * math.log(2):.3f}'


def test_nnls():
    from scipy.optimize import nnls
    rs = np.random.RandomState(0); Ls = np.array([8., 16., 24.]); n = 0
    for A in (np.c_[np.ones(3), Ls ** -2.], np.c_[np.ones(3), Ls ** 2.]):
        Y = rs.randn(3, 500) + rs.rand(1, 500) * 2; X = dxi.nnls2(A, Y)
        for i in range(500):
            x, _ = nnls(A, Y[:, i]); n += 1
            assert np.allclose(X[:, i], x, rtol=1e-8, atol=1e-10 * max(1, np.abs(x).max())), (X[:, i], x)
        assert (X >= 0).all()
    t = np.linspace(.01, .2, 7); mk = lambda f: {int(L): f(L) * t for L in Ls}; ec = {int(L): -t for L in Ls}
    b = dxi.base_curves(mk(lambda L: 1.), ec, 128, 24); assert np.allclose(b['two'], t) and np.allclose(b['cross'], t) and (b['cross_len'] > 1e3).all()
    b = dxi.base_curves(mk(lambda L: L ** -2.), ec, 128, 24)
    assert np.allclose(b['two'], t / 128 ** 2) and np.allclose(b['cross'], t / 128 ** 2) and np.allclose(b['sa'], t / 128 ** 2) and np.allclose(b['cross_len'], 0, atol=1e-2)
    assert np.allclose(b['fss_t'], t / 128 ** 2)
    b = dxi.base_curves(mk(lambda L: 1 / (2. + .01 * L ** 2)), ec, 128, 24); assert np.allclose(b['cross'], t / (2 + .01 * 128 ** 2)) and np.allclose(b['cross_len'], math.sqrt(200))
    b = dxi.base_curves(mk(lambda L: 3. + 50 * L ** -2.), ec, 128, 24); assert np.allclose(b['two'], t * (3 + 50 / 128 ** 2))
    b = dxi.base_curves(mk(lambda L: L ** .5), ec, 128, 24); assert (b['two'] > 0).all() and (b['cross'] > 0).all()   # growing with L: constrained, positive
    m = {int(L): np.abs(rs.randn(7, 30)) * L ** -.4 for L in Ls}; e = {int(L): rs.randn(7, 30) for L in Ls}
    b = dxi.base_curves({L: (v ** 2).mean(1) for L, v in m.items()}, {L: v.mean(1) for L, v in e.items()}, 128, 24)
    f = proto.fss_t_predict({L: dict(m=m[L], ec=e[L]) for L in m}, 128); assert np.allclose(b['fss_t'], f['m2']) and np.allclose(b['fss_t_ec'], f['ec'])
    b2 = dxi.base_curves({L: np.stack([(v ** 2).mean(1)] * 3, 1) for L, v in m.items()}, {L: np.stack([v.mean(1)] * 3, 1) for L, v in e.items()}, 128, 24)
    assert all(np.allclose(b2[k][:, 2], b[k]) for k in b)                                       # bootstrap (2-D) path == 1-D path
    return f'nnls2 == scipy.optimize.nnls on {n} random problems; one-term synthetic data recovered (a only, b only, c0 + c1); FSS_t path == proto.fss_t_predict'


def test_i9():
    D = dxi.NEXT / 'protocol' / 'MAIN_OUT'
    if not (D / 'truth' / 'truth_hyst_L128.npz').exists():
        raise Skip('raw arrays not released (I9 truth and prediction npz)')
    ic = json.loads((D / 'cfg_effective.json').read_text()); sc = json.loads((D / 'score.json').read_text()); out = {}
    cfg = dict(CFG, nboot=8)
    for pn in ('hyst', 'hystslow'):
        p = next(q for q in ic['protocols'] if q['name'] == pn); RT = dxi.Run(dict(np.load(D / 'truth' / f'truth_{pn}_L128.npz')), p, 128, ('t',), cfg)
        assert RT.W == sc['protocols'][f'{pn}_L128']['cycles']['pilot_window']
        qt = dxi.quant(RT, RT.w0)
        for me in ('emu', 'emu_s2', 'emu_s3'):
            R = dxi.Run(dict(np.load(D / 'pred' / f'{me}_{pn}_L128.npz')), p, 128, ('e',), cfg); r = float(dxi.errs(dxi.quant(R, R.w0), qt)['r'][0])
            ref = sc['protocols'][f'{pn}_L128']['cycles']['methods'][me]['rel_A_m']; assert abs(r - ref) < 2e-5, (pn, me, r, ref); out[f'{pn}/{me}'] = round(r, 4)
    # dxi.repro (I9 side): placeholder N8 entries, so only the I9-side numbers and the file handling are checked here
    z = dict(point=0., sd=1e9); res = dict(P={})
    for Ps in ('200', '400'):
        res['P'][Ps] = dict(protocol=dxi.proto_of(CFG, int(Ps)), truth={'128': dict(m2w=z, A=z)}, models={f'{e}_L128': dict(m2w=z, r=z, E_m2=z) for e in list(CFG['repro']['emu']) + list(CFG['repro']['mpnn'])},
                            baselines={'128': dict(fss_t=dict(m2w=z, r=z, E_m2=z))})
    rows = dxi.repro(cfg, res); assert len(rows) == 2 * (2 + 9 + 9 + 1 + 3) and all(x['within'] for x in rows) and all(x.get('protocol_identical', True) for x in rows)
    n3 = json.loads((dxi.NEXT / 'ml_baselines' / 'MAIN_OUT' / 'i9' / 'score_i9.json').read_text())
    for x in rows:
        if x['quantity'] == 'r':
            src = n3 if x['method'].startswith('mpnn') else sc   # N3's own I9 score for its MPNN rollouts
            ref = src['protocols'][f"{CFG['repro']['protocols'][str(x['P'])]}_L128"]['cycles']['methods'][{**CFG['repro']['emu'], **CFG['repro']['mpnn']}.get(x['method'], x['method'])]['rel_A_m']
            assert abs(x['i9'] - ref) < 1e-4 * max(1, abs(ref)), (x, ref)
    f9 = [round(x['i9'], 3) for x in rows if x['method'] == 'fss_t' and x['quantity'] == 'r']; m9 = [round(x['i9'], 3) for x in rows if x['method'].startswith('mpnn') and x['quantity'] == 'r']
    return f'r = A_pred/A_ref - 1 equals I9 score.json rel_A_m to 2e-5 (I9 averaged in float32): {out}; repro(): {len(rows)} rows, I9 protocol identical to cfg, FSS_t recomputed == I9 file, FSS_t r {f9}; MPNN r from N3 rollouts equals N3 score_i9 rel_A_m {m9}'


def _spectra(l):
    """Exact coarse-lattice spectra S(k) (rfft half) of the PLAN r3 state tests: OZ, Gaussian, 2D Porod-like."""
    k = np.arange(l); kh = 4 * np.sin(np.pi * k / l) ** 2; K = kh[:, None] + kh[None, :l // 2 + 1]
    return dict(oz=lambda xi: 1 / (1 + (xi / 2) ** 2 * K), gauss=lambda sig: np.exp(-.5 * (sig / 2) ** 2 * K), porod=lambda R: (1 + (R / 2) ** 2 * K) ** -1.5)


def test_xi_states():
    """B1/S1 (PLAN r3): phase states on exact OZ / Gaussian / Porod spectra. Undefined (non-OZ) and over-L/4 phases
    never create a length bound; xi_valid_max and the ratios come only from valid phases; a phase with < 95% defined
    replicates is not valid; R_half stays a separate length."""
    L, l, nb = 128, 64, 400; th = CFG['thresholds']; sp = _spectra(l)
    specs = [sp['oz'](10.), sp['oz'](20.), sp['gauss'](20.), sp['porod'](30.), sp['oz'](60.), np.ones((l, l // 2 + 1)), sp['oz'](16.)]
    rho = np.array([s[1, 0] / s[2, 0] for s in specs]); rho[5] = .95                                     # phase 5: hot side, rho <= 1
    rs = np.random.RandomState(5); rb = rho[:, None] * (1 + .002 * rs.randn(len(rho), nb))
    xi, bxi = dxi.xi12(rho, np.ones_like(rho), l), dxi.xi12(rb, np.ones_like(rb), l)
    bxi[6, : nb // 2] = np.nan                                                                             # phase 6: only 50 % of the replicates defined
    v = dxi.xi_state(xi, bxi, rho, L, th); st = list(v['state'])
    assert np.allclose(xi[[0, 1, 4, 6]], [10, 20, 60, 16], rtol=1e-9) and np.isnan(xi[[2, 3, 5]]).all()
    assert st == ['valid', 'valid', 'undefined_nonOZ', 'undefined_nonOZ', 'over_quarter', 'undefined_low', 'noisy'], st
    Rh = dxi.r_half(np.array(specs), l)
    U4 = np.array([.05, .05, .2, .2, .3, .01, .05]); one = lambda a: np.asarray(a, float)[:, None]
    q = dict(xi=one(xi), rho=one(rho), m2=one(np.full(7, .1)), U4=one(U4), xi2=one(np.full(7, np.nan)), RB1=np.full(7, 3.), m2w=np.array([.1]), mw=np.array([0.]), A=np.array([.01]))
    b = dict(xi=bxi, m2w=.1 + .001 * rs.randn(nb), mw=.001 * rs.randn(nb), A=.01 + .001 * rs.randn(nb))
    t, aux = dxi.truth_block(type('R', (), dict(L=L, Rh=Rh))(), q, b, CFG)
    assert t['phase_max'] == 1 and abs(t['xi_valid_max']['point'] - 20) < 1e-9 and t['xi_valid_max']['n_boot'] == nb and aux['im'] == 1
    r24 = t['ratios']['train_L']; assert abs(r24['point'] - 20 / 24) < 1e-9 and r24['ci95'][1] < 1                 # no '>= L/4' bound anywhere
    assert t['ratio_flags'] == ['over_quarter', 'undefined_nonOZ'] and t['train_label'] == 'valid phases below training size; 3 phases not assessable (states over_quarter 1, undefined_nonOZ 2): undetermined for the cycle', t['train_label']
    assert t['train_band']['n_V'] == 2 and t['train_band']['hi_max'] < 24 and t['train_band']['c'] > 0 and 'not selection-adjusted' in t['ratios_note']
    assert t['state_counts']['undefined_nonOZ'] == 2 and t['over_quarter_max']['point'] > 32 and 'length_scale' not in t
    assert t['R_half_used'] == [False, False, True, True, True, True, False] and t['R_half_max'] == max(Rh[[2, 3, 4]]) and t['phase_max_coord'] == 2 / 7
    gauss_rh = float(Rh[2]); porod_rh = float(Rh[3])
    assert gauss_rh < 32 and porod_rh < 32                                       # the undefined phases' own length is below L/4: a '>= 32' bound would be false
    md = dxi._cx(t['xi_valid_max']); assert md.endswith(f'(n {nb}/{nb})')
    return (f"states {st}; xi_valid_max 20 (not the over-quarter 60 or the undefined Gaussian/Porod phases, whose R_half are {gauss_rh:.1f} and {porod_rh:.1f} < 32); "
            f"ratio /24 = {r24['point']:.3f} (pointwise) with flags only; wording: '{t['train_label']}'; a phase with 50% defined replicates is 'noisy'")


def band_rates(nrep=300, nph=50, nb=400, seed=20261111):
    """B1 (r4): rate of the 'exceeds the training size' wording under the simultaneous band, synthetic as in
    verify_audit_r3/b1_selection_sim.py: point x = xi_true + e, replicates x + e' (independent, sd 1), all phases in V."""
    rs = np.random.RandomState(seed); ph = np.arange(nph); TL = CFG['thresholds']['train_L']; res = {}
    cases = dict(null23=np.full(nph, 23.), null24=np.full(nph, 24.), bump28=23 + 5 * np.exp(-.5 * ((ph - 25) / 3.) ** 2))
    cnt = {s: 0 for s in dxi.STATES}
    for name, xt in cases.items():
        n = 0
        for _ in range(nrep):
            x = xt + rs.randn(nph); bs = x[:, None] + rs.randn(nph, nb)
            n += dxi.train_label(dxi.sim_band(x, bs, np.ones(nph, bool)), cnt, TL).startswith('measured')
        res[name] = n / nrep
    return res


def test_paired():
    """B2/S2 (r4): paired contrasts are replicate-wise differences on SHARED truth replicates; the label follows the
    sign of the interval only, the truth-noise floor is an auxiliary flag. M1: s label precedence and fields. B1: the
    training-size wording from the simultaneous band (rates on synthetic data: xi = 23 null, xi = 24 boundary, bump)."""
    rs = np.random.RandomState(1); nb = 400; c = rs.randn(nb) * .05                                          # common (truth) replicate noise
    base = (.30, .30 + c + .005 * rs.randn(nb)); mod = (.20, .20 + c + .005 * rs.randn(nb))
    p = dxi.paired(base, mod, .02, 1320, 1320); naive = math.hypot(np.std(base[1]), np.std(mod[1]))
    assert abs(p['point'] - .10) < 1e-12 and p['sd'] < naive / 5 and p['label'] == 'baseline worse' and not p['within_truth_noise_floor']
    assert np.isclose(p['sd'], np.std(base[1] - mod[1], ddof=1)) and p['n_truth'] == 1320 and p['n_model'] == 1320
    small = (.21, .21 + c + .0005 * rs.randn(nb)); m2 = (.20, .20 + c + .0005 * rs.randn(nb))          # Audit's example: same delta 0.01, two margins
    a, b = dxi.paired(small, m2, .005), dxi.paired(small, m2, .02)
    assert a['label'] == b['label'] == 'baseline worse' and not a['within_truth_noise_floor'] and b['within_truth_noise_floor'] and 'within the truth sampling-noise floor' in b['label_aux']
    p3 = dxi.paired((.20, .20 + c + .03 * rs.randn(nb)), mod, .001); assert p3['label'] == 'difference unresolved (CI includes 0)', p3
    assert not any('advantage' in str(x) or 'equivalent' in str(x) for x in (p, a, b, p3))
    for d, lab in ((dxi.s_label(dict(ci95=[1.9, 2.1]), .25), 'compatible'), (dxi.s_label(dict(ci95=[1.8, 1.9]), .25), 'compatible'),
                   (dxi.s_label(dict(ci95=[1.2, 1.6]), .25), 'deviates'), (dxi.s_label(dict(ci95=[1.6, 2.4]), .25), 'undetermined')):
        assert d.startswith(lab), d
    one = lambda v: dict(m2=np.full((3, 1), v), m2w=np.array([v])); many = lambda v, r: dict(m2=np.full((3, 400), v) * r, m2w=v * r)
    rr = np.exp(rs.randn(400) * .002)
    sb = dxi.s_block(64, 128, (one(1.), many(1., rr)), (one(1 / 128 ** 1.85 * 64 ** 1.85), many(1 / 128 ** 1.85 * 64 ** 1.85, np.ones(400))), .25)
    assert sb['ci_inside_delta'] and sb['ci_excludes_2'] and sb['label'].startswith('compatible')          # M1: first condition takes precedence
    cnt0 = {s: 0 for s in dxi.STATES}; cntq = dict(cnt0, over_quarter=1)
    bd = lambda lo, hi: dict(n_V=5, c=3., lo_max=lo, lo_max_phase=0, hi_max=hi)
    assert dxi.train_label(bd(25, 30), cnt0, 24).startswith('measured') and dxi.train_label(bd(15, 20), cnt0, 24).startswith('consistent with the easy case')
    assert dxi.train_label(bd(15, 20), cntq, 24).endswith('undetermined for the cycle') and dxi.train_label(bd(20, 26), cnt0, 24) == 'undetermined'
    assert dxi.train_label(dict(n_V=5, c=None), cnt0, 24) == 'undetermined (no simultaneous band)' and dxi.train_label(dict(n_V=0), cnt0, 24) == 'no valid phase'
    x = np.full(4, 20.); bs = x[:, None] * np.exp(.01 * rs.randn(4, 400)); bs[0, :25] = np.nan                        # > 5 % replicates undefined on V
    assert dxi.sim_band(x, bs, np.ones(4, bool))['c'] is None
    t0 = time.time(); rt = band_rates()
    assert rt['null23'] < .02 and rt['null24'] <= .06 and rt['bump28'] > .90, rt
    return (f"paired SD {p['sd']:.4f} vs unpaired {naive:.4f}; label by CI sign only, floor as auxiliary flag (Audit example: 'baseline worse' at both margins); "
            f"M1 precedence and fields; band 'exceeds' rates over 300 synthetic cycles x 50 phases: xi=23 {rt['null23']:.3f}, xi=24 {rt['null24']:.3f}, bump to 28 {rt['bump28']:.3f} ({time.time() - t0:.0f} s)")


def test_mpnn_bitwise():
    """MPNN (N3, import only): run_driven == mlblib.resumable.run_protocol_resumable (N3's own runner) for m and ec,
    segmented and not, with the same kernel object; provenance and contract checked by kernel_of."""
    if not HAVE_MPNN:
        raise Skip('MPNN checkpoint not released')
    dxi._mlb(); from mlblib.resumable import run_protocol_resumable
    k, sha = dxi.kernel_of(CFG, 'mpnn_s1'); assert k.hist == 1 and sha == CFG['kernels']['mpnn_s1']['sha256']
    t0 = time.time(); ref, _ = run_protocol_resumable(proto, k, 16, PT, 6, PT['burn'], 'mpnn_s1'); tc = time.time() - t0
    for seg in (False, True):
        r = dxi.run_driven('emu', k, 16, PT, 6, PT['burn'], ('protocol', 'mpnn_s1', PT['name'], 16), segmented=seg, seg_max=8)
        assert eq(r, ref, ('t', 'T', 'm', 'ec')), seg
    bad = json.loads(json.dumps(CFG)); bad['contract_id'] = '0' * 64; dxi._KERNELS.pop('mpnn_s2', None)
    try:
        dxi.kernel_of(bad, 'mpnn_s2'); raise AssertionError('wrong contract id accepted')
    except RuntimeError as e:
        assert 'contract' in str(e)
    return f'm, ec, t, T bit-identical to mlblib run_protocol_resumable (L16, 6 chains, segmented and not; first call incl. compile {tc:.0f} s); wrong contract id refused'


def _job(i):
    return dict(id=f'x{i}_P1_L8', file=f'pred/x{i}_P1_L8.npz', blocks=10, stage='small')


def _case(tmp, name, i):
    out = tmp / 'races' / name
    for s in ('jobs', 'done', 'fail', 'pred', 'ckpt'):
        (out / s).mkdir(parents=True, exist_ok=True)
    return out, _job(i)


def _final(out, j, sha_expected=None):
    """End state required by PLAN r3 test 5: result file present (unchanged if sha_expected), parsable done whose sha
    equals the file's, job done, no FATAL conflict."""
    f = out / j['file']; s = dxi.lock.sha256(f); d = dxi.done_rec(out, j)
    assert d is not None and d['sha256'] == s and dxi.is_done(out, j) and not dxi.fatal(out, j), (d, s)
    assert sha_expected is None or s == sha_expected
    return s


def test_races(tmp):
    """B3 (verify_audit_r2 items 1-8): Audit's four interleavings (release, finish, adopt, stale takeover), the
    adopt livelock, different duplicates (also after a crash between link and done), an empty done and a partial fail
    record. Every case ends with the result file unchanged, done sha == file sha and the job completable."""
    from unittest.mock import patch
    dxi.ADOPT_WAIT_S = 0.   # S1 retries without waiting in tests
    say = lambda s: None; A = dict(m=np.arange(6, dtype=np.float32), meta='{}'); Bdiff = dict(m=np.ones(6, dtype=np.float32), meta='{}'); res = {}
    f1, f2 = tmp / 'races' / 'a.npz', tmp / 'races' / 'b.npz'; f1.parent.mkdir(parents=True, exist_ok=True)
    dxi.savez_det(f1, **A); time.sleep(1.1); dxi.savez_det(f2, **A); assert f1.read_bytes() == f2.read_bytes(); shaA = dxi.lock.sha256(f1)

    def takeover(d, tok):   # another worker displaces the claim d: rename aside, new claim with token tok
        os.rename(d, d.with_name(f'.gone_{uuid.uuid4().hex[:6]}')); d.mkdir(); dxi._put_json(d / 'owner.json', dict(host='elsewhere', pid=7, token=tok)); dxi.beat(d, tok, dict(block=0, N=10))
    # 1) release race: A releases right after B took over -> B's claim survives, nobody else can claim it
    out, j = _case(tmp, 'release', 1); d = dxi.claim(out, j, 'a', 1800, 'A'); takeover(d, 'B'); dxi.release(d, 'A')
    assert dxi.owns(d, 'B') and dxi.claim(out, j, 'c', 1800, 'C') is None; res['release'] = 'new claim survives'
    # 2) finish race: B takes over while A stages its result; A publishes; B's checkpoint survives; B then finishes the same result
    out, j = _case(tmp, 'finish', 2); d = dxi.claim(out, j, 'a', 1800, 'A'); ckB = out / 'ckpt' / f"{j['id']}.B.pt"; ckB.write_text('B')
    ckA = out / 'ckpt' / f"{j['id']}.A.pt"; ckA.write_text('A'); st = dxi._stage_tmp
    with patch.object(dxi, '_stage_tmp', lambda o, r, a: (takeover(d, 'B'), st(o, r, a))[1]):
        assert dxi.finish(out, j, 'A', A, dict(run='A'), say)
    assert ckB.exists() and not ckA.exists() and dxi.owns(d, 'B'); s0 = _final(out, j, shaA)
    assert dxi.finish(out, j, 'B', A, dict(run='B'), say) and _final(out, j, s0) and json.loads(dxi.done_path(out, j).read_text())['run'] == 'A'
    res['finish'] = 'first publication kept, other checkpoint kept, second identical finisher accepted'
    # 3) adopt race: while an adopter hashes the file, the publisher creates done and removes its pending
    out, j = _case(tmp, 'adopt', 3); dxi._savez(out, j['file'], **A); pend = out / 'done' / f"{j['id']}.pending.P.json"; dxi._put_json(pend, dict(sha256=shaA, run='P'))
    orig = dxi.lock.sha256

    def sha_then_publisher_done(f):
        s = orig(f); dxi.make_done(out, j, dict(run='P'), s, say); pend.unlink(missing_ok=True); return s
    with patch.object(dxi.lock, 'sha256', sha_then_publisher_done):
        assert dxi.adopt(out, j, say)
    _final(out, j, shaA); res['adopt'] = 'no orphan move, no false FATAL'
    # 4) stale-takeover race: C2 decided on a stale view of A's claim, C1 got there first; C2 displaces C1 (recorded) and C1 stops
    out, j = _case(tmp, 'takeover', 4); d = dxi.claim(out, j, 'a', 1800, 'A'); (d / 'owner.json').write_text(json.dumps(dict(host='elsewhere', pid=1, token='A')))
    old = dxi._nas_now(out, 't') - 4000; os.utime(d / 'hb.A', (old, old)); os.utime(d / 'owner.json', (old, old))
    assert dxi.claim(out, j, 'c1', 1800, 'C1') is not None and dxi.owns(d, 'C1'); ro = dxi._owner; seen = []
    with patch.object(dxi, '_owner', lambda p: (seen.append(1), dict(host='elsewhere', pid=1, token='A'))[1] if not seen else ro(p)):
        assert dxi.claim(out, j, 'c2', -1, 'C2') is not None
    assert dxi.owns(d, 'C2') and not dxi.owns(d, 'C1') and list((out / 'jobs').glob(f".displaced_{j['id']}_*.json"))
    assert dxi.finish(out, j, 'C2', A, dict(run='C2'), say); _final(out, j, shaA); res['takeover'] = 'displacement recorded; displaced worker sees owns() False (stops within one block)'
    # 5) livelock of r2: done present, result file missing -> recomputation publishes and completes (same bits) ...
    out, j = _case(tmp, 'livelock', 5); dxi._link_json(dxi.done_path(out, j), dict(sha256=shaA, run='old'))
    assert not dxi.is_done(out, j) and not dxi.adopt(out, j, say) and dxi.finish(out, j, 'R', A, dict(run='R'), say); _final(out, j, shaA)
    # ... or, with different bits, stops LOUDLY (FATAL conflict, file kept) instead of looping
    out, j = _case(tmp, 'livelock_diff', 6); dxi._link_json(dxi.done_path(out, j), dict(sha256=shaA, run='old'))
    assert not dxi.finish(out, j, 'R', Bdiff, dict(run='R'), say) and dxi.fatal(out, j) and (out / j['file']).exists(); res['livelock'] = 'completes (same bits) or FATAL (different bits)'
    # 6) different duplicate: first result and its done are kept, the conflict is recorded (not a failure)
    out, j = _case(tmp, 'diffdup', 7); assert dxi.finish(out, j, 'A', A, dict(run='A'), say)
    assert dxi.finish(out, j, 'B', Bdiff, dict(run='B'), say) and _final(out, j, shaA) and list((out / 'conflict').glob(f"{j['id']}.*.json")) and not dxi.fatal(out, j)
    # 6b) A crashed between link and done; B (different bits) finishes later: A's result is adopted via A's pending
    out, j = _case(tmp, 'diffdup_crash', 8)
    with patch.object(dxi, 'make_done', lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())):
        try:
            dxi.finish(out, j, 'A', A, dict(run='A'), say)
        except KeyboardInterrupt:
            pass
    assert not dxi.is_done(out, j) and dxi.finish(out, j, 'B', Bdiff, dict(run='B'), say); _final(out, j, shaA)
    assert json.loads(dxi.done_path(out, j).read_text())['token'] == 'A'; res['different_duplicate'] = 'first result kept, conflict recorded, done from its own pending'
    # 7) empty done (killed while writing an r2-style marker): not done, repaired by adoption
    out, j = _case(tmp, 'emptydone', 9); dxi._savez(out, j['file'], **A); dxi._put_json(out / 'done' / f"{j['id']}.pending.A.json", dict(sha256=shaA, run='A'))
    dxi.done_path(out, j).write_text(''); assert not dxi.is_done(out, j) and dxi.adopt(out, j, say); _final(out, j, shaA); res['empty_done'] = 'repaired'
    # 8) a partial fail record is not counted; a published file without any matching pending is a FATAL conflict (kept)
    (out / 'fail' / f"{j['id']}.zz.json").write_text('{"card": "g'); assert dxi.failed_cards(out, j) == set()
    out, j = _case(tmp, 'nopending', 10); dxi._savez(out, j['file'], **A); assert not dxi.adopt(out, j, say) and dxi.fatal(out, j) and dxi.lock.sha256(out / j['file']) == shaA
    # 9) S1 (r4, verify_audit_r3 s1_repair_sim): damaged done being repaired concurrently. A repairs the done while B,
    #    on two stale reads inside make_done, sets A's valid done aside; (a) B dies there; (b) B lives and a third
    #    adopter C runs between B's rename and B's re-link. Pending records are kept after success, so both end done.
    import sys as _sys
    for crash in (True, False):
        out, j = _case(tmp, f's1_{"crash" if crash else "third"}', 20 + crash); dxi._savez(out, j['file'], **A)
        pend = out / 'done' / f"{j['id']}.pending.A.json"; dxi._put_json(pend, dict(sha256=shaA, token='A')); dxi.done_path(out, j).write_text('')
        read, rename, n = dxi.done_rec, dxi.os.rename, [0]

        def hooked_read(o, jj):
            if _sys._getframe(1).f_code.co_name == 'make_done' and n[0] < 2:     # B's two stale reads inside make_done
                n[0] += 1
                if n[0] == 1:
                    with patch.object(dxi, 'done_rec', read), patch.object(dxi.os, 'rename', rename):
                        assert dxi.make_done(o, jj, dict(token='A'), shaA, say)          # A repairs the done (and keeps its pending)
                return None
            return read(o, jj)

        def hooked_rename(a, b):
            rename(a, b)
            if '.broken_' in str(b):
                if crash:
                    raise KeyboardInterrupt('B died after moving the repaired done aside')
                with patch.object(dxi, 'done_rec', read), patch.object(dxi.os, 'rename', rename):
                    assert dxi.adopt(out, j, say)                                          # C adopts in between
        try:
            with patch.object(dxi, 'done_rec', hooked_read), patch.object(dxi.os, 'rename', hooked_rename):
                dxi.adopt(out, j, say)
        except KeyboardInterrupt:
            pass
        assert dxi.adopt(out, j, say) and pend.exists(); _final(out, j, shaA)
    res['S1_repair'] = 'both interleavings (B dies after the rename / third adopter in between) end done, no FATAL, result unchanged'
    # S2 per-card counting (kept from r2)
    cfg = dict(jobs=dict(retries=2)); j5 = _job(11)
    for c in ('nodeA:3', 'nodeA:3', 'nodeB:3'):
        dxi._put_json(out / 'fail' / f"{j5['id']}.{uuid.uuid4().hex[:8]}.json", dict(card=c))
    assert dxi.failed_cards(out, j5) == {'nodeA:3', 'nodeB:3'} and not dxi.exhausted(out, j5, cfg)
    dxi._put_json(out / 'fail' / f"{j5['id']}.{uuid.uuid4().hex[:8]}.json", dict(card='nodeA:4')); assert dxi.exhausted(out, j5, cfg)
    return '; '.join(f'{k}: {v}' for k, v in res.items()) + '; partial fail record not counted; unmatched file -> FATAL, kept; failures per distinct card'


def test_status(tmp):
    """S5/S7: per-job progress, monotonic stall alarm with a per-job threshold, no-worker alarm, statuscheck."""
    from unittest.mock import patch
    tc = tiny_cfg(); tc['jobs'] = dict(tc['jobs'], stall_min_s=5); o2 = tmp / 'status' / 'OUT'; (o2 / 'jobs').mkdir(parents=True); J = dxi.jobs(tc, dxi.dropped(tc, o2))
    clock = [1000.]; mon = {}
    with patch.object(dxi.time, 'monotonic', lambda: clock[0]):
        dxi.status(tc, o2, 'small+emu', mon=mon, groups=('small', 'emu')); clock[0] += 10
        S = (dxi.status(tc, o2, 'small+emu', mon=mon, groups=('small', 'emu')), json.loads((o2 / 'STATUS.json').read_text()))[1]
        assert any(x.startswith('no-worker') for x in S['alarms'])
        d = dxi.claim(o2, J[0], 'w', 1800, 'T'); dxi.beat(d, 'T', dict(block=40, N=100)); dxi.status(tc, o2, 's', mon=mon); clock[0] += 3
        S = (dxi.status(tc, o2, 's', mon=mon), json.loads((o2 / 'STATUS.json').read_text()))[1]; assert not S['alarms'] and S['running'][0]['frac'] == .4
        clock[0] += 10; dxi.status(tc, o2, 's', mon=mon); S = json.loads((o2 / 'STATUS.json').read_text()); assert any(x.startswith(J[0]['id']) for x in S['alarms'])
        dxi.beat(d, 'T', dict(block=60, N=100)); dxi.status(tc, o2, 's', mon=mon); S = json.loads((o2 / 'STATUS.json').read_text()); assert not S['alarms']
    dxi.BENCH[0] = dict(configs={dxi.bench_key(J[0]): dict(s_per_block=20., s_per_record=0.)}); thr = dxi.stall_threshold(tc, J[0]); dxi.BENCH[0] = None
    assert thr == 3 * tc['jobs']['seg_max'] * 20.
    # S4 (r4): statuscheck exit codes in the order DONE -> FAILED -> FATAL -> stale -> alarms
    st0 = json.loads((o2 / 'STATUS.json').read_text()); put = lambda **kw: (o2 / 'STATUS.json').write_text(json.dumps(dict(st0, **kw)))
    codes = {}
    put(alarms=[]); codes['fresh'] = dxi.statuscheck(tc, o2)
    put(alarms=['x: no progress']); codes['alarm'] = dxi.statuscheck(tc, o2)
    put(alarms=['x'], updated_epoch=st0['updated_epoch'] - 4000); codes['stale'] = dxi.statuscheck(tc, o2)
    (o2 / 'STATUS.json').write_text('{"trunc'); codes['unreadable'] = dxi.statuscheck(tc, o2)
    j0 = J[0]; dxi.conflict(o2, j0, 'FATAL', reason='test'); put(alarms=['x']); codes['fatal'] = dxi.statuscheck(tc, o2)
    put(stage='failed', reason='boom'); codes['stage_failed'] = dxi.statuscheck(tc, o2)
    put(); (o2 / 'FAILED').write_text('Traceback\nRuntimeError: boom'); codes['FAILED'] = dxi.statuscheck(tc, o2)
    (o2 / 'DONE').write_text('x'); codes['DONE'] = dxi.statuscheck(tc, o2)
    assert codes == dict(fresh=0, alarm=4, stale=1, unreadable=1, fatal=3, stage_failed=2, FAILED=2, DONE=0), codes
    # S3 (r4): a period dropped by the stop rule loses its MPNN jobs too
    b = json.loads((HERE / 'OUT_bench' / 'bench.json').read_text()); b['total_gpu_h'] = 500.; bf = tmp / 'status' / 'bench_over.json'; bf.write_text(json.dumps(b))
    c3 = json.loads(json.dumps(CFG)); c3['stop_rule'] = dict(c3['stop_rule'], bench=str(bf)); o3 = tmp / 'status' / 'OUT3'; dr = dxi.dropped(c3, o3)
    J3 = dxi.jobs(c3, dr); assert dr['P'] == [6400] and sorted(dr['mpnn_dropped_by_stop_rule']) == [[6400, 1], [6400, 2], [6400, 3]]
    assert not any(j['P'] == 6400 for j in J3) and sum(j['role'].startswith('mpnn') for j in J3) == 18 and all(x[0] != 6400 for x in dr['mpnn_jobs'])
    return (f'progress in STATUS.json, stall alarm on the driver monotonic clock (cleared on progress), no-worker alarm, per-job threshold {thr:.0f} s = 3 x seg_max x rate; '
            f'statuscheck codes {codes}; stop rule drops P6400 incl. its 3 MPNN jobs (recorded)')


def test_ckpt_after_save(tmp):
    """S3: if saving the result fails, the checkpoint survives and the job resumes from it (on another card: S2 never
    retries a job on the card where it failed); the published result equals the uninterrupted run; checkpoint removed last."""
    cfg = tiny_cfg(); cp = tmp / 'cfg_s3.json'; cp.write_text(json.dumps(cfg)); out = tmp / 'S3' / 'OUT'; dxi.main(['plan', '--cfg', str(cp), '--out', str(out)])
    c, _ = dxi.h2h.effective_cfg(str(cp), out); jid = 'small_P80_L16'; j = next(x for x in dxi.jobs(c) if x['id'] == jid)
    orig, card = dxi._stage_tmp, dxi.card_id

    def bad(o, rel, arrs):
        if jid in rel:
            raise OSError('simulated NAS write error')
        return orig(o, rel, arrs)
    try:
        dxi._stage_tmp = bad; rc = [dxi.worker(c, out, ['small'], wait=False) for _ in range(8)]
        ck = dxi.ckpts_of(out, j); assert 75 in rc and len(ck) == 1 and not dxi.is_done(out, j) and dxi.failed_cards(out, j) == {card()}
        dxi._stage_tmp = orig; assert dxi.worker(c, out, ['small'], wait=False) == 0 and not dxi.is_done(out, j)          # not retried on the same card
        dxi.card_id = lambda: 'other:9'
        assert dxi.worker(c, out, ['small'], wait=False) == 0 and dxi.is_done(out, j) and dxi.ckpts_of(out, j) == ck   # own checkpoint removed; the failed attempt's is left for the driver
        lin = dxi.done_rec(out, j)['checkpoint_lineage']; assert any('resumed_from' in x and x['resumed_from'] == ck[0].name for x in lin) and any(x.get('token') for x in lin)   # M3
    finally:
        dxi._stage_tmp, dxi.card_id = orig, card
    one = dxi.run_driven('truth', None, 16, dxi.proto_of(c, 80), 12, 40, ('driven_xi', 'small', 'P80', 16), segmented=False)
    assert eq(one, np.load(out / j['file']), ('t', 'T') + dxi.REC + ('Sk', 'SkA')) and all(dxi.is_done(out, x) for x in dxi.jobs(c) if x['stage'] == 'small')
    return 'save failure keeps the checkpoint; job skipped on the failing card, resumed on another card, bit-identical to the uninterrupted run; own checkpoint removed after the done marker, checkpoints of other attempts untouched; checkpoint lineage (resume source, writers) in the done record'


def tiny_cfg():
    c = json.loads(json.dumps(CFG))
    c.update(periods=[dict(P=40, n=6, window_start=2, rec_every=1), dict(P=80, n=5, window_start=2, rec_every=2)], burn=40, chains=12,
             small_sizes=[8, 12, 16], sa_L=16, truth_sizes=[16, 32, 64], target_L=32, big_L=64, s_pairs=[[16, 32], [32, 64]], s_pairs_small=[[12, 16]],
             emu=dict(L=32, seeds=[1, 2, 3]), emu_big=dict(L=64, seeds=[1], P=[80], chains=6), nboot=24, n_halfsplit=6, repro=None,
             mpnn=dict(CFG['mpnn'], L=32, seeds=[1], chains=12),
             stop_rule=dict(bench=None, max_gpu_h=400, drop_emu_big=True, drop_P=[6400]))
    if not HAVE_MPNN:   # MPNN checkpoints not released: the smoke test runs without the MPNN jobs
        c['mpnn'] = None; c['kernels'] = {n: m for n, m in c['kernels'].items() if m['type'] != 'mlb'}
    c['periodic'] = dict(c['periodic'], nb=20); c['jobs'] = dict(c['jobs'], ckpt_min_s=0, seg_max=16, poll_s=1, heartbeat_s=1, min_free_gb=1)
    return c


def test_smoke(tmp):
    nm = 1 if HAVE_MPNN else 0   # MPNN jobs per period
    cfg = tiny_cfg(); cp = tmp / 'cfg_tiny.json'; cp.write_text(json.dumps(cfg, indent=1)); out = tmp / 'A' / 'OUT'; arg = ['--cfg', str(cp), '--out', str(out)]
    assert dxi.main(['plan'] + arg) == 0; J = dxi.jobs(cfg, dxi.dropped(cfg, out)); assert len(J) == 2 * (3 + 3 + 3 + nm) + 1 and len({j['id'] for j in J}) == len(J)
    try:
        dxi.main(['truth'] + arg); raise AssertionError('truth ran without LOCK.json')
    except RuntimeError as e:
        assert 'LOCK.json' in str(e)
    for s in ('jobs', 'done', 'fail'):
        (out / s).mkdir(exist_ok=True)
    d = dxi.claim(out, J[0], 'me', 1800, 't1'); assert d is not None and dxi.claim(out, J[0], 'me2', 1800, 't2') is None                   # atomic claim, live owner
    (d / 'owner.json').write_text(json.dumps(dict(host=dxi.HOST, pid=2 ** 22 - 3, token='t1')))                                                # dead owner on this host -> taken over once
    d2 = dxi.claim(out, J[0], 'me2', 1800, 't2'); assert d2 is not None and dxi.claim(out, J[0], 'me3', 1800, 't3') is None; dxi.release(d2, 't2'); d3 = dxi.claim(out, J[0], 'me3', 1800, 't3'); assert d3 is not None; dxi.release(d3, 't3')   # released -> free
    # a worker killed in the middle of an emulator job: checkpoint left behind, the next worker resumes it
    j = next(x for x in J if x['id'] == 'emu_s2_P80_L32'); p = dxi.proto_of(cfg, 80); lab = ('driven_xi', 'emu_s2', 'P80', 32); (out / 'ckpt').mkdir()
    try:
        dxi.run_driven('emu', dxi.kernel_of(cfg, 'emu_s2')[0], 32, p, 12, 40, lab, ckpt=out / 'ckpt' / f"{j['id']}.killed.pt", seg_max=16, stop_after=4)
    except dxi.Interrupted:
        pass
    assert (out / 'ckpt' / f"{j['id']}.killed.pt").exists()
    assert dxi.main(['small'] + arg) == 0 and dxi.main(['emu'] + arg) == 0 and not list((out / 'fail').iterdir()) and [p.name for p in (out / 'ckpt').iterdir()] == [f"{j['id']}.killed.pt"]
    one = dxi.run_driven('emu', dxi.kernel_of(cfg, 'emu_s2')[0], 32, p, 12, 40, lab, segmented=False); got = np.load(out / j['file'])
    assert eq(one, got, ('t', 'T') + dxi.REC + ('Sk', 'SkA')); meta = json.loads(str(got['meta'])); assert meta['net_sha256'] == CFG['kernels']['emu_s2']['sha256']
    assert got['m'].dtype == np.float32 and got['Sk'].dtype == np.float32 and got['m'].shape == (100, 12) and got['Sk'].shape == (100, 16, 9)
    assert not (out / 'truth').exists()
    dxi.main(['baseline'] + arg); dxi.main(['lock'] + arg); L1 = json.loads((out / 'LOCK.json').read_text())
    assert len(L1['predictions']) == 6 + 7 + 2 * nm + 6 + 1 and (str(HERE / 'PLAN.md') in L1['code']) == (HERE / 'PLAN.md').exists() and str(HERE / 'dxi.py') in L1['code'] and str(dxi.NEXT / 'protocol' / 'proto.py') in L1['code'] and any(k.endswith('net_emu_s3.pt') for k in L1['code'])
    assert str(dxi.P3 / 'shared/main' / 'src' / 'sim.py') in L1['code']
    try:
        dxi.main(['lock'] + arg); raise AssertionError('second lock accepted')
    except (RuntimeError, FileExistsError):
        pass
    assert dxi.main(['truth'] + arg) == 0 and (out / 'truth' / 'TRUTH_MANIFEST.json').exists()
    sha = dxi.lock.sha256(out / 'LOCK.json'); t = np.load(out / 'truth' / 'truth_P40_L32.npz'); assert str(t['lock_sha']) == sha and f'truth|{sha[:16]}' in json.loads(str(t['meta']))['rng_label']
    dxi.main(['score'] + arg); sc = json.loads((out / 'score.json').read_text()); md = (out / 'score.md').read_text()
    assert sc['lock']['ok'] and sc['truth_manifest']['ok'] and set(sc['P']) == {'40', '80'} and all(f'## Table {x}' in md for x in 'ABC')
    assert all((out / f'fig_{x}.pdf').stat().st_size > 2000 for x in 'abc')
    nan = json.loads(json.dumps(sc)); (tmp / 'fignan').mkdir()          # figure code with no defined E_xi / xi values at all (display guard)
    for r_ in nan['P'].values():
        for e_ in r_['models'].values():
            e_['E_xi']['point'] = None; e_['noise_floor']['floor']['E_xi'] = None; e_['xi'] = [None] * len(e_['xi'])
        for t_ in r_['truth'].values():
            t_['xi'] = [None] * len(t_['xi'])
    dxi.figures(nan, cfg, tmp / 'fignan'); assert (tmp / 'fignan' / 'fig_b.pdf').exists()
    mp = {'mpnn_s1_L32'} if nm else set()
    r = sc['P']['80']; assert set(r['models']) == {'emu_s1_L32', 'emu_s2_L32', 'emu_s3_L32', 'emu_s1_L64'} | mp and set(r['seed_range']) == {'emu'} | ({'mpnn'} if nm else set()) and '12_16' in r['s'] and set(r['baselines']) == {'16', '32', '64'} and 'emu_s1_32_64' in r['s']
    assert all(k in r['models']['emu_s1_L32'] for k in ('r', 'E_m2', 'E_xi', 'xi_ratio', 'm2_ratio', 'R_half_ratio', 'noise_floor', 'stationarity', 'init', 'xi_state', 'excluded_truth_valid_phases'))
    pb = r['baselines']['32']['fss_t']['paired']; assert set(pb) == {'emu_s1_L32', 'emu_s2_L32', 'emu_s3_L32'} | mp
    assert abs(pb['emu_s1_L32']['dE_m2']['point'] - (r['baselines']['32']['fss_t']['E_m2']['point'] - r['models']['emu_s1_L32']['E_m2']['point'])) < 1e-12
    assert 'paired' in r['baselines']['64']['two'] and set(r['baselines']['64']['two']['paired']) == {'emu_s1_L64'} and 'length_scale' not in r['truth']['32']
    assert abs(r['models']['emu_s1_L64']['noise_floor']['factor'] - math.sqrt((1 / 6 + 1 / 12) / (4 / 12))) < 1e-12 and abs(r['models']['emu_s1_L32']['noise_floor']['factor'] - 1 / math.sqrt(2)) < 1e-12
    assert all(k in r['baselines']['32'] for k in dxi.BASE) and r['truth']['32']['m2w']['ci95'] is not None
    # a prediction changed after the lock is detected (score refuses)
    f = out / 'pred' / 'base_P40_L32.npz'; b = f.read_bytes(); f.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
    try:
        dxi.main(['score'] + arg); raise AssertionError('tampered prediction accepted')
    except RuntimeError as e:
        assert 'integrity' in str(e)
    f.write_bytes(b)
    # automatic driver + a worker, in a second directory: (small || emu) -> baseline -> lock -> truth -> score -> DONE
    out2 = tmp / 'B' / 'OUT'; arg2 = ['--cfg', str(cp), '--out', str(out2)]; dxi.main(['plan'] + arg2); c2, cpath = dxi.h2h.effective_cfg(str(cp), out2); rc = {}
    th = threading.Thread(target=lambda: rc.update(d=dxi.driver(c2, out2, cpath, str(cp), poll=1))); th.start()
    rc['w'] = dxi.worker(c2, out2, ['small', 'emu', 'truth']); th.join(600)
    st = json.loads((out2 / 'STATUS.json').read_text())
    assert rc == dict(d=0, w=0) and (out2 / 'DONE').exists() and not (out2 / 'FAILED').exists() and st['stage'] == 'done' and st['jobs_done'] == st['jobs_total'] == 19 + 2 * nm and not list((out2 / 'ckpt').iterdir()), (rc, st)
    for jj in J:   # predictions are deterministic (same labels); the truth is not (label carries the lock digest)
        a, b = np.load(out / jj['file']), np.load(out2 / jj['file']); same = eq(a, b, ('m', 'ec', 'S10', 's1', 'Sk'))
        assert same == (jj['stage'] != 'truth'), jj['id']
        if jj['stage'] != 'truth':   # S1: deterministic npz -> identical bytes across independent runs
            assert dxi.lock.sha256(out / jj['file']) == dxi.lock.sha256(out2 / jj['file']), jj['id']
    assert dxi.driver(c2, out2, cpath, str(cp), poll=1) == 0 and dxi.worker(c2, out2, ['small', 'emu', 'truth']) == 0                # idempotent re-run
    x = sc['P']['80']['truth']['32']
    return (f"{19 + 2 * nm} jobs ({'incl. 2 MPNN' if nm else 'MPNN checkpoint not released: no MPNN jobs'}) x 2 directories; lock {len(L1['predictions'])} predictions, {len(L1['code'])} code files; resumed emulator job bit-identical; tampering detected; driver DONE; "
            f"tiny-run numbers (12 chains, not physics): window <m2> L32 P80 {x['m2w']['point']:.4f}, xi_valid_max {(x.get('xi_valid_max') or {}).get('point')}, states {x['state_counts']}, emu_s1 r {r['models']['emu_s1_L32']['r']['point']:.3f}" + (f", mpnn_s1 r {r['models']['mpnn_s1_L32']['r']['point']:.3f}" if nm else ''))


def main():
    tmp = Path(tempfile.mkdtemp(prefix='dxi_test_')); res = []; t00 = time.time()
    print(f'device {DEV} {torch.cuda.get_device_name() if DEV == "cuda" else ""}; torch {torch.__version__}; tmp {tmp}', flush=True)
    for name, fn in (('1 bitwise vs proto.run_protocol', test_bitwise), ('2 segmented == unsegmented (resume)', lambda: test_resume(tmp)), ('3 structure factor', test_structure),
                     ('4 NNLS baselines', test_nnls), ('5 I9 loop-area estimator', test_i9), ('7 B1/S1 phase states on exact spectra', test_xi_states),
                     ('8 B3/S4 publication invariants under forced interleavings', lambda: test_races(tmp)), ('9 S3 checkpoint kept until saved', lambda: test_ckpt_after_save(tmp)),
                     ('10 B2 paired contrasts and descriptive labels', test_paired), ('11 S5/S7 progress, monotonic stall alarms, statuscheck', lambda: test_status(tmp)),
                     ('12 MPNN bitwise vs mlblib runner', test_mpnn_bitwise),
                     ('6 end-to-end smoke', lambda: test_smoke(tmp))):
        t0 = time.time()
        try:
            msg = fn(); ok = True
        except Skip as e:
            print(f'SKIP {name}: {e}', flush=True); continue
        except Exception:
            msg = traceback.format_exc(); ok = False
        res.append(ok); print(f"{'PASS' if ok else 'FAIL'}  test {name}  ({time.time() - t0:.1f} s)\n      {msg}", flush=True)
    if not os.environ.get('DXI_TEST_KEEP'):
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'ALL PASS' if all(res) else 'FAILURES'}: {sum(res)}/{len(res)} passed ({12 - len(res)} skipped) in {time.time() - t00:.0f} s", flush=True)
    return 0 if all(res) else 1


if __name__ == '__main__':
    sys.exit(main())
