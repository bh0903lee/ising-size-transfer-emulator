"""Tests for wsp.py (PLAN.md 'Tests'). Synthetic data only; uses the frozen dxi.SkMeter on CPU for the record format.
Run: CUDA_VISIBLE_DEVICES= python tests_wsp.py [scratch_dir]"""
import copy
import json
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('H2H_DEVICE', 'cpu')
import numpy as np
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'driven_xi'))
import wsp  # noqa: E402
import dxi  # noqa: E402  (frozen; import only)
from proto import cycle_of, phase_curves  # noqa: E402
from h2hlib.score import strat_resample  # noqa: E402
from h2hlib.sim import coarse, coarse_energy  # noqa: E402

RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in info.items()})
    print(('PASS ' if ok else 'FAIL ') + name, {k: RES[name][k] for k in info}, flush=True)


def gauss_fields(C, B, rs):
    """Real Gaussian fields on the l x l torus with covariance C(d) (C[l, l], symmetric, PSD): E P_k = fft2(C)."""
    F = np.clip(np.fft.fft2(C).real, 0, None); l = C.shape[0]
    w = rs.standard_normal((B, l, l))
    return np.fft.ifft2(np.sqrt(F) * np.fft.fft2(w)).real


def exp_cov(l, xi):
    f = np.fft.fftfreq(l) * l; dx, dy = np.meshgrid(f, f, indexing='ij')
    return np.exp(-np.hypot(dx, dy) / xi)


def meter(y, L):
    """Record of the coarse field y [B, l, l] exactly as dxi.run_driven (m, ec via coarse_energy, SkMeter)."""
    yt = torch.as_tensor(y, dtype=torch.float32); B = yt.shape[0]
    o, sk, ska = dxi.SkMeter(L, B, chunk=64)(yt)
    rec = dict(m=yt.mean((1, 2)).numpy(), ec=coarse_energy(yt).numpy(), Sk=sk.numpy(), SkA=ska.numpy())
    rec.update({k: v.numpy() for k, v in o.items()})
    return rec


def stack(recs):
    return {k: np.stack([r[k] for r in recs]) for k in recs[0]}


# ------------------------------------------------------------------------------------------------ 1 identities

def test_identities():
    rs = np.random.RandomState(1); L, B = 32, 60; l = L // 2
    recs = []
    for _ in range(3):   # micro +-1 fields with domains: sign of a smoothed Gaussian field + flips
        g = gauss_fields(exp_cov(L, 4.0), B, rs) + 0.3 * rs.standard_normal((B, L, L)) + 0.4 * rs.choice([-1, 1], (B, 1, 1))
        x = torch.as_tensor(np.where(g > 0, 1., -1.), dtype=torch.float32)
        recs.append(meter(coarse(x).numpy(), L))
    d = stack(recs); g = wsp.Geo(L); halfA = (np.arange(B) // 3) % 2 == 0
    o = wsp.identities(d, np.arange(3), g, halfA)
    check('identities_a_to_e', o['passed'], **{k: v for k, v in o.items() if k != 'passed'})
    q, _ = wsp.spec_quants(d['Sk'], g); m2 = (d['m'].astype(np.float64) ** 2).mean(1)
    check('I_all_equals_L2m2', np.allclose(q['I_all'], L * L * m2, rtol=1e-5), max_rel=np.max(np.abs(q['I_all'] / (L * L * m2) - 1)))
    check('m2C_equals_m2', np.allclose(q['m2C'], m2, rtol=1e-5))
    # SkB reconstruction = mean over the complementary half
    y = coarse(torch.as_tensor(np.where(rs.standard_normal((B, L, L)) > 0, 1., -1.), dtype=torch.float32))
    r = meter(y.numpy(), L); full = np.fft.fft2(y.numpy().astype(np.float64)); Pk = (np.abs(full) ** 2 / l ** 2)[:, :, :l // 2 + 1]
    nA = halfA.sum(); SkB = (B * r['Sk'].astype(np.float64) - nA * r['SkA']) / (B - nA)
    check('SkB_reconstruction', np.allclose(SkB, Pk[~halfA].mean(0), rtol=1e-4, atol=1e-5), max_abs=np.max(np.abs(SkB - Pk[~halfA].mean(0))))


# ------------------------------------------------------------------------------------------------ 2 radial average

def test_radial():
    L, xi = 128, 3.0; l = L // 2; g = wsp.Geo(L); C = exp_cov(l, xi); S = np.fft.rfft2(C).real[None]
    q, prof = wsp.spec_quants(S, g)
    j = g.shell; exact = np.bincount(j[j >= 0], C.ravel()[j >= 0], g.J + 1) / g.cnt
    check('radial_exact_profile', np.allclose(prof[0], exact, atol=1e-10), max_abs=np.max(np.abs(prof[0] - exact)))
    ok = all(np.isclose(q[f'I_R{R}'][0], 4 * C.ravel()[2 * g.rho <= R].sum(), rtol=1e-10) for R in wsp.R_LIST)
    check('I_R_exact_disk_sums', ok, I_R8=q['I_R8'][0], I_all=q['I_all'][0], I_all_exact=4 * C.sum())
    # shell radius in micro units and the half-height length of exp(-r/xi): 2 xi ln 2 (micro)
    rh = q['R_half'][0]; target = 2 * xi * math.log(2)
    check('R_half_exp_kernel', abs(rh / target - 1) < 0.05, R_half=rh, target=target)
    # agreement with the frozen dxi.r_half
    check('R_half_equals_dxi_r_half', np.allclose(q['R_half'], dxi.r_half(S, l), rtol=1e-10, equal_nan=True))
    # connected lengths: C_conn = C - mean(C); zero crossing exists and lies beyond the half-height radius
    check('R_conn_ordering', q['R_conn_half'][0] < q['R_zero'][0] and q['R_conn_half'][0] <= rh + 1e-9,
          R_conn_half=q['R_conn_half'][0], R_zero=q['R_zero'][0])
    # stochastic recovery from Gaussian fields with the same covariance, through the recorded format
    rs = np.random.RandomState(2); B = 300
    r = meter(gauss_fields(C, B, rs), L); qs, ps = wsp.spec_quants(r['Sk'][None], g)
    err = np.abs(ps[0, :11] - exact[:11]).max()
    relI = max(abs(qs[f'I_R{R}'][0] / q[f'I_R{R}'][0] - 1) for R in (4, 8, 12, 16))
    check('radial_stochastic_recovery', err < 0.03 and relI < 0.1, max_abs_profile_err_r_le_20=err, max_rel_I_R_le_16=relI)


# ------------------------------------------------------------------------------------------------ 3 half-split floor

def _halves(r, B):
    nA = int(((np.arange(B) // 3) % 2 == 0).sum()); Sk = r['Sk'].astype(np.float64); SkA = r['SkA'].astype(np.float64)
    return Sk, SkA, (B * Sk - nA * SkA) / (B - nA)


def test_halfsplit():
    L, l = 32, 16; g = wsp.Geo(L); C = exp_cov(l, 2.0); rs = np.random.RandomState(3); K = 300; qn = 'I_R8'
    out = {}
    for B in (120, 480):
        lr, se2, fl = [], [], []
        for _ in range(K):
            v = []
            for _run in range(2):   # model and reference: independent runs from the same distribution
                Sk, SkA, SkB = _halves(meter(gauss_fields(C, B, rs), L), B)
                v.append([wsp.spec_quants(S[None], g)[0][qn][0] for S in (Sk, SkA, SkB)])
            (m, mA, mB), (f, fA, fB) = v
            Dm, Dr = math.log(mA / mB), math.log(fA / fB)
            lr.append(math.log(m / f)); se2.append((Dm ** 2 + Dr ** 2) / 4); fl.append(abs(Dr) / math.sqrt(2))
        lr, se2, fl = map(np.array, (lr, se2, fl))
        out[B] = dict(var_lr=np.mean(lr ** 2), mean_se2=se2.mean(), floor_rms=np.sqrt(np.mean(fl ** 2)), rms_lr=np.sqrt(np.mean(lr ** 2)),
                      cover_cons=np.mean(np.abs(lr) < wsp.T_CONS * np.sqrt(se2)), cover_t2=np.mean(np.abs(lr) < 4.302653 * np.sqrt(se2)),
                      cover_2=np.mean(np.abs(lr) < 2 * np.sqrt(se2)))
    a, b = out[120], out[480]
    check('halfsplit_variance_calibrated', 0.75 < a['mean_se2'] / a['var_lr'] < 1.33 and 0.75 < b['mean_se2'] / b['var_lr'] < 1.33,
          ratio_B120=a['mean_se2'] / a['var_lr'], ratio_B480=b['mean_se2'] / b['var_lr'])
    check('halfsplit_floor_matches_rms_logratio', 0.8 < a['floor_rms'] / a['rms_lr'] < 1.25, floor_rms=a['floor_rms'], rms_lr=a['rms_lr'])
    check('halfsplit_floor_scales_1_over_sqrtB', 0.4 < b['floor_rms'] / a['floor_rms'] < 0.6, ratio=b['floor_rms'] / a['floor_rms'])
    # r2: the interval in use is +- T_CONS se_pair (t, 1 df); equal variances here, so it over-covers (theory 0.994)
    check('halfsplit_coverage_conservative_equal_var', a['cover_cons'] >= 0.97 and a['cover_cons'] >= a['cover_t2'] > a['cover_2'],
          cover_cons=a['cover_cons'], cover_t2_r1=a['cover_t2'], cover_2=a['cover_2'])
    # unequal variances through the recorded format: model with 24 chains against a reference with 2400 (sd ratio 10)
    K = 300; hit = hit2 = 0; hm, hr = wsp.hs_scale(dict(B=24, nA=12)), wsp.hs_scale(dict(B=2400, nA=1200)); truth = None
    for _ in range(K):
        v = []
        for B in (24, 2400):
            Sk, SkA, SkB = _halves(meter(gauss_fields(C, B, rs), L), B)
            v.append([wsp.spec_quants(S[None], g)[0][qn][0] for S in (Sk, SkA, SkB)])
        (m, mA, mB), (f, fA, fB) = v; lr = math.log(m / f); se = math.hypot(math.log(mA / mB) * hm, math.log(fA / fB) * hr)
        hit += abs(lr) < wsp.T_CONS * se; hit2 += abs(lr) < 4.302653 * se
    check('halfsplit_coverage_conservative_sd_ratio_10_fields', hit / K >= 0.93 and hit2 / K < hit / K, cover_cons=hit / K, cover_t2_r1=hit2 / K)


# ------------------------------------------------------------------------------------------------ 4 design helpers and pipeline

def test_design_and_pipeline(scratch):
    p = dict(P=40, n=4, window_start=2, rec_every=1)
    t = wsp.TAU * (np.arange(p['P'] * p['n'] // wsp.TAU) + 1)
    check('cycle_of_equals_proto', np.array_equal(wsp.cycle_of(t, 40), cycle_of(t, dict(period=40))))
    check('window_equals_dxi', wsp.window(p) == dxi.window(dict(window_start=2, n_periods=4)))
    M, idx, n, phm = wsp.agg_weights(t, p)
    check('agg_counts', n[0] == 40 and n[1] == 20 and n[2] == 20 and (n[3:] == 2).all(), n=n.tolist())
    check('bin_mean_phase_inside_bin', all(b / 20 <= phm[3 + b] < (b + 1) / 20 for b in range(20)))
    rs = np.random.RandomState(7); rs2 = np.random.RandomState(7)
    check('strat_resample_equals_h2hlib', np.array_equal(wsp.strat_resample(rs, 60), strat_resample(rs2, 60)))
    # end-to-end on a synthetic OUT: truth and models drawn from the same process, 'small' sizes, a baseline,
    # a score.json in which emu_s2 fails periodic stationarity, and one unparsable file name
    od = Path(scratch) / 'OUT_synth'; (od / 'truth').mkdir(parents=True, exist_ok=True); (od / 'pred').mkdir(exist_ok=True)
    cfg = dict(name='NSYN synthetic', periods=[dict(P=40, n=4, window_start=2, rec_every=1)])
    (od / 'cfg_effective.json').write_text(json.dumps(cfg))
    for role, L, seed in (('truth', 32, 1), ('emu_s1', 32, 2), ('emu_s2', 32, 3), ('small', 8, 4), ('small', 16, 5), ('truth', 64, 6)):
        rr = np.random.RandomState(seed); B = 60; recs = []
        for k in range(len(t)):
            xi = 1.0 + 1.5 * (1 + math.sin(2 * math.pi * (t[k] - 1) / 40))   # phase-dependent correlation
            recs.append(meter(gauss_fields(exp_cov(L // 2, xi), B, rr), L))
        d = stack(recs)
        np.savez(od / ('truth' if role == 'truth' else 'pred') / f'{role}_P40_L{L}.npz', t=t, T=2.27 + 0.25 * np.sin(2 * math.pi * (t - 1) / 40), **d)
    np.savez(od / 'pred' / 'base_P40_L32.npz', t=t, fss_t=np.full(len(t), 0.01), sa=np.full(len(t), 0.02))
    np.savez(od / 'pred' / 'weird-name.npz', t=t)
    sj = od / 'score.json'
    if sj.exists():
        sj.unlink()
    try:
        wsp.collect([od]); refused = False
    except SystemExit:
        refused = True
    j0, _, _ = wsp.collect([od], allow_missing_stationarity=True)
    check('missing_score_json_refused_unless_allowed', refused and all(j['stationary'] is None for j in j0))
    ok_ = dict(passed=True, checks={}, reason=None)
    score = dict(P={'40': dict(truth={'32': dict(stationarity=ok_), '64': dict(stationarity=ok_)},
                               small={'8': dict(stationarity=ok_), '16': dict(stationarity=ok_)},
                               models={'emu_s1_L32': dict(stationarity=ok_), 'emu_s2_L32': dict(stationarity=dict(passed=False, checks={}, reason='synthetic fail'))})})
    sj.write_text(json.dumps(score))
    jobs, studies, bad = wsp.collect([od])
    check('unparsable_names_counted', bad == [f"{list(studies)[0]}/pred/weird-name.npz"], bad=bad)
    S, comps = wsp.analyse(jobs, nboot=50, n_proc=1)
    res = wsp.build(S, comps, studies, 50, bad)
    dest = Path(scratch) / 'SPAT_synth'; dest.mkdir(exist_ok=True)
    (dest / 'why_spatial.json').write_text(json.dumps(res, indent=1)); wsp.save_profiles(S, dest / 'profiles.npz')
    c = comps[0]; w = c['spectral']['I_R8']['aggs']['window']
    check('pipeline_runs', len(S) == 7 and len(comps) == 2 and res['checks']['identities_all_passed'] and studies[list(studies)[0]]['score_sha256'],
          n_runs=len(S), n_comps=len(comps), example_logratio_I_R8=w['log_ratio'], example_se=w['se'])
    cm = {c['role']: c for c in comps}
    check('stationarity_flags_compare', cm['emu_s1']['stationary_both'] is True and cm['emu_s1']['label_flag'] is None
          and cm['emu_s2']['stationary_model'] is False and cm['emu_s2']['label_flag'] == 'nonstationary'
          and res['checks']['stationarity'] == dict(runs_unknown=0, runs_failed=1, comparisons_flagged=1), st=str(res['checks']['stationarity']))
    ss = res['seed_spread'][0]
    check('seed_spread_counts_stationary_and_pools', ss['n_stationary'] == 1 and ss['q']['I_R24']['window']['pooled']['df'] == 1
          and ss['q']['I_Lm']['window']['pooled']['label'] is not None and set(ss['first_R']) == set(wsp.MAIN_AGGS))
    sd = [e for e in res['size_dependence'] if e['P'] == 40][0]
    check('size_dependence_structure_and_flags', [r['L'] for r in sd['reference']] == [8, 16, 32, 64] and len(sd['slopes']) == 3
          and len(sd['models']) == 2 and sd['baselines'][0]['I_L']['fss_t']['window'] == round(32 * 32 * 0.01, 6)
          and [m['flag'] for m in sd['models']] == [None, 'nonstationary'] and all(s['flag'] is None for s in sd['slopes']))
    sd2 = wsp.size_dependence({k: dict(v, stationary=(False if v['role'] == 'small' and v['L'] == 16 else v.get('stationary'))) for k, v in S.items()})
    check('slope_flag_either_endpoint', [s['flag'] for s in [e for e in sd2 if e['P'] == 40][0]['slopes']] == ['nonstationary', 'nonstationary', None])
    # table marks flagged cells
    import wsp_table
    md = wsp_table.tables(res)
    check('table_marks_dagger', '†' in md and 'emu_s2' in md and '† cells: 0 of' not in md.split('## 2.')[0])
    # increments add up to delta_frac; f_bg identity; nn disagreement (per chain) == spectral; first_R consistency
    e = cm['emu_s1']; inc = sum(e['increments']['window'][str(R)]['diff_frac_of_IL'] for R in wsp.R_LIST)
    check('increments_sum_to_delta_frac', abs(inc - e['spectral']['I_R64']['aggs']['window']['delta_frac_of_IL']) < 1e-4, inc=inc)
    k = [k for k in S if '|truth|' in k and k.endswith('L32')][0]; sq = S[k]['spec']['full']
    check('f_bg_identity', all(np.allclose(sq[f'Fbg_R{R}'], 1 - sq[f'Ic_R{R}'] / sq[f'I_R{R}']) for R in wsp.R_LIST))
    check('nn_disagreement_perchain_equals_spectral',
          np.allclose(S[k]['pc_point']['nn_disagree'], sq['nn_disagree'], rtol=1e-4, atol=1e-6)
          and np.allclose(S[k]['pc_point']['nn_disagree_norm'], sq['nn_disagree_norm'], rtol=1e-4, atol=1e-6),
          max_abs=np.max(np.abs(S[k]['pc_point']['nn_disagree'] - sq['nn_disagree'])))
    labs = {R: e['spectral'][f'I_R{R}']['aggs']['window']['label'] for R in wsp.R_LIST}
    fr = e['first_R']['window']
    exp_a = next((R for R in wsp.R_LIST if labs[R] not in ('consistent', None)), None)
    exp_b = next((R for R in wsp.R_LIST if labs[R] in ('deficit', 'excess')), None)
    check('first_R_definition', fr['first_nonconsistent'] == exp_a and fr['first_resolved'] == exp_b and isinstance(e['first_R']['heat_cool_agree'], bool), labels=str(labs))
    # r2b: every spectral entry carries lr +- crit se with crit = T_BOUND (SD-ratio check passed) or T_CONS (fallback), the
    # t1 interval alongside; labels follow from the interval in use
    ok_iv = True; vr = e['var_ratio']
    for q in wsp.SPEC_LOG:
        if q == 'I_all':
            continue
        for a in wsp.MAIN_AGGS:
            x = e['spectral'][q]['aggs'][a]
            if x['log_ratio'] is None or x['se'] is None:
                continue
            cr = wsp.T_BOUND if vr['ok'][wsp.AGGS.index(a)] else wsp.T_CONS
            ok_iv &= x['interval'] == (wsp.IV_BOUND if cr == wsp.T_BOUND else wsp.IV_FALLBACK) and abs(x['half_width'] - cr * x['se']) <= 2e-5 * max(1, x['half_width']) \
                and x['se_ref_df'] == 1 and x['label'] == wsp.label_iv(x['lo'], x['hi']) and abs(x['hi_t1'] - x['log_ratio'] - wsp.T_CONS * x['se']) <= 2e-5 * max(1, x['hi_t1'])
    check('spectral_entries_use_bounded_or_fallback_interval', ok_iv and all(vr['ok'][:3]) and vr['proxies'] == list(wsp.VR_PROXIES)
          and all(1 / 3 <= x <= 3 for x in vr['worst'][:3]) and e['spectral']['I_all']['aggs']['window']['interval'] == 'bootstrap'
          and res['meta']['t_cons'] == wsp.T_CONS and res['meta']['t_bound'] == wsp.T_BOUND and 't_main' not in res['meta'] and 't_bin3' not in res['meta'])
    b = e['bins']['I_R8']; bp = e['bins_perchain']['I_Lm']
    check('bins_structure', set(b) == {'log_ratio', 'se', 'flag', 'n_flagged', 'n_valid', 'expected_null_max', 'crit', 'n_fallback'} and b['n_valid'] == 20
          and b['n_flagged'] == sum(abs(x) > c_ * s_ for x, s_, c_ in zip(b['log_ratio'], b['se'], b['crit']))
          and bp['n_valid'] == 20 and bp['crit'] > 1.96 and set(e['bins_perchain']) == set(wsp.PERCHAIN), crit_sim=bp['crit'], n_flag_spec=b['n_flagged'])
    # Audit F10 through the pipeline: I_conn compared for every R and aggregate, equal to the run values; table and JSON
    cn = e['connected']; sm_, sr_ = S[[k_ for k_ in S if '|emu_s1|' in k_][0]]['spec'], S[k]['spec']; w0 = wsp.AGGS.index('window')
    okc = set(cn) == set(wsp.SPEC_DIF)
    for R in wsp.R_LIST:
        x = cn[f'Ic_R{R}']['window']
        if R >= 32 / math.sqrt(2):
            okc &= x['complete'] is True and x['diff'] is None
        else:
            d_ = sm_['full'][f'Ic_R{R}'][w0] - sr_['full'][f'Ic_R{R}'][w0]
            se_ = math.hypot((sm_['A'][f'Ic_R{R}'][w0] - sm_['B'][f'Ic_R{R}'][w0]) / 2, (sr_['A'][f'Ic_R{R}'][w0] - sr_['B'][f'Ic_R{R}'][w0]) / 2)
            okc &= bool(np.isclose(x['diff'], d_, rtol=1e-4, atol=1e-9) and np.isclose(x['se'], se_, rtol=1e-4) and x['complete'] is False
                        and (x['ratio'] is None) == x['ref_near_zero'] and x['label'] in ('deficit', 'excess', 'consistent', 'inconclusive'))
    check('F10_connected_in_pipeline_json_and_table', okc and '## 2b. Connected integral' in md and json.loads(json.dumps(res))['comparisons'][0]['connected'].keys() == cn.keys(),
          example=str({k_: cn['Ic_R8']['window'][k_] for k_ in ('diff', 'se', 'ratio', 'sign_change', 'ref_near_zero', 'label')}))
    # r2b (N14-1a): per-chain mode powers compared with the chain bootstrap; identity (f) of the record
    kk = [k_ for k_ in S if '|emu_s1|' in k_][0]; okm = all(q in e['perchain'] and e['perchain'][q]['window']['lo'] is not None for q in wsp.MODES)
    lmode = [k_ for k_ in S if '|small|' in k_ and k_.endswith('L8')][0]
    check('N14_1a_mode_powers_compared', okm and set(e['bins_perchain']) == set(wsp.PERCHAIN) and e['mode_wavelength']['S10'] == 32
          and abs(e['mode_wavelength']['S11'] - 32 / math.sqrt(2)) < 1e-4 and e['mode_wavelength']['S40'] == 8
          and S[k]['identities']['f_modes_maxrel'] < 1e-5 and 'S30' not in S[lmode]['pc_point'] and 'S20' in S[lmode]['pc_point']
          and '## 5a. Per-chain mode powers' in md and res['seed_spread'][0]['q']['S10']['window'] is not None,
          f_modes_maxrel=S[k]['identities']['f_modes_maxrel'], S10_window=str(e['perchain']['S10']['window']))
    # r2b (N14-1b): a model whose proxy spreads are 10x the reference's falls back to T_CONS, and the output says so
    mo3 = copy.deepcopy(S[kk])
    for q in mo3['lin_boot']:
        b_ = mo3['lin_boot'][q]; mo3['lin_boot'][q] = np.exp(np.log(b_.mean(1, keepdims=True)) + 10 * (np.log(b_) - np.log(b_.mean(1, keepdims=True))))
    c3 = wsp.compare(mo3, S[k]); x3 = c3['spectral']['I_R8']['aggs']['window']
    check('N14_1b_fallback_when_ratio_out_of_bound', c3['var_ratio']['n_fallback'] == len(wsp.AGGS) and x3['interval'] == wsp.IV_FALLBACK
          and abs(x3['half_width'] - wsp.T_CONS * x3['se']) < 1e-5 * max(1, x3['half_width']) and c3['connected']['Ic_R8']['window']['crit'] == wsp._f(wsp.T_CONS)
          and all(v == wsp._f(wsp.T_CONS) for v in c3['bins']['I_R8']['crit']) and e['var_ratio']['n_fallback'] == 0, worst=c3['var_ratio']['worst'][0])
    # r2b (N14-4): input and script hashes in the output
    check('N14_4_hashes_in_meta', all(res['meta']['inputs_sha256'][k_] == wsp.file_sha256(S[k_]['file']) for k_ in S)
          and all(res['runs'][k_]['sha256'] == res['meta']['inputs_sha256'][k_] for k_ in S)
          and set(res['meta']['scripts_sha256']) == {n for n in wsp.SCRIPTS if (HERE / n).exists()} and res['meta']['scripts_sha256']['wsp_plot.py'] == wsp.file_sha256(HERE / 'wsp_plot.py'))
    # r2b (N14-3): multi-seed plot bars are the seed-pooled interval (shared reference noise included), wider than the seed range
    import wsp_plot
    ser = wsp_plot.ratio_series(res, None, 32, 'emu', 'window'); (R_, mean_, lo_, hi_, n_, fl_, nf_) = next(iter(ser.values()))
    pool8 = res['seed_spread'][0]['q']['I_R8']['window']['pooled']; i8 = list(R_).index(8)
    rng_lo = min(c_['spectral']['I_R8']['aggs']['window']['log_ratio'] for c_ in comps); rng_hi = max(c_['spectral']['I_R8']['aggs']['window']['log_ratio'] for c_ in comps)
    cser = wsp_plot.conn_series(res, None, 32, 'emu', 'window'); (Rc, mc_, loc, hic, nc, nz, _) = next(iter(cser.values()))
    pc8 = res['seed_spread'][0]['connected']['Ic_R8']['window']['pooled']
    check('N14_3_plot_bars_include_shared_reference_noise', n_ == 2 and np.isclose(lo_[i8], math.exp(pool8['lo']), rtol=1e-5) and np.isclose(hi_[i8], math.exp(pool8['hi']), rtol=1e-5)
          and lo_[i8] < math.exp(rng_lo) and hi_[i8] > math.exp(rng_hi) and np.isclose(loc[list(Rc).index(8)], pc8['lo'], rtol=1e-5))
    # sign change and near-zero reference through compare() itself (run summaries with edited I_conn values)
    mo2, rf2 = copy.deepcopy(S[[k_ for k_ in S if '|emu_s1|' in k_][0]]), copy.deepcopy(S[k])
    for v in ('full', 'A', 'B'):
        mo2['spec'][v]['Ic_R8'] = -mo2['spec'][v]['Ic_R8']                       # model sign flipped
        rf2['spec'][v]['Ic_R4'] = rf2['spec'][v]['Ic_R4'] * 0 + (0.0 if v == 'full' else (1e-3 if v == 'A' else -1e-3))   # reference ~ 0
    c2 = wsp.compare(mo2, rf2)['connected']
    check('F10_compare_sign_change_and_near_zero', c2['Ic_R8']['window']['sign_change'] is True and c2['Ic_R8']['window']['ratio'] < 0
          and c2['Ic_R4']['window']['ref_near_zero'] is True and c2['Ic_R4']['window']['ratio'] is None and c2['Ic_R4']['window']['diff'] is not None)
    # dxi phase-curve route (one record per bin per cycle here): bin R_half == dxi.r_half(phase_curves(Sk))
    dd = np.load(S[k]['file'])
    ph = phase_curves(dd['t'], dd['Sk'].astype(np.float64), dict(period=40), wsp.window(p))
    mine = S[k]['spec']['full']['R_half'][3:]
    check('bins_match_dxi_phase_curves', np.allclose(mine, dxi.r_half(ph, 16), rtol=1e-6, equal_nan=True))
    sc = wsp.compare(S[k], S[k])
    check('self_comparison_unity', all(abs(sc['spectral'][q]['aggs']['window']['log_ratio'] or 0) < 1e-12 for q in wsp.SPEC_LOG))
    return dest, res


def test_helpers():
    L_ = wsp.label_iv
    check('label_rules', L_(0.01, 0.2) == 'excess' and L_(-0.3, -0.01) == 'deficit' and L_(-0.05, 0.05) == 'consistent'
          and L_(-0.2, 0.15) == 'inconclusive' and L_(None, 1) is None)
    check('hs_scale', wsp.hs_scale(dict(B=1320, nA=660)) == 0.5 and np.isclose(wsp.hs_scale(dict(B=9, nA=6)), math.sqrt(18) / 9))
    check('t_cons_is_t1', abs(wsp.T_CONS - stats.t.ppf(0.975, 1)) < 1e-5 and not hasattr(wsp, 'T_MAIN') and not hasattr(wsp, 'bin_se3'))
    rs = np.random.RandomState(11); r = np.abs(rs.standard_normal(300))
    cal = wsp.calibration({i: dict(calib_IL=dict(ratio=x)) for i, x in enumerate(r)})
    cal2 = wsp.calibration({i: dict(calib_IL=dict(ratio=2 * x)) for i, x in enumerate(r)})
    check('calibration_chi2_interval', cal['lo'] < 1 < cal['hi'] and cal2['lo'] > 1.5, cal=str(cal), cal2=str(cal2))
    # nn disagreement normalisation: 1/2 - (C10 + C01)/4 equals (2 + ec)/4 for the recorded ec (identity c)
    g = wsp.Geo(16); C = exp_cov(8, 1.5); q, _ = wsp.spec_quants(np.fft.rfft2(C).real[None], g)
    check('nn_disagree_formula', np.isclose(q['nn_disagree'][0], 0.5 - (C[1, 0] + C[0, 1]) / 4)
          and np.isclose(q['nn_disagree_norm'][0], 0.5 * (1 - (C[1, 0] + C[0, 1]) / (2 * C[0, 0]))))


# ------------------------------------------------------------------------------------------------ 5 inference (r2, Audit F09)

def test_inference():
    """Coverage of the procedures in use, by simulation: unequal variances (sd ratio 1, 10, 100) and fully correlated bins."""
    rs = np.random.RandomState(9001); N = 400000; cov, cov_r1 = {}, {}
    # (a) spectral interval: one half-split difference per run. Full-sample log estimators with sd a (model) and 1 (reference);
    #     the half-split difference D = log(Q_A / Q_B) has sd 2 x that (equal halves), se = |D| x hs_scale = |D| / 2
    for a in (0.01, 1, 10, 100):
        lr = a * rs.standard_normal(N) - rs.standard_normal(N); Dm, Dr = 2 * a * rs.standard_normal(N), 2 * rs.standard_normal(N)
        se = np.sqrt((Dm * 0.5) ** 2 + (Dr * 0.5) ** 2)
        cov[a] = float(np.mean(np.abs(lr) <= wsp.T_CONS * se)); cov_r1[a] = float(np.mean(np.abs(lr) <= 4.302653 * se))
    check('F09_spectral_interval_coverage_any_variance_ratio', all(v >= 0.948 for v in cov.values()) and cov[1] > 0.99,
          **{f'sd_ratio_{k}': v for k, v in cov.items()})
    check('F09_r1_t2_rule_undercovers', cov_r1[10] < 0.89 and cov_r1[100] < 0.87 and abs(cov_r1[1] - 0.95) < 0.003, **{f'sd_ratio_{k}': v for k, v in cov_r1.items()})
    # (b) label rule on that interval: P(deficit or excess | no difference) <= 5% for every ratio
    lev = {}
    for a in (1, 10, 100):
        lr = a * rs.standard_normal(20000) - rs.standard_normal(20000); se = np.hypot(a * rs.standard_normal(20000), rs.standard_normal(20000))
        lev[a] = float(np.mean([wsp.label_iv(x - wsp.T_CONS * s_, x + wsp.T_CONS * s_) in ('deficit', 'excess') for x, s_ in zip(lr, se)]))
    check('F09_label_level', all(v <= 0.056 for v in lev.values()), **{f'sd_ratio_{k}': v for k, v in lev.items()})
    # (c) spectral bins, 20 FULLY CORRELATED bins (identical lr and se in every bin), unequal variances: expected number
    #     of flagged bins <= 1 with wsp.bin_flags; the r1 rule (3-bin RMS se, t6) gives 2.68 at equal variances
    K = 20000; exp_new, exp_r1, dist = {}, {}, {}
    for a in (1, 10, 100):
        lr = a * rs.standard_normal(K) - rs.standard_normal(K); se = np.hypot(a * rs.standard_normal(K), rs.standard_normal(K))
        n = np.array([wsp.bin_flags(np.full(20, x), np.full(20, s_))['n_flagged'] for x, s_ in zip(lr[:4000], se[:4000])])
        exp_new[a] = float(n.mean()); dist[a] = sorted(set(n.tolist())); exp_r1[a] = float(20 * np.mean(np.abs(lr) > 2.446912 * se))
    b0 = wsp.bin_flags(np.full(20, 0.1), np.full(20, 1.))
    check('F09_bins_fully_correlated_expected_count', all(v <= 1.25 for v in exp_new.values()) and all(d == [0, 20] for d in dist.values())
          and exp_r1[1] > 2.4 and b0['expected_null_max'] == 1.0 and 'se3' not in b0,
          expected_flagged_of_20={k: round(v, 3) for k, v in exp_new.items()}, r1_rule_expected={k: round(v, 3) for k, v in exp_r1.items()},
          count_values=str(dist))
    #     independent bins with unequal variances: same bound on the expectation
    lr = 10 * rs.standard_normal((4000, 20)) - rs.standard_normal((4000, 20)); se = np.hypot(10 * rs.standard_normal((4000, 20)), rs.standard_normal((4000, 20)))
    ni = np.mean([wsp.bin_flags(x, s_)['n_flagged'] for x, s_ in zip(lr, se)])
    check('F09_bins_independent_expected_count', ni <= 1.1, expected_flagged_of_20=float(ni))
    # (d) per-chain quantities: chain bootstrap of the log ratio of means (as compare()), model and reference resampled
    #     independently, unequal variances (per-chain sd ratio 10 and 100; skewed chi-square-like data as m^2), at the
    #     production chain number B = 1320. (With B = 300 and this skew the percentile interval covers 0.91-0.92 at sd
    #     ratio 10-100: a small-sample property of the percentile bootstrap, not of the unequal variances.)
    def boot_run(x, key, nboot=400):          # x [n_agg, B] per-chain values -> point [n_agg], replicates [n_agg, nboot]
        W = wsp.boot_weights(x.shape[1], nboot, key); return x.mean(1), x @ W.T
    K = 300; cb = {}; Bc = 1320
    for a in (1, 10, 100):
        hit = 0
        for k in range(K):
            xm = 1 + 0.02 * a * (rs.standard_normal((1, Bc)) ** 2 - 1) / math.sqrt(2) if a < 100 else 1 + 0.5 * (rs.standard_normal((1, Bc)) ** 2 - 1) / math.sqrt(2)
            xr = 1 + (0.02 if a < 100 else 0.005) * (rs.standard_normal((1, Bc)) ** 2 - 1) / math.sqrt(2)
            (pm, bm), (pr, br) = boot_run(xm, ('m', a, k)), boot_run(xr, ('r', a, k))
            c = wsp.ci_of(wsp._log(pm)[0] - wsp._log(pr)[0], wsp._log(bm)[0] - wsp._log(br)[0]); hit += c['lo'] <= 0 <= c['hi']
        cb[a] = hit / K
    check('F09_perchain_bootstrap_coverage_unequal_variance', all(0.92 <= v <= 0.985 for v in cb.values()), **{f'sd_ratio_{k}': v for k, v in cb.items()})
    # (e) per-chain phase bins: simultaneous band, family-wise level with fully correlated and with independent bins, sd ratio 10,
    #     production chain number B = 1320, nboot 400, K = 1000 each: r2b (N14-4) tolerance 0.05 +- 2 SE (SE = 0.0069)
    fw = {}; Bb = 1320; K = 1000
    for kind in ('fully_correlated', 'independent'):
        anyf = 0; npw = 0
        for k in range(K):
            if kind == 'fully_correlated':
                xm = np.repeat(1 + 0.2 * rs.standard_normal((1, Bb)), 20, 0); xr = np.repeat(1 + 0.02 * rs.standard_normal((1, Bb)), 20, 0)
            else:
                xm = 1 + 0.2 * rs.standard_normal((20, Bb)); xr = 1 + 0.02 * rs.standard_normal((20, Bb))
            (pm, bm), (pr, br) = boot_run(xm, ('bm', kind, k)), boot_run(xr, ('br', kind, k))
            b = wsp.sim_band(wsp._log(pm) - wsp._log(pr), wsp._log(bm) - wsp._log(br)); anyf += b['any_flagged']; npw += b['n_pointwise']
        fw[kind] = (anyf / K, npw / K)
    se_fw = math.sqrt(0.05 * 0.95 / K)
    check('F09_perchain_bins_simultaneous_band_level', all(abs(v[0] - 0.05) <= 2 * se_fw for v in fw.values()) and all(0.7 <= v[1] <= 1.3 for v in fw.values()),
          familywise_fully_correlated=fw['fully_correlated'][0], familywise_independent=fw['independent'][0],
          pointwise_mean_fully_correlated=fw['fully_correlated'][1], pointwise_mean_independent=fw['independent'][1])
    # (f) seed-pooled interval: n = 3 seeds (between-seed sd tau), shared reference noise sd 1 estimated with 1 df (half split)
    #     or with many df (bootstrap); coverage >= 95% for any tau
    cp = {}
    for tau in (0.01, 1, 100):
        for df_ref in (1, None):
            Kp = 20000; x = tau * rs.standard_normal((Kp, 3)) - rs.standard_normal((Kp, 1)); ser = np.abs(rs.standard_normal(Kp)) if df_ref else np.ones(Kp)
            hit = 0
            for xi, sr in zip(x[:6000], ser[:6000]):
                p_ = wsp.pooled_iv(xi, float(sr), df_ref); hit += p_['lo'] <= 0 <= p_['hi']
            cp[f'tau_{tau}_dfref_{df_ref}'] = hit / 6000
    check('F09_seed_pooled_coverage', all(v >= 0.943 for v in cp.values()) and wsp.pooled_iv([0., .1, .2], 0.1, 1)['df'] == 1
          and wsp.pooled_iv([0., .1, .2], 0.1)['df'] == 2, **cp)


def _conn(Qm, QmA, QmB, Qr, QrA, QrB, IL=100., **kw):
    return wsp.conn_entry(Qm, QmA, QmB, Qr, QrA, QrB, 0.5, 0.5, IL, **kw)


def test_connected():
    """Audit F10: model-vs-reference comparison of I_conn(R): signed difference, se, conservative interval, conditional ratio."""
    e = _conn(-30., -30.2, -29.8, -20., -20.1, -19.9)                      # both negative, resolved difference
    se = math.hypot(0.4 * 0.5, 0.2 * 0.5)
    check('F10_conn_difference_and_se', np.isclose(e['diff'], -10.) and np.isclose(e['se'], se, rtol=1e-5) and np.isclose(e['lo'], -10 - wsp.T_CONS * se, rtol=1e-5)
          and np.isclose(e['diff_frac_of_IL'], -0.1) and e['label'] == 'deficit' and np.isclose(e['ratio'], 1.5) and not e['sign_change'] and not e['ref_near_zero'])
    e = _conn(5., 5.1, 4.9, -20., -20.1, -19.9)                            # sign change: ratio negative, flagged, difference positive
    check('F10_conn_sign_change', e['sign_change'] is True and e['diff'] == 25. and e['label'] == 'excess' and e['ratio'] == -0.25 and e['ref_near_zero'] is False)
    e = _conn(3., 3.1, 2.9, 0.05, 0.6, -0.5, IL=10.)                            # reference near zero: |Q_ref| <= 2 |A - B| -> no ratio
    check('F10_conn_reference_near_zero_no_ratio', e['ref_near_zero'] is True and e['ratio'] is None and np.isclose(e['diff'], 2.95) and e['label'] == 'inconclusive'
          and e['lo'] < 0 < e['hi'])
    e0 = _conn(1., 1.5, 0.5, 0., 0., 0.); e1 = _conn(10., 10.001, 9.999, 10., 10.001, 9.999, IL=1000.)
    check('F10_conn_reference_exactly_zero_and_consistent', e0['ref_near_zero'] is True and e0['ratio'] is None and e0['sign_change'] is False
          and e1['label'] == 'consistent' and e1['diff'] == 0)
    ec = _conn(1e-12, 0., 0., -1e-12, 0., 0., complete=True)
    check('F10_conn_complete_disk_not_compared', ec['complete'] is True and ec['diff'] is None and ec['label'] is None and ec['ratio'] is None)


def test_conn_consistent_rule():
    """r2b (internal audit N14-2): 'consistent' for I_conn needs half-width <= 0.1 |I_conn,ref(R)|, not <= 0.1 I_L."""
    e = _conn(2.0, 2.05, 1.95, 2.0, 2.05, 1.95, IL=1000.)       # small R: |I_conn| << I_L, 100% relative error
    r2_label = wsp.label_iv(e['frac_lo'], e['frac_hi'])          # the r2 rule on the same numbers
    e2 = _conn(200., 200.01, 199.99, 200., 200.01, 199.99, IL=1000.)
    e3 = _conn(5., 5.0001, 4.9999, 0.01, 0.02, 0.0, IL=1000.)    # reference not resolved from 0: never consistent
    check('N14_2_conn_consistent_relative_to_reference', e['label'] == 'inconclusive' and r2_label == 'consistent' and e2['label'] == 'consistent'
          and e3['ref_near_zero'] and e3['label'] in ('excess', 'inconclusive') and e['half_width_over_ref'] > 0.1,
          small_R_hw_over_ref=e['half_width_over_ref'], r2_label=r2_label)


def test_bounded():
    """r2b (internal audit N14-1): bounded-ratio critical value T_BOUND for the half-split spectral intervals."""
    from scipy import integrate, optimize

    def cov(c, a):   # exact P(|a Z1 - Z2| <= c sqrt(a^2 U^2 + V^2)): R ~ Rayleigh integrated out, angle by quadrature
        w = a * a / (a * a + 1)
        g = lambda t: math.sqrt(w * math.cos(t) ** 2 + (1 - w) * math.sin(t) ** 2)
        return integrate.quad(lambda t: c * g(t) / math.sqrt(1 + c * c * g(t) ** 2), 0, math.pi / 2, limit=200)[0] / (math.pi / 2)
    grid = np.exp(np.linspace(0, math.log(3), 200)); mc = min(cov(wsp.T_BOUND, a) for a in grid)
    c_exact = optimize.brentq(lambda c: min(cov(c, a) for a in grid) - 0.95, 3, 13, xtol=1e-7)
    check('N14_1_T_BOUND_exact', abs(c_exact - wsp.T_BOUND) < 1e-4 and abs(mc - 0.95) < 2e-5 and abs(cov(wsp.T_CONS, 1e6) - 0.95) < 1e-6
          and abs(cov(4.302653, 1.) - 0.95) < 1e-6, c_exact=c_exact, min_cov=mc, cov_ratio1=cov(wsp.T_BOUND, 1.), cov_ratio10=cov(wsp.T_BOUND, 10.))
    # Monte Carlo of the interval (Gaussian limit): >= 95% for SD ratio in [1/3, 3]; below for ratio 10 (-> fallback needed)
    rs = np.random.RandomState(31337); N = 400000; cv = {}
    for a in (1 / 3, 0.5, 1, 2, 3, 10):
        lr = a * rs.standard_normal(N) - rs.standard_normal(N); se = np.hypot(a * rs.standard_normal(N), rs.standard_normal(N))
        cv[round(a, 3)] = float(np.mean(np.abs(lr) <= wsp.T_BOUND * se))
    check('N14_1_bounded_coverage_mc', all(cv[k] >= 0.947 for k in (0.333, 0.5, 1, 2, 3)) and cv[10] < 0.93, **{f'sd_ratio_{k}': v for k, v in cv.items()})
    # the whole rule: crit chosen from a noisy proxy ratio (5% lognormal error), true ratio anywhere: coverage >= ~95%
    full = {}
    for a in (0.1, 1 / 3.3, 1 / 3, 1, 2.9, 3.3, 10, 100):
        lr = a * rs.standard_normal(N) - rs.standard_normal(N); se = np.hypot(a * rs.standard_normal(N), rs.standard_normal(N))
        prox = a * np.exp(0.05 * rs.standard_normal(N)); c = np.where((prox <= wsp.VR_BOUND) & (prox >= 1 / wsp.VR_BOUND), wsp.T_BOUND, wsp.T_CONS)
        full[round(a, 3)] = float(np.mean(np.abs(lr) <= c * se))
    check('N14_1_bounded_rule_with_checked_ratio', all(v >= 0.945 for v in full.values()), **{f'sd_ratio_{k}': v for k, v in full.items()})
    # recorded format (dxi.SkMeter): model 60 chains vs reference 300 chains (SD ratio ~ sqrt 5 = 2.24): the proxy check
    # passes and the bounded interval for I(R = 8) covers
    L, l = 32, 16; g = wsp.Geo(L); C = exp_cov(l, 2.0); qn = 'I_R8'; K = 300; hit = hit_t2 = 0; worst = []
    for k in range(K):
        v, lin = [], []
        for B in (60, 300):
            r = meter(gauss_fields(C, B, rs), L); Sk, SkA, SkB = _halves(r, B)
            v.append([wsp.spec_quants(S[None], g)[0][qn][0] for S in (Sk, SkA, SkB)])
            W = wsp.boot_weights(B, 200, ('bounded', k, B)); X = {'m2': r['m'].astype(float) ** 2, 's0': r['s0'].astype(float),
                                                                     'S10': r['S10'].astype(float), 'S11': r['S11'].astype(float)}
            lin.append(dict(lin_boot={q: (x[None] @ W.T) for q, x in X.items()}))
        (m, mA, mB), (f_, fA, fB) = v; lr = math.log(m / f_)
        se = math.hypot(math.log(mA / mB) * wsp.hs_scale(dict(B=60, nA=30)), math.log(fA / fB) * wsp.hs_scale(dict(B=300, nA=150)))
        vr = wsp.var_ratio(*lin); worst.append(vr['worst'][0]); c = vr['crit'][0]
        hit += abs(lr) <= c * se; hit_t2 += abs(lr) <= 4.302653 * se
    check('N14_1_bounded_recorded_format_60_vs_300', hit / K >= 0.93 and 1.6 < np.median(worst) < 3, cover=hit / K, cover_t2=hit_t2 / K,
          median_proxy_ratio=float(np.median(worst)))


def test_mark_R():
    """Audit F11: R = 12 on the L = 24 torus is the axis-direction maximum, not the largest minimum-image distance."""
    g = wsp.Geo(24); r = 2 * g.rho
    check('F11_R12_is_axis_maximum_not_largest', len(r) == 144 and int((r > 12 + 1e-9).sum()) == 33 and np.isclose(r.max(), 24 / math.sqrt(2))
          and np.isclose(max(abs(x) for x in 2 * np.fft.fftfreq(12) * 12), 12) and g.N[12] == 144 - 33 and not g.complete[12] and g.complete[24] and g.torus_cut[16]
          and 'axis-direction' in wsp.MARK_R[12] and 'sqrt2' in wsp.MARK_R[12] and 'max separation' not in wsp.MARK_R[12],
          n_beyond_R12=int((r > 12 + 1e-9).sum()), max_radius=float(r.max()))
    import wsp_table, wsp_plot
    txt = ''.join(Path(m.__file__).read_text() for m in (wsp, wsp_table, wsp_plot))
    check('F11_no_stale_description', 'maximum separation on the L = 24' not in txt and 'max separation on the L=24' not in txt
          and 'axis-direction' in Path(wsp_table.__file__).read_text() and 'axis-direction' in Path(wsp_plot.__file__).read_text())


def test_real_schedules():
    """Heating / cooling assignment on the real N8, N9 and N12 c0 schedules (proto.schedule; no data values)."""
    from proto import schedule
    cfgs = {'N8': HERE.parent / 'driven_xi' / 'OUT' / 'cfg_effective.json', 'N9': HERE.parent / 'driven_xi_long' / 'OUT' / 'cfg_effective.json',
            'N12c0': HERE.parent / 'driven_short_long' / 'cfg_c0.json'}
    bad = tot = 0; amp_err = 0.; per = {}
    for nm, f in cfgs.items():
        cfg = json.loads(f.read_text())
        for r in cfg['periods']:
            P = r['P']; pd = dxi.proto_of(cfg, P); Tk, rec, ts = schedule(pd)
            pw = wsp.proto_of(cfg, P); M, idx, n, _ = wsp.agg_weights(ts, pw)
            ph = wsp.phase_of(ts[idx], P); b = wsp.bin_of(ts[idx], P); slope = np.cos(2 * math.pi * ph)
            heat = np.isin(b, wsp.HEAT_BINS)
            nb = int(((heat & (slope < -1e-12)) | (~heat & (slope > 1e-12))).sum()); bad += nb; tot += len(idx)
            Tw = Tk[rec][idx]; amp_err = max(amp_err, float(np.abs(Tw - (cfg['drive']['T_mid'] + cfg['drive']['amp'] * np.sin(2 * math.pi * ph))).max()))
            per[f'{nm}_P{P}'] = dict(n=len(idx), bad=nb, min_per_bin=int(n[3:].min()))
    check('real_schedules_heat_cool_zero_misassignment', bad == 0 and amp_err < 1e-9 and tot > 0, n_records=tot, misassigned=bad,
          max_T_phase_error=amp_err, min_records_per_bin=min(v['min_per_bin'] for v in per.values()))


def main():
    scratch = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    for f in ('synth_ratio.png', 'synth_size.png', 'synth_phase.png', 'synth_phase_IL.png', 'synth_conn.png'):
        (scratch / f).unlink(missing_ok=True)
    test_identities(); test_radial(); test_halfsplit(); test_helpers(); test_inference(); test_connected(); test_conn_consistent_rule(); test_bounded()
    test_mark_R(); test_real_schedules()
    dest, res = test_design_and_pipeline(scratch)
    import wsp_plot
    wsp_plot.fig_ratio_vs_R(res, str(scratch / 'synth_ratio.png'), Ls=(32,)); wsp_plot.fig_IL_vs_L(res, str(scratch / 'synth_size.png'))
    wsp_plot.fig_phase(res, str(scratch / 'synth_phase.png'), list(res['meta']['studies'])[0], 40, 32)
    wsp_plot.fig_phase(res, str(scratch / 'synth_phase_IL.png'), list(res['meta']['studies'])[0], 40, 32, q='I_Lm')
    wsp_plot.fig_conn(res, str(scratch / 'synth_conn.png'), Ls=(32,))
    cs_ = wsp_plot.conn_series(res, None, 32, 'emu', 'window')
    check('plots_render', all((scratch / f).exists() and (scratch / f).stat().st_size > 5000 for f in ('synth_ratio.png', 'synth_size.png', 'synth_phase.png',
                                                                                                    'synth_phase_IL.png', 'synth_conn.png'))
          and len(cs_) == 1 and list(next(iter(cs_.values()))[0]) == [4, 8, 12, 16])
    (scratch / 'tests_wsp.json').write_text(json.dumps(RES, indent=1))
    nf = sum(not v['ok'] for v in RES.values())
    print(f'{len(RES) - nf}/{len(RES)} passed; synthetic output in {dest}', flush=True)
    return 1 if nf else 0


if __name__ == '__main__':
    sys.exit(main())
