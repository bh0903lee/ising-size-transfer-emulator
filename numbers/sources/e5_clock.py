"""E5 clock_rescale (does one equilibrium-autocorrelation time rescaling of the H1 model remove the H2 - H1 difference
under periodic driving?): numbers for docs/122.

Reads only frozen outputs (nothing is written):
  studies/clock_rescale/OUT/score.json            frozen clk.py score (PLAN.md r4; lock, truth manifest, clock table,
                                                       units, per-contrast table)
  studies/clock_rescale/clk_decomp_boot.json      common-seed decomposition with bootstrap (clk_decomp.py --boot,
                                                       audit full_followups_20261201 M02)
  studies/clock_rescale/DONE_FAILED_CHECK_result.json  DONE + FAILED check (done_failed_check.py)
  studies/clock_rescale/OUT/done/*.json           host / GPU / finish time of each job (GPU 3 fault check only)
  studies/local_kernel/OUT_dxi/score.json, studies/driven_short_long/OUT_c0/score.json
                                                       independent references of the same protocol (GPU 3 cross-check only)
Binding: score.binding.lock_sha256 == sha256(OUT/LOCK.json); lock and truth manifest ok; scorer sha == sha256(clk.py);
clk_decomp_boot binds score.json, LOCK, truth manifest, clk.py and clk_decomp.py by sha256 and was run with --boot;
score.json and clk_decomp_boot.json are pinned to the sha256 read when doc 122 was written.

Design (PLAN.md): structures AR4-RF5 (H1), AR4-RF5-H2 (H2), AR4-RF9, AR4-RF9-H2, model seeds 1-6 (N13 nets); arms S and S-clk
(same net, time axis rescaled by its own clock factor c from contract-0 L = 16, 24 equilibrium tau_int(m^2) ratios); drive
P = 200, 400, 1600 at L = 128, 1320 chains, fresh reference after the lock. Metrics |r| and E_m2_phase (window phase curve).
Eligibility (two-sided): a unit is steady-state iff the reference AND the model are periodic-stationary on the window.
Primary decomposition = the common-seed table of clk_decomp_boot.json, reading 'steady_state': every role on the seeds whose
four units (H1, H2, H1c, H2c) are all steady-state. Roles: raw = H2 - H1, clk = H2c - H1c, h1c = H1c - H1, h2c = H2c - H2,
int = clk - raw. Intervals: seed-level t (df = n - 1) and the chain-bootstrap 'pc' interval of the seed mean.
Keys: e5.clk.*, e5.p<P>.*, e5.d.<rf>.p<P>.<X>.<role>{,.lo,.hi,.blo,.bhi}, e5.d.<rf>.p<P>.{n,share.<X>},
e5.da.* (all units, P = 200 only), e5.x.<rf>.p<P>.<X> (H1c - H2), e5.u.* (arm means), e5.gpu3.*.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
E = 'studies/clock_rescale'
SCORE_SHA = 'e7fe79a03ee05d1969f42e347f92de9f393a637b71a9322078df1c8f3b2e166f'
DECOMP_SHA = '45e1657ac7468c95be8067208eaffbad1eba72081bd12c224f1551c83d90f990'
STRUCT = {'rf5': 'AR4-RF5', 'rf5h2': 'AR4-RF5-H2', 'rf9': 'AR4-RF9', 'rf9h2': 'AR4-RF9-H2'}
ARMS = {'h1': '', 'h2': '-H2', 'h1c': '-clk', 'h2c': '-H2-clk'}
PS = ('200', '400', '1600')
XS = {'r': 'abs_r', 'E': 'E_m2_phase'}
ROLES = {'raw': 'raw', 'clk': 'clocked', 'h1c': 'h1_clock', 'h2c': 'h2_clock', 'int': 'interaction'}
SEEDS = (1, 2, 3, 4, 5, 6)
XPIN = {'studies/local_kernel/OUT_dxi/score.json': 'd2d95262258c6d3e5e940ec7d0c6dd1e3001536c22e6014baa385841714b2fb9',
        'studies/driven_short_long/OUT_c0/score.json': '8f9329c7f95899bbf1f4659101af1f9340a4bcc41e6f650e9e4e0564698b3426',
        f'{E}/DONE_FAILED_CHECK_result.json': '64cb6d033c44434e5953f7ac25b148f8e946303c6913bd118b6065da3adfe435'}
FAULT_UTC = '2026-12-02 16:40'   # nodeA GPU 3 fell off the bus around this time (Xid 79)


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def arm_name(rf, arm):
    return f'AR4-{rf.upper()}{ARMS[arm]}'


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'e5.{k}' not in V, k
        V[f'e5.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    # ---- integrity and binding
    sp, dp = f'{E}/OUT/score.json', f'{E}/clk_decomp_boot.json'
    assert sha(sp) == SCORE_SHA, 'E5 score.json changed since doc 122'
    d = json.loads((ROOT / sp).read_text()); dc = json.loads((ROOT / dp).read_text())
    assert sha(dp) == DECOMP_SHA, 'clk_decomp_boot.json changed since doc 122'
    assert d['lock']['ok'] and d['truth_manifest']['ok'] and d['truth_manifest']['lock_match']
    assert d['binding']['lock_sha256'] == d['lock']['lock_sha256'] == sha(f'{E}/OUT/LOCK.json')
    assert d['binding']['scorer_sha256'] == sha(f'{E}/clk.py') and d['final_model_applied'] == []
    assert dc['schema'] == 'e5_clk_decomp_v1' and dc['boot'] is True and dc['score_sha256'] == SCORE_SHA
    assert dc['lock_sha256'] == d['binding']['lock_sha256'] and dc['truth_manifest_sha256'] == d['binding']['truth_manifest_sha256']
    assert dc['clk_sha256'] == sha(f'{E}/clk.py') and dc['clk_decomp_sha256'] == sha(f'{E}/clk_decomp.py')
    for p_, h_ in XPIN.items():
        assert sha(p_) == h_, f'{p_} changed since doc 122'
    chk = json.loads((ROOT / f'{E}/DONE_FAILED_CHECK_result.json').read_text())
    assert chk['verdict'] == 'no_conflict' and chk['DONE'] and not chk['FAILED'] and chk['suspect'] == []
    assert (ROOT / f'{E}/OUT/DONE').exists() and not (ROOT / f'{E}/OUT/FAILED').exists()
    assert d['nboot'] == 400 and all(len(v) == 6 for v in d['seeds'].values())
    src = f'{E}/OUT/score.json'
    srcd = f'{E}/clk_decomp_boot.json (reading steady_state, common seeds)'

    # ---- clock factors
    ck, cs = d['clock'], d['clock_by_structure']
    assert len(ck) == 24 and all(v['n_cells'] == v['n_cells_total'] == 40 and v['boot_coverage'] == 1.0 for v in ck.values())
    for t, S in STRUCT.items():
        b = cs[S]; ms = [ck[f'{S}_s{s}'] for s in SEEDS]
        put(f'clk.{t}.c', b['c_geomean'], '.3f', f'{src}: clock_by_structure.{S}.c_geomean (geometric mean over 6 seeds)')
        put(f'clk.{t}.c.lo', b['c_ci95'][0], '.3f', 'same, seed-level t interval of log c, ci95[0]'); put(f'clk.{t}.c.hi', b['c_ci95'][1], '.3f', 'same, ci95[1]')
        put(f'clk.{t}.c.min', min(m['c'] for m in ms), '.3f', f'{src}: clock.{S}_s*.c, min over seeds'); put(f'clk.{t}.c.max', max(m['c'] for m in ms), '.3f', 'same, max')
        for L in ('16', '24'):
            put(f'clk.{t}.cL{L}', float(np.exp(np.mean([np.log(m['c_by_L'][L]) for m in ms]))), '.3f', f'{src}: clock.{S}_s*.c_by_L.{L}, geometric mean over seeds')
        for k, kk in (('crit', 'critical_only'), ('l24', 'L24_only'), ('quench', 'quench_collapse')):
            put(f'clk.{t}.sens.{k}', float(np.exp(b['sensitivity'][kk]['mean'])), '.3f', f'{src}: clock_by_structure.{S}.sensitivity.{kk} (exp of the seed mean of log c; recorded, not applied)')
        put(f'clk.{t}.q1', np.mean([m['quench'][L]['rms_log_c1'] for m in ms for L in ('16', '24')]), '.3f', f'{src}: clock.{S}_s*.quench.<L>.rms_log_c1 (critical quench, c = 1), mean over seeds and L = 16, 24')
        put(f'clk.{t}.qc', np.mean([m['quench'][L]['rms_log_c'] for m in ms for L in ('16', '24')]), '.3f', 'same, rms_log_c (time axis rescaled by c)')
        put(f'clk.{t}.cellsd.min', min(m['cell_log_sd'] for m in ms), '.3f', f'{src}: clock.{S}_s*.cell_log_sd, min'); put(f'clk.{t}.cellsd.max', max(m['cell_log_sd'] for m in ms), '.3f', 'same, max')
    for t in ('rf5', 'rf9'):
        assert V[f'e5.clk.{t}.sens.quench']['v'] < V[f'e5.clk.{t}.c']['v']     # text: quench-collapse c of H1 below the applied c
        assert V[f'e5.clk.{t}.qc']['v'] < V[f'e5.clk.{t}.q1']['v']               # text: the applied c lowers the H1 quench error
    for t in ('rf5h2', 'rf9h2'):
        assert abs(V[f'e5.clk.{t}.qc']['v'] - V[f'e5.clk.{t}.q1']['v']) < 0.002   # text: H2 quench error unchanged
    allm = list(ck.values())
    put('clk.statcorr.min', min(m['static']['corr_log_tau_ratio_vs_log_m2_ratio'] for m in allm), '.2f', f'{src}: clock.*.static.corr_log_tau_ratio_vs_log_m2_ratio, min over 24 nets')
    put('clk.statcorr.max', max(m['static']['corr_log_tau_ratio_vs_log_m2_ratio'] for m in allm), '.2f', 'same, max')
    put('clk.statsd.max', max(m['static']['log_m2_ratio_sd'] for m in allm), '.3f', f'{src}: clock.*.static.log_m2_ratio_sd, max (per-cell static <m2> log ratio)')
    h1 = [ck[f'{STRUCT[t]}_s{s}'] for t in ('rf5', 'rf9') for s in SEEDS]
    h2 = [ck[f'{STRUCT[t]}_s{s}'] for t in ('rf5h2', 'rf9h2') for s in SEEDS]
    assert all(m['ci95'][1] < 1 for m in h1)                    # text: every H1 net is slow, its interval below 1
    assert all(0.97 < m['c'] < 1.03 for m in h2)                 # text: every H2 net within 3 % of 1
    put('clk.h1.n', len(h1), 'd', f'{src}: H1 nets (RF5 and RF9, 6 seeds each)')
    put('clk.h1.nL24lower', sum(m['c_by_L']['24'] < m['c_by_L']['16'] for m in h1), 'd', f'{src}: H1 nets with c(L = 24) < c(L = 16)')
    put('clk.h2.nL24lower', sum(m['c_by_L']['24'] < m['c_by_L']['16'] for m in h2), 'd', 'same, H2 nets')
    for rf in ('rf5', 'rf9'):
        q = d['clock_paired'][f'{STRUCT[rf + "h2"]}_minus_{STRUCT[rf]}']
        for k, kk in (('logc', 'log_c'), ('abslogc', 'abs_log_c')):
            put(f'clk.d.{rf}.{k}', q[kk]['mean'], '+.3f', f'{src}: clock_paired.{STRUCT[rf + "h2"]}_minus_{STRUCT[rf]}.{kk}.mean (seed-paired H2 - H1, df 5)')
            put(f'clk.d.{rf}.{k}.lo', q[kk]['ci95'][0], '+.3f', 'same, ci95[0]'); put(f'clk.d.{rf}.{k}.hi', q[kk]['ci95'][1], '+.3f', 'same, ci95[1]')
        assert q['abs_log_c']['ci95'][1] < 0                    # text: H2 is closer to c = 1 in every structure (interval below 0)

    # ---- references, noise floors and eligibility
    U = {}
    for P in PS:
        p = d['P'][P]
        assert p['truth']['stationarity']['passed']                # every reference is periodic-stationary
        put(f'p{P}.floor.r', p['noise_half_split']['r'], '.3f', f'{src}: P.{P}.noise_half_split.r (|r| noise floor)')
        put(f'p{P}.floor.E', p['noise_half_split']['E_m2_phase'], '.3f', f'{src}: P.{P}.noise_half_split.E_m2_phase')
        for n, u in p['units'].items():
            U[P, n] = u
            assert u['eligible'] == (u['class'] == 'steady_state') == u['stationarity']['passed']   # reference passed: one-sided = two-sided
    put('nunits', len(U), 'd', f'{src}: units (8 arms x 6 seeds x 3 periods)')
    put('nsteady', sum(u['eligible'] for u in U.values()), 'd', f'{src}: steady-state units (reference and model periodic-stationary)')
    fw = sorted(n for (P, n), u in U.items() if not u['eligible'])
    assert all(P == '200' for (P, n), u in U.items() if not u['eligible'])   # text: P = 400 and 1600 all steady-state
    assert fw == sorted(['AR4-RF5-H2_s3', 'AR4-RF5-H2_s4', 'AR4-RF9_s6', 'AR4-RF9-H2_s1', 'AR4-RF5-clk_s1', 'AR4-RF5-clk_s6',
                         'AR4-RF9-clk_s1', 'AR4-RF9-clk_s4'])
    assert all(not U['200', n]['stationarity']['checks']['phase_change_m'] for n in fw)   # every failure includes the m^2 phase-curve check
    put('p200.nfinite', len(fw), 'd', f'{src}: finite-window units at P = 200 (model side; phase-curve test of m^2)')
    put('p200.nfinite.w', len(fw), 'w', 'same, word')
    for rf in ('rf5', 'rf9'):
        for a in ARMS:
            put(f'p200.{rf}.{a}.nsteady', sum(U['200', f'{arm_name(rf, a)}_s{s}']['eligible'] for s in SEEDS), 'd', f'{src}: steady-state seeds of {arm_name(rf, a)} at P = 200')
    # arm means of the unit errors (steady-state seeds)
    for P in PS:
        for rf in ('rf5', 'rf9'):
            for a in ARMS:
                us = [U[P, f'{arm_name(rf, a)}_s{s}'] for s in SEEDS if U[P, f'{arm_name(rf, a)}_s{s}']['eligible']]
                put(f'u.{rf}.{a}.p{P}.r', np.mean([u['abs_r']['point'] for u in us]), '.3f', f'{src}: P.{P}.units.{arm_name(rf, a)}_s*.abs_r, mean over steady-state seeds')
                put(f'u.{rf}.{a}.p{P}.E', np.mean([u['E_m2_phase']['point'] for u in us]), '.3f', 'same, E_m2_phase')

    # arm error / noise floor at P = 400, 1600 (text of section 4.2)
    rat = lambda arms: [V[f'e5.u.{rf}.{a}.p{P}.{x}']['v'] / V[f'e5.p{P}.floor.{x}']['v'] for rf in ('rf5', 'rf9') for a in arms for P in ('400', '1600') for x in ('r', 'E')]
    put('u.h2.floorx.max', max(rat(('h2', 'h2c'))), '.1f', 'arm-mean |r|, E_m2_phase of H2 and H2c over the noise floor, P = 400, 1600: max')
    put('u.h1c.floorx.min', min(rat(('h1c',))), '.1f', 'same for H1c: min'); put('u.h1c.floorx.max', max(rat(('h1c',))), '.1f', 'same for H1c: max')
    put('u.h1.floorx.min', min(rat(('h1',))), '.1f', 'same for H1: min'); put('u.h1.floorx.max', max(rat(('h1',))), '.1f', 'same for H1: max')
    assert V['e5.u.h1c.floorx.max']['v'] < V['e5.u.h1.floorx.min']['v']

    # ---- decomposition on the common seed set (primary: steady_state; P = 200 also all_units)
    POS = {}
    for rd, pre in (('steady_state', 'd'), ('all_units', 'da')):
        for rf, RF in (('rf5', 'RF5'), ('rf9', 'RF9')):
            for P in PS:
                if rd == 'all_units' and P != '200':
                    # all units are steady-state at P = 400, 1600: both readings identical (asserted)
                    for X in XS.values():
                        a_, b_ = dc['reading']['all_units'][RF][f'P{P}|{X}'], dc['reading']['steady_state'][RF][f'P{P}|{X}']
                        assert a_['common_seeds'] == b_['common_seeds'] == list(SEEDS) and all(a_[r]['mean'] == b_[r]['mean'] for r in ROLES.values())
                    continue
                ns = set()
                for xk, X in XS.items():
                    q = dc['reading'][rd][RF][f'P{P}|{X}']; ns.add(tuple(q['common_seeds']))
                    ir = q['identity_residual']
                    assert max(ir.values()) < 1e-12
                    for rk, R in ROLES.items():
                        x = q[R]; b = f'{pre}.{rf}.p{P}.{xk}.{rk}'
                        put(b, x['mean'], '+.3f', f'{srcd if pre == "d" else dp + " (reading all_units)"}: {RF}.P{P}|{X}.{R}.mean')
                        put(f'{b}.lo', x['ci95'][0], '+.3f', 'same, seed-level t interval, ci95[0]'); put(f'{b}.hi', x['ci95'][1], '+.3f', 'same, ci95[1]')
                        put(f'{b}.blo', x['boot_ci95'][0], '+.3f', 'same, chain-bootstrap pc interval of the seed mean, ci95[0]'); put(f'{b}.bhi', x['boot_ci95'][1], '+.3f', 'same, ci95[1]')
                        POS[pre, rf, P, xk, rk] = (x['position'], x['signs_agree'])
                    if q['share_removed'] is not None:
                        put(f'{pre}.{rf}.p{P}.share.{xk}', q['share_removed'], '.2f', f'{dp}: {RF}.P{P}|{X}.share_removed (1 - clocked / raw, descriptive)')
                assert len(ns) == 1
                put(f'{pre}.{rf}.p{P}.n', len(ns.pop()), 'd', f'{dp}: {rd} {RF}.P{P}: number of common seeds')
    # text assertions on the primary table
    for rf in ('rf5', 'rf9'):
        for P in ('400', '1600'):
            for xk in XS:
                assert POS['d', rf, P, xk, 'raw'] == ('below 0', True)    # raw H2 - H1 below 0, all six seeds negative
                assert POS['d', rf, P, xk, 'h1c'] == ('below 0', True)    # clock correction lowers the H1 error, all six seeds
                assert POS['d', rf, P, xk, 'h2c'][0] == 'includes 0'      # ... and does nothing measurable to H2
                assert POS['d', rf, P, xk, 'int'][0] == 'above 0'
                exp_clk = 'below 0' if (rf, P, xk) == ('rf5', '400', 'r') else 'includes 0'
                assert POS['d', rf, P, xk, 'clk'][0] == exp_clk           # after both corrections: interval contains 0 except RF5, P = 400, |r|
    # chain-bootstrap interval of clk (seeds fixed): below 0 for RF5 P = 400 (both), RF5 P = 1600 E, RF9 P = 1600 |r|; includes 0 for RF9 P = 400 |r|, RF5 P = 1600 |r|
    bl = lambda k: V[f'e5.d.{k}.clk.bhi']['v'] < 0
    cells = [f'{rf}.p{P}.{x}' for rf in ('rf5', 'rf9') for P in ('400', '1600') for x in XS]
    neg = [k for k in cells if bl(k)]
    assert sorted(neg) == sorted(['rf5.p400.r', 'rf5.p400.E', 'rf5.p1600.E', 'rf9.p1600.r'])
    assert all(V[f'e5.d.{k}.clk.blo']['v'] <= 0 for k in cells)   # no chain interval above 0
    put('d.clk.ncell', len(cells), 'd', f'{dp}: steady_state clk cells at P = 400, 1600 (2 RF x 2 periods x 2 metrics)')
    put('d.clk.nbneg', len(neg), 'd', 'same: chain-bootstrap interval of clk below 0')
    put('d.clk.ntneg', sum(POS['d', k.split('.')[0], k.split('.')[1][1:], k.split('.')[2], 'clk'][0] == 'below 0' for k in cells), 'd', 'same: seed-level t interval below 0')
    # M1 (PLAN section 5: RF5 primary, P = 200 and 400 primary periods). Wording: removed in RF9 and at P = 1600;
    # in the primary cell RF5 P = 400 about half to three quarters removed with a residual remaining.
    sh = lambda k: V[f'e5.d.{k}']['v']
    assert 0.5 < sh('rf5.p400.share.E') < sh('rf5.p400.share.r') < 0.8 and POS['d', 'rf5', '400', 'r', 'clk'][0] == 'below 0'
    assert min(sh(f'{rf}.p{P}.share.{x}') for rf, P in (('rf9', '400'), ('rf9', '1600'), ('rf5', '1600')) for x in XS) > 0.85
    assert 0 < V['e5.d.rf5.p400.E.clk.hi']['v'] < 0.005                     # text: E interval of the primary cell only just contains 0
    for rf in ('rf5', 'rf9'):                                                    # text: P = 200 all-units diagnostic in the same direction
        for x in XS:
            g = lambda r_: V[f'e5.da.{rf}.p200.{x}.{r_}']['v']
            assert g('raw') < 0 and g('h1c') < 0 and abs(g('clk')) < abs(g('raw'))
    put('d.share.high.min', min(sh(f'{rf}.p{P}.share.{x}') for rf, P in (('rf9', '400'), ('rf9', '1600'), ('rf5', '1600')) for x in XS), '.2f',
        f'{dp}: share_removed, min over RF9 (P = 400, 1600) and RF5 P = 1600, both metrics')
    assert V['e5.d.rf5.p200.n']['v'] == 2 and V['e5.d.rf9.p200.n']['v'] == 3
    assert all(POS['d', 'rf5', '200', xk, 'raw'][0] == 'includes 0' for xk in XS)
    assert POS['d', 'rf9', '200', 'r', 'raw'][0] == 'includes 0' and POS['d', 'rf9', '200', 'E', 'raw'][0] == 'below 0'
    # the per-contrast table of score.json (clk.reading) puts RF9, P = 200, |r| raw on 4 seeds with an interval below 0;
    # on the common 3 seeds it includes 0 (the M02 issue: different seed sets per contrast)
    rr = d['reading']['steady_state']['RF9']['P200|abs_r']['raw']
    assert rr['n_seeds'] == 4 and rr['position'] == 'below 0'
    put('rdg.rf9.p200.r.raw.n', rr['n_seeds'], 'd', f'{src}: reading.steady_state.RF9.P200|abs_r.raw.n_seeds (per-contrast seed set)')
    sh = d['reading']['steady_state']['RF9']['P200|abs_r']['share_removed']
    assert sh is not None and sh > 1
    put('rdg.rf9.p200.r.share', sh, '.2f', f'{src}: reading.steady_state.RF9.P200|abs_r.share_removed (mixes seed sets)')
    put('rdg.rf9.p200.r.raw', rr['mean'], '+.3f', 'same, mean'); put('rdg.rf9.p200.r.raw.lo', rr['ci95'][0], '+.3f', 'same, ci95[0]'); put('rdg.rf9.p200.r.raw.hi', rr['ci95'][1], '+.3f', 'same, ci95[1]')

    # ---- H1c - H2 (does one rescaling bring H1 to the untreated H2?), per-contrast steady_state seed set of score.json
    for rf, RF in (('rf5', 'RF5'), ('rf9', 'RF9')):
        for P in PS:
            for xk, X in XS.items():
                q = d['P'][P]['contrasts'][f'{RF}_H1c_minus_H2'][X]['steady_state']
                b = f'x.{rf}.p{P}.{xk}'
                put(b, q['seed_t']['point'], '+.3f', f'{src}: P.{P}.contrasts.{RF}_H1c_minus_H2.{X}.steady_state.seed_t.point')
                put(f'{b}.lo', q['seed_t']['ci95'][0], '+.3f', 'same, ci95[0]'); put(f'{b}.hi', q['seed_t']['ci95'][1], '+.3f', 'same, ci95[1]')
                put(f'{b}.n', q['n_seeds'], 'd', 'same, n_seeds')
                assert q['seed_t']['ci95'][0] <= 0 <= q['seed_t']['ci95'][1]   # text: every H1c - H2 interval contains 0

    # ---- nodeA GPU 3 (fell off the bus around 16:40 UTC on 2026-12-02)
    g3 = []
    for f in (ROOT / E / 'OUT/done').glob('*.json'):
        if '.pending.' in f.name:
            continue
        r = json.loads(f.read_text())
        if (r.get('host'), r.get('gpu')) == ('nodeA', '3'):
            g3.append((r['finished_utc'], f.stem))
    assert len(g3) == 17 and max(g3)[0] < FAULT_UTC and max(g3)[1] == 'truth_P400_L128'
    put('gpu3.njobs', len(g3), 'd', f'{E}/OUT/done/*.json: jobs finished on nodeA GPU 3 (all before the fault)')
    put('gpu3.nrollout', sum(1 for t, n in g3 if '-clk_' in n), 'd', 'same: clocked drive rollouts')
    put('gpu3.nclock', sum(1 for t, n in g3 if n.startswith('clock_')), 'd', 'same: clock fits')
    # cross-check of the GPU 3 reference (P = 400, L = 128) against two independent references of the same protocol
    t = d['P']['400']['truth']
    zs = []
    for o in ('studies/local_kernel/OUT_dxi/score.json', 'studies/driven_short_long/OUT_c0/score.json'):
        assert sha(o) == XPIN[o]
        x = json.loads((ROOT / o).read_text())['P']['400']
        assert x['protocol'] == d['P']['400']['protocol']   # identical protocol (period, length, window, burn)
        for q in ('m2w', 'A'):
            a_, b_ = t[q], x['truth']['128'][q]
            zs.append(abs(a_['point'] - b_['point']) / np.hypot(a_['sd'], b_['sd']))
    assert max(zs) < 2
    put('gpu3.zmax', max(zs), '.1f', 'E5 reference P = 400, L = 128 (GPU 3) vs N16 and N12 contract-0 references of the same protocol: max |z| of window-mean m^2 and loop area')
    return V
