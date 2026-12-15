"""Transition models of prior work (site-independent convolutional networks after Gao et al., conditional diffusion model
after Tan et al.) fitted to NN data set 0 at L <= 24, small-system check, and periodic driving at L = 128 beside the
three AR4-RF5 emulator seeds on one common reference: numbers for docs/141 (internal N18 run A).

Reads only frozen outputs (nothing is written):
  studies/prior_work/OUT/SELECTION.json, OUT/GATE_TABLE.md      selection stage (fits, small-system check, choice)
  studies/prior_work/OUT/sel/D_samplercheck.json                 diffusion model: fast solvers vs the 2000-step sampler
  studies/prior_work/OUT_dxi_A/score.json                        frozen dxi score of the driven stage
  studies/prior_work/OUT_dxi_A/score_families.json               pw_post: roles renamed to families, model-vs-model pairs
  studies/prior_work/OUT_dxi_A/LOCK.json, OUT_dxi_A/truth/TRUTH_MANIFEST.json, cfg_dxi_A.json, OUT_dxi_A/done/*.json
  studies/prior_work/BENCH.md                                    measured time per L = 128 step of the 2000-step sampler
  replicate references (same three emulator nets, same windows): driven_short_long/OUT_c0 (P 200, 400),
  driven_xi_long/OUT (P 1600), local_kernel/OUT_dxi (seed 1, all P)
Binding: score.binding.lock_sha256 == sha256(LOCK.json); lock and truth manifest ok; score_families names the current
score.json by sha256 and copies its numbers (asserted); every input pinned by sha256 (values of docs/141).
Internal names -> manuscript: G-wbce = class-weighted loss, 3x3 first layer ('weighted'); G-ce = unweighted loss
('unweighted'); G-k5 = class-weighted loss, 5x5 first layer ('5x5'); D = conditional diffusion model; C4r5_s1-3 = emulator
(AR4-RF5) model seeds 1-3 (score roles emu_s7-9).
E_m2 here is the dxi E_m2 = phase-curve error (as n16). Paired contrast sign: other model minus emulator, positive
favours the emulator (TERMS rule 4; pw_post stores a - b with a = network, b = emulator: same sign).
Intervals: chain (and reference-replicate) bootstrap, conditional on the fixed training seeds.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
K = 'studies/prior_work'
PIN = {f'{K}/OUT/SELECTION.json': '04a2a1bef20db36fe74b3ced44f3d0716c0cb3e98a44614b46a9a06c9c5b765f',
       f'{K}/OUT/GATE_TABLE.md': '26dc86a8d811c588fef50c0043ec6935d1ee07a3ad041b111d4262195d019420',
       f'{K}/OUT/sel/D_samplercheck.json': '18a40a98c3bd2057eade926a20895bf0a65ae22f1f7f8d4f34b357eb9a113f1e',
       f'{K}/OUT_dxi_A/score.json': '58916a729c324b79f73b55db7619722919a8ac2ab6137ae5799ccda7b5e9049d',
       f'{K}/OUT_dxi_A/score_families.json': '4351fd42f068ed1f53bf38d727dc90ff0e72fe4e964c3affad305bbd8288242a',
       f'{K}/OUT_dxi_A/LOCK.json': 'ca06517ba6653a61467d644809a7c28cdfbe4b3faf82f38bffada031498143a4',
       f'{K}/OUT_dxi_A/truth/TRUTH_MANIFEST.json': '0179d4e637ec7171c306375afa05da084713c6e26b95bc7299da2627a907914d',
       # replicate references of the same three emulator nets (same protocol and window)
       'studies/driven_short_long/OUT_c0/score.json': '8f9329c7f95899bbf1f4659101af1f9340a4bcc41e6f650e9e4e0564698b3426',
       'studies/local_kernel/OUT_dxi/score.json': 'd2d95262258c6d3e5e940ec7d0c6dd1e3001536c22e6014baa385841714b2fb9'}
N9 = 'studies/driven_xi_long/OUT/score.json'
GV = ('G-wbce', 'G-ce', 'G-k5')                       # network variants (internal family names)
VK = {'G-wbce': 'w', 'G-ce': 'u', 'G-k5': 'k5'}       # key stems: weighted, unweighted, 5x5 first layer
EM = ('C4r5_s1', 'C4r5_s2', 'C4r5_s3')
EK = {'C4r5_s1': 'e1', 'C4r5_s2': 'e2', 'C4r5_s3': 'e3'}
PS = ('200', '400', '1600')
EXTRAP = ('fss_t', 'sa', 'two', 'cross')


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def js(p):
    return json.loads((ROOT / p).read_text())


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'pw.{k}' not in V, k
        V[f'pw.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    def rng(name, vals, fmt, s):
        put(f'{name}.min', min(vals), fmt, f'{s}, min'); put(f'{name}.max', max(vals), fmt, 'same, max')

    for p, h in PIN.items():
        assert sha(p) == h, f'{p} changed since doc 141'
    sel = js(f'{K}/OUT/SELECTION.json'); sc = js(f'{K}/OUT_dxi_A/score.json'); sf = js(f'{K}/OUT_dxi_A/score_families.json')
    cfg = js(f'{K}/cfg_dxi_A.json'); dsc = js(f'{K}/OUT/sel/D_samplercheck.json')
    assert sc['lock']['ok'] and sc['truth_manifest']['ok'] and sc['truth_manifest']['lock_match']
    assert sc['binding']['lock_sha256'] == sc['lock']['lock_sha256'] == PIN[f'{K}/OUT_dxi_A/LOCK.json']
    assert sc['binding']['truth_manifest_sha256'] == PIN[f'{K}/OUT_dxi_A/truth/TRUTH_MANIFEST.json']
    assert sc['dropped']['P'] == [] and (ROOT / K / 'OUT_dxi_A/DONE').exists() and not (ROOT / K / 'OUT_dxi_A/FAILED').exists()
    assert sf['n18']['score_json_sha256'] == PIN[f'{K}/OUT_dxi_A/score.json']
    assert sf['n18']['selection_sha256'] == PIN[f'{K}/OUT/SELECTION.json']
    RM = sf['n18']['role_map']; assert sorted(RM.values()) == sorted(GV + EM)
    for r_, f in RM.items():
        assert cfg['kernels'][r_]['family'] == f and cfg['kernels'][r_]['sha256'] == sc['net_sha256'][r_] == sf['net_sha256'][f]
    for f in GV:
        assert sel['nets'][f]['sha256'] == sel['families'][f]['chosen']['net_sha256'] == sf['net_sha256'][f]
    srcg = f'{K}/OUT/SELECTION.json'; src = f'{K}/OUT_dxi_A/score_families.json'

    # ---- small-system check (same check and tolerances as the non-neural local kernels; emulator seeds 1-3 as reference)
    ref = sel['reference']
    assert all(all(v.values()) for v in sel['active_components'].values())
    rng('gate.ref.veq', list(ref['V_eq'].values()), '.3f', f'{srcg}: reference.V_eq (emulator model seeds 1-3)')
    n16 = js('studies/local_kernel/OUT/SELECTION.json')['reference']
    assert abs(ref['val_nll_mean'] - n16['val_nll_mean']) < 1e-12   # same three nets, same validation chains as the kernels
    put('gate.ref.valnll', ref['val_nll_mean'], '.4f', f'{srcg}: reference.val_nll_mean (= local_kernel reference)')
    gall = []
    for f in GV:
        F = sel['families'][f]; c = F['chosen']; t = F['table']; b = f'gate.{VK[f]}'
        assert len(t) == 3 and not any(x['passed'] for x in t) and F['best_attempted']
        assert c['V_eq'] == min(x['V_eq'] for x in t)                 # rule: no seed passes -> smallest rollout-validation score
        put(f'{b}.np', c['n_params'], ',d', f'{srcg}: families.{f}.chosen.n_params')
        put(f'{b}.veq', c['V_eq'], '.3f', f'{srcg}: families.{f}.chosen.V_eq (seed {c["seed"]})')
        put(f'{b}.seed', c['seed'], 'd', f'{srcg}: families.{f}.chosen.seed')
        put(f'{b}.npass', sum(x['passed'] for x in t), 'd', f'{srcg}: families.{f}.table: seeds passing the check')
        put(f'{b}.ncand', len(t), 'd', 'same: model seeds')
        put(f'{b}.gap', c['val_nll_gap'], '.4f', f'{srcg}: families.{f}.chosen.val_nll_gap (validation NLL minus the emulator mean)')
        put(f'{b}.gapmin', min(x['val_nll_gap'] for x in t), '.4f', f'{srcg}: families.{f}.table val_nll_gap, min over seeds')
        put(f'{b}.dnll', 1e4 * min(x['val_nll_gap'] for x in t), '.0f', 'same x 1e4 (figure, own NLL axis)')
        put(f'{b}.dnll.sel', 1e4 * c['val_nll_gap'], '.0f', 'chosen seed val_nll_gap x 1e4 (figure tick)')
        for x in t:
            assert not any(v for L in ('L16', 'L24') for v in x['checks_full'][L]['passed'].values())   # every component fails
        gall += t
    assert sum(x['passed'] for x in gall) == 0
    put('gate.G.ncand', len(gall), 'd', f'{srcg}: network candidates (3 variants x 3 model seeds)')
    rng('gate.G.veq', [x['V_eq'] for x in gall], '.2f', f'{srcg}: V_eq of all network candidates')
    rng('gate.G.veqsel', [sel['families'][f]['chosen']['V_eq'] for f in GV], '.2f', f'{srcg}: V_eq of the chosen network seeds')
    rng('gate.G.gap', [x['val_nll_gap'] for x in gall], '.4f', f'{srcg}: val_nll_gap of all network candidates')
    put('gate.G.gapse.max', max(x['val_nll_gap_se'] for x in gall), '.4f', 'same, max paired SE')
    rng('gate.G.l24m2', [x['checks_full']['L24']['values']['E_m2'] for x in gall], '.2f', f'{srcg}: L = 24 E_m2 of all network candidates')
    tol = {x['checks_full']['L24']['thresholds']['E_m2'] for x in gall}; assert tol == {0.05}
    put('gate.tol.m2', 0.05, '.2f', f'{srcg}: checks_full.L24.thresholds.E_m2 (small-system check bound on the m^2 error)')
    assert V['pw.gate.G.gap.min']['v'] > 0
    D = sel['families']['D']; tD = D['table']
    assert len(tD) == 3 and not any(x['passed'] for x in tD) and D['chosen']['V_eq'] == min(x['V_eq'] for x in tD)
    assert all(not x['checks_full']['L24']['passed']['E_m2'] for x in tD) and all(x['sampler'] == 'em2000' for x in tD)
    put('gate.D.np', D['chosen']['n_params'], ',d', f'{srcg}: families.D.chosen.n_params')
    put('gate.D.npass', 0, 'd', f'{srcg}: families.D.table: seeds passing the check')
    put('gate.D.ncand', len(tD), 'd', 'same: model seeds')
    rng('gate.D.veq', [x['V_eq'] for x in tD], '.3f', f'{srcg}: V_eq of the three diffusion-model seeds (2000-step sampler)')
    put('gate.D.veqsel', D['chosen']['V_eq'], '.3f', f'{srcg}: families.D.chosen.V_eq')
    rng('gate.D.l24m2', [x['checks_full']['L24']['values']['E_m2'] for x in tD], '.3f', f'{srcg}: L = 24 E_m2 of the diffusion-model seeds')
    # ratios used in words (supplement): diffusion V_eq between the networks and the emulator
    assert max(x['V_eq'] for x in tD) < min(x['V_eq'] for x in gall) / 5 and min(x['V_eq'] for x in tD) > 3 * max(ref['V_eq'].values())

    # ---- diffusion model: fast solvers vs the 2000-step Euler-Maruyama sampler on the small-system check rollouts (seed 1)
    assert dsc['decision'] == 'none' and dsc['run_B'] is False and dsc['sampler_ref'] == 'em2000'
    assert dsc['candidates'] == ['dpmpp2m32', 'dpmpp2m64', 'dpmpp2m128']
    nfail, m2x, m2d, m2big = [], [], [], []
    for c in dsc['candidates']:
        rows = dsc['comparisons'][c]['rows']
        assert len(rows) == 220 and dsc['comparisons'][c]['agree'] in (False, 'False')
        nfail.append(sum(r['status'] == 'fail' for r in rows))
        m2 = [r for r in rows if r['component'] == 'm2']; assert len(m2) == 72
        m2x.append(sum(r['ci95'][0] > 0 or r['ci95'][1] < 0 for r in m2))
        m2d.append(max(abs(r['diff']) for r in m2))
        assert all(r['margin'] == 0.5 * 0.05 for r in m2)   # comparison margin = half the check bound on the m^2 error
        m2big.append(sum(abs(r['diff']) > 0.05 for r in m2))   # |relative m^2 difference| above the check bound itself
    put('sc.npts', 220, 'd', f'{K}/OUT/sel/D_samplercheck.json: comparison points per solver (m^2, U4, quench, tau at L = 16, 24)')
    put('sc.nm2', 72, 'd', 'same: m^2 points (temperatures x L = 16, 24)')
    rng('sc.m2res', m2x, 'd', 'same: m^2 points whose relative difference to the 2000-step sampler has its interval excluding zero (solvers with 32, 64, 128 evaluations)')
    rng('sc.m2d', m2d, '.2f', 'same: max |relative m^2 difference| per solver')
    assert V['pw.gate.tol.m2']['v'] == 0.05
    rng('sc.m2big', m2big, 'd', 'same: m^2 points whose |relative difference| to the 2000-step sampler exceeds the check bound on the m^2 error (0.05 = pw.gate.tol.m2), per solver')
    em = dsc['part_wall_s']['em2000']
    put('sc.em.gpuh', sum(em.values()) / 3600, '.0f', f'{K}/OUT/sel/D_samplercheck.json part_wall_s.em2000 (eq + tau + quench) / 3600: GPU-h of the 2000-step sampler for the small-system check of one model seed')
    bench = (ROOT / K / 'BENCH.md').read_text()
    m = re.search(r'\| D nf 32, EM 2000 \| ([0-9.]+) s \|', bench); assert m
    step = float(m.group(1)); nstep = 6000 + 200 * 48 // 2
    assert '10,800 kernel' in bench
    put('D.l128.gpuh', round(step * nstep / 3600, -1), '.0f', f'{K}/BENCH.md (rounded to 10): measured {step} s per L = 128 step (1320 chains) x {nstep} steps of one period-200 run / 3600 (RTX PRO 6000)')

    # ---- driven stage, L = 128
    U = {}
    for P in PS:
        p, q = sf['P'][P], sc['P'][P]
        assert p['protocol'] == q['protocol'] and p['protocol']['window_start'] == {'200': 24, '400': 16, '1600': 10}[P]
        for L in ('64', '128', '256'):
            assert q['truth'][L]['stationarity']['passed']
        put(f'p{P}.floor.E', q['noise_half_split']['128']['E_m2'], '.3f', f'{K}/OUT_dxi_A/score.json: P.{P}.noise_half_split.128.E_m2 (noise floor of the phase-curve error)')
        put(f'p{P}.ref.m2w', q['truth']['128']['m2w']['point'], '.4f', f'score.json P.{P}.truth.128.m2w (window-mean m^2 of the reference)')
        put(f'p{P}.l8.m2w', q['small']['8']['m2w']['point'], '.3f', f'score.json P.{P}.small.8.m2w (microscopic L = 8 run of the same drive)')
        for r_, f in RM.items():
            m = p['models'][f'{f}_L128']; o = q['models'][f'{r_}_L128']
            for x in ('r', 'E_m2', 'm2_ratio', 'm2w'):
                assert m[x] == o[x]
            U[f, P] = m
            b = f'{VK.get(f) or EK[f]}.p{P}'
            for x, kk, fm in (('r', 'r', '+.3f'), ('E_m2', 'E', '.3f'), ('m2_ratio', 'm2r', '.2f')):
                put(f'{b}.{kk}', m[x]['point'], fm, f'{src}: P.{P}.models.{f}_L128.{x}.point')
                put(f'{b}.{kk}.lo', m[x]['ci95'][0], fm, 'same, ci95[0]'); put(f'{b}.{kk}.hi', m[x]['ci95'][1], fm, 'same, ci95[1]')
            put(f'{b}.st', int(m['stationarity']['passed']), 'd', f'{src}: P.{P}.models.{f}_L128.stationarity.passed (reference stationary: 1 = steady-state)')
    fw = sorted(k for k, m in U.items() if not m['stationarity']['passed'])
    assert fw == [('C4r5_s1', '200')]                                  # one finite-window comparison
    put('nfinite', len(fw), 'd', 'driven units without periodic stationarity of the model (emulator seed 1, P = 200)')
    for P in PS:   # emulator: mean +- SD over the steady-state model seeds (the finite-window seed is reported separately)
        vals = [U[e, P]['r']['point'] for e in EM if U[e, P]['stationarity']['passed']]
        put(f'emu.p{P}.r.m', float(np.mean(vals)), '+.3f', f'{src}: r of the emulator seeds, steady-state units, mean')
        put(f'emu.p{P}.r.sd', float(np.std(vals, ddof=1)), '.3f', 'same, SD (ddof 1)')
        put(f'emu.p{P}.r.n', len(vals), 'd', 'same: steady-state seeds')
        for e in EM:
            put(f'{EK[e]}.p{P}.absr', abs(U[e, P]['r']['point']), '.3f', f'|r| of {e} (figure)')
        for f in GV:
            put(f'{VK[f]}.p{P}.absr', abs(U[f, P]['r']['point']), '.3f', f'|r| of {f} (figure)')
    G = [(f, P) for f in GV for P in PS]; E_ = [(e, P) for e in EM for P in PS]
    rng('G.m2r', [U[k]['m2_ratio']['point'] for k in G], '.0f', f'{src}: window-mean m^2 ratio (model / reference) of the networks, all P')
    rng('G.m2r.p200400', [U[f, P]['m2_ratio']['point'] for f in GV for P in ('200', '400')], '.0f', 'same, P = 200, 400')
    rng('G.m2r.p1600', [U[f, '1600']['m2_ratio']['point'] for f in GV], '.0f', 'same, P = 1600')
    rng('G.m2w', [U[k]['m2w']['point'] for k in G], '.2f', f'{src}: window-mean m^2 of the networks')
    assert min(U[k]['m2w']['point'] for k in G) > 0.6 and all(abs(V[f'pw.p{P}.l8.m2w']['v'] - 0.634) < 5e-4 for P in PS)
    rng('G.E', [U[k]['E_m2']['point'] for k in G], '.1f', f'{src}: phase-curve error of the networks')
    rng('emu.E', [U[k]['E_m2']['point'] for k in E_], '.3f', f'{src}: phase-curve error of the emulator seeds (all units)')
    rng('emu.m2r', [U[k]['m2_ratio']['point'] for k in E_], '.2f', f'{src}: window-mean m^2 ratio of the emulator seeds')
    rng('G.r.p200', [U[f, '200']['r']['point'] for f in GV], '+.2f', f'{src}: r of the networks, P = 200')
    rng('G.r.p400', [U[f, '400']['r']['point'] for f in GV], '+.2f', 'same, P = 400')
    rng('G.r.p1600', [U[f, '1600']['r']['point'] for f in GV], '+.2f', 'same, P = 1600')
    assert all(U[f, P]['r']['ci95'][0] > 0 for f in GV for P in ('200', '400')) and all(U[f, '1600']['r']['ci95'][1] < 0 for f in GV)
    assert all(U[k]['m2_ratio']['ci95'][0] > 10 for k in G) and all(U[e, P]['r']['point'] < 0 for e, P in E_)

    # ---- paired contrasts network - emulator (seed-wise and with the seed mean), and between network variants
    seed, pool, gg = [], [], []
    for P in PS:
        for n, x in sf['P'][P]['model_pairs'].items():
            a, b_ = x['a'], x['b']
            for key in ('dE_m2', 'd_abs_r'):
                y = x[key]
                if a in GV and b_ in EM:
                    seed.append((P, a, b_, key, y['ci95'][0] > 0, x['eligibility']['scope']))
                elif a in GV and b_.startswith('C4r5 (pooled'):
                    pool.append((P, a, key, y['ci95'][0] > 0, x['eligibility']['scope']))
                else:
                    assert a in GV and b_ in GV
                    gg.append((P, a, b_, key, y['point']))
            if a in GV and b_ in EM:
                assert (x['eligibility']['scope'] == 'steady_state') == ((b_, P) != ('C4r5_s1', '200'))
    assert len(seed) == 54 and len(pool) == 18 and len(gg) == 12
    assert all(s[4] for s in seed) and all(s[3] for s in pool)        # every interval above zero (network farther)
    put('ctr.n', len(seed), 'd', f'{src}: P.<P>.model_pairs network vs emulator seed (3 variants x 3 seeds x 3 periods x 2 metrics)')
    put('ctr.nss', sum(s[5] == 'steady_state' for s in seed), 'd', 'same: steady-state contrasts')
    put('ctr.nfw', sum(s[5] != 'steady_state' for s in seed), 'd', 'same: finite-window contrasts (emulator seed 1, P = 200)')
    put('ctr.npool', len(pool), 'd', f'{src}: contrasts with the mean of the three emulator seeds (all intervals above zero)')
    dE = [sf['P'][s[0]]['model_pairs'][f'{s[1]}_vs_{s[2]}']['dE_m2']['point'] for s in seed if s[3] == 'dE_m2']
    rng('ctr.dE', dE, '.2f', f'{src}: phase-curve error contrast network - emulator seed')
    put('gg.dE.absmax', max(abs(g[4]) for g in gg if g[3] == 'dE_m2'), '.3f', f'{src}: max |phase-curve error difference| between network variants (weighting, 5x5 first layer)')
    assert V['pw.gg.dE.absmax']['v'] < 0.03 < 2.5 < V['pw.ctr.dE.min']['v']

    # ---- paired contrasts with the four small-system extrapolations (steady-state units, both error metrics)
    lab = {'G': [], 'emu': []}
    for P in PS:
        for bn in EXTRAP:
            Bq = sc['P'][P]['baselines']['128'][bn]
            assert Bq['stationarity_m'] is True                     # every extrapolation curve periodic-stationary
            for r_, f in RM.items():
                if not U[f, P]['stationarity']['passed']:
                    continue
                pr = Bq['paired'][f'{r_}_L128']
                lab['G' if f in GV else 'emu'] += [(pr['dE_m2']['label'], 'E'), (pr['d_abs_r']['label'], 'r')]
    put('base.emu.n', len(lab['emu']), 'd', f'{K}/OUT_dxi_A/score.json: P.<P>.baselines.128.<b>.paired.<emulator>_L128, steady-state units, 2 metrics')
    put('base.emu.nworse', sum(l == 'baseline worse' for l, _ in lab['emu']), 'd', 'same: extrapolation farther from the reference')
    assert V['pw.base.emu.n']['v'] == V['pw.base.emu.nworse']['v'] == 64
    gE = [l for l, m_ in lab['G'] if m_ == 'E']; gr = [l for l, m_ in lab['G'] if m_ == 'r']
    put('base.G.nE', len(gE), 'd', 'same, networks, phase-curve error contrasts')
    put('base.G.nEbetter', sum(l == 'baseline better' for l in gE), 'd', 'same: extrapolation closer to the reference')
    assert V['pw.base.G.nE']['v'] == V['pw.base.G.nEbetter']['v'] == 36
    put('base.G.nr.better', sum(l == 'baseline better' for l in gr), 'd', 'networks, |r| contrasts: extrapolation closer')
    put('base.G.nr.worse', sum(l == 'baseline worse' for l in gr), 'd', 'same: extrapolation farther')
    put('base.G.nr.unres', sum(l not in ('baseline better', 'baseline worse') for l in gr), 'd', 'same: interval includes zero')

    # ---- replicate references: the same three emulator nets on independent references (same protocol and window)
    S = {'N12': js('studies/driven_short_long/OUT_c0/score.json'), 'N9': js(N9), 'N16': js('studies/local_kernel/OUT_dxi/score.json')}
    role = {e: [r_ for r_, f in RM.items() if f == e][0] for e in EM}
    zs = []
    for P in PS:
        for i, e in enumerate(EM, 1):
            ma = sc['P'][P]['models'][f'{role[e]}_L128']
            for s_, rb in (('N12', f'emu_s{i}'), ('N9', f'emu_s{i}'), ('N16', 'emu_s9' if i == 1 else None)):
                if rb is None or P not in S[s_]['P'] or f'{rb}_L128' not in S[s_]['P'][P]['models']:
                    continue
                pb = S[s_]['P'][P]
                if pb['protocol'] != sc['P'][P]['protocol']:
                    continue                                          # other window: not a replicate
                mb = pb['models'][f'{rb}_L128']
                for x in ('r', 'E_m2', 'm2_ratio'):
                    zs.append((ma[x]['point'] - mb[x]['point']) / np.hypot(ma[x]['sd'], mb[x]['sd']))
    assert len(zs) == 36
    put('rep.n', len(zs), 'd', 'replicate comparisons (r, phase-curve error, window-mean m^2 ratio) of the emulator seeds against the second-half, period-scan and kernel references of the same window')
    put('rep.within', int(sum(abs(z) < 1.96 for z in zs)), 'd', 'same: |z| < 1.96 (difference within the combined 95% interval)')
    put('rep.zmax', max(abs(z) for z in zs), '.2f', 'same: max |z|')
    zout = sorted(abs(z) for z in zs if abs(z) >= 1.96); assert len(zout) == len(zs) - V['pw.rep.within']['v'] == 2
    put('rep.zout.min', zout[0], '.2f', 'same: smaller |z| of the two comparisons outside the combined 95% interval (the larger = rep.zmax)')
    tz = []
    for P in PS:
        ta = sc['P'][P]['truth']['128']['m2w']
        for s_ in ('N12', 'N9', 'N16'):
            if P in S[s_]['P'] and S[s_]['P'][P]['protocol'] == sc['P'][P]['protocol']:
                tb = S[s_]['P'][P]['truth']['128']['m2w']
                tz.append((P, s_, (ta['point'] - tb['point']) / np.hypot(ta['sd'], tb['sd'])))
    assert len(tz) == 6
    z9 = [z for P, s_, z in tz if s_ == 'N9'][0]
    put('rep.ref.z1600', z9, '+.2f', 'window-mean m^2 of the L = 128 reference at P = 1600: this reference vs the period-scan reference, z')
    put('rep.ref.zother', max(abs(z) for P, s_, z in tz if s_ != 'N9'), '.2f', 'same, max |z| over the other five reference pairs (P = 200, 400 second-half runs; kernel reference)')
    assert abs(z9) < 1.96 and V['pw.rep.ref.zother']['v'] < 1.96

    # ---- cost of the L = 128 stage (done records)
    tot = 0.0; n = 0
    for f in (ROOT / K / 'OUT_dxi_A/done').glob('*.json'):
        if '.pending.' in f.name:
            continue
        r = json.loads(f.read_text()); assert r['device'].startswith('NVIDIA RTX PRO 6000 Blackwell'); tot += r['seconds_this_attempt']; n += 1
    assert n == 36
    put('gpuh', tot / 3600, '.1f', f'{K}/OUT_dxi_A/done/*.json seconds_this_attempt / 3600 (36 jobs, RTX PRO 6000 Blackwell; selection stage not timed)')
    return V


if __name__ == '__main__':
    for k, e in sorted(values().items()):
        print(k, format(e['v'], e['fmt']) if e['fmt'] not in ('w',) else e['v'])
