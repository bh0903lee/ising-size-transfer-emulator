"""N16 local_kernel (non-neural local autoregressive kernels B0-B4c fitted to the contract-0 data, small-system gate,
then periodic driving at L = 128 next to the C4r5 emulator on the same reference): numbers for docs/123.

Reads only frozen outputs (nothing is written):
  studies/local_kernel/OUT/SELECTION.json, OUT/GATE_TABLE.md   selection stage (lk.py select; fit and gate records)
  studies/local_kernel/OUT_dxi/score.json                      frozen dxi score of the driven stage (via lk_dxi.py)
  studies/local_kernel/OUT_dxi/score_families.json             lk_post.py: roles renamed to families, two-sided
                                                                   eligibility, model-vs-model pairs (lk_pair.py)
  studies/local_kernel/cfg_dxi.json                            role map, selection sha256
  studies/local_kernel/OUT_dxi/done/*.json                     host / GPU / finish time (GPU 3 fault check only)
  studies/clock_rescale/OUT/score.json, studies/driven_short_long/OUT_c0/score.json, studies/driven_xi/OUT/score.json
                                                                   independent runs of the same protocols (GPU 3 cross-check only)
Binding: score.binding.lock_sha256 == sha256(OUT_dxi/LOCK.json); lock and truth manifest ok; score_families names the
current score.json by sha256 and copies its numbers (asserted for r, E_m2, m2_ratio of every model); cfg_dxi and
score_families name the current SELECTION.json; score.json, score_families.json, SELECTION.json and GATE_TABLE.md are
pinned to the sha256 read when doc 123 was written.

E_m2 here is the dxi E_m2 = E_m2_phase (window phase curve; the N8 / N9 / N12 definition), not the full-record E^log of
the manuscript's tab:protocol. Model fits use one frame-sample seed per family; all intervals are chain bootstrap (400).
Eligibility (two-sided): steady-state iff the reference of the same size AND the model are periodic-stationary on the window.
Keys: n16.gate.*, n16.<fam>.p<P>.{r,r.lo,r.hi,E,E.lo,E.hi,m2r,st}, n16.pair.<a>_<b>.p<P>.{dE,dr}{,.lo,.hi}, n16.base.*,
n16.gpu3.*, ranges and counts below.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
K = 'studies/local_kernel'
PIN = {f'{K}/OUT_dxi/score.json': 'd2d95262258c6d3e5e940ec7d0c6dd1e3001536c22e6014baa385841714b2fb9',
       f'{K}/OUT_dxi/score_families.json': 'bc10e794c4eb2b2baed2f0c41076850bbc4308ed1da0c99eda35e820d4083c24',
       f'{K}/OUT/SELECTION.json': 'd6ad734dcc9f29ceec114ae963704041d92551ad3feb14a979c068f507541873',
       f'{K}/OUT/GATE_TABLE.md': '124faba66a28e5cf9766ef3fa247a0684c1c2b631e23dcd673309fac8958aec9',
       f'{K}/OUT/EXPANSION.json': 'b3c332857e707d2d3d7dbcc5fb6210f1b55f88c081dfd853cd84abcf12409d49',
       # cross-study reads (GPU 3 cross-check, old parametric kernels)
       'studies/clock_rescale/OUT/score.json': 'e7fe79a03ee05d1969f42e347f92de9f393a637b71a9322078df1c8f3b2e166f',
       'studies/driven_short_long/OUT_c0/score.json': '8f9329c7f95899bbf1f4659101af1f9340a4bcc41e6f650e9e4e0564698b3426',
       'studies/driven_xi/OUT/score.json': '83f0d1fb082b309bdb217dce009e9986c648b618b17d8729215dc505d0de376a',
       'studies/protocol/MAIN_OUT/score.json': '9fb394232c94b801b65f4cfaebd265cfb1fc787f092e83b3d7510cd1824e3ba1'}
FAMS = ('B0', 'B1', 'B2', 'B3', 'B3p', 'B4', 'B4c')
DRIVEN = ('B1', 'B2', 'B3', 'B3p', 'B4', 'B4c', 'C4r5')
PS = ('200', '400', '1600')
FAULT_UTC = '2026-12-02 16:40'   # nodeA GPU 3 fell off the bus around this time (Xid 79)


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'n16.{k}' not in V, k
        V[f'n16.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    for p, h in PIN.items():
        assert sha(p) == h, f'{p} changed since doc 123'
    sc = json.loads((ROOT / f'{K}/OUT_dxi/score.json').read_text())
    sf = json.loads((ROOT / f'{K}/OUT_dxi/score_families.json').read_text())
    sel = json.loads((ROOT / f'{K}/OUT/SELECTION.json').read_text())
    cfg = json.loads((ROOT / f'{K}/cfg_dxi.json').read_text())
    assert sc['lock']['ok'] and sc['truth_manifest']['ok'] and sc['truth_manifest']['lock_match']
    assert sc['binding']['lock_sha256'] == sc['lock']['lock_sha256'] == sha(f'{K}/OUT_dxi/LOCK.json')
    assert sc['dropped']['P'] == [] and (ROOT / f'{K}/OUT_dxi/DONE').exists() and not (ROOT / f'{K}/OUT_dxi/FAILED').exists()
    assert sf['n16']['score_json_sha256'] == PIN[f'{K}/OUT_dxi/score.json']
    assert sf['n16']['selection_sha256'] == cfg['selection_sha256'] == PIN[f'{K}/OUT/SELECTION.json']
    RM = cfg['role_map']; assert sf['n16']['role_map'] == RM and sorted(RM.values()) == sorted(DRIVEN)
    assert all(sc['net_sha256'][r] == sf['net_sha256'][f] for r, f in RM.items())
    srcg = f'{K}/OUT/SELECTION.json'
    src = f'{K}/OUT_dxi/score_families.json'

    # ---- selection stage: fit and small-system gate
    ref = sel['reference']
    assert all(ref['passed_all'].values()) and all(all(v.values()) for v in sel['active_components'].values())
    put('gate.ref.veq.min', min(ref['V_eq'].values()), '.3f', f'{srcg}: reference.V_eq (emulator checkpoints emu_s1-s3), min')
    put('gate.ref.veq.max', max(ref['V_eq'].values()), '.3f', 'same, max')
    put('gate.ref.valnll', ref['val_nll_mean'], '.4f', f'{srcg}: reference.val_nll_mean')
    put('gate.ref.np', 46085, ',d', f'{K}/OUT/GATE_TABLE.md: params of the C4r5 reference checkpoints')
    assert '| emu_s1 (C4r5) | 46085 |' in (ROOT / f'{K}/OUT/GATE_TABLE.md').read_text()
    allc = [c for f in FAMS for c in sel['families'][f]['table']]
    assert all(c['converged'] for c in allc) and sel['unconverged'] == [] and sel['expansion_needed'] == {}
    put('gate.ncand', len(allc), 'd', f'{srcg}: candidates (7 families x lam grid, with the one-step edge expansions)')
    put('gate.npass', sum(c['passed'] for c in allc), 'd', 'same: candidates that pass every active gate component')
    passed = []
    for f in FAMS:
        F = sel['families'][f]; c = F['chosen']; t = F['table']
        b = f'gate.{f}'
        put(f'{b}.np', c['n_params'], ',d', f'{srcg}: families.{f}.chosen.n_params')
        put(f'{b}.lam', c['lam'], 'g', f'{srcg}: families.{f}.chosen.lam')
        put(f'{b}.veq', c['V_eq'], '.3f', f'{srcg}: families.{f}.chosen.V_eq')
        put(f'{b}.gap', c['val_nll_gap'], '.4f', f'{srcg}: families.{f}.chosen.val_nll_gap (validation NLL minus the emulator reference mean)')
        put(f'{b}.gap.se', c['val_nll_gap_se'], 'x1', 'same, SE (paired, stratified by entry)')
        put(f'{b}.gapmin', min(x['val_nll_gap'] for x in t), '.4f', f'{srcg}: families.{f}.table[*].val_nll_gap, min over lam')
        put(f'{b}.npass', sum(x['passed'] for x in t), 'd', f'{srcg}: families.{f}.table: candidates passing the gate')
        put(f'{b}.ncand', len(t), 'd', 'same: candidates')
        nfail = sum(not v for L in ('L16', 'L24') for v in c['checks_full'][L]['passed'].values())
        put(f'{b}.nfailcomp', nfail, 'd', f'{srcg}: families.{f}.chosen.checks_full: failed components of 8 (E_U4, E_m2, E_q, E_tau at L = 16, 24)')
        if c['passed']:
            passed.append(f)
        assert c['passed'] == (not F.get('best_attempted'))
    assert passed == ['B1', 'B2', 'B3', 'B3p']                                      # text: four families pass, B0, B4, B4c do not
    assert all(V[f'n16.gate.{f}.nfailcomp']['v'] == 8 and V[f'n16.gate.{f}.npass']['v'] == 0 for f in ('B0', 'B4', 'B4c'))  # fail every component at every lam
    gm = [V[f'n16.gate.{f}.gapmin']['v'] for f in ('B0', 'B1', 'B2', 'B3', 'B3p')]
    assert all(a > b for a, b in zip(gm, gm[1:]))                                  # text: the ladder lowers the validation NLL gap at every step
    assert min(V[f'n16.gate.{f}.gap']['v'] for f in ('B4', 'B4c')) > V['n16.gate.B0.gap']['v']   # no-new-value kernels: larger gap than B0
    put('gate.B0.veq.ratio', V['n16.gate.B0.veq']['v'] / np.mean(list(ref['V_eq'].values())), '.0f', 'chosen B0 V_eq / mean V_eq of the three emulator checkpoints')
    # B3p: every smaller lam fails E_tau (text), so the gate picks lam = 1e-3
    t3 = sel['families']['B3p']['table']
    assert all((not x['passed']) and any(not x['checks_full'][L]['passed']['E_tau'] for L in ('L16', 'L24'))
               and all(v for L in ('L16', 'L24') for k, v in x['checks_full'][L]['passed'].items() if k != 'E_tau') for x in t3 if x['lam'] < 1e-3)
    # B4, B4c: chosen at the largest lam (the single edge expansion, EXPANSION.json) with V_eq still falling -> not lam-converged
    ex = json.loads((ROOT / f'{K}/OUT/EXPANSION.json').read_text())
    for f in ('B4', 'B4c'):
        t = sorted(sel['families'][f]['table'], key=lambda x: x['lam'])
        assert sel['families'][f]['chosen']['lam'] == t[-1]['lam'] == max(ex[f]) == 1e-3
        assert t[-1]['V_eq'] < t[-2]['V_eq'] < t[-3]['V_eq']
        assert t[-1]['V_eq'] > 20 * V['n16.gate.ref.veq.max']['v']   # text: V_eq tens of times the reference
        put(f'gate.{f}.veq.prev', t[-2]['V_eq'], '.3f', f'{srcg}: families.{f}.table V_eq at lam = 1e-4 (chosen lam = 1e-3 is the grid edge)')
    put('gate.B3p.gap.ratio.B2', V['n16.gate.B3p.gap']['v'] / V['n16.gate.B2.gap']['v'], '.2f', 'chosen B3p gap / chosen B2 gap (the gate picks lam = 1e-3 for B3p)')

    # ---- driven stage, per family and period
    U = {}
    for P in PS:
        p, q = sf['P'][P], sc['P'][P]
        for L in ('64', '128', '256'):
            assert p['truth'][L]['stationarity']['passed']                         # every reference periodic-stationary
        put(f'p{P}.floor.r', p['noise_half_split']['128']['r'], '.3f', f'{src}: P.{P}.noise_half_split.128.r (|r| noise floor)')
        put(f'p{P}.floor.E', p['noise_half_split']['128']['E_m2'], '.3f', 'same, E_m2')
        for r_, f in RM.items():
            m = p['models'][f'{f}_L128']; o = q['models'][f'{r_}_L128']
            for x in ('r', 'E_m2', 'm2_ratio'):
                assert m[x]['point'] == o[x]['point']                              # numbers copied unchanged
            el = m['eligibility']
            assert el['truth_stationary'] and el['model_stationary'] == m['stationarity']['passed'] and (el['scope'] == 'steady_state') == el['stationary_both']
            U[f, P] = m
            b = f'{f}.p{P}'
            put(f'{b}.r', m['r']['point'], '+.3f', f'{src}: P.{P}.models.{f}_L128.r.point')
            put(f'{b}.r.lo', m['r']['ci95'][0], '+.3f', 'same, ci95[0]'); put(f'{b}.r.hi', m['r']['ci95'][1], '+.3f', 'same, ci95[1]')
            put(f'{b}.E', m['E_m2']['point'], '.3f', f'{src}: P.{P}.models.{f}_L128.E_m2.point (E_m2_phase)')
            put(f'{b}.E.lo', m['E_m2']['ci95'][0], '.3f', 'same, ci95[0]'); put(f'{b}.E.hi', m['E_m2']['ci95'][1], '.3f', 'same, ci95[1]')
            put(f'{b}.m2r', m['m2_ratio']['point'], '.2f', f'{src}: P.{P}.models.{f}_L128.m2_ratio.point (window-mean m^2, model / reference)')
            xs = m['xi_state']; put(f'{b}.xi.valid', sum(x == 'valid' for x in xs), 'd', f'{src}: P.{P}.models.{f}_L128.xi_state: phases with a valid xi')
            put(f'{b}.xi.nonoz', sum(x == 'undefined_nonOZ' for x in xs), 'd', 'same: undefined_nonOZ phases')
            if f == 'C4r5':
                put(f'p{P}.nphase', len(xs), 'd', f'{src}: P.{P}: phases of the xi table')
            put(f'{b}.st', int(el['stationary_both']), 'd', 'same: 1 = steady-state (reference and model periodic-stationary), 0 = finite-window')
    fw = sorted(k for k, m in U.items() if not m['eligibility']['stationary_both'])
    assert fw == [('B3p', '200')] and not U['B3p', '200']['stationarity']['checks']['phase_change_m']
    put('nunits', len(U), 'd', f'{src}: driven units (6 kernel families + emulator x 3 periods, L = 128)')
    put('nsteady', len(U) - len(fw), 'd', 'same: steady-state'); put('nfinite', len(fw), 'd', 'same: finite-window (B3p at P = 200)')
    put('nfinite.w', len(fw), 'w', 'same, word')

    def rng(name, vals, fmt, s):
        put(f'{name}.min', min(vals), fmt, f'{s}, min'); put(f'{name}.max', max(vals), fmt, 'same, max')

    assert all(V[f'n16.{f}.p200.xi.nonoz']['v'] == V['n16.p200.nphase']['v'] for f in ('B4', 'B4c'))   # text: B4, B4c xi undefined (non-OZ) at every P = 200 phase
    assert all(V[f'n16.{f}.p{P}.xi.valid']['v'] == V[f'n16.p{P}.nphase']['v'] for f in ('B1', 'B2', 'B3', 'C4r5') for P in ('200', '400'))
    small = [(f, P) for f in ('B1', 'B2', 'B3') for P in PS]
    assert U['B3p', '1600']['r']['point'] < U['B3p', '400']['r']['point'] < U['B3p', '200']['r']['point']   # text: B3p r range = P1600..P200
    assert abs(U['B3', '200']['r']['point']) > abs(U['C4r5', '200']['r']['point'])                        # text: on |r| B3 farther at P = 200
    rng('b123.absr', [abs(U[k]['r']['point']) for k in small], '.3f', f'{src}: |r| of B1, B2, B3 at P = 200, 400, 1600')
    rng('b123.E', [U[k]['E_m2']['point'] for k in small], '.3f', f'{src}: E_m2 of B1, B2, B3')
    rng('emu.absr', [abs(U['C4r5', P]['r']['point']) for P in PS], '.3f', f'{src}: |r| of the C4r5 emulator')
    rng('emu.E', [U['C4r5', P]['E_m2']['point'] for P in PS], '.3f', f'{src}: E_m2 of the C4r5 emulator')
    big = [(f, P) for f in ('B4', 'B4c') for P in PS]
    rng('b4.E', [U[k]['E_m2']['point'] for k in big], '.2f', f'{src}: E_m2 of B4, B4c')
    rng('b4.m2r', [U[k]['m2_ratio']['point'] for k in big], '.1f', f'{src}: window-mean m^2 ratio of B4, B4c')
    rng('b4.p200.r', [U[f, '200']['r']['point'] for f in ('B4', 'B4c')], '+.2f', f'{src}: r of B4, B4c at P = 200')
    assert max(abs(U[k]['r']['point']) for k in small) < 0.2 and all(U[k]['r']['point'] < 0 for k in small if k[0] in ('B1', 'B3'))
    assert all(U[k]['r']['point'] > 0 for k in small if k[0] == 'B2')              # text: B1, B3 underestimate the loop area, B2 overestimates it
    assert all(U['C4r5', P]['r']['ci95'][1] < 0 for P in PS)
    old = json.loads((ROOT / 'studies/protocol/MAIN_OUT/score.json').read_text())['protocols']
    oldr = [old[p]['cycles']['methods'][m]['rel_A_m'] for p in ('hyst_L128', 'hystslow_L128') for m in ('m3', 'm3c4')]
    assert max(abs(U[k]['r']['point']) for k in small) < 0.25 * min(oldr)   # text: B1-B3 |r| far below the old kernels' r
    put('b123.absr.oldfrac', max(abs(U[k]['r']['point']) for k in small) / min(oldr), '.2f', 'max |r| of B1-B3 / smallest r of the 18- and 22-parameter kernels (I9, P = 200, 400)')
    assert min(U[k]['E_m2']['point'] for k in big) > 2.8 and min(U[k]['m2_ratio']['point'] for k in big) > 9
    assert all(U['B3p', P]['r']['ci95'][0] > 0 for P in PS)                        # B3p overestimates at every period (interval above 0)
    assert all(U[f, '1600']['r']['point'] < 0 and U[f, '1600']['m2_ratio']['point'] > 9 for f in ('B4', 'B4c'))   # P = 1600: r < 0 with m^2 ~10x

    # ---- model-vs-model paired contrasts (lk_pair.py; shared reference replicates; negative favours a)
    POS = {}
    for P in PS:
        for n, x in sf['P'][P]['model_pairs'].items():
            a, b_ = x['a'], x['b']
            for key, xk in (('dE_m2', 'dE'), ('d_abs_r', 'dr')):
                y = x[key]; k = f'pair.{a}_{b_}.p{P}.{xk}'
                put(k, y['point'], '+.3f', f'{src}: P.{P}.model_pairs.{n}.{key}.point')
                put(f'{k}.lo', y['ci95'][0], '+.3f', 'same, ci95[0]'); put(f'{k}.hi', y['ci95'][1], '+.3f', 'same, ci95[1]')
                POS[a, b_, P, xk] = 'below' if y['ci95'][1] < 0 else 'above' if y['ci95'][0] > 0 else 'incl'
            st = x['eligibility']['stationary_all']
            assert st == ((a, P) != ('B3p', '200'))
    assert len({(a, b) for a, b, P, xk in POS}) == len(cfg['n16_pairs'])
    assert all(POS['B3', 'C4r5', P, 'dE'] == 'incl' for P in PS)                   # text: B3 and the emulator indistinguishable in E_m2 at every period
    assert [POS['B3', 'C4r5', P, 'dr'] for P in PS] == ['above', 'incl', 'incl']   # |r|: B3 farther at P = 200 only
    assert all(POS['B3', o, P, xk] == 'below' for o in ('B4', 'B4c') for P in PS for xk in ('dE', 'dr'))   # B3 closer than B4 and B4c everywhere
    dE44 = max(abs(V[f'n16.pair.B4c_B4.p{P}.dE']['v']) for P in PS)
    put('pair.B4c_B4.dE.absmax', dE44, '.3f', f'{src}: max over P of |dE_m2(B4c - B4)|')
    put('pair.B4c_B4.dE.pct', 100 * dE44 / V['n16.b4.E.min']['v'], '.1f', 'same, in per cent of the smallest E_m2 of B4, B4c')
    assert V['n16.pair.B4c_B4.dE.pct']['v'] < 2
    assert all(POS['B4c', 'B4', P, 'dE'] == 'below' for P in PS) and [POS['B4c', 'B4', P, 'dr'] for P in PS] == ['above', 'above', 'below']
    assert all(POS['B1', 'C4r5', P, 'dr'] == 'above' for P in PS)                  # B1 farther than the emulator in |r| at every period
    assert [POS['B2', 'C4r5', P, 'dE'] for P in PS] == ['above', 'incl', 'below']
    assert all(POS['B3p', 'C4r5', P, xk] == 'above' for P in PS for xk in ('dE', 'dr'))

    # ---- paired contrasts with the four small-system extrapolations (dxi; steady-state units, L = 128)
    for f in DRIVEN:
        lab = []
        # dxi stores the paired labels under baselines.<L>.<b>.paired.<model> (score.json naming: role)
        role = [r for r, ff in RM.items() if ff == f][0]   # score.json names the model by its role
        for P in PS:
            for bn in ('fss_t', 'sa', 'two', 'cross'):
                pr = sc['P'][P]['baselines']['128'][bn]['paired'][f'{role}_L128']
                if U[f, P]['eligibility']['stationary_both']:
                    lab += [pr['dE_m2']['label'], pr['d_abs_r']['label']]
        put(f'base.{f}.n', len(lab), 'd', f'{K}/OUT_dxi/score.json: P.<P>.baselines.128.<b>.paired.{role}_L128 labels, steady-state units (4 extrapolations x 2 metrics)')
        put(f'base.{f}.nworse', sum(l == 'baseline worse' for l in lab), 'd', 'same: label "baseline worse" (model closer to the reference)')
    for f in ('B1', 'B2', 'B3', 'C4r5'):
        assert V[f'n16.base.{f}.nworse']['v'] == V[f'n16.base.{f}.n']['v'] == 24   # text: every extrapolation farther than B1-B3 and the emulator
    assert V['n16.base.B3p.n']['v'] == 16 and V['n16.base.B3p.nworse']['v'] == 15   # B3p (P = 400, 1600): one |r| contrast unresolved (two, P = 1600)
    assert all(V[f'n16.base.{f}.nworse']['v'] < V[f'n16.base.{f}.n']['v'] for f in ('B4', 'B4c'))

    # ---- nodeA GPU 3 (fell off the bus around 16:40 UTC on 2026-12-02)
    g3 = []
    for f in (ROOT / K / 'OUT_dxi/done').glob('*.json'):
        if '.pending.' in f.name:
            continue
        r = json.loads(f.read_text())
        if (r.get('host'), r.get('gpu')) == ('nodeA', '3'):
            g3.append((r['finished_utc'], f.stem))
    assert len(g3) == 14 and max(g3) == ('2026-12-02 16:34:28', 'truth_P1600_L64') and max(g3)[0] < FAULT_UTC
    put('gpu3.njobs', len(g3), 'd', f'{K}/OUT_dxi/done/*.json: jobs finished on nodeA GPU 3 (all before the fault)')
    put('gpu3.nsmall', sum(n.startswith('small_') for t, n in g3), 'd', 'same: small-system reference runs (L = 8, 16, 24)')
    put('gpu3.ntruth', sum(n.startswith('truth_') for t, n in g3), 'd', 'same: reference runs (P = 200 L = 128, P = 1600 L = 64)')
    put('gpu3.nemu', sum(n.startswith('emu_') for t, n in g3), 'd', 'same: model rollouts (B4 and B1 at P = 200, B3p at P = 1600)')
    assert sorted(n for t, n in g3 if n.startswith('emu_')) == ['emu_s2_P200_L128', 'emu_s4_P200_L128', 'emu_s5_P1600_L128']
    # cross-check of the GPU 3 microscopic runs against independent runs of the identical protocol
    zs = []
    other = {'200': ['studies/clock_rescale/OUT/score.json', 'studies/driven_short_long/OUT_c0/score.json'],
             '400': ['studies/driven_short_long/OUT_c0/score.json']}
    for P, files in other.items():
        for o in files:
            x = json.loads((ROOT / o).read_text())['P'][P]
            assert x['protocol'] == sc['P'][P]['protocol']
            pairs = []
            if P == '200':
                xt = x['truth']['128'] if '128' in x['truth'] else x['truth']   # E5 stores its single L = 128 reference unkeyed
                pairs.append((sc['P'][P]['truth']['128'], xt, ('m2w', 'A')))
            if 'small' in x:
                pairs += [(sc['P'][P]['small'][L], x['small'][L], ('m2w',)) for L in ('8', '16', '24')]
            for a_, b_, qs in pairs:
                for qq in qs:
                    zs.append(abs(a_[qq]['point'] - b_[qq]['point']) / np.hypot(a_[qq]['sd'], b_[qq]['sd']))
    assert len(zs) == 2 * 2 + 3 + 3 and max(zs) < 2
    put('gpu3.ncmp', len(zs), 'd', 'GPU 3 microscopic runs (reference P = 200 L = 128; small runs P = 200, 400) vs E5 and N12 contract-0 runs of the identical protocol: comparisons')
    put('gpu3.zmax', max(zs), '.1f', 'same: max |z| of window-mean m^2 (and loop area for the reference)')
    # P = 1600, L = 64 reference: N9 (driven_xi) used a shorter run (n 10, window 4-9), so only an approximate comparison
    x = json.loads((ROOT / 'studies/driven_xi/OUT/score.json').read_text())['P']['1600']['truth']['64']['m2w']
    a_ = sc['P']['1600']['truth']['64']['m2w']
    put('gpu3.z1600', abs(a_['point'] - x['point']) / np.hypot(a_['sd'], x['sd']), '.1f', 'N16 reference P = 1600 L = 64 (GPU 3) vs N9 reference (different run length and window): |z| of window-mean m^2')
    return V
