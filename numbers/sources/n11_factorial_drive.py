"""N11 factorial_drive, group tier1 (the 515 trained models of the structure factorial and its controls under the periodic
drives hyst (P = 200, cycles 8-23) and hystslow (P = 400, cycles 5-15), L = 128, 1320 chains): numbers for docs/121.

Reads only frozen tier1 outputs (nothing is written; nothing of tier2 / tier2_big is read or assumed):
  studies/factorial_drive/OUT/LOCK_tier1.json                      group lock (predictions, code, nets, manifest)
  studies/factorial_drive/OUT/score/{hyst_L128,hystslow_L128}.json frozen fdrive.py score of the tier1 keys
  studies/factorial_drive/OUT/score/summary_tier1.json             lock check and calibration summary of the group
  studies/factorial_drive/OUT/done/<job>.json, OUT/site_sync/ledger.jsonl   executor records (card type counts only)
  studies/factorial/configs/full.json, studies/factorial/out_full/summary.json   design; equilibrium C3 table
  studies/factorial/analysis.py                                    frozen c3_interaction (the equilibrium C3 definition)
Binding: summary_tier1.lock.ok and its lock_sha256 == sha256(LOCK_tier1.json); the LOCK's manifest sha256 == the current
FREEZE_MANIFEST.json; every tier1 done record's sha256 == the locked prediction sha256.

Quantities (PLAN.md sections 4 and 6; r = A/A_ref - 1 on the cycle window; E_m2_phase = phase-curve log error on the window,
the N8 / N9 E^log definition, NOT the I9 score's all-record-times E_m2): floors f_r, f_E = the key's noise_floor.scaled_n_ref.
Classes (two-sided): steady_state = the reference AND the run pass the phase-curve test on the window; else finite_window.
Both references pass, so a run's class is its own test (asserted). PLAN section 6.4: the primary analysis uses all runs; the
sensitivity analysis drops a structure cell in which any seed is finite-window. The PLAN section 6 analysis script does not
exist yet: the contrasts below (6.2 Q-a, 6.3 Q-b) are computed here from the frozen score files with the PLAN definitions,
Q-b with the frozen factorial c3_interaction. Card types: hardware is not randomised over jobs (site/DEVIATIONS.md 2), so the
counts are provenance only, never a hardware comparison.
"""
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
FD = 'studies/factorial_drive'
SC = f'{FD}/OUT/score'
PK = {'h': 'hyst_L128', 'hs': 'hystslow_L128'}
SEEDS = (1, 2, 3, 4, 5)
# sha256 of the frozen tier1 score files at the time doc 121 was written (2026-12-01). A rescore or a tier2 run that rewrites
# them stops the build; then re-check the doc and update the pins deliberately.
SCORE_PINS = {'hyst_L128.json': '50810ff884bfddc44919bfb61f397ffc5bf6ffc2058509c596205cc35f47fb88',
              'hystslow_L128.json': '5b205bf72dfc38c18ba94dc7eb4f5c106e80356883e6d45466cb0e453bd92da7',
              'summary_tier1.json': '623e9a521773c0d74c851000fe4f1fb7beb4fcb72eb15e5b651aff39e6d92284'}
A5, A6 = 'NVIDIA RTX A5000', 'NVIDIA RTX A6000'


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def c3_fn():
    spec = importlib.util.spec_from_file_location('factorial_analysis_frozen', ROOT / 'studies/factorial/analysis.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.c3_interaction


def tci(D, conf):
    D = np.asarray(D, float); m = D.mean(); se = D.std(ddof=1) / np.sqrt(len(D)); q = stats.t.ppf(1 - (1 - conf) / 2, len(D) - 1)
    return m, m - q * se, m + q * se


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'n11.{k}' not in V, k
        V[f'n11.{k}'] = dict(v=v if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)
        if isinstance(v, np.integer):
            V[f'n11.{k}']['v'] = int(v)

    # ---- lock, binding, design
    S = json.loads((ROOT / SC / 'summary_tier1.json').read_text())
    L = json.loads((ROOT / FD / 'OUT/LOCK_tier1.json').read_text())
    assert S['group'] == 'tier1' and S['lock']['ok'] and not S['lock']['problems'] and S['lock']['lock_sha256'] == sha(f'{FD}/OUT/LOCK_tier1.json')
    assert L['group'] == 'tier1' and L['manifest']['sha256'] == sha(f'{FD}/FREEZE_MANIFEST.json')
    assert sorted(S['keys']) == sorted(PK.values())
    for f, h in SCORE_PINS.items():
        assert sha(f'{SC}/{f}') == h, f'{SC}/{f} changed since doc 121 (pinned sha256)'
    # the frozen analysis module used for Q-b is the one in the N11 freeze manifest and in the tier1 LOCK code list
    an = 'studies/factorial/analysis.py'
    FM = json.loads((ROOT / FD / 'FREEZE_MANIFEST.json').read_text())['files']
    assert FM[an] == sha(an) == L['code'][str(ROOT / an)]
    jobs = [p[len('pred/'):-len('.npz')] for p in L['predictions']]
    put('njobs', len(jobs), 'd', f'{FD}/OUT/LOCK_tier1.json predictions (515 models x 2 protocols + 3 calibration)')
    put('nnets', len(L['nets']), 'd', 'same: nets (515 factorial checkpoints + 3 calibration emulators)')
    F = json.loads((ROOT / 'studies/factorial/configs/full.json').read_text()); FA = F.get('analysis', F)
    design = FA['design']; assert design == {'rf': [3, 5, 7, 9], 'ar': [1, 2, 4], 'hist': [1, 2]}

    H = {p: json.loads((ROOT / SC / f'{k}.json').read_text()) for p, k in PK.items()}
    R = {}
    for p, h in H.items():
        assert h['group'] == 'tier1' and h['key'] == PK[p] and h['reference']['stationary'] and h['comparison'] == 'periodic-stationary reference'
        R[p] = {w: r for w, r in h['runs'].items() if (r.get('model') or {}).get('kind') == 'factorial'}
        assert all(r['meta_check'] == 'full' and r['chains'] == 1320 for r in R[p].values())
        assert S['keys'][PK[p]]['n_runs'] == len(h['runs']) and S['keys'][PK[p]]['reference_stationary']
        assert S['keys'][PK[p]]['n_stationary'] == sum(r['stationary'] for r in h['runs'].values())
    assert set(R['h']) == set(R['hs']) and len(R['h']) == 515 == (len(jobs) - 3) // 2 and sum(j.startswith('i9_emu_s') for j in jobs) == 3
    grid = [w for w, r in R['h'].items() if r['model']['grid']]
    ctrl = [w for w in R['h'] if w not in grid]
    put('nmodels', len(R['h']), 'd', f'{SC}/<key>.json runs of kind factorial')
    put('ngrid', len(grid), 'd', 'same: grid models (24 structures x 4 arms x 5 seeds)')
    put('nctrl', len(ctrl), 'd', 'same: controls (7 structures x arm nllm x 5 seeds)')
    put('nctrl.struct', len({R['h'][w]['model']['struct'] for w in ctrl}), 'd', 'same: control structures')
    assert len(grid) == 480 and len(ctrl) == 35

    # ---- eligibility (two-sided)
    for p, k in PK.items():
        src = f'{SC}/{k}.json'
        Rp = R[p]; fl = H[p]['noise_floor']['scaled_n_ref']
        put(f'{p}.ref.steady', int(H[p]['reference']['stationary']), 'd', f'{src} reference.stationary (1 = periodic-stationary on the window)')
        put(f'{p}.nsteady', sum(r['stationary'] for r in Rp.values()), 'd', f'{src}: factorial runs steady-state (reference and run periodic-stationary)')
        put(f'{p}.nfinite', sum(not r['stationary'] for r in Rp.values()), 'd', 'same: finite-window')
        for ar in (1, 2, 4):
            g = [r for w, r in Rp.items() if w in grid and r['model']['spec']['ar'] == ar]
            put(f'{p}.ar{ar}.n', len(g), 'd', f'{src}: grid runs with AR {ar}')
            put(f'{p}.ar{ar}.nsteady', sum(r['stationary'] for r in g), 'd', 'same: steady-state')
            ar_r = [r['metrics']['r']['point'] for r in g]
            put(f'{p}.ar{ar}.r.min', min(ar_r), '+.3f', 'same: r, min'); put(f'{p}.ar{ar}.r.max', max(ar_r), '+.3f', 'same, max')
            put(f'{p}.ar{ar}.r.med', float(np.median(ar_r)), '+.3f', 'same, median')
            if ar == 1:
                assert min(ar_r) > 0   # text: every AR1 run overestimates the loop area
        for arm in ('nll', 'r1', 'nllm', 'nllm_r1'):
            g = [r for w, r in Rp.items() if w in grid and r['model']['arm'] == arm]
            put(f'{p}.arm.{arm}.nsteady', sum(r['stationary'] for r in g), 'd', f'{src}: grid runs of arm {arm} (of 120), steady-state')
        c = [Rp[w] for w in ctrl]
        put(f'{p}.ctrl.nsteady', sum(r['stationary'] for r in c), 'd', f'{src}: control runs steady-state (of 35)')
        put(f'{p}.floor.r', fl['abs_r'], '.3f', f'{src} noise_floor.scaled_n_ref.abs_r'); put(f'{p}.floor.E', fl['E_m2_phase'], '.3f', 'same, E_m2_phase')
    assert V['n11.h.ar1.nsteady']['v'] == 160 == V['n11.hs.ar1.nsteady']['v']   # text: all AR1 runs pass (on both protocols)

    # ---- calibration (C4r5 emulator rerun vs the I9 prediction files, hyst)
    cal = H['h']['calibration']; pm = cal['primary_mean_over_seeds']
    assert all(pm[m]['agree'] and pm[m]['n_seeds'] == 3 for m in ('r', 'm2_ratio', 'E_m2_phase'))
    assert all(x['scorer_reproduction']['ok'] and x['scorer_reproduction']['diff_r'] == 0 and not x['flag_single_paired_failure'] for x in cal['per_seed'].values())
    assert all(x[m]['agree_paired'] for x in cal['per_seed'].values() for m in ('r', 'm2_ratio', 'E_m2_phase'))
    src = f'{SC}/hyst_L128.json calibration'
    put('cal.r.d', pm['r']['mean_delta'], '+.3f', f'{src}.primary_mean_over_seeds.r.mean_delta (own rollout - I9 file, 3 seeds)')
    put('cal.r.lo', pm['r']['ci95'][0], '+.3f', 'same, ci95[0]'); put('cal.r.hi', pm['r']['ci95'][1], '+.3f', 'same, ci95[1]')
    put('cal.E.d', pm['E_m2_phase']['mean_delta'], '+.4f', f'{src}.primary_mean_over_seeds.E_m2_phase.mean_delta')
    put('cal.E.lo', pm['E_m2_phase']['ci95'][0], '+.3f', 'same, ci95[0]'); put('cal.E.hi', pm['E_m2_phase']['ci95'][1], '+.3f', 'same, ci95[1]')
    put('cal.m2r.d', pm['m2_ratio']['mean_delta'], '+.3f', f'{src}.primary_mean_over_seeds.m2_ratio.mean_delta')
    put('cal.m2r.lo', pm['m2_ratio']['ci95'][0], '+.3f', 'same, ci95[0]'); put('cal.m2r.hi', pm['m2_ratio']['ci95'][1], '+.3f', 'same, ci95[1]')
    own = {w: r for w, r in H['h']['runs'].items() if w.startswith('i9_emu_s')}
    put('cal.own.nsteady', sum(r['stationary'] for r in own.values()), 'd', f'{SC}/hyst_L128.json runs i9_emu_s1..3 steady-state (own rollouts)')
    fil = {w: r for w, r in H['h']['runs'].items() if w.startswith('reffile_emu_s')}
    put('cal.file.nsteady', sum(r['stationary'] for r in fil.values()), 'd', 'same: I9 prediction files reffile_emu_s1..3 steady-state')
    assert len(own) == 3 == len(fil) and not own['i9_emu_s3']['stationary'] and own['i9_emu_s1']['stationary'] and own['i9_emu_s2']['stationary']   # text: the rerun of seed 3 is finite-window

    # ---- Q-a (PLAN 6.2): D_s = y(rf9_ar4_h2, s) - y(rf5_ar4_h1, s), primary arm nllm_r1, auxiliary nllm; all runs
    B, A = 'rf9_ar4_h2', 'rf5_ar4_h1'
    for p, k in PK.items():
        Rp = R[p]; fl = H[p]['noise_floor']['scaled_n_ref']
        yr = lambda w: np.log(abs(Rp[w]['metrics']['r']['point']) + fl['abs_r'])
        yE = lambda w: np.log(Rp[w]['metrics']['E_m2_phase']['point'] + fl['E_m2_phase'])
        yP = lambda w: np.log(abs(np.log(Rp[w]['metrics']['m2_ratio']['point'])) + fl['abs_log_m2_ratio'])
        for arm, t in (('nllm_r1', 'mr'), ('nllm', 'm')):
            wb = [f'{B}_{arm}_s{s}' for s in SEEDS]; wa = [f'{A}_{arm}_s{s}' for s in SEEDS]
            b = f'{p}.qa.{t}'
            src = f'{SC}/{k}.json runs {B}_{arm}_s* vs {A}_{arm}_s*'
            D = [yr(x) - yr(y) for x, y in zip(wb, wa)]
            m, lo, hi = tci(D, 0.95); _, lo2, hi2 = tci(D, 0.9875)
            put(f'{b}.yr', m, '+.2f', f'{src}: mean D of y_r = log(|r| + f_r) over 5 seeds')
            put(f'{b}.yr.lo', lo, '+.2f', 'same, 95% t interval (df 4)'); put(f'{b}.yr.hi', hi, '+.2f', 'same')
            put(f'{b}.yr.blo', lo2, '+.2f', 'same, Bonferroni 98.75% t interval (df 4)'); put(f'{b}.yr.bhi', hi2, '+.2f', 'same')
            put(f'{b}.yr.neg', sum(1 for x in D if x < 0), 'd', 'same: seeds with D < 0')
            Dr = [Rp[x]['metrics']['r']['point'] - Rp[y]['metrics']['r']['point'] for x, y in zip(wb, wa)]
            m, lo, hi = tci(Dr, 0.95)
            put(f'{b}.r', m, '+.3f', f'{src}: mean D of signed r'); put(f'{b}.r.lo', lo, '+.3f', 'same, 95% t interval'); put(f'{b}.r.hi', hi, '+.3f', 'same')
            DP = [yP(x) - yP(y) for x, y in zip(wb, wa)]
            m, lo, hi = tci(DP, 0.95); _, lo2, hi2 = tci(DP, 0.9875)
            put(f'{b}.yP', m, '+.2f', f'{src}: mean D of y_rho = log(|log m2_ratio| + f_rho)')
            put(f'{b}.yP.lo', lo, '+.2f', 'same, 95% t interval (df 4)'); put(f'{b}.yP.hi', hi, '+.2f', 'same')
            put(f'{b}.yP.blo', lo2, '+.2f', 'same, Bonferroni 98.75% t interval (df 4)'); put(f'{b}.yP.bhi', hi2, '+.2f', 'same')
            put(f'{b}.yP.neg', sum(1 for x in DP if x < 0), 'd', 'same: seeds with D < 0')
            DE = [yE(x) - yE(y) for x, y in zip(wb, wa)]
            m, lo, hi = tci(DE, 0.95)
            put(f'{b}.yE', m, '+.2f', f'{src}: mean D of y_E = log(E_m2_phase + f_E)'); put(f'{b}.yE.lo', lo, '+.2f', 'same, 95% t interval'); put(f'{b}.yE.hi', hi, '+.2f', 'same')
            _, lo2, hi2 = tci(DE, 0.9875)
            put(f'{b}.yE.blo', lo2, '+.2f', 'same, Bonferroni 98.75% t interval (df 4)'); put(f'{b}.yE.bhi', hi2, '+.2f', 'same')
            put(f'{b}.yE.neg', sum(1 for x in DE if x < 0), 'd', 'same: seeds with D < 0')
            for nm, ws in (('b', wb), ('a', wa)):
                put(f'{b}.{nm}.nsteady', sum(Rp[w]['stationary'] for w in ws), 'd', f'{SC}/{k}.json runs {ws[0][:-3]}_s*: steady-state (of 5)')
                rr = [Rp[w]['metrics']['r']['point'] for w in ws]
                put(f'{b}.{nm}.r.min', min(rr), '+.3f', 'same: r, min'); put(f'{b}.{nm}.r.max', max(rr), '+.3f', 'same, max')
            # sensitivity (PLAN 6.4): contrast available only if both cells are fully steady-state
            put(f'{b}.sens', int(all(Rp[w]['stationary'] for w in wb + wa)), 'd', 'same: 1 = both cells steady-state in every seed (sensitivity contrast available)')
    # text: no Q-a interval excludes 0 (both protocols, both arms, y_r, 95 %)
    # text: both Q-a cells have small |r| (about 0.1 or less); in hyst the primary-arm cell rf5_ar4_h1 has finite-window seeds
    assert all(max(abs(V[f'n11.{p}.qa.{t}.{c}.r.{e}']['v']) for c in 'ab' for e in ('min', 'max')) < 0.12 for p in PK for t in ('mr', 'm'))
    assert V['n11.h.qa.mr.sens']['v'] == 0 and V['n11.h.qa.mr.a.nsteady']['v'] < 5 and V['n11.hs.qa.mr.sens']['v'] == 1
    assert V['n11.h.qa.m.sens']['v'] == 0 and V['n11.hs.qa.m.sens']['v'] == 1 and V['n11.h.qa.mr.b.nsteady']['v'] < 5
    # text: on hyst, primary arm, y_rho points the other way (D > 0) while y_r and y_E point to D < 0; no y_rho interval excludes 0
    assert V['n11.h.qa.mr.yP']['v'] > 0 > V['n11.h.qa.mr.yr']['v'] and V['n11.h.qa.mr.yE']['v'] < 0
    assert all(V[f'n11.{p}.qa.{t}.yP.lo']['v'] < 0 < V[f'n11.{p}.qa.{t}.yP.hi']['v'] for p in PK for t in ('mr', 'm'))
    assert V['n11.h.qa.m.yE.hi']['v'] < 0   # text: auxiliary arm, hyst, y_E interval below 0

    # ---- exploratory contrasts of PLAN 6.2 (y_r, uncorrected 95 % t interval, df 4): rf effect at hist 2, hist effect at
    # rf 9, and each other stage-B structure (ar 4) minus rf5_ar4_h1
    EXP = [('rf9h2_rf5h2', 'rf9_ar4_h2', 'rf5_ar4_h2'), ('rf9h2_rf9h1', 'rf9_ar4_h2', 'rf9_ar4_h1')] + \
          [(f'rf{rf}h{hh}_a', f'rf{rf}_ar4_h{hh}', A) for rf in (3, 5, 7, 9) for hh in (1, 2) if (rf, hh) not in ((5, 1), (9, 2))]
    for p, k in PK.items():
        Rp = R[p]; fl = H[p]['noise_floor']['scaled_n_ref']
        yr = lambda w: np.log(abs(Rp[w]['metrics']['r']['point']) + fl['abs_r'])
        for arm, t in (('nllm_r1', 'mr'), ('nllm', 'm')):
            for tg, x, y in EXP:
                D = [yr(f'{x}_{arm}_s{s}') - yr(f'{y}_{arm}_s{s}') for s in SEEDS]
                m, lo, hi = tci(D, 0.95); b = f'{p}.qx.{t}.{tg}'
                src = f'{SC}/{k}.json runs {x}_{arm}_s* vs {y}_{arm}_s*: mean D of y_r'
                put(b, m, '+.2f', src); put(f'{b}.lo', lo, '+.2f', 'same, 95% t interval (df 4)'); put(f'{b}.hi', hi, '+.2f', 'same')
                put(f'{b}.neg', sum(1 for z in D if z < 0), 'd', 'same: seeds with D < 0')
                put(f'{b}.nsteady', sum(Rp[f'{w}_{arm}_s{s}']['stationary'] for w in (x, y) for s in SEEDS), 'd', 'same: steady-state runs of the 10')
            # text: RF 3 structures farther than rf5_ar4_h1 and H 2 closer than H 1 at RF 9, in every case (intervals exclude 0)
            assert V[f'n11.{p}.qx.{t}.rf3h1_a.lo']['v'] > 0 and V[f'n11.{p}.qx.{t}.rf3h2_a.lo']['v'] > 0 and V[f'n11.{p}.qx.{t}.rf9h2_rf9h1.hi']['v'] < 0
    assert all(V[f'n11.{p}.qa.{t}.yr.lo']['v'] < 0 < V[f'n11.{p}.qa.{t}.yr.hi']['v'] for p in PK for t in ('mr', 'm'))

    # ---- Q-b (PLAN 6.3): ar x rf interaction, arm nllm, grid, hist-averaged within seed; equilibrium C3 definition
    c3 = c3_fn()
    # the equilibrium side of the correlation is pinned too (Audit full-read audit 2026-12-05, C01): a changed summary.json
    # stops the build; re-check the Spearman values before updating this hash
    EQ = 'studies/factorial/out_full/summary.json'
    assert sha(EQ) == '773a08f7da3d93a0c0cea88b2acb0eabc6cbce77ad77d72a8255ada4573d9590', f'{EQ} changed'
    eq = json.loads((ROOT / EQ).read_text())['analysis']['C3']
    eqi = np.asarray(eq['interaction_table'], float)          # [rf, ar], equilibrium y = log(P1 + floor0), L64
    for p, k in PK.items():
        Rp = R[p]; fl = H[p]['noise_floor']['scaled_n_ref']
        for q, key, f0 in (('r', 'abs_r', fl['abs_r']), ('E', 'E_m2_phase', fl['E_m2_phase'])):
            tab = {}
            for w, r in Rp.items():
                m = r['model']
                if m['grid'] and m['arm'] == 'nllm':
                    x = r['metrics']['r']['point'] if q == 'r' else r['metrics']['E_m2_phase']['point']
                    tab[(m['struct'], 'nllm', m['seed'], 128)] = {key: abs(x)}
            o = c3(tab, design, 'nllm', list(SEEDS), 128, f0, key=key)
            assert o['status'] == 'ok' and tuple(o['df']) == (6, 24)
            src = f'{SC}/{k}.json grid runs arm nllm; factorial/analysis.py c3_interaction (y = log({key} + floor))'
            b = f'{p}.qb.{q}'
            put(f'{b}.F', o['F'], '.1f', f'{src}: F = MS(ar:rf) / MS(seed x ar:rf), df (6, 24)')
            put(f'{b}.p', o['p'], 'x1', 'same: p')
            assert o['p'] < 1e-3   # text: 'large' interaction
            # effect size: share of the ar:rf interaction in the variance of the 12 cell means of y
            cell = np.asarray(o['cell_means'], float).mean(2)       # [rf, ar], seed and hist mean
            inter = np.asarray(o['interaction_table'], float)
            put(f'{b}.share', 100 * (inter ** 2).sum() / ((cell - cell.mean()) ** 2).sum(), '.0f',
                'same: 100 x SS of the ar:rf interaction residuals / SS of the 12 cell means about the grand mean (percent)')
            rho, pr = stats.spearmanr(inter.ravel(), eqi.ravel())
            put(f'{b}.rho', rho, '+.2f', f'{src} vs studies/factorial/out_full/summary.json analysis.C3.interaction_table: Spearman rho of the 12 residuals')
            put(f'{b}.rho.p', pr, 'x1', 'same: p')
            if q == 'r':
                # cell table: mean |r| over seeds and hist (arm nllm), ar x rf
                for rf in design['rf']:
                    for ar in design['ar']:
                        v = [abs(Rp[f'rf{rf}_ar{ar}_h{hh}_nllm_s{s}']['metrics']['r']['point']) for hh in (1, 2) for s in SEEDS]
                        put(f'{p}.cell.rf{rf}.ar{ar}', float(np.mean(v)), '.3f', f'{SC}/{k}.json rf{rf}_ar{ar}_h*_nllm_s*: mean |r| over 2 hist x 5 seeds')
                        sv = [Rp[f'rf{rf}_ar{ar}_h{hh}_nllm_s{s}']['metrics']['r']['point'] for hh in (1, 2) for s in SEEDS]
                        put(f'{p}.cell.rf{rf}.ar{ar}.absmean', abs(float(np.mean(sv))), '.3f', 'same: |mean r| (magnitude of the cell mean)')
                        put(f'{p}.cell.rf{rf}.ar{ar}.nsteady', sum(Rp[f'rf{rf}_ar{ar}_h{hh}_nllm_s{s}']['stationary'] for hh in (1, 2) for s in SEEDS), 'd',
                            'same: steady-state runs (of 10)')

    # text: only the AR4 cells with RF >= 5 have small mean |r| (< 0.1); every other cell > 0.2 (both protocols); the
    # interaction residuals correlate positively with the equilibrium ones (both responses, both protocols)
    for p in PK:
        for rf in design['rf']:
            for ar in design['ar']:
                v = V[f'n11.{p}.cell.rf{rf}.ar{ar}']['v']
                assert (v < 0.1) if (ar == 4 and rf >= 5) else (v > 0.2), (p, rf, ar, v)
        assert V[f'n11.{p}.qb.r.rho']['v'] > 0 and V[f'n11.{p}.qb.E.rho']['v'] > 0
        # (2026-12-05, manuscript) the separation in one pair of numbers: largest cell mean |r| of the AR4 RF >= 5 cells and
        # smallest of all other cells (arm nllm, grid, all runs)
        good = [V[f'n11.{p}.cell.rf{rf}.ar4']['v'] for rf in (5, 7, 9)]
        rest = [V[f'n11.{p}.cell.rf{rf}.ar{ar}']['v'] for rf in design['rf'] for ar in design['ar'] if not (ar == 4 and rf >= 5)]
        src = f'{SC}/{PK[p]}.json rf*_ar*_h*_nllm_s*: mean |r| over 2 hist x 5 seeds (n11.{p}.cell.*)'
        put(f'{p}.cell.ar4ge5.max', max(good), '.3f', f'{src}, max over the AR4 cells with RF >= 5')
        put(f'{p}.cell.other.min', min(rest), '.3f', f'{src}, min over the other nine cells')
    # text: the hyst AR2 x RF5/7/9 cells rest entirely on finite-window runs
    assert all(V[f'n11.h.cell.rf{rf}.ar2.nsteady']['v'] == 0 for rf in (5, 7, 9))

    # ---- card types: PROVENANCE ONLY (no hardware comparison). Only the locked tier1 jobs are read: last executor from the
    # done record (its sha256 must equal the locked prediction), lineage from the last ledger line of that job. The ledger is
    # a live append-only file; later lines for tier1 jobs would change these counts (none are expected after the lock).
    led = {}
    for line in (ROOT / FD / 'OUT/site_sync/ledger.jsonl').read_text().splitlines():
        x = json.loads(line); led.setdefault(x['job'], []).append(x)
    dev, lin, prod, devp = Counter(), Counter(), Counter(), Counter()
    for j in jobs:
        d = json.loads((ROOT / FD / 'OUT/done' / f'{j}.json').read_text())
        assert d['sha256'] == L['predictions'][f'pred/{j}.npz'] and d['device'] in (A5, A6)
        dev[d['device']] += 1; devp[d['device'], j.split('__')[1]] += 1
        x = led[j][-1]
        assert x['sha256'] == d['sha256'] and x['device'] == d['device']
        st = (x.get('lineage') or {}).get('status', 'pre_r3')
        lin[st] += 1
        pw = x.get('producer_whole_run'); prod[pw['device'] if pw else None] += 1
    assert set(lin) <= {'single', 'same_type_takeover', 'cross_type_resume', 'unknown', 'pre_r3'}
    src = f'{FD}/OUT/done/<job>.json device (last executor) for the locked tier1 jobs'
    put('card.a5000', dev[A5], 'd', f'{src}: RTX A5000'); put('card.a6000', dev[A6], 'd', 'same: RTX A6000')
    for p, k in PK.items():
        put(f'card.{p}.a5000', devp[A5, k], 'd', f'{src}: {k}, RTX A5000'); put(f'card.{p}.a6000', devp[A6, k], 'd', f'same: {k}, RTX A6000')
    src = f'{FD}/OUT/site_sync/ledger.jsonl lineage.status (last line per job)'
    put('lin.single', lin['single'], 'd', f'{src}: single'); put('lin.same', lin['same_type_takeover'], 'd', 'same: same_type_takeover')
    put('lin.cross', lin['cross_type_resume'], 'd', 'same: cross_type_resume'); put('lin.unknown', lin['unknown'] + lin['pre_r3'], 'd', 'same: unknown or no lineage (synced before r3)')
    put('lin.prod.a5000', prod[A5], 'd', f'{src}: producer_whole_run RTX A5000 (single owner)'); put('lin.prod.a6000', prod[A6], 'd', 'same: RTX A6000')
    assert sum(dev.values()) == len(jobs) == sum(lin.values())
    return V
