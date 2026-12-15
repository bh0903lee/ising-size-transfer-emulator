"""N11 factorial_drive, group tier2 (stage-B structures ar4 x rf{3,5,7,9} x hist{1,2}, arms nllm and nllm_r1, 5 seeds = 80
models, under the N9 periodic drives P = 1600 (cycles 10-19) and P = 6400 (cycles 6-11), L = 128, 1320 chains; plus the
calibration emulator emu_s1 at P1600): numbers for docs/121b.

Keys: n11.p16.* (P1600_L128), n11.p64.* (P6400_L128), n11.t2.* (group-level and cross-protocol). The tier1 keys n11.h.* and
n11.hs.* come from sources/n11_factorial_drive.py and are not touched here; the cross-protocol block below re-reads the pinned
tier1 score files (same sha256 pins as the tier1 source) only to put the tier1 and tier2 structure cells side by side.

Reads only frozen outputs (nothing is written; nothing of tier2_big is read or assumed):
  studies/factorial_drive/OUT/LOCK_tier2.json                         group lock (predictions, code, nets, manifest)
  studies/factorial_drive/OUT/score/{P1600_L128,P6400_L128}.json      frozen fdrive.py score of the tier2 keys
  studies/factorial_drive/OUT/score/summary_tier2.json                lock check and calibration summary of the group
  studies/factorial_drive/OUT/score/{hyst_L128,hystslow_L128}.json    tier1 scores (pinned; cross-protocol block only)
  studies/factorial_drive/OUT/done/<job>.json                         executor records (card type counts only)
Binding: summary_tier2.lock.ok and its lock_sha256 == sha256(LOCK_tier2.json); the LOCK's manifest sha256 == the current
FREEZE_MANIFEST.json and every code hash in the LOCK equals the manifest's; every tier2 done record's sha256 == the locked
prediction sha256; LOCK_tier2 is in OUT/LOCK_LEDGER.txt with the same sha256.

Quantities and contrasts: the PLAN.md r2b definitions, exactly as in sources/n11_factorial_drive.py (section 6.2 Q-a and its
exploratory list; y_r = log(|r| + f_r), f = the key's noise_floor.scaled_n_ref). PLAN 6.3 Q-b (ar x rf interaction) is a tier1
analysis (it needs the ar factor); tier2 has ar = 4 only, so the frozen factorial/analysis.py is not used here. Added here and
marked exploratory in the doc: the H 2 - H 1 contrast at RF 7 (not in the PLAN 6.2 list), the 8-structure cell table per arm,
and Spearman rank correlations of the 8 structure means of y_r between protocols.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
FD = 'studies/factorial_drive'
SC = f'{FD}/OUT/score'
PK = {'p16': 'P1600_L128', 'p64': 'P6400_L128'}
T1 = {'h': 'hyst_L128', 'hs': 'hystslow_L128'}
SEEDS = (1, 2, 3, 4, 5)
ARMS = (('nllm_r1', 'mr'), ('nllm', 'm'))
STRUCTS = [f'rf{rf}_ar4_h{hh}' for rf in (3, 5, 7, 9) for hh in (1, 2)]
# sha256 of the frozen score files at the time doc 121b was written (2026-12-05). The tier1 pins equal those of
# sources/n11_factorial_drive.py. A rescore that rewrites any of them stops the build; then re-check the doc and update.
SCORE_PINS = {'P1600_L128.json': '297293d27b513ba9eb0a7f30112a8449f1e1c439718e646c7f60edaa3726bae9',
              'P6400_L128.json': '8815856294d7543da34f99a791a81fecdcab625e2b1f7dc2cfddbe57e8fff344',
              'summary_tier2.json': '3381e627cb99ec0ddd449e2cc65d6a325ab5380252cf7db2d7c5e45bd438028c',
              'hyst_L128.json': '50810ff884bfddc44919bfb61f397ffc5bf6ffc2058509c596205cc35f47fb88',
              'hystslow_L128.json': '5b205bf72dfc38c18ba94dc7eb4f5c106e80356883e6d45466cb0e453bd92da7'}
A5, A6 = 'NVIDIA RTX A5000', 'NVIDIA RTX A6000'


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def tci(D, conf):
    D = np.asarray(D, float); m = D.mean(); se = D.std(ddof=1) / np.sqrt(len(D)); q = stats.t.ppf(1 - (1 - conf) / 2, len(D) - 1)
    return m, m - q * se, m + q * se


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'n11.{k}' not in V, k
        V[f'n11.{k}'] = dict(v=int(v) if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    # ---- lock, binding, design
    for f, h in SCORE_PINS.items():
        assert sha(f'{SC}/{f}') == h, f'{SC}/{f} changed since doc 121b (pinned sha256)'
    S = json.loads((ROOT / SC / 'summary_tier2.json').read_text())
    L = json.loads((ROOT / FD / 'OUT/LOCK_tier2.json').read_text())
    lsha = sha(f'{FD}/OUT/LOCK_tier2.json')
    assert S['group'] == 'tier2' and S['lock']['ok'] and not S['lock']['problems'] and S['lock']['lock_sha256'] == lsha
    assert L['group'] == 'tier2' and L['manifest']['sha256'] == sha(f'{FD}/FREEZE_MANIFEST.json')
    FM = json.loads((ROOT / FD / 'FREEZE_MANIFEST.json').read_text())['files']
    for p, h in L['code'].items():
        rel = str(Path(p).relative_to(ROOT)) if Path(p).is_absolute() else p
        assert FM.get(rel) == h, f'LOCK_tier2 code hash differs from the freeze manifest: {rel}'
    assert any(lsha in line and line.rstrip().endswith('LOCK_tier2.json') for line in (ROOT / FD / 'OUT/LOCK_LEDGER.txt').read_text().splitlines())
    assert sorted(S['keys']) == sorted(PK.values())
    jobs = [p[len('pred/'):-len('.npz')] for p in L['predictions']]
    assert all(j.split('__')[1] in PK.values() for j in jobs)
    put('t2.njobs', len(jobs), 'd', f'{FD}/OUT/LOCK_tier2.json predictions (80 models x 2 protocols + 1 calibration)')
    put('t2.nnets', len(L['nets']), 'd', 'same: nets (80 factorial checkpoints + 1 calibration emulator)')

    H = {p: json.loads((ROOT / SC / f'{k}.json').read_text()) for p, k in PK.items()}
    R = {}
    for p, h in H.items():
        assert h['group'] == 'tier2' and h['key'] == PK[p] and h['reference']['stationary'] and h['comparison'] == 'periodic-stationary reference'
        R[p] = {w: r for w, r in h['runs'].items() if (r.get('model') or {}).get('kind') == 'factorial'}
        assert all(r['meta_check'] == 'full' and r['chains'] == 1320 and r['model']['grid'] and r['model']['spec']['ar'] == 4 for r in R[p].values())
        assert sorted(R[p]) == sorted(f'{s}_{a}_s{e}' for s in STRUCTS for a, _ in ARMS for e in SEEDS)
        assert S['keys'][PK[p]]['n_runs'] == len(h['runs']) and S['keys'][PK[p]]['reference_stationary']
        assert S['keys'][PK[p]]['n_stationary'] == sum(r['stationary'] for r in h['runs'].values())
    assert set(R['p16']) == set(R['p64']) and len(R['p16']) == 80 == (len(jobs) - 1) // 2
    assert [j for j in jobs if not j.split('__')[0] in R['p16']] == ['i9_emu_s1__P1600_L128']
    put('t2.nmodels', len(R['p16']), 'd', f'{SC}/<key>.json runs of kind factorial (8 structures x 2 arms x 5 seeds)')

    # ---- eligibility (two-sided) and distribution of r
    for p, k in PK.items():
        src = f'{SC}/{k}.json'
        Rp = R[p]; fl = H[p]['noise_floor']['scaled_n_ref']
        put(f'{p}.ref.steady', int(H[p]['reference']['stationary']), 'd', f'{src} reference.stationary (1 = periodic-stationary on the window)')
        put(f'{p}.nsteady', sum(r['stationary'] for r in Rp.values()), 'd', f'{src}: factorial runs steady-state (reference and run periodic-stationary)')
        put(f'{p}.nfinite', sum(not r['stationary'] for r in Rp.values()), 'd', 'same: finite-window')
        put(f'{p}.floor.r', fl['abs_r'], '.3f', f'{src} noise_floor.scaled_n_ref.abs_r'); put(f'{p}.floor.E', fl['E_m2_phase'], '.3f', 'same, E_m2_phase')
        rr = [r['metrics']['r']['point'] for r in Rp.values()]
        put(f'{p}.r.min', min(rr), '+.3f', f'{src}: r over the 80 factorial runs, min'); put(f'{p}.r.max', max(rr), '+.3f', 'same, max')
        put(f'{p}.r.med', float(np.median(rr)), '+.3f', 'same, median')
    # text: every tier2 run is steady-state, so the PLAN 6.4 sensitivity analysis equals the primary one
    assert all(V[f'n11.{p}.nfinite']['v'] == 0 for p in PK)

    # ---- calibration (C4r5 emulator emu_s1 rerun vs the N9 prediction file, P1600; one seed)
    cal = H['p16']['calibration']; pm = cal['primary_mean_over_seeds']
    assert cal == S['keys']['P1600_L128']['calibration'] and S['keys']['P6400_L128']['calibration'] is None
    assert all(pm[m]['agree'] and pm[m]['n_seeds'] == 1 for m in ('r', 'm2_ratio', 'E_m2_phase'))
    x = cal['per_seed']['emu_s1']
    assert x['scorer_reproduction']['ok'] and x['scorer_reproduction']['source'] == 'N9 score.json' and not x['flag_single_paired_failure']
    assert max(abs(v) for v in x['scorer_reproduction']['diffs'].values()) < 1e-8
    assert all(x[m]['agree_paired'] and x[m]['agree_combined'] for m in ('r', 'm2_ratio', 'E_m2_phase'))
    src = f'{SC}/P1600_L128.json calibration'
    put('p16.cal.r.d', pm['r']['mean_delta'], '+.3f', f'{src}.primary_mean_over_seeds.r.mean_delta (own rollout - N9 file, seed 1)')
    put('p16.cal.r.lo', pm['r']['ci95'][0], '+.3f', 'same, ci95[0]'); put('p16.cal.r.hi', pm['r']['ci95'][1], '+.3f', 'same, ci95[1]')
    put('p16.cal.m2r.d', pm['m2_ratio']['mean_delta'], '+.3f', f'{src}.primary_mean_over_seeds.m2_ratio.mean_delta')
    put('p16.cal.m2r.lo', pm['m2_ratio']['ci95'][0], '+.3f', 'same, ci95[0]'); put('p16.cal.m2r.hi', pm['m2_ratio']['ci95'][1], '+.3f', 'same, ci95[1]')
    put('p16.cal.E.d', pm['E_m2_phase']['mean_delta'], '+.4f', f'{src}.primary_mean_over_seeds.E_m2_phase.mean_delta')
    put('p16.cal.E.lo', pm['E_m2_phase']['ci95'][0], '+.3f', 'same, ci95[0]'); put('p16.cal.E.hi', pm['E_m2_phase']['ci95'][1], '+.3f', 'same, ci95[1]')
    put('p16.cal.own.r', x['r']['own'], '+.3f', f'{src}.per_seed.emu_s1.r.own (C4r5 emulator, own rollout)')
    put('p16.cal.file.r', x['r']['file'], '+.3f', 'same: r.file (N9 prediction file)')
    own, fil = H['p16']['runs']['i9_emu_s1'], H['p16']['runs']['reffile_emu_s1']
    put('p16.cal.own.steady', int(own['stationary']), 'd', f'{SC}/P1600_L128.json runs i9_emu_s1 steady-state (1 = yes)')
    put('p16.cal.file.steady', int(fil['stationary']), 'd', 'same: reffile_emu_s1')
    assert own['metrics']['r']['point'] == x['r']['own'] and fil['metrics']['r']['point'] == x['r']['file']

    # ---- Q-a (PLAN 6.2): D_s = y(rf9_ar4_h2, s) - y(rf5_ar4_h1, s), primary arm nllm_r1, auxiliary nllm; all runs (all steady)
    B, A = 'rf9_ar4_h2', 'rf5_ar4_h1'
    for p, k in PK.items():
        Rp = R[p]; fl = H[p]['noise_floor']['scaled_n_ref']
        yr = lambda w: np.log(abs(Rp[w]['metrics']['r']['point']) + fl['abs_r'])
        yE = lambda w: np.log(Rp[w]['metrics']['E_m2_phase']['point'] + fl['E_m2_phase'])
        yP = lambda w: np.log(abs(np.log(Rp[w]['metrics']['m2_ratio']['point'])) + fl['abs_log_m2_ratio'])
        for arm, t in ARMS:
            wb = [f'{B}_{arm}_s{s}' for s in SEEDS]; wa = [f'{A}_{arm}_s{s}' for s in SEEDS]
            b = f'{p}.qa.{t}'
            src = f'{SC}/{k}.json runs {B}_{arm}_s* vs {A}_{arm}_s*'
            for q, f, nm in (('yr', yr, 'y_r = log(|r| + f_r)'), ('yE', yE, 'y_E = log(E_m2_phase + f_E)'),
                             ('yP', yP, 'y_rho = log(|log m2_ratio| + f_rho)')):
                D = [f(x) - f(y) for x, y in zip(wb, wa)]
                m, lo, hi = tci(D, 0.95); _, lo2, hi2 = tci(D, 0.9875)
                put(f'{b}.{q}', m, '+.2f', f'{src}: mean D of {nm} over 5 seeds')
                put(f'{b}.{q}.lo', lo, '+.2f', 'same, 95% t interval (df 4)'); put(f'{b}.{q}.hi', hi, '+.2f', 'same')
                put(f'{b}.{q}.blo', lo2, '+.2f', 'same, Bonferroni 98.75% t interval (df 4)'); put(f'{b}.{q}.bhi', hi2, '+.2f', 'same')
                put(f'{b}.{q}.neg', sum(1 for z in D if z < 0), 'd', 'same: seeds with D < 0')
            Dr = [Rp[x]['metrics']['r']['point'] - Rp[y]['metrics']['r']['point'] for x, y in zip(wb, wa)]
            m, lo, hi = tci(Dr, 0.95)
            put(f'{b}.r', m, '+.3f', f'{src}: mean D of signed r'); put(f'{b}.r.lo', lo, '+.3f', 'same, 95% t interval'); put(f'{b}.r.hi', hi, '+.3f', 'same')
            for nm, ws in (('b', wb), ('a', wa)):
                put(f'{b}.{nm}.nsteady', sum(Rp[w]['stationary'] for w in ws), 'd', f'{SC}/{k}.json runs {ws[0][:-3]}_s*: steady-state (of 5)')
                rr = [Rp[w]['metrics']['r']['point'] for w in ws]
                put(f'{b}.{nm}.r.min', min(rr), '+.3f', 'same: r, min'); put(f'{b}.{nm}.r.max', max(rr), '+.3f', 'same, max')
    # text (primary family, y_r, arm nllm_r1): at both tier2 periods the 95 % interval lies below 0 and all 5 seeds have D < 0;
    # the Bonferroni 98.75 % interval lies below 0 at P1600 and includes 0 at P6400
    assert all(V[f'n11.{p}.qa.mr.yr.hi']['v'] < 0 and V[f'n11.{p}.qa.mr.yr.neg']['v'] == 5 for p in PK)
    assert V['n11.p16.qa.mr.yr.bhi']['v'] < 0 < V['n11.p64.qa.mr.yr.bhi']['v']
    # text (auxiliary arm nllm, y_r): the point estimate is D < 0 but the 95 % interval includes 0 at both periods
    assert all(V[f'n11.{p}.qa.m.yr']['v'] < 0 < V[f'n11.{p}.qa.m.yr.hi']['v'] for p in PK)
    # text: y_E and y_rho: the 95 % interval lies below 0 in all four cases (2 periods x 2 arms)
    assert all(V[f'n11.{p}.qa.{t}.{q}.hi']['v'] < 0 for p in PK for _, t in ARMS for q in ('yE', 'yP'))
    # text: in the primary arm rf5_ar4_h1 underestimates the loop area (r < 0) in every seed at both periods
    assert all(V[f'n11.{p}.qa.mr.a.r.max']['v'] < 0 for p in PK)
    # text: the signed-r contrast has a positive point estimate in all four cases; its interval lies above 0 at P1600 nllm_r1
    # and P6400 nllm only
    assert all(V[f'n11.{p}.qa.{t}.r']['v'] > 0 for p in PK for _, t in ARMS)
    assert [(p, t) for p in PK for _, t in ARMS if V[f'n11.{p}.qa.{t}.r.lo']['v'] > 0] == [('p16', 'mr'), ('p64', 'm')]
    # text: Bonferroni interval below 0 only at P1600 among the four primary-family protocols is checked with the tier1
    # source (n11.h / n11.hs .qa.mr.yr intervals include 0 there; asserted in sources/n11_factorial_drive.py)

    # ---- exploratory contrasts (y_r, uncorrected 95 % t interval, df 4): the PLAN 6.2 list (as in tier1) + H 2 - H 1 at RF 7
    EXP = [('rf9h2_rf5h2', 'rf9_ar4_h2', 'rf5_ar4_h2'), ('rf9h2_rf9h1', 'rf9_ar4_h2', 'rf9_ar4_h1'),
           ('rf7h2_rf7h1', 'rf7_ar4_h2', 'rf7_ar4_h1')] + \
          [(f'rf{rf}h{hh}_a', f'rf{rf}_ar4_h{hh}', A) for rf in (3, 5, 7, 9) for hh in (1, 2) if (rf, hh) not in ((5, 1), (9, 2))]
    for p, k in PK.items():
        Rp = R[p]; fl = H[p]['noise_floor']['scaled_n_ref']
        yr = lambda w: np.log(abs(Rp[w]['metrics']['r']['point']) + fl['abs_r'])
        for arm, t in ARMS:
            for tg, x, y in EXP:
                D = [yr(f'{x}_{arm}_s{s}') - yr(f'{y}_{arm}_s{s}') for s in SEEDS]
                m, lo, hi = tci(D, 0.95); b = f'{p}.qx.{t}.{tg}'
                put(b, m, '+.2f', f'{SC}/{k}.json runs {x}_{arm}_s* vs {y}_{arm}_s*: mean D of y_r')
                put(f'{b}.lo', lo, '+.2f', 'same, 95% t interval (df 4)'); put(f'{b}.hi', hi, '+.2f', 'same')
                put(f'{b}.neg', sum(1 for z in D if z < 0), 'd', 'same: seeds with D < 0')
            # text: RF 3 structures farther than rf5_ar4_h1 and H 2 closer than H 1 at RF 9, in every tier2 case (as in tier1)
            assert V[f'n11.{p}.qx.{t}.rf3h1_a.lo']['v'] > 0 and V[f'n11.{p}.qx.{t}.rf3h2_a.lo']['v'] > 0, (p, t)
            assert V[f'n11.{p}.qx.{t}.rf9h2_rf9h1.hi']['v'] < 0, (p, t)
    # text: H 2 - H 1 at RF 5 (rf5h2_a) and RF 7: intervals below 0 at P1600 in both arms; at P6400 all point estimates are
    # D < 0 but only the RF 7 contrast of the primary arm has an interval below 0
    assert all(V[f'n11.p16.qx.{t}.{c}.hi']['v'] < 0 for _, t in ARMS for c in ('rf5h2_a', 'rf7h2_rf7h1'))
    assert all(V[f'n11.p64.qx.{t}.{c}']['v'] < 0 for _, t in ARMS for c in ('rf5h2_a', 'rf7h2_rf7h1'))
    assert V['n11.p64.qx.mr.rf7h2_rf7h1.hi']['v'] < 0 and min(V[f'n11.p64.qx.{t}.rf5h2_a.hi']['v'] for _, t in ARMS) > 0
    assert V['n11.p64.qx.m.rf7h2_rf7h1.hi']['v'] > 0

    # ---- structure cells and cross-protocol ordering (exploratory). Cell = 5 seeds of one (structure, arm, protocol).
    # The tier1 files are read only here, with the same pins as the tier1 source; keys n11.t2.cell.<proto>.* are new.
    HA = {**{p: json.loads((ROOT / SC / f'{k}.json').read_text()) for p, k in T1.items()}, **H}
    KA = {**T1, **PK}
    MY = {}
    for p, h in HA.items():
        fl = h['noise_floor']['scaled_n_ref']['abs_r']
        for arm, t in ARMS:
            for st in STRUCTS:
                rs = [h['runs'][f'{st}_{arm}_s{s}'] for s in SEEDS]
                r = np.array([x['metrics']['r']['point'] for x in rs])
                tg = st.replace('_ar4_', '')            # rf9h2
                b = f't2.cell.{p}.{t}.{tg}'
                src = f'{SC}/{KA[p]}.json runs {st}_{arm}_s*'
                put(b, float(np.abs(r).mean()), '.3f', f'{src}: mean |r| over 5 seeds')
                put(f'{b}.mean', float(r.mean()), '+.3f', 'same: mean signed r')
                put(f'{b}.nsteady', sum(x['stationary'] for x in rs), 'd', 'same: steady-state runs (of 5)')
                MY[p, t, st] = float(np.log(np.abs(r) + fl).mean())
    PR = ('h', 'hs', 'p16', 'p64')
    for _, t in ARMS:
        for p in PR:
            order = sorted(STRUCTS, key=lambda st: MY[p, t, st])
            for st in ('rf5_ar4_h2', 'rf9_ar4_h2', 'rf5_ar4_h1'):
                put(f't2.rank.{p}.{t}.{st.replace("_ar4_", "")}', order.index(st) + 1, 'd',
                    f'{SC}/{KA[p]}.json: rank (1 = closest) of {st} among the 8 ar4 structures by the 5-seed mean of y_r = log(|r| + f_r)')
            # text: in every protocol and arm both RF 3 structures rank last; rf5_ar4_h2 ranks 1st or 2nd, rf9_ar4_h2 1st-3rd
            assert {order[-1], order[-2]} == {'rf3_ar4_h1', 'rf3_ar4_h2'}, (p, t, order)
            assert order.index('rf5_ar4_h2') <= 1 and order.index('rf9_ar4_h2') <= 2, (p, t, order)
        for p, q in (('h', 'p16'), ('hs', 'p16'), ('h', 'p64'), ('hs', 'p64'), ('p16', 'p64'), ('h', 'hs')):
            rho, _ = stats.spearmanr([MY[p, t, st] for st in STRUCTS], [MY[q, t, st] for st in STRUCTS])
            put(f't2.rho.{t}.{p}_{q}', rho, '+.2f', f'{SC}/{KA[p]}.json vs {KA[q]}.json: Spearman rho of the 8 ar4 structure means of y_r, arm {t} (8 points; descriptive, no p value)')
    # text: the 8-structure ordering agrees closely across all four periods in the primary arm (every rho >= 0.95) and
    # less closely in the auxiliary arm (every rho > 0.6)
    assert min(v['v'] for k, v in V.items() if k.startswith('n11.t2.rho.mr.')) >= 0.95
    assert min(v['v'] for k, v in V.items() if k.startswith('n11.t2.rho.m.')) > 0.6
    # range of the six primary-arm rank correlations (manuscript sec:mechanism; added 2026-12-05, existing keys unchanged)
    _rr = [v['v'] for k, v in V.items() if k.startswith('n11.t2.rho.mr.')]
    put('t2.rho.mr.min', min(_rr), '+.2f', 'min over the six n11.t2.rho.mr.* pairs (four periods, arm nllm_r1)')
    put('t2.rho.mr.max', max(_rr), '+.2f', 'max over the six n11.t2.rho.mr.* pairs (four periods, arm nllm_r1)')
    # text: at P6400, arm nllm, rf5_ar4_h1 ranks ahead of rf7_ar4_h2; in tier1 hyst arm nllm the RF 7 H 2 cell has the larger
    # mean |r| (the exception to H 2 < H 1 at RF >= 5 over all four periods and both arms)
    assert MY['p64', 'm', 'rf5_ar4_h1'] < MY['p64', 'm', 'rf7_ar4_h2']
    exc = [(p, t, rf) for p in PR for _, t in ARMS for rf in (5, 7, 9)
           if V[f'n11.t2.cell.{p}.{t}.rf{rf}h2']['v'] >= V[f'n11.t2.cell.{p}.{t}.rf{rf}h1']['v']]
    assert exc == [('h', 'm', 7)], exc
    # text: the RF 3 cells shrink with the period (mean |r| of rf3_ar4_h1 decreases hyst > hystslow > P1600 > P6400, both arms)
    for _, t in ARMS:
        v = [V[f'n11.t2.cell.{p}.{t}.rf3h1']['v'] for p in PR]
        assert all(a > b for a, b in zip(v, v[1:])), (t, v)
        # text: the y_r contrast rf3_ar4_h1 - rf5_ar4_h1 (seed mean) is smaller at both tier2 periods than at both tier1 periods
        d = {p: MY[p, t, 'rf3_ar4_h1'] - MY[p, t, 'rf5_ar4_h1'] for p in PR}
        assert max(d['p16'], d['p64']) < min(d['h'], d['hs']), (t, d)
    # text: every RF >= 5 cell of tier2 has mean |r| < 0.15 and both RF 3 cells > 0.15
    for p in PK:
        for _, t in ARMS:
            for st in STRUCTS:
                v = V[f'n11.t2.cell.{p}.{t}.{st.replace("_ar4_", "")}']['v']
                assert (v > 0.15) if st.startswith('rf3') else (v < 0.15), (p, t, st, v)

    # ---- H 2 - H 1 in y_r at every RF (3, 5, 7, 9) and both tier2 periods, primary arm (exploratory, uncorrected);
    # manuscript: "the same sign at every receptive field" (added 2026-12-05 after the analysis-code audit; existing keys unchanged)
    _hh = []
    for p, k in PK.items():
        Rp = R[p]; fl = H[p]['noise_floor']['scaled_n_ref']
        yr = lambda w: np.log(abs(Rp[w]['metrics']['r']['point']) + fl['abs_r'])
        for rf in (3, 5, 7, 9):
            _hh.append(float(np.mean([yr(f'rf{rf}_ar4_h2_nllm_r1_s{s}') - yr(f'rf{rf}_ar4_h1_nllm_r1_s{s}') for s in SEEDS])))
    put('t2.h2h1.mr.n', len(_hh), 'd', f'{SC}/P1600_L128.json, P6400_L128.json: H2 - H1 seed-mean contrasts of y_r, RF 3/5/7/9 x 2 periods, arm nllm_r1')
    put('t2.h2h1.mr.nneg', sum(1 for z in _hh if z < 0), 'd', 'same: contrasts with mean D < 0')
    assert len(_hh) == 8 and all(z < 0 for z in _hh), _hh
    assert abs(_hh[3] - V['n11.p16.qx.mr.rf9h2_rf9h1']['v']) < 1e-12 and abs(_hh[1] - V['n11.p16.qx.mr.rf5h2_a']['v']) < 1e-12

    # ---- card types: PROVENANCE ONLY (no hardware comparison); last executor from the done record of each locked tier2 job
    dev = Counter()
    for j in jobs:
        d = json.loads((ROOT / FD / 'OUT/done' / f'{j}.json').read_text())
        assert d['sha256'] == L['predictions'][f'pred/{j}.npz'] and d['device'] in (A5, A6)
        dev[d['device']] += 1
    src = f'{FD}/OUT/done/<job>.json device (last executor) for the locked tier2 jobs'
    put('t2.card.a5000', dev[A5], 'd', f'{src}: RTX A5000'); put('t2.card.a6000', dev[A6], 'd', 'same: RTX A6000')
    assert sum(dev.values()) == len(jobs)
    return V
