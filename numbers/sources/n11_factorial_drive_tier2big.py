"""N11 factorial_drive, group tier2_big (L = 256, P = 1600, cycles 10-19, 1320 chains): stage-B structures
ar4 x rf{5,9} x hist{1,2} in arm nllm (20 models) plus rf5_ar4_h1 and rf9_ar4_h2 in arm nllm_r1 (10 models, the Q-a pair),
5 seeds each, 30 locked predictions, no calibration job: numbers for docs/121c.

Keys: n11.p16b.* (P1600_L256). They mirror the tier2 keys of sources/n11_factorial_drive_tier2.py (n11.p16.*, n11.t2.cell.p16.*)
so that a table can carry an L = 256 column next to the P1600 / P6400 L = 128 columns:
  n11.p16b.cell.<arm>.<cell>{,.mean,.nsteady}   like n11.t2.cell.p16.<arm>.<cell> (mean |r| over 5 seeds; mean signed r; steady runs)
  n11.p16b.qa.<arm>.<y>{,.lo,.hi,.neg}           like n11.p16.qa.* (PLAN 6.2 Q-a, L256 reported as auxiliary; no Bonferroni,
                                                 the PLAN's adjusted family is the four L = 128 protocols)
  n11.p16b.qx.m.<contrast>{,.lo,.hi,.neg}        exploratory contrasts available in arm nllm (all four structures present)
  n11.p16b.dl.<arm>.<cell>{,.lo,.hi,.neg}        exploratory: same model, same seed, y_r at L = 256 minus y_r at L = 128 (P1600);
                                                 each size is scored against its own reference and its own noise floor
Every tier2_big run and the L = 256 reference are periodic-stationary on the window (asserted), so the both-sides eligibility rule
(studies/driven_addons/eligibility.py; doc 119) admits every unit and the steady-state reading equals the all-runs reading.

Reads only frozen outputs (nothing is written):
  studies/factorial_drive/OUT/LOCK_tier2_big.json                 group lock (predictions, code, nets, manifest)
  studies/factorial_drive/OUT/score/P1600_L256.json               frozen fdrive.py score of the tier2_big key
  studies/factorial_drive/OUT/score/summary_tier2_big.json        lock check and calibration summary of the group
  studies/factorial_drive/OUT/score/P1600_L128.json               tier2 score (pinned as in the tier2 source; L-contrast only)
  studies/factorial_drive/OUT/done/<job>.json                     executor records (card type counts only)
Binding: summary_tier2_big.lock.ok and its lock_sha256 == sha256(LOCK_tier2_big.json); the LOCK's manifest sha256 == the current
FREEZE_MANIFEST.json and every code hash in the LOCK equals the manifest's; every tier2_big done record's sha256 == the locked
prediction sha256; LOCK_tier2_big is in OUT/LOCK_LEDGER.txt with the same sha256; OUT/DONE exists.

Quantities: PLAN.md r2b section 4 and 6, as in the tier2 source (y_r = log(|r| + f_r), y_E = log(E_m2_phase + f_E),
y_rho = log(|log m2_ratio| + f_rho), f = the key's noise_floor.scaled_n_ref; seed-paired t intervals, df 4).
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
KEY, K128 = 'P1600_L256', 'P1600_L128'
SEEDS = (1, 2, 3, 4, 5)
ARMS = (('nllm_r1', 'mr'), ('nllm', 'm'))
CELLS = {'mr': ['rf5_ar4_h1', 'rf9_ar4_h2'], 'm': ['rf5_ar4_h1', 'rf5_ar4_h2', 'rf9_ar4_h1', 'rf9_ar4_h2']}
# sha256 of the frozen files at the time doc 121c was written (2026-12-09); P1600_L128 pin equals the tier2 source's
SCORE_PINS = {'P1600_L256.json': '93679532814d6fcfce63c0c938e63c9cc1c18fb73f9bfe7cf79810b17695ee74',
              'summary_tier2_big.json': '91b8c9a1b090b417893c03ab69b01abc9b28141f8a16b9e7ab9a6cafb5f180e2',
              'P1600_L128.json': '297293d27b513ba9eb0a7f30112a8449f1e1c439718e646c7f60edaa3726bae9'}
LOCK_SHA = 'a6cae8dc0754c47bedbdaf8654e2ea6e0bc872c8adc1e7cc17ea2a5475518537'
A5, A6 = 'NVIDIA RTX A5000', 'NVIDIA RTX A6000'


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def tci(D, conf=0.95):
    D = np.asarray(D, float); m = D.mean(); se = D.std(ddof=1) / np.sqrt(len(D)); q = stats.t.ppf(1 - (1 - conf) / 2, len(D) - 1)
    return m, m - q * se, m + q * se


def tag(st):
    return st.replace('_ar4_', '')            # rf9_ar4_h2 -> rf9h2


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'n11.{k}' not in V, k
        V[f'n11.{k}'] = dict(v=int(v) if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    # ---- lock, binding, design
    for f, h in SCORE_PINS.items():
        assert sha(f'{SC}/{f}') == h, f'{SC}/{f} changed since doc 121c (pinned sha256)'
    assert (ROOT / FD / 'OUT/DONE').exists()
    S = json.loads((ROOT / SC / 'summary_tier2_big.json').read_text())
    L = json.loads((ROOT / FD / 'OUT/LOCK_tier2_big.json').read_text())
    lsha = sha(f'{FD}/OUT/LOCK_tier2_big.json')
    assert lsha == LOCK_SHA
    assert S['group'] == 'tier2_big' and S['lock']['ok'] and not S['lock']['problems'] and S['lock']['lock_sha256'] == lsha
    assert L['group'] == 'tier2_big' and L['manifest']['sha256'] == sha(f'{FD}/FREEZE_MANIFEST.json')
    FM = json.loads((ROOT / FD / 'FREEZE_MANIFEST.json').read_text())['files']
    for p, h in L['code'].items():
        rel = str(Path(p).relative_to(ROOT)) if Path(p).is_absolute() else p
        assert FM.get(rel) == h, f'LOCK_tier2_big code hash differs from the freeze manifest: {rel}'
    assert any(lsha in line and line.rstrip().endswith('LOCK_tier2_big.json') for line in (ROOT / FD / 'OUT/LOCK_LEDGER.txt').read_text().splitlines())
    assert list(S['keys']) == [KEY] and S['keys'][KEY]['calibration'] is None
    jobs = [p[len('pred/'):-len('.npz')] for p in L['predictions']]
    assert all(j.split('__')[1] == KEY for j in jobs)
    put('p16b.njobs', len(jobs), 'd', f'{FD}/OUT/LOCK_tier2_big.json predictions (30 models x 1 protocol; no calibration job)')
    put('p16b.nnets', len(L['nets']), 'd', 'same: nets')

    h = json.loads((ROOT / SC / f'{KEY}.json').read_text())
    src = f'{SC}/{KEY}.json'
    assert h['group'] == 'tier2_big' and h['key'] == KEY and h['comparison'] == 'periodic-stationary reference'
    assert h['protocol']['period'] == 1600 and h['window'] == list(range(10, 20))
    assert h['reference']['stationary'] and h['reference']['chains'] == 1320
    R = h['runs']
    assert all(r['model']['kind'] == 'factorial' and r['meta_check'] == 'full' and r['chains'] == 1320 and r['model']['grid']
               and r['model']['spec']['ar'] == 4 for r in R.values())
    want = sorted(f'{st}_{arm}_s{s}' for arm, t in ARMS for st in CELLS[t] for s in SEEDS)
    assert sorted(R) == want and sorted(j.split('__')[0] for j in jobs) == want
    assert S['keys'][KEY]['n_runs'] == len(R) and S['keys'][KEY]['reference_stationary']
    assert S['keys'][KEY]['n_stationary'] == sum(r['stationary'] for r in R.values())
    put('p16b.nmodels', len(R), 'd', f'{src} runs (arm nllm 4 structures + arm nllm_r1 2 structures, 5 seeds)')

    # ---- eligibility (two-sided), noise floor, distribution of r
    fl = h['noise_floor']['scaled_n_ref']
    put('p16b.ref.steady', int(h['reference']['stationary']), 'd', f'{src} reference.stationary (1 = periodic-stationary on the window)')
    put('p16b.nsteady', sum(r['stationary'] for r in R.values()), 'd', f'{src}: runs steady-state (reference and run periodic-stationary)')
    put('p16b.nfinite', sum(not r['stationary'] for r in R.values()), 'd', 'same: finite-window')
    assert V['n11.p16b.nfinite']['v'] == 0          # text: every run steady-state; sensitivity analysis = primary analysis
    put('p16b.floor.r', fl['abs_r'], '.3f', f'{src} noise_floor.scaled_n_ref.abs_r'); put('p16b.floor.E', fl['E_m2_phase'], '.3f', 'same, E_m2_phase')
    rr = [r['metrics']['r']['point'] for r in R.values()]
    put('p16b.r.min', min(rr), '+.3f', f'{src}: r over the 30 runs, min'); put('p16b.r.max', max(rr), '+.3f', 'same, max')
    put('p16b.r.med', float(np.median(rr)), '+.3f', 'same, median')
    # reference loop area and window-mean m2 (L = 256 vs L = 128 references; descriptive)
    h128 = json.loads((ROOT / SC / f'{K128}.json').read_text())
    assert h128['reference']['stationary'] and h128['key'] == K128
    put('p16b.ref.A', h['reference']['A'], '.4f', f'{src} reference.A (window-mean loop area of the L = 256 reference)')
    put('p16b.ref.m2', h['reference']['m2w'], '.4f', f'{src} reference.m2w (window-mean m2)')
    put('p16b.ref128.A', h128['reference']['A'], '.4f', f'{SC}/{K128}.json reference.A (L = 128 reference, same protocol)')
    put('p16b.ref128.m2', h128['reference']['m2w'], '.4f', 'same, m2w')

    yr = lambda hh, w: np.log(abs(hh['runs'][w]['metrics']['r']['point']) + hh['noise_floor']['scaled_n_ref']['abs_r'])
    yE = lambda hh, w: np.log(hh['runs'][w]['metrics']['E_m2_phase']['point'] + hh['noise_floor']['scaled_n_ref']['E_m2_phase'])
    yP = lambda hh, w: np.log(abs(np.log(hh['runs'][w]['metrics']['m2_ratio']['point'])) + hh['noise_floor']['scaled_n_ref']['abs_log_m2_ratio'])

    # ---- structure cells (5 seeds of one structure and arm); keys like n11.t2.cell.p16.<arm>.<cell>
    MY = {}
    for arm, t in ARMS:
        for st in CELLS[t]:
            rs = [R[f'{st}_{arm}_s{s}'] for s in SEEDS]
            r = np.array([x['metrics']['r']['point'] for x in rs])
            b = f'p16b.cell.{t}.{tag(st)}'
            s_ = f'{src} runs {st}_{arm}_s*'
            put(b, float(np.abs(r).mean()), '.3f', f'{s_}: mean |r| over 5 seeds')
            put(f'{b}.mean', float(r.mean()), '+.3f', 'same: mean signed r')
            put(f'{b}.nsteady', sum(x['stationary'] for x in rs), 'd', 'same: steady-state runs (of 5)')
            put(f'{b}.E', float(np.mean([x['metrics']['E_m2_phase']['point'] for x in rs])), '.3f', 'same: mean E_m2_phase')
            MY[t, st] = float(np.mean([yr(h, f'{st}_{arm}_s{s}') for s in SEEDS]))
            put(f'{b}.rsd', float(np.mean([x['metrics']['r']['sd'] for x in rs])), '.3f', 'same: mean over seeds of the per-run bootstrap SD of r (rollout and reference chain sampling)')
            put(f'{b}.ssd', float(np.std(r, ddof=1)), '.3f', 'same: SD of r over the 5 seeds')
    # text: every H1 cell underestimates the loop area on average (mean signed r < 0); the r range spans both signs
    assert all(V[f'n11.p16b.cell.{t}.{tag(st)}.mean']['v'] < 0 for _, t in ARMS for st in CELLS[t] if st.endswith('h1'))
    assert min(rr) < 0 < max(rr)
    # text: in arm nllm the two H2 cells have smaller mean |r| than the two H1 cells; RF 9 H1 has the largest
    cm = {st: V[f'n11.p16b.cell.m.{tag(st)}']['v'] for st in CELLS['m']}
    assert max(cm['rf5_ar4_h2'], cm['rf9_ar4_h2']) < min(cm['rf5_ar4_h1'], cm['rf9_ar4_h1'])
    assert max(cm, key=cm.get) == 'rf9_ar4_h1'
    # ranks among the 4 arm-nllm structures by the 5-seed mean of y_r, at L = 256 and (same 4 cells) at L = 128
    MY128 = {st: float(np.mean([yr(h128, f'{st}_nllm_s{s}') for s in SEEDS])) for st in CELLS['m']}
    o256 = sorted(CELLS['m'], key=lambda st: MY['m', st]); o128 = sorted(CELLS['m'], key=lambda st: MY128[st])
    for st in CELLS['m']:
        put(f'p16b.rank.m.{tag(st)}', o256.index(st) + 1, 'd', f'{src}: rank (1 = closest) of {st} among the 4 arm-nllm structures by the 5-seed mean of y_r')
        put(f'p16b.rank128.m.{tag(st)}', o128.index(st) + 1, 'd', f'{SC}/{K128}.json: rank of {st} among the same 4 arm-nllm structures (L = 128)')
    # text: at both sizes the two H2 structures take ranks 1-2, rf5_ar4_h1 rank 3 and rf9_ar4_h1 rank 4 (the H2 pair swaps)
    for o in (o256, o128):
        assert set(o[:2]) == {'rf5_ar4_h2', 'rf9_ar4_h2'} and o[2:] == ['rf5_ar4_h1', 'rf9_ar4_h1'], o

    # text (S6f2, 2026-12-10): the seed SD of r in the two primary-arm cells is 'comparable to' the mean per-run bootstrap SD
    # (both printed); guard: ratio between 0.8 and 1.2
    assert all(0.8 < V[f'n11.p16b.cell.mr.{tag(st)}.ssd']['v'] / V[f'n11.p16b.cell.mr.{tag(st)}.rsd']['v'] < 1.2 for st in CELLS['mr'])
    # text: rf9_ar4_h2 mean signed r is near 0 in nllm_r1 and positive (overestimate) in nllm; rf5_ar4_h1 negative in both
    assert abs(V['n11.p16b.cell.mr.rf9h2.mean']['v']) < V['n11.p16b.floor.r']['v'] and V['n11.p16b.cell.m.rf9h2.mean']['v'] > 0
    # manuscript (m5, S6f tab:factdrive; 2026-12-09): 'AR4-RF9-H2 at the noise floor' = mean signed r within the floor and
    # mean |r| within 1.25 x the floor
    assert V['n11.p16b.cell.mr.rf9h2']['v'] < 1.25 * V['n11.p16b.floor.r']['v']

    # ---- Q-a (PLAN 6.2; L256 auxiliary): D_s = y(rf9_ar4_h2, s) - y(rf5_ar4_h1, s), both arms
    B, A = 'rf9_ar4_h2', 'rf5_ar4_h1'
    for arm, t in ARMS:
        wb = [f'{B}_{arm}_s{s}' for s in SEEDS]; wa = [f'{A}_{arm}_s{s}' for s in SEEDS]
        b = f'p16b.qa.{t}'; s_ = f'{src} runs {B}_{arm}_s* vs {A}_{arm}_s*'
        for q, f, nm in (('yr', yr, 'y_r = log(|r| + f_r)'), ('yE', yE, 'y_E = log(E_m2_phase + f_E)'),
                         ('yP', yP, 'y_rho = log(|log m2_ratio| + f_rho)')):
            D = [f(h, x) - f(h, y) for x, y in zip(wb, wa)]
            m, lo, hi = tci(D)
            put(f'{b}.{q}', m, '+.2f', f'{s_}: mean D of {nm} over 5 seeds')
            put(f'{b}.{q}.lo', lo, '+.2f', 'same, 95% t interval (df 4)'); put(f'{b}.{q}.hi', hi, '+.2f', 'same')
            put(f'{b}.{q}.neg', sum(1 for z in D if z < 0), 'd', 'same: seeds with D < 0')
        Dr = [R[x]['metrics']['r']['point'] - R[y]['metrics']['r']['point'] for x, y in zip(wb, wa)]
        m, lo, hi = tci(Dr)
        put(f'{b}.r', m, '+.3f', f'{s_}: mean D of signed r'); put(f'{b}.r.lo', lo, '+.3f', 'same, 95% t interval'); put(f'{b}.r.hi', hi, '+.3f', 'same')
    # text: y_r: point estimate D < 0 in both arms, 95% interval includes 0, 4 of 5 seeds D < 0
    for _, t in ARMS:
        assert V[f'n11.p16b.qa.{t}.yr']['v'] < 0 < V[f'n11.p16b.qa.{t}.yr.hi']['v'] and V[f'n11.p16b.qa.{t}.yr.neg']['v'] == 4, t
        # text: y_E: interval below 0 and all 5 seeds D < 0 in both arms
        assert V[f'n11.p16b.qa.{t}.yE.hi']['v'] < 0 and V[f'n11.p16b.qa.{t}.yE.neg']['v'] == 5, t
        assert V[f'n11.p16b.qa.{t}.r']['v'] > 0                 # signed r: positive point estimate in both arms
    # text: y_rho below 0 in arm nllm_r1, includes 0 in arm nllm; signed-r interval includes 0 in nllm_r1, above 0 in nllm
    assert V['n11.p16b.qa.mr.yP.hi']['v'] < 0 < V['n11.p16b.qa.m.yP.hi']['v']
    assert V['n11.p16b.qa.mr.r.lo']['v'] < 0 < V['n11.p16b.qa.m.r.lo']['v']
    # text: L = 256 vs L = 128 (P1600, arm nllm_r1, y_r): point estimates within 0.1, the L = 256 interval wider
    t2 = __import__('n11_factorial_drive_tier2').values()
    assert abs(V['n11.p16b.qa.mr.yr']['v'] - t2['n11.p16.qa.mr.yr']['v']) < 0.1
    assert V['n11.p16b.qa.mr.yr.hi']['v'] - V['n11.p16b.qa.mr.yr.lo']['v'] > t2['n11.p16.qa.mr.yr.hi']['v'] - t2['n11.p16.qa.mr.yr.lo']['v']

    # ---- exploratory contrasts in arm nllm (y_r, uncorrected 95% t interval, df 4)
    EXP = [('rf9h2_rf5h2', 'rf9_ar4_h2', 'rf5_ar4_h2'), ('rf9h2_rf9h1', 'rf9_ar4_h2', 'rf9_ar4_h1'),
           ('rf5h2_a', 'rf5_ar4_h2', A), ('rf9h1_a', 'rf9_ar4_h1', A)]
    for tg, x, y in EXP:
        D = [yr(h, f'{x}_nllm_s{s}') - yr(h, f'{y}_nllm_s{s}') for s in SEEDS]
        m, lo, hi = tci(D); b = f'p16b.qx.m.{tg}'
        put(b, m, '+.2f', f'{src} runs {x}_nllm_s* vs {y}_nllm_s*: mean D of y_r')
        put(f'{b}.lo', lo, '+.2f', 'same, 95% t interval (df 4)'); put(f'{b}.hi', hi, '+.2f', 'same')
        put(f'{b}.neg', sum(1 for z in D if z < 0), 'd', 'same: seeds with D < 0')
    # text: H2 - H1 at RF 9: interval below 0, 5/5 seeds; the other three contrasts have intervals that include 0
    assert V['n11.p16b.qx.m.rf9h2_rf9h1.hi']['v'] < 0 and V['n11.p16b.qx.m.rf9h2_rf9h1.neg']['v'] == 5
    for c in ('rf9h2_rf5h2', 'rf5h2_a', 'rf9h1_a'):
        assert V[f'n11.p16b.qx.m.{c}.lo']['v'] < 0 < V[f'n11.p16b.qx.m.{c}.hi']['v'], c
    assert abs(V['n11.p16b.qx.m.rf9h2_rf9h1']['v'] - t2['n11.p16.qx.m.rf9h2_rf9h1']['v']) < 0.2   # text: similar to L = 128
    # text: the arm-nllm rf5_ar4_h2 cell overestimates the loop area in all 5 seeds (mean r = mean |r| > 0)
    assert V['n11.p16b.cell.m.rf5h2.mean']['v'] > 0 and abs(V['n11.p16b.cell.m.rf5h2.mean']['v'] - V['n11.p16b.cell.m.rf5h2']['v']) < 1e-12

    # ---- same model and seed, L = 256 minus L = 128 (P1600; each size against its own reference; exploratory)
    for arm, t in ARMS:
        for st in CELLS[t]:
            ws = [f'{st}_{arm}_s{s}' for s in SEEDS]
            assert all(h128['runs'][w]['stationary'] for w in ws)
            D = [yr(h, w) - yr(h128, w) for w in ws]
            m, lo, hi = tci(D); b = f'p16b.dl.{t}.{tag(st)}'
            put(b, m, '+.2f', f'{src} vs {SC}/{K128}.json runs {st}_{arm}_s*: mean over seeds of y_r(L256) - y_r(L128)')
            put(f'{b}.lo', lo, '+.2f', 'same, 95% t interval (df 4)'); put(f'{b}.hi', hi, '+.2f', 'same')
            put(f'{b}.neg', sum(1 for z in D if z < 0), 'd', 'same: seeds with D < 0')
    dls = {(t, st): V[f'n11.p16b.dl.{t}.{tag(st)}'] for _, t in ARMS for st in CELLS[t]}
    put('p16b.dl.min', min(v['v'] for v in dls.values()), '+.2f', 'min over the six n11.p16b.dl.* seed means')
    put('p16b.dl.max', max(v['v'] for v in dls.values()), '+.2f', 'max over the six n11.p16b.dl.* seed means')
    # text: every H1 cell has a smaller y_r at L = 256 than at L = 128 (interval below 0, 5/5 seeds); among the H2 cells only
    # rf9_ar4_h2 in arm nllm_r1 has an interval below 0, the two arm-nllm H2 cells include 0
    below = sorted(f'{t}.{tag(st)}' for (t, st) in dls if V[f'n11.p16b.dl.{t}.{tag(st)}.hi']['v'] < 0)
    assert below == ['m.rf5h1', 'm.rf9h1', 'mr.rf5h1', 'mr.rf9h2'], below
    assert all(V[f'n11.p16b.dl.{t}.{tag(st)}.neg']['v'] == 5 for (t, st) in dls if st.endswith('h1'))

    # ---- card types: PROVENANCE ONLY (no hardware comparison); last executor from the done record of each locked job
    dev = Counter()
    for j in jobs:
        d = json.loads((ROOT / FD / 'OUT/done' / f'{j}.json').read_text())
        assert d['sha256'] == L['predictions'][f'pred/{j}.npz'] and d['device'] in (A5, A6)
        dev[d['device']] += 1
    s_ = f'{FD}/OUT/done/<job>.json device (last executor) for the locked tier2_big jobs'
    put('p16b.card.a5000', dev[A5], 'd', f'{s_}: RTX A5000'); put('p16b.card.a6000', dev[A6], 'd', 'same: RTX A6000')
    assert sum(dev.values()) == len(jobs)
    return V
