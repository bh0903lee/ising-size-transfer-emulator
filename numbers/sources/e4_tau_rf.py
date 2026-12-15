"""E4 tau_rf (coarse time step tau x receptive field RF x input frames H under the information contract; periodic drive
P = 200, 400, 1600 at L = 128, 1320 chains): numbers for docs/132.

Reads only frozen outputs (nothing is written):
  studies/tau_rf/OUT/score.json                  frozen taurf.py score (PLAN.md r4): per tau the units, cells, within-tau
                                                       contrasts, selection + small-system dynamic scores; cross-tau
                                                       contrasts, RF*, reference stationarity
  studies/tau_rf/OUT/tau<t>/LOCK.json, LOCK_LEDGER.txt, truth/TRUTH_MANIFEST.json, done/<job>.json
  studies/tau_rf/FREEZE_MANIFEST.json, OUT/STATUS.json, OUT/DONE
Binding: score.binding[tau].lock_sha256 == sha256(OUT/tau<t>/LOCK.json) and the LOCK is in that tau's ledger;
truth_manifest_sha256 == sha256(TRUTH_MANIFEST.json) whose lock_sha == the lock; scorer_sha256 == sha256(taurf.py) and
plan_sha256 == sha256(PLAN.md); every file of FREEZE_MANIFEST.json (taurf.py, PLAN.md, cfg.json, dstr.py, eligibility.py, ...)
has its frozen hash; every emulator done record's sha256 == the locked prediction; OUT/DONE exists, no FAILED, STATUS all done.
score.json is pinned to the sha256 read when doc 132 was written.

Eligibility (two-sided, studies/driven_addons/eligibility.py via dstr.unit_eligibility; doc 119): a unit (tau, structure,
seed, P) is steady-state iff the reference of ITS tau AND the model are periodic-stationary on the cycle window. Steady-state
statements use only those units ('steady_state' reading); 'all units' keys (suffix a) are a finite-window diagnostic.
Each tau is scored against its own reference (temperature held over tau-sweep blocks): every cross-tau contrast compares
errors measured against different references.

Keys (X = r for |r|, E for E_m2_phase; <t> = 1, 2, 4; <P> = 200, 400, 1600; <st> = rf3, rf5, rf7, rf9, rf3h2, rf5h2, rf9h2,
rf5d4p, rf7d4p):
  e4.n*, e4.t<t>.*                    design and eligibility counts
  e4.ref.t<t>.p<P>.{m2,A}{,.lo,.hi}   reference window-mean m2 and loop area (bootstrap percentile interval)
  e4.floor.t<t>.p<P>.X                noise floor (reference half split)
  e4.cell.t<t>.<st>.p<P>.X{,.lo,.hi}, .n   steady-state seed mean, seed-level t interval, steady-state seeds (of 6)
  e4.cell.t<t>.<st>.p<P>.Xa           all-units seed mean (6 seeds)
  e4.rfs.t<t>.p<P>.X, .best, .ns      RF* (smallest sufficient RF, PLAN 5), best RF, seeds used (steady-state reading);
                                       e4.rfsa.* the all-units reading
  e4.x.<c>.p<P>.X{,.lo,.hi,.n,.neg}   cross-tau contrasts (PLAN 5), steady-state seeds; e4.xa.* all units
  e4.w.t<t>.<c>.p<P>.X{,.lo,.hi,.n}   within-tau contrasts (dstr.contrast, seed-level t), steady-state seeds
  e4.dyn.t<t>.<st>.{D,B,Q,sel}        small-system held-out dynamic scores, seed means (6 seeds); e4.dyn.t<t>.{Dfl,Qfl} floors
  e4.q4.t<t>.p<P>.X                   Spearman rho (descriptive) between D_tau and the steady-state driven error of the
                                       structures of one tau
"""
import glob
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
E = 'studies/tau_rf'
SCORE_SHA = '3f0a3d21e2780e67422e3b2cb47eacd0d0b49ba6a50d0368ae946767a9e17d84'
TAUS = ('1', '2', '4')
PS = ('200', '400', '1600')
XS = {'r': 'abs_r', 'E': 'E_m2_phase'}
SEEDS = (1, 2, 3, 4, 5, 6)
STRUCTS = {'1': ['AR4-RF3', 'AR4-RF5', 'AR4-RF7', 'AR4-RF9', 'AR4-RF3-H2', 'AR4-RF5-H2'],
           '2': ['AR4-RF3', 'AR4-RF5', 'AR4-RF7', 'AR4-RF9', 'AR4-RF5-H2', 'AR4-RF9-H2'],
           '4': ['AR4-RF3', 'AR4-RF5', 'AR4-RF7', 'AR4-RF9', 'AR4-RF5-H2', 'AR4-RF9-H2', 'AR4-RF5-D4P', 'AR4-RF7-D4P']}
CROSS = {'lc1': 'LC1_tau1_RF5v3', 'lc2': 'LC2_tau4_RF9v5', 'lc3': 'LC3_tau4_RF9v7', 'int53': 'INT_5v3_tau1_vs_2',
         'int95': 'INT_9v5_tau4_vs_2', 'm1': 'MATCH_tau1', 'm4': 'MATCH_tau4', 'mem1rf3': 'MEM_tau1_RF3',
         'mem4rf5': 'MEM_tau4_RF5', 'mem4rf9': 'MEM_tau4_RF9'}


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def tg(st):
    return st.replace('AR4-', '').replace('-', '').lower()        # AR4-RF5-H2 -> rf5h2, AR4-RF5-D4P -> rf5d4p


def tci(D):
    D = np.asarray(D, float); m = D.mean()
    if len(D) < 2:
        return m, None, None
    se = D.std(ddof=1) / np.sqrt(len(D)); q = stats.t.ppf(0.975, len(D) - 1)
    return m, m - q * se, m + q * se


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'e4.{k}' not in V, k
        V[f'e4.{k}'] = dict(v=int(v) if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    g = lambda k: V[f'e4.{k}']['v']

    # ---- integrity and binding
    sp = f'{E}/OUT/score.json'
    assert sha(sp) == SCORE_SHA, 'E4 score.json changed since doc 132'
    S = json.loads((ROOT / sp).read_text())
    assert S['plan'] == 'studies/tau_rf/PLAN.md r4' and S['plan_sha256'] == sha(f'{E}/PLAN.md')
    assert S['scorer_sha256'] == sha(f'{E}/taurf.py') and S['final_model_applied'] == []
    FM = json.loads((ROOT / E / 'FREEZE_MANIFEST.json').read_text())['files']
    assert all(sha(p) == h for p, h in FM.items()) and f'{E}/taurf.py' in FM and f'{E}/PLAN.md' in FM
    assert 'studies/driven_addons/eligibility.py' in FM and 'studies/drive_structure/dstr.py' in FM
    assert (ROOT / E / 'OUT/DONE').exists() and not (ROOT / E / 'OUT/FAILED').exists()
    ST = json.loads((ROOT / E / 'OUT/STATUS.json').read_text())
    assert ST['stage'] == 'done' and ST['jobs_done'] == ST['jobs_total'] and not ST['conflicts']['n']
    assert all(j['done'] == j['total'] and not j['failed'] for j in ST['jobs'].values())
    for t in TAUS:
        b = S['binding'][t]; lp = f'{E}/OUT/tau{t}/LOCK.json'
        assert b['lock_sha256'] == sha(lp) and b['contract_id'] == S['tau'][t]['view']['contract_id']
        assert any(b['lock_sha256'] in l and l.rstrip().endswith(f'tau{t}/LOCK.json') for l in (ROOT / E / f'OUT/tau{t}/LOCK_LEDGER.txt').read_text().splitlines())
        tm = json.loads((ROOT / E / f'OUT/tau{t}/truth/TRUTH_MANIFEST.json').read_text())
        assert b['truth_manifest_sha256'] == sha(f'{E}/OUT/tau{t}/truth/TRUTH_MANIFEST.json') and tm['lock_sha'] == b['lock_sha256']
        assert (b['n13_lock_sha256'] is not None) == (t == '2') and S['tau'][t]['mode'] == ('n13' if t == '2' else 'train')
    src = sp

    # ---- emulator done records: sha256 == locked prediction; card types (provenance only)
    dev = Counter(); g1gpu3 = 0; nemu = 0
    for t in TAUS:
        Lk = json.loads((ROOT / E / f'OUT/tau{t}/LOCK.json').read_text())['predictions']
        for f in glob.glob(str(ROOT / E / f'OUT/tau{t}/done/*_L128.json')):
            if '.pending.' in f:
                continue
            d = json.loads(Path(f).read_text())
            if d.get('family') != 'emu':
                continue
            nemu += 1
            assert Lk[f"pred/{d['job']}.npz"] == d['sha256'], d['job']
            dev[d['device']] += 1
            g1gpu3 += int(d['host'] == 'nodeA' and str(d['gpu']) == '3')
    assert nemu == 360 and dev == Counter({'NVIDIA RTX A6000': 360}) and g1gpu3 == 0
    put('card.a6000', dev['NVIDIA RTX A6000'], 'd', f'{E}/OUT/tau*/done/*_L128.json (family emu) device: RTX A6000 (all driven rollouts)')
    put('card.g1gpu3', g1gpu3, 'd', 'same: rollouts recorded on nodeA GPU 3 (the card that failed 2026-12-02)')

    # ---- training data identity (tau 1, 4 regenerate contract 0's microscopic chains with another record spacing)
    fr = [v for t in ('1', '4') for v in S['tau'][t]['same_trajectory_as_contract0'].values()]
    assert len(fr) == 18 and all(v == 1.0 for v in fr)
    put('data.nfiles', len(fr), 'd', f'{src}: tau.{{1,4}}.same_trajectory_as_contract0 (files with common-time frames bitwise equal to contract 0: all, fraction 1.0)')

    # ---- design and eligibility
    U = {}
    for t in TAUS:
        assert sorted(S['cells'][t]) == sorted(STRUCTS[t])
        for P in PS:
            p = S['tau'][t]['P'][P]
            assert p['protocol']['period'] == int(P) and not p['baselines']
            assert p['truth']['stationarity']['passed'] and S['reference_stationary'][t][P]
            assert sorted(p['units']) == sorted(f'{st}_s{s}' for st in STRUCTS[t] for s in SEEDS)
            for n, u in p['units'].items():
                assert u['eligible'] == (u['class'] == 'steady_state') == u['stationarity']['passed'] and u['eligible'] == u['scored']
                assert u['eligible'] == (u['failed_sides'] == [])
                assert n == f"{u['key']}_s{u['seed']}"
                U[t, P, u['key'], u['seed']] = u
    put('nmodels', sum(len(STRUCTS[t]) * len(SEEDS) for t in TAUS), 'd', f'{src}: models (structures x 6 seeds, tau 1: 6, tau 2: 6, tau 4: 8 structures)')
    put('nmodels.trained', sum(len(STRUCTS[t]) * len(SEEDS) for t in ('1', '4')), 'd', 'same: trained in this study (tau 1, 4); tau 2 = N13 checkpoints')
    put('nref.steady', sum(S['reference_stationary'][t][P] for t in TAUS for P in PS), 'd', f'{src} reference_stationary: references periodic-stationary (of 9)')
    put('nunits', len(U), 'd', f'{src}: units (tau, structure, seed, P)')
    put('nsteady', sum(u['eligible'] for u in U.values()), 'd', 'same: steady-state units (reference and model periodic-stationary)')
    put('nfinite', sum(not u['eligible'] for u in U.values()), 'd', 'same: finite-window units')
    for t in TAUS:
        put(f't{t}.nmodels', len(STRUCTS[t]) * len(SEEDS), 'd', f'{src}: tau {t} models')
        for P in PS:
            us = [u for (tt, pp, _, _), u in U.items() if tt == t and pp == P]
            put(f't{t}.p{P}.nunits', len(us), 'd', f'{src}: tau {t}, P = {P}: units')
            put(f't{t}.p{P}.nsteady', sum(u['eligible'] for u in us), 'd', 'same: steady-state units')
    # every finite-window unit fails on the model side only (all references stationary), and none at P = 1600
    assert all(u['failed_sides'] == ['model'] for u in U.values() if not u['eligible'])
    put('p1600.nfinite', sum(not u['eligible'] for (t, P, _, _), u in U.items() if P == '1600'), 'd', f'{src}: finite-window units at P = 1600')
    put('p200.nfinite', sum(not u['eligible'] for (t, P, _, _), u in U.items() if P == '200'), 'd', 'same, P = 200')
    put('p400.nfinite', sum(not u['eligible'] for (t, P, _, _), u in U.items() if P == '400'), 'd', 'same, P = 400')

    # ---- references and noise floors
    for t in TAUS:
        for P in PS:
            tr = S['tau'][t]['P'][P]['truth']; nf = S['tau'][t]['P'][P]['noise_half_split']; b = f'ref.t{t}.p{P}'
            put(f'{b}.m2', tr['m2w']['point'], '.4f', f'{src}: tau.{t}.P.{P}.truth.m2w.point (window-mean m2 of the tau {t} reference)')
            put(f'{b}.m2.lo', tr['m2w']['ci95'][0], '.4f', 'same, bootstrap percentile ci95[0]'); put(f'{b}.m2.hi', tr['m2w']['ci95'][1], '.4f', 'same, ci95[1]')
            put(f'{b}.A', tr['A']['point'], '.5f', f'{src}: tau.{t}.P.{P}.truth.A.point (loop area)')
            put(f'{b}.A.lo', tr['A']['ci95'][0], '.5f', 'same, ci95[0]'); put(f'{b}.A.hi', tr['A']['ci95'][1], '.5f', 'same, ci95[1]')
            for xk, X in XS.items():
                put(f'floor.t{t}.p{P}.{xk}', nf['r' if xk == 'r' else X], '.3f', f'{src}: tau.{t}.P.{P}.noise_half_split.{"r" if xk == "r" else X} (noise floor)')

    # ---- cells (recomputed from the units; equal to score.cells)
    C = {}
    for t in TAUS:
        for st in STRUCTS[t]:
            for P in PS:
                cs = S['cells'][t][st]['P'][P]
                el = [s for s in SEEDS if U[t, P, st, s]['eligible']]
                assert cs['n_scored'] == len(el)
                b = f'cell.t{t}.{tg(st)}.p{P}'
                put(f'{b}.n', len(el), 'd', f'{src}: tau {t}, {st}, P = {P}: steady-state seeds (of 6)')
                for xk, X in XS.items():
                    xs = [U[t, P, st, s][X]['point'] for s in el]
                    m, lo, hi = tci(xs)
                    ref = cs[f'{X}|steady_state']
                    assert ref['n'] == len(el) and abs(ref['mean'] - m) < 1e-12
                    if lo is not None:
                        assert abs(ref['ci95'][0] - lo) < 1e-9 and abs(ref['ci95'][1] - hi) < 1e-9
                    put(f'{b}.{xk}', m, '.3f', f'{src}: tau.{t}.P.{P}.units.{st}_s*.{X}, mean over steady-state seeds (= cells.{t}.{st}.P.{P}."{X}|steady_state")')
                    if lo is not None:
                        put(f'{b}.{xk}.lo', lo, '.3f', 'same, seed-level 95% t interval, ci95[0]'); put(f'{b}.{xk}.hi', hi, '.3f', 'same, ci95[1]')
                    ma = float(np.mean([U[t, P, st, s][X]['point'] for s in SEEDS]))
                    assert abs(cs[X]['mean'] - ma) < 1e-12
                    put(f'{b}.{xk}a', ma, '.3f', f'{src}: same structure, all 6 units (finite-window diagnostic)')
                    C[t, st, P, xk] = m

    # ---- RF* (PLAN 5; AR4 H1, one common seed set)
    for rd, pre in (('steady_state', 'rfs'), ('all_units', 'rfsa')):
        for t in TAUS:
            for P in PS:
                for xk, X in XS.items():
                    q = S['rf_min'][rd][t][P][X]; b = f'{pre}.t{t}.p{P}.{xk}'
                    assert q['rf_min'] is not None and q['k_se'] == 2.0
                    put(b, q['rf_min'], 'd', f'{src}: rf_min.{rd}.{t}.{P}.{X}.rf_min (smallest RF whose seed-paired difference to the best is <= 2 SE)')
                    put(f'{b}.best', q['best_rf'], 'd', 'same: best_rf (lowest seed mean)')
                    put(f'{b}.ns', len(q['seeds']), 'd', 'same: number of common seeds used')
    rs = [g(f'rfs.t{t}.p{P}.{xk}') for t in TAUS for P in PS for xk in XS]
    # text: RF* is 5 or 7 in every (tau, P, metric); never 3 and never 9 (steady-state reading)
    assert set(rs) <= {5, 7}
    for t in TAUS:
        put(f'rfs.t{t}.n7', sum(g(f'rfs.t{t}.p{P}.{xk}') == 7 for P in PS for xk in XS), 'd', f'{src}: rf_min.steady_state.{t}: (P, metric) combinations (of 6) with RF* = 7')
    # text: tau 2 has RF* = 5 in all six combinations; tau 4 has RF* = 7 in five of six (RF* = 5 for |r| at P = 1600)
    assert g('rfs.t2.n7') == 0 and g('rfs.t4.n7') == 5 and g('rfs.t4.p1600.r') == 5
    # threshold sensitivity of RF* (k = 1 and 3 standard errors instead of 2; recomputed from rf_min.steady_state diffs)
    for k in (1, 3):
        for t in TAUS:
            for P in PS:
                for xk, X in XS.items():
                    q = S['rf_min']['steady_state'][t][P][X]
                    tied = [int(st.split('RF')[1]) for st, d in q['diffs'].items() if d['mean'] <= k * d['se']]
                    if k == 2:
                        assert min(tied) == q['rf_min']
                    put(f'rfs{k}.t{t}.p{P}.{xk}', min(tied), 'd', f'{src}: rf_min.steady_state.{t}.{P}.{X}.diffs: smallest RF with mean <= {k} SE (threshold sensitivity; the PLAN rule uses 2 SE)')
            put(f'rfs{k}.t{t}.n7', sum(g(f'rfs{k}.t{t}.p{P}.{xk}') == 7 for P in PS for xk in XS), 'd', f'same: (P, metric) combinations (of 6) with RF* = 7 at {k} SE, tau {t}')
    put('rfs.nmono', sum(g(f'rfs.t1.p{P}.{xk}') <= g(f'rfs.t2.p{P}.{xk}') <= g(f'rfs.t4.p{P}.{xk}') for P in PS for xk in XS), 'd',
        f'{src}: (P, metric) combinations (of 6) with RF*(tau 1) <= RF*(tau 2) <= RF*(tau 4), steady-state reading')

    # ---- cross-tau contrasts (recomputed from the units; equal to score.cross)
    for ck, name in CROSS.items():
        cr = S['cross'][name]; terms = cr['terms']
        for P in PS:
            for xk, X in XS.items():
                per = {s: sum(c * U[str(t), P, st, s][X]['point'] for t, st, c in terms) for s in SEEDS}
                for rd, pre in (('steady_state', 'x'), ('all_units', 'xa')):
                    q = cr['P'][P][rd][X]
                    ss = [s for s in SEEDS if rd == 'all_units' or all(U[str(t), P, st, s]['eligible'] for t, st, _ in terms)]
                    assert q['seeds'] == ss and all(abs(q['per_seed'][str(s)] - per[s]) < 1e-12 for s in ss)
                    m, lo, hi = tci([per[s] for s in ss])
                    assert abs(q['mean'] - m) < 1e-12 and (lo is None or abs(q['ci95'][0] - lo) < 1e-9)
                    b = f'{pre}.{ck}.p{P}.{xk}'
                    put(b, m, '+.3f', f'{src}: cross.{name}.P.{P}.{rd}.{X}.mean ({cr["text"]}; seed-paired, {"steady-state seeds" if pre == "x" else "all 6 seeds"})')
                    if lo is not None:
                        put(f'{b}.lo', lo, '+.3f', 'same, seed-level 95% t interval, ci95[0]'); put(f'{b}.hi', hi, '+.3f', 'same, ci95[1]')
                    put(f'{b}.n', len(ss), 'd', 'same: seeds'); put(f'{b}.neg', sum(per[s] < 0 for s in ss), 'd', 'same: seeds with a negative contrast')
                    if pre == 'x' and lo is not None:
                        # add the sampling error of each tau's own reference (shared by all units of that tau; the seed-level t
                        # interval does not contain it). |r|: delta method, d|r|/d log A_ref = -sign(r)(1 + r), relative SD of
                        # A_ref from the reference bootstrap (truth.A.sd / point); same-tau terms combine with their signs.
                        # E_m2_phase: no reference-only replicates are stored; bound per tau = sum_k |c_k| x (seed mean of the
                        # unit bootstrap SD) / sqrt(2) (equal chain counts: about half the unit variance is the reference's),
                        # same-tau terms added without cancellation (conservative).
                        vr = 0.0
                        for tt in {t for t, _, _ in terms}:
                            if xk == 'r':
                                tr = S['tau'][str(tt)]['P'][P]['truth']['A']; rel = tr['sd'] / tr['point']
                                gg = sum(c * np.mean([-np.sign(U[str(t), P, st, s_]['r']['point']) * (1 + U[str(t), P, st, s_]['r']['point']) for s_ in ss])
                                         for t, st, c in terms if t == tt)
                                vr += (gg * rel) ** 2
                            else:
                                vr += sum(abs(c) * np.mean([U[str(t), P, st, s_][X]['sd'] for s_ in ss]) / np.sqrt(2) for t, st, c in terms if t == tt) ** 2
                        q_ = stats.t.ppf(0.975, len(ss) - 1); se_ = (hi - m) / q_
                        st_ = np.sqrt(se_ ** 2 + vr)
                        put(f'{b}.rlo', m - q_ * st_, '+.3f', 'same, interval including the reference sampling error of each tau (seed-level t SE combined with the reference term; see source), [0]')
                        put(f'{b}.rhi', m + q_ * st_, '+.3f', 'same, [1]')

    # ---- within-tau contrasts (score values; seed-level t over steady-state seeds)
    W = {}
    for t in TAUS:
        for P in PS:
            for c, cc in S['tau'][t]['P'][P]['contrasts'].items():
                for xk, X in XS.items():
                    q = cc[X]['steady_state']; b = f'w.t{t}.{c.lower().replace("_", "")}.p{P}.{xk}'
                    if q is None:
                        continue
                    put(f'{b}.n', q['n_seeds'], 'd', f'{src}: tau.{t}.P.{P}.contrasts.{c}.{X}.steady_state.n_seeds')
                    if q.get('seed_t'):
                        put(b, q['seed_t']['point'], '+.3f', f'{src}: tau.{t}.P.{P}.contrasts.{c}.{X}.steady_state.seed_t.point (seed-paired, steady-state seeds)')
                        put(f'{b}.lo', q['seed_t']['ci95'][0], '+.3f', 'same, seed-level 95% t interval, ci95[0]'); put(f'{b}.hi', q['seed_t']['ci95'][1], '+.3f', 'same, ci95[1]')
                        W[t, c, P, xk] = (q['seed_t']['point'], q['seed_t']['ci95'], q['n_seeds'], q['sign_consistent'])

    # ---- small-system held-out dynamic scores (seed means; contract data only)
    dc = S['dyn_cells']
    assert dc['n_common'] == len(dc['common']) and all(v == dc['n_common'] for v in dc['n_per_tau'].values())
    put('dyn.ncells', dc['n_common'], 'd', f'{src}: dyn_cells.n_common (temperature x size cells common to the three tau)')
    DY = {}
    for t in TAUS:
        sel = S['tau'][t]['selection']
        assert sorted(sel) == sorted(f'{st}_s{s}' for st in STRUCTS[t] for s in SEEDS)
        assert all(x['dyn']['n_cells'] == dc['n_common'] for x in sel.values())
        for k, kk in (('Dfl', 'D_tau_floor'), ('Qfl', 'Q_floor')):
            put(f'dyn.t{t}.{k}', float(np.mean([x['dyn'][kk] for x in sel.values()])), '.3f', f'{src}: tau.{t}.selection.*.dyn.{kk}, mean (training chains in place of the emulator)')
        for st in STRUCTS[t]:
            xs = [sel[f'{st}_s{s}'] for s in SEEDS]
            for k, kk in (('D', 'D_tau'), ('B', 'B_tau'), ('Q', 'Q')):
                put(f'dyn.t{t}.{tg(st)}.{k}', float(np.mean([x['dyn'][kk] for x in xs])), '+.3f' if k == 'B' else '.3f', f'{src}: tau.{t}.selection.{st}_s*.dyn.{kk}, mean over 6 seeds')
            put(f'dyn.t{t}.{tg(st)}.sel', float(np.mean([x['selection_score'] for x in xs])), '.4f', f'{src}: tau.{t}.selection.{st}_s*.selection_score (rollout-validation score), mean')
            DY[t, st] = g(f'dyn.t{t}.{tg(st)}.D')
    # Q4: per tau, rank agreement of D_tau with the steady-state driven error over that tau's structures (descriptive)
    for t in TAUS:
        for P in PS:
            for xk in XS:
                rho, _ = stats.spearmanr([DY[t, st] for st in STRUCTS[t]], [C[t, st, P, xk] for st in STRUCTS[t]])
                put(f'q4.t{t}.p{P}.{xk}', rho, '+.2f', f'{src}: Spearman rho of D_tau (seed mean) and the steady-state seed mean of {XS[xk]} at P = {P} over the {len(STRUCTS[t])} tau-{t} structures (descriptive, no p value)')
    for t in TAUS:
        keep = [st for st in STRUCTS[t] if 'RF3' not in st]
        for P in PS:
            for xk in XS:
                rho, _ = stats.spearmanr([DY[t, st] for st in keep], [C[t, st, P, xk] for st in keep])
                put(f'q4x.t{t}.p{P}.{xk}', rho, '+.2f', f'same as e4.q4.t{t}.p{P}.{xk} without the RF3 structures ({len(keep)} structures)')
    q4 = [g(f'q4.t{t}.p{P}.{xk}') for t in TAUS for P in PS for xk in XS]
    put('q4.min', min(q4), '+.2f', 'min over the 18 e4.q4.* rank correlations'); put('q4.max', max(q4), '+.2f', 'same, max')
    put('q4.npos', sum(v > 0 for v in q4), 'd', 'number of the 18 e4.q4.* rank correlations above 0')
    # text: 17 of 18 positive; the exception is tau 4, |r|, P = 1600 (rho about 0)
    assert g('q4.npos') == 17 and min(q4) == g('q4.t4.p1600.r')

    # ---- which tau is best (each tau against its own reference)
    combos = [(P, xk) for P in PS for xk in XS]
    best5 = {(P, xk): min(TAUS, key=lambda t: C[t, 'AR4-RF5', P, xk]) for P, xk in combos}
    put('rf5.t2best.n', sum(v == '2' for v in best5.values()), 'd', f'{src}: (P, metric) combinations (of 6) where AR4-RF5 has its lowest steady-state seed mean at tau 2')
    put('rf5.t2best.E.n', sum(best5[P, 'E'] == '2' for P in PS), 'd', 'same, E_m2_phase only (of 3 periods)')
    assert [k for k, v in best5.items() if v != '2'] == [('1600', 'r')] and best5['1600', 'r'] == '4'
    bestall = {(P, xk): min(((t, st) for t in TAUS for st in STRUCTS[t]), key=lambda z: C[z[0], z[1], P, xk]) for P, xk in combos}
    put('best.t2.n', sum(v[0] == '2' for v in bestall.values()), 'd', f'{src}: (P, metric) combinations (of 6) whose lowest cell over all tau and structures is a tau-2 cell')
    put('best.t2h2.n', sum(v[0] == '2' and v[1].endswith('-H2') for v in bestall.values()), 'd', 'same, and the cell is a two-input-frame structure')
    assert g('best.t2.n') == g('best.t2h2.n') == 6
    # AR4-RF3 at tau 1, 2: selection at the learning-rate floor and window-mean m2 ratio (ordered-phase failure)
    for t in TAUS:
        sel = S['tau'][t]['selection']
        put(f'sel.t{t}.rf3.nlrmin', sum('lr_min' in sel[f'AR4-RF3_s{s}']['edge_flags_final'] for s in SEEDS), 'd', f'{src}: tau.{t}.selection.AR4-RF3_s*.edge_flags_final containing lr_min (of 6)')
    assert g('sel.t1.rf3.nlrmin') == 5 and g('sel.t2.rf3.nlrmin') == 6 and g('sel.t4.rf3.nlrmin') == 0
    m2r = [U[t, P, 'AR4-RF3', s]['m2_ratio']['point'] for t in ('1', '2') for P in PS for s in SEEDS if U[t, P, 'AR4-RF3', s]['eligible']]
    put('rf3.m2r.min', min(m2r), '.1f', f'{src}: AR4-RF3 units at tau 1, 2 (steady-state): window-mean m2 ratio model/reference, min')
    put('rf3.m2r.max', max(m2r), '.1f', 'same, max')
    m2r4 = [U['4', P, 'AR4-RF3', s]['m2_ratio']['point'] for P in PS for s in SEEDS if U['4', P, 'AR4-RF3', s]['eligible']]
    put('rf3.t4.m2r.max', max(m2r4), '.1f', 'same at tau 4, max')
    # cells below the |r| noise floor
    bf = sorted((t, tg(st), P) for t in TAUS for st in STRUCTS[t] for P in PS if C[t, st, P, 'r'] <= g(f'floor.t{t}.p{P}.r'))
    put('cell.nbelowfloor', len(bf), 'd', f'{src}: cells whose steady-state seed mean |r| is at or below the |r| noise floor')
    assert bf == [('2', 'rf5h2', '1600'), ('2', 'rf5h2', '400'), ('2', 'rf9h2', '1600')], bf

    # ---- text assertions (doc 132); I = 95% seed-level t interval of the steady-state reading
    below = lambda k: g(f'{k}.hi') < 0
    above = lambda k: g(f'{k}.lo') > 0
    incl = lambda k: g(f'{k}.lo') <= 0 <= g(f'{k}.hi')
    cells = [(P, xk) for P in PS for xk in XS]
    assert g('p1600.nfinite') == 0
    # consistency: cross MEM / LC contrasts equal the within-tau contrasts on the same steady-state seeds
    for ck, w in (('mem1rf3', 'w.t1.h2rf3'), ('mem4rf9', 'w.t4.h2rf9'), ('mem4rf5', 'w.t4.h2rf5'), ('lc1', 'w.t1.rf5v3'),
                  ('lc2', 'w.t4.rf9v5'), ('lc3', 'w.t4.rf9v7')):
        for P, xk in cells:
            assert abs(g(f'x.{ck}.p{P}.{xk}') - g(f'{w}.p{P}.{xk}')) < 1e-9 and g(f'x.{ck}.p{P}.{xk}.n') == g(f'{w}.p{P}.{xk}.n'), (ck, P, xk)
    # Q1, tau 1: RF5 is far better than RF3 (LC1 interval below 0, every steady-state seed negative), in all six (P, X)
    assert all(below(f'x.lc1.p{P}.{xk}') and g(f'x.lc1.p{P}.{xk}.neg') == g(f'x.lc1.p{P}.{xk}.n') for P, xk in cells)
    # ... and the RF3 cell is above 1 in |r| at tau 1 and tau 2 at every period, but below 1 at tau 4
    assert all(g(f'cell.t{t}.rf3.p{P}.r') > 1 for t in ('1', '2') for P in PS) and all(g(f'cell.t4.rf3.p{P}.r') < 1 for P in PS)
    # Q1, tau 4: RF9 - RF5 below 0 except |r| at P = 200 and 1600 (interval includes 0); RF9 - RF7 includes 0 everywhere
    assert [(P, xk) for P, xk in cells if not below(f'x.lc2.p{P}.{xk}')] == [('200', 'r'), ('1600', 'r')]
    assert all(incl(f'x.lc3.p{P}.{xk}') for P, xk in cells)
    # capacity controls (tau 4, fixed depth, parameter-matched width): RF9 - RF5-D4P below 0 except |r| at P = 1600;
    # RF9 - RF7-D4P, RF5-D4P - RF5 and RF7-D4P - RF7 include 0 everywhere
    assert [(P, xk) for P, xk in cells if not below(f'w.t4.rf9vrf5d4p.p{P}.{xk}')] == [('1600', 'r')]
    assert all(incl(f'w.t4.{c}.p{P}.{xk}') for c in ('rf9vrf7d4p', 'rf5d4pvrf5', 'rf7d4pvrf7') for P, xk in cells)
    # interactions: INT_9v5 below 0 at P = 400 (both) and P = 1600 E; INT_5v3 above 0 for |r| at P = 200, 400, below 0 for E
    assert [(P, xk) for P, xk in cells if below(f'x.int95.p{P}.{xk}')] == [('400', 'r'), ('400', 'E'), ('1600', 'E')]
    assert above('x.int53.p200.r') and above('x.int53.p400.r') and incl('x.int53.p1600.r') and all(below(f'x.int53.p{P}.E') for P in PS)
    # Q2 MATCH: tau1-RF3 worse than tau2-RF5 in every seed, all six (P, X)
    assert all(above(f'x.m1.p{P}.{xk}') and g(f'x.m1.p{P}.{xk}.neg') == 0 for P, xk in cells)
    # tau4-RF9 vs tau2-RF5: worse at P = 200 (both); |r| smaller at P = 400 and 1600; E larger at P = 400, includes 0 at 1600
    assert above('x.m4.p200.r') and above('x.m4.p200.E') and below('x.m4.p400.r') and below('x.m4.p1600.r')
    assert above('x.m4.p400.E') and incl('x.m4.p1600.E')
    # Q3: tau 1 RF3 H2 - H1: E below 0 at every P; |r| below 0 at P = 1600 only
    assert all(below(f'x.mem1rf3.p{P}.E') for P in PS) and [P for P in PS if below(f'x.mem1rf3.p{P}.r')] == ['1600']
    # tau 4: H2 - H1 at RF5 includes 0 everywhere; at RF9 includes 0 except |r| at P = 400 (above 0)
    assert all(incl(f'x.mem4rf5.p{P}.{xk}') for P, xk in cells)
    assert [(P, xk) for P, xk in cells if not incl(f'x.mem4rf9.p{P}.{xk}')] == [('400', 'r')] and above('x.mem4rf9.p400.r')
    # tau 2: H2 - H1 below 0 at P = 400, 1600 for RF5 and RF9 (both metrics)
    assert all(below(f'w.t2.{c}.p{P}.{xk}') for c in ('h2rf5', 'h2rf9') for P in ('400', '1600') for xk in XS)
    # tau 1 RF5: H2 - H1 below 0 for |r| at P = 400, 1600 and for E at P = 1600
    assert below('w.t1.h2rf5.p400.r') and below('w.t1.h2rf5.p1600.r') and below('w.t1.h2rf5.p1600.E')
    # Q4 small-system (physical time, comparable across tau): every H2 structure at tau 1, 2 has smaller D_tau than its H1
    # counterpart; the H1 structures with RF >= 5 have their largest D_tau at tau 1, where they are slow (B_tau > 0)
    assert all(g(f'dyn.t{t}.{h}.D') < g(f'dyn.t{t}.{h[:-2]}.D') for t, h in (('1', 'rf3h2'), ('1', 'rf5h2'), ('2', 'rf5h2'), ('2', 'rf9h2')))
    assert all(g(f'dyn.t1.{st}.D') > max(g(f'dyn.t2.{st}.D'), g(f'dyn.t4.{st}.D')) and g(f'dyn.t1.{st}.B') > 0 for st in ('rf5', 'rf7', 'rf9'))
    # reference sampling error: the only (contrast, P, metric) whose interval side changes is INT_9v5, |r|, P = 400 (now includes 0)
    side = lambda lo_, hi_: 'below' if hi_ < 0 else 'above' if lo_ > 0 else 'incl'
    ch = [(c, P, xk) for c in CROSS for P, xk in cells if f'e4.x.{c}.p{P}.{xk}.rlo' in V
          and side(g(f'x.{c}.p{P}.{xk}.lo'), g(f'x.{c}.p{P}.{xk}.hi')) != side(g(f'x.{c}.p{P}.{xk}.rlo'), g(f'x.{c}.p{P}.{xk}.rhi'))]
    assert ch == [('int95', '400', 'r')], ch
    put('x.nside.changed', len(ch), 'd', 'cross-tau contrasts (contrast x P x metric) whose interval side changes when the reference sampling error is added')
    # tau 1 RF5: H2 - H1 in E at P = 200 is above 0 (H2 worse)
    assert above('w.t1.h2rf5.p200.E')
    # RF* threshold sensitivity: with 1 SE, RF* = 7 in 3 (tau 1) and 2 (tau 2) combinations; with 3 SE none; tau 4 unchanged
    assert (g('rfs1.t1.n7'), g('rfs1.t2.n7'), g('rfs1.t4.n7'), g('rfs3.t1.n7'), g('rfs3.t2.n7'), g('rfs3.t4.n7')) == (3, 2, 5, 0, 0, 5)
    # tau 1 rank correlation rests on the RF3 structures: without them P = 200 E is negative
    assert g('q4x.t1.p200.E') < -0.5 and g('q4.t1.p200.E') > 0
    # tau 4: RF5 is the lowest H1 structure for |r| at P = 1600
    assert g('rfs.t4.p1600.r.best') == 5
    # at P = 1600 |r|, tau 4 RF5 and RF9 are below tau 2 RF5 and RF9 (different references)
    assert all(g(f'cell.t4.{st}.p1600.r') < g(f'cell.t2.{st}.p1600.r') for st in ('rf5', 'rf9'))
    # tau 2 without RF3: range of rho from P = 1600 |r| (min) to P = 200 E (max)
    q2 = [g(f'q4x.t2.p{P}.{xk}') for P, xk in cells]
    assert min(q2) == g('q4x.t2.p1600.r') and max(q2) == g('q4x.t2.p200.E')
    # tau 1 has RF* = 7 in one of six combinations
    assert g('rfs.t1.n7') == 1
    # the three references of one P agree within 5 % in window-mean m2 and loop area
    for P in PS:
        for q in ('m2', 'A'):
            xs = [g(f'ref.t{t}.p{P}.{q}') for t in TAUS]
            assert max(xs) / min(xs) < 1.05, (P, q, xs)
    # tau 1 RF3-H2: E above five times the tau 1 RF5 cell at every P
    assert all(g(f'cell.t1.rf3h2.p{P}.E') > 5 * g(f'cell.t1.rf5.p{P}.E') for P in PS)
    # Q4 ranges: tau 2 all >= 0.75, tau 1 all >= 0.45, tau 4 all < 0.65
    assert min(g(f'q4.t2.p{P}.{xk}') for P, xk in cells) >= 0.75 and min(g(f'q4.t1.p{P}.{xk}') for P, xk in cells) >= 0.45
    assert max(g(f'q4.t4.p{P}.{xk}') for P, xk in cells) < 0.65
    # AR4-RF5 |r| across tau (different references): tau 4 below tau 2 at P = 1600, above at P = 200
    assert g('cell.t4.rf5.p1600.r') < g('cell.t2.rf5.p1600.r') and g('cell.t4.rf5.p200.r') > g('cell.t2.rf5.p200.r')
    # cells with at most 3 steady-state seeds: tau 2 RF9, tau 4 RF3 and RF5-H2, all at P = 200
    assert sorted(k for k, v in V.items() if k.startswith('e4.cell.') and k.endswith('.n') and v['v'] <= 3) == \
        ['e4.cell.t2.rf9.p200.n', 'e4.cell.t4.rf3.p200.n', 'e4.cell.t4.rf5h2.p200.n']
    # every D_tau is above its floor (the floor is the data-to-data value)
    assert all(v['v'] > g(f'dyn.t{k.split(".")[2][1]}.Dfl') for k, v in V.items() if k.startswith('e4.dyn.t') and k.endswith('.D'))
    # ---- manuscript bindings (S6i sec:timestep, tab:tau(b), m2_setup; 2026-12-09)
    # tab:tau(b) marks exactly these cells with their steady-state seed count (fewer than 6)
    assert sorted(k for k, v in V.items() if k.startswith('e4.cell.') and k.endswith('.n') and v['v'] < 6) == sorted(
        f'e4.cell.{c}.n' for c in ('t1.rf5.p200', 't1.rf7.p400', 't1.rf9.p200', 't1.rf9.p400', 't2.rf9.p200', 't2.rf9h2.p200',
                                   't4.rf3.p200', 't4.rf5.p200', 't4.rf7.p200', 't4.rf5h2.p200', 't4.rf5h2.p400',
                                   't4.rf5d4p.p400', 't4.rf7d4p.p200'))
    put('rf5.t2best.nw', g('rf5.t2best.n'), 'w', 'e4.rf5.t2best.n as a word (main text)')
    # RF* counts over the four (P, metric) combinations at P = 400, 1600 (P = 200 has cells with <= 3 steady-state seeds)
    LONG = [(P, xk) for P in ('400', '1600') for xk in XS]
    for t, rf in (('1', 5), ('2', 5), ('4', 7)):
        put(f'rfs.t{t}.n{rf}l', sum(g(f'rfs.t{t}.p{P}.{xk}') == rf for P, xk in LONG), 'w', f'number of the 4 (P = 400, 1600; metric) combinations with RF* = {rf} at tau {t}')
    assert (g('rfs.t1.n5l'), g('rfs.t2.n5l'), g('rfs.t4.n7l')) == (3, 4, 3)
    assert all(g(f'rfs.t{t}.p{P}.{xk}') in (5, 7) for t in TAUS for P, xk in LONG)
    # text: "the smallest sufficient RF is 5 at tau 2 in all six (P, metric) combinations, 7 at tau 4 in five of six,
    #        5 at tau 1 in five of six"; "the lowest cell of every combination is a tau-2 two-frame cell"
    assert all(g(f'rfs.t2.p{P}.{xk}') == 5 for P in PS for xk in XS)
    assert sum(g(f'rfs.t1.p{P}.{xk}') == 5 for P in PS for xk in XS) == 6 - g('rfs.t1.n7') == 5
    assert sum(g(f'rfs.t4.p{P}.{xk}') == 7 for P in PS for xk in XS) == g('rfs.t4.n7') == 5
    # text: "AR4-RF5 at tau 1 has the largest small-system tau_int error"
    assert g('dyn.t1.rf5.D') > max(g('dyn.t2.rf5.D'), g('dyn.t4.rf5.D'))
    return V
