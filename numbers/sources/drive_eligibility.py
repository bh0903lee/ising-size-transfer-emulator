"""Both-sides stationarity eligibility of the period scan (N8) and its long runs (N9): numbers for docs/119 and
the stationarity statements of the manuscript (m3_drive tab:dxi footnote, S6 tab:dxifull caption, sec:dxi long runs).

Reads only (nothing is written):
  studies/driven_addons/out/N8/OUT/eligibility.json   (eligibility.py on studies/driven_xi/OUT/score.json)
  studies/driven_addons/out/N9/OUT/eligibility.json   (eligibility.py on studies/driven_xi_long/OUT/score.json)
and checks that each eligibility.json was made from the score.json that the period-scan sources read (score_sha256).
eligibility.py (Audit followups r1, F08) changes no number. It classes a unit (P, model, L) as 'steady_state' if the
reference of the same (P, L) and the model are periodic-stationary on the cycle window, and a paired contrast
(extrapolation - model, one per metric) as steady_state if the reference, the model and the extrapolation curve are
stationary; everything else is 'finite_window' (a description of a finite-time window). The frozen scorer labelled the
paired contrasts without either flag. Stationarity flags were recomputed from the recorded npz with dxi's own functions
and agree with score.json (recheck, asserted).
Keys: elig.n8.*, elig.n9.* (counts of paired contrasts are per metric, i.e. two per (unit, extrapolation) row).
N12 and N15 eligibility is in n12_short_long.py and n15_drive_sens.py.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
EL = {'n8': 'studies/driven_addons/out/N8/OUT/eligibility.json', 'n9': 'studies/driven_addons/out/N9/OUT/eligibility.json'}
SC = {'n8': 'studies/driven_xi/OUT/score.json', 'n9': 'studies/driven_xi_long/OUT/score.json'}
EL_SHA = {'n8': 'ecf334389cb2a9bdd2766156d0ae8d0e401f47b1c0136adab0ca5b88c768de9f', 'n9': 'ead719e249921375314cd74f04150f2e96aac243055ce04f060a707af50b1cd5'}   # pinned 2026-12-09
WORSE, BETTER, UNRES = 'baseline worse', 'baseline better', 'difference unresolved (CI includes 0)'


def load(k):
    raw = (ROOT / EL[k]).read_bytes(); assert hashlib.sha256(raw).hexdigest() == EL_SHA[k], f'{EL[k]} changed'
    e = json.loads(raw)
    assert e['source']['score_sha256'] == hashlib.sha256((ROOT / SC[k]).read_bytes()).hexdigest(), f'{EL[k]} is stale'
    assert all(x['identical'] for x in e['recheck'])   # recomputed stationarity = recorded flags
    return e


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'elig.{k}' not in V, k
        V[f'elig.{k}'] = dict(v=v, fmt=fmt, src=src)

    FIN = {}
    for k in ('n8', 'n9'):
        e = load(k)
        src = EL[k]
        units, rows, lab, base_fail, ref_fail = [], [], Counter(), set(), set()
        for P, p in e['P'].items():
            for L, r in p['reference'].items():
                if not r['stationary'] and int(L) >= 128:
                    ref_fail.add((int(P), int(L)))
            for run, u in p['models'].items():
                units.append((int(P), run, u))
            for L, bb in p['baselines'].items():
                for b, v in bb.items():
                    if 'baseline' in v['failed_sides']:
                        base_fail.add((int(P), int(L), b))
            for x in p['paired']:
                rows.append(x)
                for m in ('dE_m2', 'd_abs_r'):
                    lab[x['family'], x['class'], x[m]['label']] += 1
        fams = sorted({x['family'] for x in rows})
        put(f'{k}.units', len(units), 'd', f'{src}: model units (P, model, L)')
        put(f'{k}.units.finite', sum(1 for *_, u in units if not u['eligible']), 'd', 'same: finite-window units')
        for f in fams:
            n = {c: sum(v for (ff, cc, _), v in lab.items() if ff == f and cc == c) for c in ('steady_state', 'finite_window')}
            put(f'{k}.{f}.n', n['steady_state'] + n['finite_window'], 'd', f'{src}: paired contrasts with the {f} seeds (4 extrapolations x 2 metrics per unit)')
            put(f'{k}.{f}.steady', n['steady_state'], 'd', 'same: steady-state'); put(f'{k}.{f}.finite', n['finite_window'], 'd', 'same: finite-window')
        if k == 'n8':
            import driven_xi
            D = driven_xi.values()
            assert V['elig.n8.emu.n']['v'] == D['dxi.n.emu']['v'] and V['elig.n8.mpnn.n']['v'] == D['dxi.n.mpnn']['v']
            # text (S6 sec:dxi): all emulator contrasts favour the emulator -- in both classes
            assert all(l == WORSE for (f, c, l) in lab if f == 'emu')
            # the MPNN contrasts that do not favour the MPNN are all finite-window: crossover form at P = 100 and 200,
            # where the L = 128 reference is not periodic-stationary
            nw = [x for x in rows if x['family'] == 'mpnn' and (x['dE_m2']['label'] != WORSE or x['d_abs_r']['label'] != WORSE)]
            assert nw and all(x['class'] == 'finite_window' and x['P'] in ('100', '200') and x['baseline'] == 'cross' and 'reference' in x['failed_sides'] for x in nw)
            put('n8.mpnn.finite.better', lab['mpnn', 'finite_window', BETTER], 'd', f'{src}: finite-window MPNN contrasts favouring the extrapolation')
            put('n8.mpnn.finite.unres', lab['mpnn', 'finite_window', UNRES], 'd', 'same: unresolved')
            put('n8.mpnn.notworse', lab['mpnn', 'finite_window', BETTER] + lab['mpnn', 'finite_window', UNRES], 'd', 'same: not favouring the MPNN')
            assert V['elig.n8.mpnn.notworse']['v'] == D['dxi.n.mpnn.notworse.w']['v']
            assert lab['mpnn', 'steady_state', WORSE] == V['elig.n8.mpnn.steady']['v']   # every steady-state MPNN contrast favours the MPNN
            # tab:dxi footnote and tab:dxifull caption: reference L = 128 not stationary at P = 100 and 200; emulator not
            # stationary at P = 100 (all model seeds) and P = 200 (model seed 2) at L = 128, and in every L = 256 run
            assert ref_fail == {(100, 128), (200, 128)}
            bad_model = sorted((P, run) for P, run, u in units if not u['model_stationary'])
            emu_bad = [x for x in bad_model if x[1].startswith('emu')]
            assert emu_bad == [(100, 'emu_s1_L128'), (100, 'emu_s2_L128'), (100, 'emu_s3_L128'), (200, 'emu_s2_L128'),
                               (1600, 'emu_s1_L256'), (3200, 'emu_s1_L256'), (6400, 'emu_s1_L256')], emu_bad
            assert [x for x in bad_model if x[1].startswith('mpnn')] == [(200, 'mpnn_s2_L128')]   # not stated in tab:dxifull (reported)
            # emulator contrasts: finite-window exactly where the reference (P = 100, 200 at L = 128), the model (L = 256
            # seed 1) or the crossover-form curve is not stationary -- so at P = 100 and 200 no steady-state contrast exists
            for x in rows:
                if x['family'] == 'emu':
                    P, L = int(x['P']), x['L']
                    fin = (P, L) in ref_fail or L == 256 or (P, L, x['baseline']) in base_fail
                    assert (x['class'] == 'finite_window') == fin, x
            put('n8.ref.nfail', len(ref_fail), 'd', f'{src}: L = 128 references without periodic stationarity (P = 100, 200)')
            # extrapolation curves without stationarity: only the crossover form
            assert base_fail == {(800, 256, 'cross'), (1600, 256, 'cross'), (3200, 128, 'cross'), (3200, 256, 'cross'), (6400, 128, 'cross'), (6400, 256, 'cross')}
            put('n8.cross.nfail', len(base_fail), 'd', f'{src}: (P, L) at which the crossover-form curve is not periodic-stationary')
        else:
            # text (m3 sec:drive-xi, S6 long runs, tab:dxilong): every unit and every reference periodic-stationary ...
            assert not ref_fail and all(u['eligible'] for *_, u in units)
            # ... but the crossover-form curve at L = 256 is not, at all three periods (finite-window contrasts)
            assert base_fail == {(1600, 256, 'cross'), (3200, 256, 'cross'), (6400, 256, 'cross')}
            assert all(l == WORSE for (f, c, l) in lab)
            put('n9.cross.nfail', len(base_fail), 'd', f'{src}: periods at which the L = 256 crossover-form curve is not periodic-stationary')
            put('n9.finite.rows', sum(1 for x in rows if x['class'] == 'finite_window'), 'd', f'{src}: finite-window (unit, extrapolation) pairs')
        FIN[k] = rows
    # final measurement of the period scan (structure review 2026-12-09, TERMS rule 10c): scan runs at P <= 800 (L = 128),
    # long runs at P >= 1600 (L = 128 and 256); the scan runs at P >= 1600 are superseded and not counted.
    fr = [x for x in FIN['n8'] if x['family'] == 'emu' and int(x['P']) <= 800] + [x for x in FIN['n9'] if x['family'] == 'emu']
    assert all(int(x['L']) == 128 for x in FIN['n8'] if x['family'] == 'emu' and int(x['P']) <= 800)
    n = {c: 2 * sum(1 for x in fr if x['class'] == c) for c in ('steady_state', 'finite_window')}
    assert all(x[m]['label'] == WORSE for x in fr for m in ('dE_m2', 'd_abs_r'))   # every contrast favours the emulator
    assert n['steady_state'] + n['finite_window'] == (4 * 4 * 3 + 3 * 2 * 4 * 3) * 2
    src = f"{EL['n8']} (P <= 800) and {EL['n9']} (P >= 1600)"
    put('final.emu.n', n['steady_state'] + n['finite_window'], 'd', f'{src}: emulator paired contrasts (4 extrapolations x 2 metrics per unit)')
    put('final.emu.steady', n['steady_state'], 'd', 'same: steady-state'); put('final.emu.finite', n['finite_window'], 'd', 'same: finite-window')
    return V
