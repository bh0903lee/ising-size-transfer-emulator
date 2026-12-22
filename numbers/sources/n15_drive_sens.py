"""N15 drive_sensitivity (E9: drive amplitude and centre temperature; E8: emulator size scan L = 16-64): numbers for
docs/118 (and later the manuscript).

Reads only frozen score outputs (nothing is written):
  studies/drive_sensitivity/OUT_<tag>/score.json            frozen dxi.py score (PLAN.md r2; lock and truth manifest)
  studies/driven_addons/out/N15/OUT_<tag>/eligibility.json  both-sides stationarity post-processing (score_sha256 checked)
  for the main drive and the L = 128/256 points of the m^2(L) comparison:
  studies/driven_short_long/OUT_c0/score.json (N12 contract 0: P = 200, same length and window as E9)
  studies/driven_xi_long/OUT/score.json      (N9: P = 1600, same length and window as the E8 P = 1600 runs)
Design (PLAN.md): contract-0 checkpoints net_emu_s1..3 (C4r5), 1320 chains, 48 cycles at P = 200 (window 24-47), 20 cycles
at P = 1600 (window 10-19).
  E9 tags amp015, amp035 (T(t) = 2.27 + A sin, A = 0.15, 0.35; main result A = 0.25) and mid225, mid229 (centre 2.25,
     2.29; main 2.27), P = 200, emulator L = 128, reference L = 64/128/256, small systems L = 8/16/24, four extrapolations.
  E8 tags Lscan_16_24, Lscan_32_64: emulator and reference at L = 16, 24 and 32, 64 for P = 200 and 1600; reported as
     window-mean m^2 of emulator and reference only (finite-window analysis by design; PLAN r2: no extrapolations, no xi).
Suppression factor = window-mean m^2 of the L = 24 small-system run / that of the L = 128 reference (same drive).
Unit classes as in n12_short_long.py (steady_state: reference and model periodic-stationary).
"""
import hashlib
import json
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
D = 'studies/drive_sensitivity/OUT_{}'
EL = 'studies/driven_addons/out/N15/OUT_{}/eligibility.json'
E9 = {'amp015': (0.15, 2.27), 'amp035': (0.35, 2.27), 'mid225': (0.25, 2.25), 'mid229': (0.25, 2.29)}
E8 = {'Lscan_16_24': (16, 24), 'Lscan_32_64': (32, 64)}
SEEDS, BASES, WORSE = (1, 2, 3), ('fss_t', 'sa', 'two', 'cross'), 'baseline worse'


def load(tag):
    raw = (ROOT / D.format(tag) / 'score.json').read_bytes()
    d = json.loads(raw)
    e = json.loads((ROOT / EL.format(tag)).read_text())
    assert e['source']['score_sha256'] == hashlib.sha256(raw).hexdigest(), f'eligibility.json of {tag} is stale'
    assert d['lock']['ok'] and d['truth_manifest']['ok'] and e['experiment'] == 'N15'
    return d, e


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'n15.{k}' not in V, k
        V[f'n15.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    # ------------------------------------------------------------------ main drive (N12 contract 0, P = 200)
    m = json.loads((ROOT / 'studies/driven_short_long/OUT_c0/score.json').read_text())['P']['200']
    supp0 = m['small']['24']['m2w']['point'] / m['truth']['128']['m2w']['point']
    put('main.supp', supp0, '.1f', 'studies/driven_short_long/OUT_c0/score.json P.200: small.24.m2w / truth.128.m2w (A = 0.25, centre 2.27)')
    put('main.ref128.m2w', m['truth']['128']['m2w']['point'], '.4f', 'same: truth.128.m2w.point')

    # ------------------------------------------------------------------ E9
    allst = []
    for tag, (A, Tm) in E9.items():
        d, e = load(tag)
        assert list(d['P']) == ['200']
        pr = d['P']['200']['protocol']; assert (pr['amp'], pr['T_mid'], pr['n_periods'], pr['window_start']) == (A, Tm, 48, 24)
        p, q = d['P']['200'], e['P']['200']
        src = f'{D.format(tag)}/score.json P.200 (+ eligibility.json)'
        put(f'{tag}.supp', p['small']['24']['m2w']['point'] / p['truth']['128']['m2w']['point'], '.1f', f'{src}: small.24.m2w / truth.128.m2w')
        put(f'{tag}.ref128.m2w', p['truth']['128']['m2w']['point'], '.4f', f'{src}: truth.128.m2w.point')
        units = {s: (p['models'][f'emu_s{s}_L128'], q['models'][f'emu_s{s}_L128']) for s in SEEDS}
        st = [s for s, (_, x) in units.items() if x['eligible']]
        put(f'{tag}.nsteady', len(st), 'd', f'{src}: steady-state model seeds (reference and model periodic-stationary)')
        put(f'{tag}.ref128.st', int(q['reference']['128']['stationary']), 'd', f'{src}: reference L = 128 periodic-stationary (1/0)')
        for s, (u, x) in units.items():
            put(f'{tag}.s{s}.r', u['r']['point'], '+.3f', f'{src}: models.emu_s{s}_L128.r.point')
            put(f'{tag}.s{s}.r.lo', u['r']['ci95'][0], '+.3f', 'same, ci95[0]'); put(f'{tag}.s{s}.r.hi', u['r']['ci95'][1], '+.3f', 'same, ci95[1]')
            put(f'{tag}.s{s}.E', u['E_m2']['point'], '.3f', f'{src}: models.emu_s{s}_L128.E_m2.point')
            put(f'{tag}.s{s}.st', int(x['eligible']), 'd', f'{src}: eligibility (1 steady-state, 0 finite-window)')
            assert u['r']['point'] < 0   # text: every unit underestimates the loop area
        ar = [abs(u['r']['point']) for u, _ in units.values()]; E = [u['E_m2']['point'] for u, _ in units.values()]
        put(f'{tag}.absr.min', min(ar), '.3f', f'{src}: min |r| over the three model seeds (all classes)'); put(f'{tag}.absr.max', max(ar), '.3f', 'same, max')
        put(f'{tag}.E.min', min(E), '.3f', f'{src}: min E^log_m2 over the three model seeds'); put(f'{tag}.E.max', max(E), '.3f', 'same, max')
        if st:
            a = [abs(units[s][0]['r']['point']) for s in st]
            put(f'{tag}.st.absr.min', min(a), '.3f', f'{src}: min |r| over steady-state seeds'); put(f'{tag}.st.absr.max', max(a), '.3f', 'same, max')
            allst += [(tag, s, abs(units[s][0]['r']['point']), units[s][0]['E_m2']['point']) for s in st]
        B = [p['baselines']['128'][b]['E_m2']['point'] for b in BASES]
        put(f'{tag}.base.E.min', min(B), '.2f', f'{src}: baselines.128 min E^log_m2 of the four extrapolations'); put(f'{tag}.base.E.max', max(B), '.2f', 'same, max')
        assert min(B) > 2 * max(E)   # text: every extrapolation far less accurate than every model seed
        lab = {}
        for x in q['paired']:
            lab.setdefault(x['class'], []).extend([x['dE_m2']['label'], x['d_abs_r']['label']])
        assert all(l == WORSE for v in lab.values() for l in v)   # text: every paired contrast favours the emulator
        put(f'{tag}.pair.steady', len(lab.get('steady_state', [])), 'd', f'{src}: steady-state paired contrasts (all favour the emulator)')
        put(f'{tag}.pair.finite', len(lab.get('finite_window', [])), 'd', f'{src}: finite-window paired contrasts (all favour the emulator)')
    # stationarity pattern stated in the text
    st = {t: [V[f'n15.{t}.s{s}.st']['v'] for s in SEEDS] for t in E9}
    assert st == {'amp015': [0, 0, 0], 'amp035': [1, 1, 1], 'mid225': [1, 1, 0], 'mid229': [0, 0, 1]}, st
    assert V['n15.amp015.ref128.st']['v'] == 0 and all(V[f'n15.{t}.ref128.st']['v'] == 1 for t in E9 if t != 'amp015')
    put('e9.nsteady', len(allst), 'd', 'E9: steady-state units over the four conditions (of 12)')
    put('e9.st.absr.min', min(x[2] for x in allst), '.3f', 'E9: min |r| over steady-state units'); put('e9.st.absr.max', max(x[2] for x in allst), '.3f', 'same, max')
    put('e9.st.E.min', min(x[3] for x in allst), '.3f', 'E9: min E^log_m2 over steady-state units'); put('e9.st.E.max', max(x[3] for x in allst), '.3f', 'same, max')
    # amplitude ordering of the suppression (text: larger amplitude, stronger suppression)
    assert V['n15.amp015.supp']['v'] < supp0 < V['n15.amp035.supp']['v']

    # ------------------------------------------------------------------ E8: m^2(L), emulator against reference
    M = {}   # (P, L) -> [m2 ratio of seeds], reference m2w, stationarity
    for tag, Ls in E8.items():
        d, e = load(tag)
        assert e['analysis_class'] == 'finite_window_by_design'
        for P in ('200', '1600'):
            p, q = d['P'][P], e['P'][P]
            for L in Ls:
                us = [p['models'][f'emu_s{s}_L{L}'] for s in SEEDS]
                M[int(P), L] = dict(m2r=[u['m2_ratio'] for u in us], E=[u['E_m2']['point'] for u in us], ref=p['truth'][str(L)]['m2w']['point'],
                                    nst=sum(1 for s in SEEDS if q['models'][f'emu_s{s}_L{L}']['eligible']), src=f'{D.format(tag)}/score.json P.{P}')
    n12 = m
    n9 = json.loads((ROOT / 'studies/driven_xi_long/OUT/score.json').read_text())['P']['1600']
    for L in (128, 256):
        M[200, L] = dict(m2r=[n12['models'][f'emu_s{s}_L{L}']['m2_ratio'] for s in SEEDS], E=[n12['models'][f'emu_s{s}_L{L}']['E_m2']['point'] for s in SEEDS],
                         ref=n12['truth'][str(L)]['m2w']['point'], nst=None, src='studies/driven_short_long/OUT_c0/score.json P.200')
        M[1600, L] = dict(m2r=[n9['models'][f'emu_s{s}_L{L}']['m2_ratio'] for s in SEEDS], E=[n9['models'][f'emu_s{s}_L{L}']['E_m2']['point'] for s in SEEDS],
                          ref=n9['truth'][str(L)]['m2w']['point'], nst=None, src='studies/driven_xi_long/OUT/score.json P.1600')
    for (P, L), x in sorted(M.items()):
        b = f'ls.p{P}.l{L}'
        put(f'{b}.ref', x['ref'], '.4f', f"{x['src']}: truth.{L}.m2w.point (reference window-mean m^2)")
        r = [y['point'] for y in x['m2r']]
        put(f'{b}.m2r.min', min(r), '.3f', f"{x['src']}: models.emu_s*_L{L}.m2_ratio.point, min over seeds"); put(f'{b}.m2r.max', max(r), '.3f', 'same, max')
        put(f'{b}.E.min', min(x['E']), '.3f', f"{x['src']}: models.emu_s*_L{L}.E_m2.point, min"); put(f'{b}.E.max', max(x['E']), '.3f', 'same, max')
        if x['nst'] is not None:
            put(f'{b}.nst', x['nst'], 'd', f"{x['src']}: model seeds with reference and model periodic-stationary")
    # text: up to L = 32 the emulator matches the window-mean m^2 within 3% at both periods; at P = 1600 the deficit grows
    # with L from 64 on (L = 64 and 128 below the smaller sizes at every seed)
    assert all(abs(y['point'] - 1) < 0.03 for P in (200, 1600) for L in (16, 24) for y in M[P, L]['m2r'])
    assert all(abs(y['point'] - 1) < 0.05 for P in (200, 1600) for L in (16, 24, 32) for y in M[P, L]['m2r'])
    small = [y['point'] for L in (16, 24, 32) for y in M[1600, L]['m2r']]
    assert max(y['point'] for y in M[1600, 64]['m2r']) < min(small) and max(y['point'] for y in M[1600, 128]['m2r']) < min(small)
    assert min(y['point'] for y in M[1600, 256]['m2r']) > max(y['point'] for y in M[1600, 128]['m2r'])   # text: L = 256 closer to 1 than L = 128 at P = 1600
    lo = [y['point'] for L in (16, 24, 32) for P in (200, 1600) for y in M[P, L]['m2r']]
    put('ls.small.m2r.min', min(lo), '.3f', 'E8: window-mean m^2 ratio, L = 16-32, both periods, min'); put('ls.small.m2r.max', max(lo), '.3f', 'same, max')
    # the only reference without periodic stationarity in the scan: P = 1600, L = 16 (finite-window by design)
    nst = {k: x['nst'] for k, x in M.items() if x['nst'] is not None}
    assert [k for k, v in nst.items() if v < 3] == [(1600, 16)] and nst[1600, 16] == 0
    # P = 200, all six sizes: window-mean m^2 ratio over the units in which the reference and the model are both
    # periodic-stationary (full review 2026-12-22, R-15b; main-text table of the size scan). L = 16-64: eligibility.json
    # of the two E8 runs; L = 128, 256: eligibility.json of N12 contract 0 (its score_sha256 bound to the score read above).
    raw12 = (ROOT / 'studies/driven_short_long/OUT_c0/score.json').read_bytes()
    e12 = json.loads((ROOT / 'studies/driven_addons/out/N12/OUT_c0/eligibility.json').read_text())
    assert e12['source']['score_sha256'] == hashlib.sha256(raw12).hexdigest() and e12['experiment'] == 'N12'
    st200 = {}
    for tag, Ls in E8.items():
        d, e = load(tag)
        for L in Ls:
            st200[L] = [d['P']['200']['models'][f'emu_s{s}_L{L}']['m2_ratio']['point'] for s in SEEDS if e['P']['200']['models'][f'emu_s{s}_L{L}']['eligible']]
    for L in (128, 256):
        q = e12['P']['200']['models']
        assert all(q[f'emu_s{s}_L{L}']['eligible'] == (q[f'emu_s{s}_L{L}']['class'] == 'steady_state') for s in SEEDS)
        st200[L] = [n12['models'][f'emu_s{s}_L{L}']['m2_ratio']['point'] for s in SEEDS if q[f'emu_s{s}_L{L}']['eligible']]
    # 17 of 18 units; the one left out is model seed 3 at L = 128 (its own periodic stationarity is not established)
    assert {L: len(v) for L, v in st200.items()} == {16: 3, 24: 3, 32: 3, 64: 3, 128: 2, 256: 3}
    assert not e12['P']['200']['models']['emu_s3_L128']['eligible']
    allst200 = [x for v in st200.values() for x in v]
    put('ls.p200.st.m2r.min', min(allst200), '.3f', 'E8 (L = 16-64) and N12 contract 0 (L = 128, 256), P = 200: window-mean m^2 ratio, units with reference and model periodic-stationary (17 of 18), min')
    put('ls.p200.st.m2r.max', max(allst200), '.3f', 'same, max')
    put('ls.p200.st.n', len(allst200), 'd', 'same: number of units (of 18)')
    assert abs(min(allst200) - 0.94817) < 1e-5 and abs(max(allst200) - 1.02461) < 1e-5   # review report 5.1.1
    assert min(allst200) == min(st200[64]) and max(allst200) == max(st200[64])           # both ends at L = 64
    return V
