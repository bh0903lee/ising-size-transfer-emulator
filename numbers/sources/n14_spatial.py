"""N14 why_spatial (spatial structure of the suppressed driven response; analysis of existing records, no new
simulation): numbers for docs/117 (and later the manuscript).

Reads only studies/why_spatial/SPAT_OUT/why_spatial.json (frozen wsp.py, PLAN.md r2b; plan and code sha256 checked
against the files, every input score.json sha256 checked against the current file). Nothing is written.
Records: N8 driven_xi/OUT (P = 100-6400, emulator and MPNN seeds at L = 128, emulator seed 1 at L = 256), N9
driven_xi_long/OUT (P = 1600-6400, L = 128 and 256), N12 driven_short_long/OUT_c0..c2 (P = 200 and 400, L = 128 and 256).
A comparison = one model unit (study, P, L, seed) against the reference of the same study, P and L, on the cycle window.
Quantities (PLAN 'estimators'; micro lattice units):
  I(R) = 4 sum_{2|d| <= R} C(d), the integrated (unconnected) coarse correlation within radius R; I(inf) = I_L = L^2 <m^2>
  delta_frac(R) = (I_model(R) - I_ref(R)) / I_ref,L, the part of the window-mean L^2 <m^2> difference accumulated within R
  first_resolved = smallest R in (4, 8, 12, 16, 24, 32, 64) whose window ratio is labelled deficit or excess (interval
  excludes 0; spectral quantities: half-split interval +- 5.42 se_pair under the checked SD-ratio assumption)
  per-chain quantities (I_L, mode powers S10 (wavelength L), nearest-neighbour disagreement): stratified chain bootstrap
Only comparisons with periodic stationarity of model and reference ('steady-state', label_flag None) enter the ranges;
the flagged ones are counted.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
WS = 'studies/why_spatial'
F = f'{WS}/SPAT_OUT/why_spatial.json'
SHORT, LONG = (200, 400), (800, 1600, 3200, 6400)


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def values():
    d = json.loads((ROOT / F).read_text())
    m = d['meta']
    assert m['plan_sha256'] == sha(f'{WS}/PLAN.md') and m['code_sha256'] == sha(f'{WS}/wsp.py')
    for out, s in m['studies'].items():
        assert s['score_sha256'] == sha(f'studies/{out}/score.json'), out
    ck = d['checks']
    assert ck['identities_all_passed'] and not ck['failed'] and m['n_fallback_comparisons'] == 0 and ck['stationarity']['runs_unknown'] == 0
    V = {}

    def put0(k, v, fmt, src):
        assert f'n14.{k}' not in V, k
        V[f'n14.{k}'] = dict(v=v, fmt=fmt, src=f'{F} {src}')
    put = put0

    C = d['comparisons']
    put('nruns', len(d['runs']), 'd', 'runs (reference, small-system, model and extrapolation records)')
    put('ncomp', len(C), 'd', 'comparisons (model unit vs reference)')
    st = [c for c in C if c['stationary_both']]
    assert all((c['label_flag'] is None) == c['stationary_both'] for c in C)
    assert len(C) - len(st) == ck['stationarity']['comparisons_flagged']
    put('ncomp.steady', len(st), 'd', 'comparisons with model and reference periodic-stationary')
    put('ncomp.flag', len(C) - len(st), 'd', 'comparisons without (flagged, not in the ranges below)')
    put('nruns.fail', ck['stationarity']['runs_failed'], 'd', 'checks.stationarity.runs_failed')
    cal = ck['calibration_IL']
    put('cal.n', cal['n'], 'd', 'checks.calibration_IL.n'); put('cal.rms', cal['rms'], '.2f', 'checks.calibration_IL.rms (half-split / bootstrap SE, expected 1)')
    put('cal.lo', cal['lo'], '.2f', 'checks.calibration_IL.lo'); put('cal.hi', cal['hi'], '.2f', 'checks.calibration_IL.hi')
    assert cal['lo'] < 1 < cal['hi']

    def family_keys(st, fam, b, pre=''):
        E = [c for c in st if c['family'] == fam]
        put = lambda k, *a: put0(pre + k, *a)
        put(f'{b}.n', len(E), 'd', f'comparisons[family={fam}, stationary_both]')
        sp = lambda q: [c['spectral'][q]['aggs']['window'] for c in E]
        pc = lambda q: [c['perchain'][q]['window'] for c in E]
        for q, key in (('I_R12', 'i12'), ('I_R24', 'i24')):
            w = sp(q)
            put(f'{b}.{key}.min', min(x['ratio'] for x in w), '.3f', f'spectral.{q}.aggs.window.ratio (model / reference), min')
            put(f'{b}.{key}.max', max(x['ratio'] for x in w), '.3f', 'same, max')
            put(f'{b}.{key}.ndef', sum(1 for x in w if x['label'] == 'deficit'), 'd', 'same: label deficit')
        for q, key in (('I_Lm', 'il'), ('S10', 's10'), ('nn_disagree_norm', 'nnd')):
            w = pc(q)
            put(f'{b}.{key}.min', min(x['ratio'] for x in w), '.3f', f'perchain.{q}.window.ratio, min')
            put(f'{b}.{key}.max', max(x['ratio'] for x in w), '.3f', 'same, max')
            cnt = Counter(x['label'] for x in w)
            put(f'{b}.{key}.ndef', cnt['deficit'], 'd', 'same: label deficit'); put(f'{b}.{key}.nexc', cnt['excess'], 'd', 'same: label excess')
        fr = Counter(c['first_R']['window']['first_resolved'] for c in E)
        put(f'{b}.first.le12', sum(v for R, v in fr.items() if R is not None and R <= 12), 'd', 'first_R.window.first_resolved <= 12')
        put(f'{b}.first.none', fr[None], 'd', 'first_R.window.first_resolved undefined (no R resolved)')
        if fam == 'emu':
            for R in (4, 8, 12):
                put(f'emu.first.r{R}', fr[R], 'd', f'first_R.window.first_resolved = {R}')
            assert set(fr) <= {4, 8, 12, None}   # text: wherever a difference is resolved, it is resolved at R <= 12
            SH = {}
            # where the I_L deficit sits: delta_frac(24) and the total deficit 1 - ratio(I_L), by period group (percent)
            for g, Ps in (('short', SHORT), ('long', LONG)):
                G = [c for c in E if c['P'] in Ps]
                d24 = [-100 * c['spectral']['I_R24']['aggs']['window']['delta_frac_of_IL'] for c in G]
                dil = [100 * (1 - c['perchain']['I_Lm']['window']['ratio']) for c in G]
                put(f'emu.{g}.n', len(G), 'd', f'emu comparisons at P in {Ps}')
                put(f'emu.{g}.d24.min', min(d24), '.1f', f'-100 x spectral.I_R24.aggs.window.delta_frac_of_IL (deficit within R = 24, % of I_L), P in {Ps}, min')
                put(f'emu.{g}.d24.max', max(d24), '.1f', 'same, max')
                put(f'emu.{g}.dil.min', min(dil), '.1f', f'100 x (1 - perchain.I_Lm.window.ratio) (total deficit, %), P in {Ps}, min')
                put(f'emu.{g}.dil.max', max(dil), '.1f', 'same, max')
                put(f'emu.{g}.il.ndef', sum(1 for c in G if c['perchain']['I_Lm']['window']['label'] == 'deficit'), 'd', 'same: I_L label deficit')
                # share of the total deficit accumulated within R = 24 (ratio of point estimates, descriptive), over the
                # comparisons whose I_L deficit is resolved
                sh = [100 * -c['spectral']['I_R24']['aggs']['window']['delta_frac_of_IL'] / (1 - c['perchain']['I_Lm']['window']['ratio'])
                      for c in G if c['perchain']['I_Lm']['window']['label'] == 'deficit']
                put(f'emu.{g}.share24.min', min(sh), '.0f', f'100 x deficit within R = 24 / total I_L deficit (resolved I_L deficits), P in {Ps}, min')
                put(f'emu.{g}.share24.max', max(sh), '.0f', 'same, max')
                SH[g] = sh
            lg = [c for c in E if c['P'] in LONG]
            # text: at P >= 800 every I_L deficit is resolved and less than 30% of it lies within R = 24; at P <= 400 more than a fifth
            assert all(c['perchain']['I_Lm']['window']['label'] == 'deficit' for c in lg)
            assert max(SH['long']) < 30 and min(SH['short']) > 20
            # and the longest mode (wavelength L) carries a deficit in most long-period comparisons
            put('emu.long.s10.ndef', sum(1 for c in lg if c['perchain']['S10']['window']['label'] == 'deficit'), 'd', 'perchain.S10.window label deficit, P >= 800')
            s10 = [c['perchain']['S10']['window']['ratio'] for c in lg]
            put('emu.long.s10.min', min(s10), '.3f', 'perchain.S10.window.ratio, P >= 800, min'); put('emu.long.s10.max', max(s10), '.3f', 'same, max')

    for fam in ('emu', 'mpnn'):
        family_keys(st, fam, fam)
    # final measurement (n14.fin.*): at P >= 1600 the emulator runs of the period scan were also made twice as long
    # (driven_xi_long, cycle window = second half; manuscript tab:dxifull uses those); the shorter-length emulator runs of
    # driven_xi/OUT at P >= 1600 are dropped. The MPNN has only the shorter-length runs (as in tab:dxifull, footnote c).
    sup = lambda c: c['study'] == 'driven_xi/OUT' and c['family'] == 'emu' and c['P'] >= 1600
    longer = {(c['P'], c['L'], c['seed']) for c in C if c['study'] == 'driven_xi_long/OUT'}
    assert {(c['P'], c['L'], c['seed']) for c in C if sup(c)} <= longer   # every dropped run has a twice-as-long run
    assert all(c['stationary_both'] for c in C if c['study'] == 'driven_xi_long/OUT')
    Cf = [c for c in C if not sup(c)]
    put('fin.ncomp', len(Cf), 'd', 'comparisons of the final measurement (shorter-length emulator runs at P >= 1600 dropped)')
    put('fin.ndrop', len(C) - len(Cf), 'd', 'dropped comparisons (emulator, driven_xi/OUT, P >= 1600)')
    family_keys([c for c in Cf if c['stationary_both']], 'emu', 'emu', pre='fin.')
    # m5 "(periods 200--6400, $L=128$ and 256)" describes the fin.emu set
    _fe = [c for c in Cf if c['stationary_both'] and c['family'] == 'emu']
    assert {c['P'] for c in _fe} == {200, 400, 800, 1600, 3200, 6400} and {c['L'] for c in _fe} == {128, 256}

    # size dependence of the reference L^2 <m^2> (window): local slope d ln I_L / d ln L
    sl = {}
    for s in d['size_dependence']:
        for x in s['slopes']:
            sl[s['study'], s['P'], x['L1'], x['L2']] = x
    a = [x['window'] for k, x in sl.items() if k[2:] == (16, 24)]
    put('slope.1624.min', min(y['point'] for y in a), '.1f', 'size_dependence slopes L 16-24 (window), min'); put('slope.1624.max', max(y['point'] for y in a), '.1f', 'same, max')
    b = {k: x for k, x in sl.items() if k[2:] == (128, 256)}
    ok = [k for k, x in b.items() if x['flag'] is None]
    put('slope.128256.n', len(ok), 'd', 'size_dependence slopes L 128-256 with stationary end points')
    put('slope.128256.n0', sum(1 for k in ok if b[k]['window']['lo'] <= 0 <= b[k]['window']['hi']), 'd', 'same: interval contains 0 (saturated)')
    put('slope.128256.absmax', max(abs(b[k]['window']['point']) for k in ok), '.2f', 'same: max |slope|')
    return V
