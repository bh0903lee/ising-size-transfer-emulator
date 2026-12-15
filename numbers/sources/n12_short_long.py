"""N12 driven_short_long (periods 200 and 400 rerun at twice the length, NN contracts 0-2, L = 128 and 256): numbers
for docs/116 (and later the manuscript).

Reads only frozen score outputs (nothing is written):
  studies/driven_short_long/OUT_c{0,1,2}/score.json        frozen dxi.py score (PLAN.md r1; lock and truth manifest)
  studies/driven_addons/out/N12/OUT_c{0,1,2}/eligibility.json   both-sides stationarity post-processing
                                                                (eligibility.py; its score_sha256 must equal the score.json read here)
Design (PLAN.md): checkpoints net_emu_s1..3 (C4r5) of each contract; P = 200 with 48 cycles (window 24-47), P = 400 with
32 cycles (window 16-31), i.e. twice the I9 length with the second half as the cycle window; emulator at L = 128 and 256
(1320 chains), reference at L = 64, 128, 256, small systems L = 8, 16, 24; estimators, stationarity test, bootstrap and the
four small-system extrapolations (fss_t, sa, two, cross) as in N8/N9.
Classes (eligibility.py): a unit (P, model, L) is 'steady_state' if the reference of the same (P, L) AND the model are
periodic-stationary on the window, else 'finite_window' (its numbers describe a finite-time window). A paired contrast
(baseline - model) is steady_state if reference, model and the baseline curve are stationary.
Keys: n12.c<k>.p<P>.l<L>.s<i>.{r, r.lo, r.hi, E}; ranges n12.c<k>.p<P>.l<L>.{absr,E}.{min,max} over the steady-state
seeds; pooled ranges and counts. Every count and universal statement used in the text is asserted here.
"""
import hashlib
import json
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
OUT = 'studies/driven_short_long/OUT_c{}'
EL = 'studies/driven_addons/out/N12/OUT_c{}/eligibility.json'
CS, PS, LS, SEEDS = (0, 1, 2), (200, 400), (128, 256), (1, 2, 3)
BASES = ('fss_t', 'sa', 'two', 'cross')
WORSE = 'baseline worse'
SCORE_SHA = {0: '8f9329c7f95899bbf1f4659101af1f9340a4bcc41e6f650e9e4e0564698b3426', 1: 'eb30714a32fbf95f682fd4a3d5a7d5c38e4530488a7749e7bb32d6bdc1a5a05c', 2: '91d96f081c187e67a31e247bdc25e881c5af8c96ff6365f2ca38ad8213352bc7'}   # pinned 2026-12-09


def load(k):
    raw = (ROOT / OUT.format(k) / 'score.json').read_bytes()
    d = json.loads(raw)
    e = json.loads((ROOT / EL.format(k)).read_text())
    assert e['source']['score_sha256'] == hashlib.sha256(raw).hexdigest(), f'eligibility.json of c{k} is stale'
    assert d['lock']['ok'] and d['truth_manifest']['ok'] and d['dropped']['P'] == [] and d['dropped']['emu_big'] is False
    assert sorted(int(p) for p in d['P']) == list(PS) and e['experiment'] == 'N12'
    return d, e


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'n12.{k}' not in V, k
        V[f'n12.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    U = {}       # (c, P, L, seed) -> unit record
    REF = {}     # (c, P, L) -> reference stationary
    BASE = {}    # (c, P, L, b) -> (E_m2, eligible)
    PAIR = []    # paired rows
    SREF, SEMU = [], []
    for c in CS:
        d, e = load(c)
        for P in PS:
            p, q = d['P'][str(P)], e['P'][str(P)]
            for L in (64, 128, 256):
                REF[c, P, L] = q['reference'][str(L)]['stationary']
                assert REF[c, P, L] == p['truth'][str(L)]['stationarity']['passed']   # recheck agreed with score.json
            for L in LS:
                for s in SEEDS:
                    m, x = p['models'][f'emu_s{s}_L{L}'], q['models'][f'emu_s{s}_L{L}']
                    assert x['raw']['r']['point'] == m['r']['point']
                    U[c, P, L, s] = dict(r=m['r'], E=m['E_m2'], m2r=m['m2_ratio'], steady=x['eligible'], sides=x['failed_sides'],
                                         checks=x['model_failed_checks'])
                for b in BASES:
                    BASE[c, P, L, b] = (p['baselines'][str(L)][b]['E_m2']['point'], q['baselines'][str(L)][b]['eligible'])
            PAIR += [x for x in q['paired'] if x['L'] in LS]
            if REF[c, P, 128] and REF[c, P, 256]:
                SREF.append(p['s']['128_256']['window']['point'])
            for s in SEEDS:
                if U[c, P, 128, s]['steady'] and U[c, P, 256, s]['steady']:
                    SEMU.append(p['s'][f'emu_s{s}_128_256']['window']['point'])

    src = 'studies/driven_short_long/OUT_c<k>/score.json + driven_addons/out/N12/OUT_c<k>/eligibility.json'
    st = [k for k, u in U.items() if u['steady']]
    fw = [k for k, u in U.items() if not u['steady']]
    put('nunits', len(U), 'd', f'{src}: emulator units (3 contracts x 2 periods x 2 sizes x 3 model seeds)')
    put('nsteady', len(st), 'd', f'{src}: steady-state units (reference and model periodic-stationary)')
    put('nfinite', len(fw), 'd', f'{src}: finite-window units')
    put('nfinite.w', len(fw), 'w', 'same, word')
    put('nref', len(REF), 'd', f'{src}: reference runs (3 contracts x 2 periods x L = 64, 128, 256)')
    bad = [k for k, v in REF.items() if not v]
    assert bad == [(1, 200, 128)]   # text: the only reference without periodic stationarity is contract 1, P = 200, L = 128
    put('nref.fail', len(bad), 'd', f'{src}: references without periodic stationarity')
    put('nref.used', sum(1 for k in REF if k[2] in LS), 'd', f'{src}: reference runs at the scored sizes L = 128, 256 (S6b2 text)')
    assert all(k[2] in LS for k in bad)
    # the finite-window units: contract 1 at P = 200, L = 128 (its reference); c0 seed 3 at P = 200, L = 128 and c2 seed 1
    # at P = 200, L = 256 (the model); every failure is the phase-curve test of m^2
    assert sorted(fw) == [(0, 200, 128, 3), (1, 200, 128, 1), (1, 200, 128, 2), (1, 200, 128, 3), (2, 200, 256, 1)]
    assert all(U[k]['checks'] == ['phase_change_m'] for k in fw if 'model' in U[k]['sides'])
    assert all(U[k]['sides'] == ['model'] for k in fw if k[0] != 1) and all(U[k]['sides'] == ['reference'] for k in fw if k[0] == 1)
    assert all(k[1] == 200 for k in fw)   # text: at P = 400 every unit is steady-state
    put('p400.nsteady', sum(1 for k in st if k[1] == 400), 'd', f'{src}: steady-state units at P = 400')
    put('p200.nsteady', sum(1 for k in st if k[1] == 200), 'd', f'{src}: steady-state units at P = 200')
    put('p200.l128.nsteady', sum(1 for k in st if k[1:3] == (200, 128)), 'd', f'{src}: steady-state units at P = 200, L = 128 (of nine)')
    put('p200.l256.nsteady', sum(1 for k in st if k[1:3] == (200, 256)), 'd', f'{src}: steady-state units at P = 200, L = 256 (of nine)')
    for c in CS:
        put(f'c{c}.p200.l128.nsteady', sum(1 for k in st if k[0] == c and k[1:3] == (200, 128)), 'd',
            f'{src}: steady-state model seeds of contract {c} at P = 200, L = 128')

    # per unit (supplementary table) and per cell ranges over the steady-state seeds
    for (c, P, L, s), u in U.items():
        b = f'c{c}.p{P}.l{L}.s{s}'
        put(f'{b}.r', u['r']['point'], '+.3f', f'{src}: P.{P}.models.emu_s{s}_L{L}.r.point')
        put(f'{b}.r.lo', u['r']['ci95'][0], '+.3f', 'same, ci95[0]'); put(f'{b}.r.hi', u['r']['ci95'][1], '+.3f', 'same, ci95[1]')
        put(f'{b}.E', u['E']['point'], '.3f', f'{src}: P.{P}.models.emu_s{s}_L{L}.E_m2.point')
        put(f'{b}.m2r', u['m2r']['point'], '.3f', f'{src}: P.{P}.models.emu_s{s}_L{L}.m2_ratio.point (window-mean m^2, model / reference)')
    for c in CS:
        for P in PS:
            for L in LS:
                ss = [U[c, P, L, s] for s in SEEDS if U[c, P, L, s]['steady']]
                if not ss:
                    continue
                b = f'c{c}.p{P}.l{L}'
                put(f'{b}.absr.min', min(abs(u['r']['point']) for u in ss), '.3f', f'{src}: min |r| over steady-state seeds')
                put(f'{b}.absr.max', max(abs(u['r']['point']) for u in ss), '.3f', 'same, max')
                put(f'{b}.E.min', min(u['E']['point'] for u in ss), '.3f', f'{src}: min E^log_m2 over steady-state seeds')
                put(f'{b}.E.max', max(u['E']['point'] for u in ss), '.3f', 'same, max')
    # tab:replication (structure review 2026-12-09): signed r range over the steady-state seeds and their number, per
    # (contract, period, size); score files pinned by sha256
    for c in CS:
        assert hashlib.sha256((ROOT / OUT.format(c) / 'score.json').read_bytes()).hexdigest() == SCORE_SHA[c], f'OUT_c{c} changed'
        for P in PS:
            for L in LS:
                ss = [U[c, P, L, s] for s in SEEDS if U[c, P, L, s]['steady']]
                b = f'c{c}.p{P}.l{L}'
                put(f'{b}.nsc', len(ss), 'd', f'{src}: steady-state model seeds (of three)')
                if ss:
                    put(f'{b}.r.min', min(u['r']['point'] for u in ss), '+.3f', f'{src}: r, min over steady-state seeds')
                    put(f'{b}.r.max', max(u['r']['point'] for u in ss), '+.3f', 'same, max')

    # pooled
    ar = lambda ks: [abs(U[k]['r']['point']) for k in ks]
    put('steady.absr.min', min(ar(st)), '.3f', f'{src}: min |r| over all steady-state units'); put('steady.absr.max', max(ar(st)), '.3f', 'same, max')
    for L in LS:
        x = [k for k in st if k[2] == L]
        put(f'steady.l{L}.absr.min', min(ar(x)), '.3f', f'{src}: min |r|, steady-state units at L = {L}'); put(f'steady.l{L}.absr.max', max(ar(x)), '.3f', 'same, max')
        E = [U[k]['E']['point'] for k in x]
        put(f'steady.l{L}.E.min', min(E), '.3f', f'{src}: min E^log_m2, steady-state units at L = {L}'); put(f'steady.l{L}.E.max', max(E), '.3f', 'same, max')
    E = [U[k]['E']['point'] for k in st]
    put('steady.E.min', min(E), '.3f', f'{src}: min E^log_m2 over steady-state units'); put('steady.E.max', max(E), '.3f', 'same, max')
    put('finite.absr.min', min(ar(fw)), '.3f', f'{src}: min |r| over finite-window units'); put('finite.absr.max', max(ar(fw)), '.3f', 'same, max')
    assert all(U[k]['r']['ci95'][1] < 0 for k in st)   # text: every steady-state unit underestimates the loop area (interval below 0)
    assert all(U[k]['r']['point'] < 0 for k in U)      # ... and every unit has r < 0
    m2 = [U[k]['m2r']['point'] for k in st]
    put('steady.m2r.min', min(m2), '.3f', f'{src}: min window-mean m^2 ratio, steady-state units'); put('steady.m2r.max', max(m2), '.3f', 'same, max')
    # the four I9 units that could not be scored at P = 200, L = 128 (contract 1, all seeds; contract 2, seed 3)
    assert U[2, 200, 128, 3]['steady'] and not any(U[1, 200, 128, s]['steady'] for s in SEEDS)
    # self-averaging between L = 128 and 256 (steady-state at both sizes)
    put('s.emu.min', min(SEMU), '.2f', f'{src}: P.<P>.s.emu_s*_128_256.window, min over seeds steady at both sizes'); put('s.emu.max', max(SEMU), '.2f', 'same, max')
    put('s.emu.n', len(SEMU), 'd', 'same: number of (contract, period, seed)')
    put('s.emu.nall', len(CS) * len(PS) * len(SEEDS), 'd', 'all (contract, period, seed) combinations of the longer cycle window (m3 self-averaging sentence)')
    assert len(SEMU) < len(CS) * len(PS) * len(SEEDS)
    put('s.ref.min', min(SREF), '.2f', f'{src}: P.<P>.s.128_256.window (reference), min'); put('s.ref.max', max(SREF), '.2f', 'same, max')

    # small-system extrapolations (E^log_m2), eligible curves only (reference and baseline curve stationary)
    for L in LS:
        B = [v[0] for k, v in BASE.items() if k[2] == L and v[1]]
        put(f'base.l{L}.E.min', min(B), '.2f', f'{src}: baselines.{L}: min E^log_m2 of the four extrapolations (eligible)')
        put(f'base.l{L}.E.max', max(B), '.2f', 'same, max')
        assert min(B) > 3 * max(U[k]['E']['point'] for k in U if k[2] == L)   # text: every extrapolation far above every unit
    cr = [BASE[c, 200, 128, 'cross'][0] for c in CS if BASE[c, 200, 128, 'cross'][1]]
    put('p200.cross.E.min', min(cr), '.2f', f'{src}: P.200 baselines.128.cross E^log_m2, min over contracts with an eligible curve (0, 2)'); put('p200.cross.E.max', max(cr), '.2f', 'same, max')
    assert not any(v[1] for k, v in BASE.items() if k[:3] == (1, 200, 128)) and all(v[1] for k, v in BASE.items() if k[:3] != (1, 200, 128))

    # paired contrasts (two metrics each)
    lab = {'steady_state': [], 'finite_window': []}
    for x in PAIR:
        lab[x['class']] += [x['dE_m2']['label'], x['d_abs_r']['label']]
    n = len(lab['steady_state']) + len(lab['finite_window'])
    assert n == 2 * len(BASES) * len(U) and all(l == WORSE for v in lab.values() for l in v)   # text: all favour the emulator
    put('pair.n', n, 'd', f'{src}: paired contrasts (4 extrapolations x 2 metrics x 36 units)')
    put('pair.steady', len(lab['steady_state']), 'd', 'same: steady-state (reference, model and extrapolation curve stationary)')
    put('pair.finite', len(lab['finite_window']), 'd', 'same: finite-window')
    return V
