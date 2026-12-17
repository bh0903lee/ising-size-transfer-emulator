"""F (factorial: structure x training objective) numbers for the manuscript (07_confirmatory.tex sec:factorial,
tab:factB, abstract/introduction/conclusion/discussion F sentences).

Reads only the frozen scorer output and the run markers (nothing is written):
  studies/factorial/out_full/summary.json          analysis (C1-C5, H3, holm, selected_slope), selection, models
                                                       (per evaluation P1 = D_L(U4), P2 = |E_L(Tc)| in pp, nonstationary)
  studies/factorial/out_full/select/selection.json tie set, inadmissible cells
  studies/factorial/out_full/done/fine_*.json      gradient-ratio diagnostics of the 240 fine-tuning runs with R
  studies/factorial/out_full/fine_*/trainlog.json  per-iteration unbiased R and gradient cosine
  studies/verification/factorial_completion/results.json   independent recomputation (own code, no summary.json)
Every confirmatory value taken from summary.json is asserted equal to the independent recomputation.
Derived descriptive values (per-structure table, structural controls, H5 rank correlation, flagged-pair sensitivity,
rollout diagnostics) are computed here from the per-evaluation records.
Key prefix f.; arms: m = NLL_m (nllm), mr = NLL_m+R (nllm_r1); structures rf{3,5,7,9}_ar4_h{1,2} -> r3h1 ... r9h2.
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
F = ROOT / 'studies/factorial/out_full'
SS = 'studies/factorial/out_full/summary.json'
VR = 'studies/verification/factorial_completion/results.json'
SEEDS = (1, 2, 3, 4, 5)
SB = ['rf3_ar4_h1', 'rf3_ar4_h2', 'rf5_ar4_h1', 'rf5_ar4_h2', 'rf7_ar4_h1', 'rf7_ar4_h2', 'rf9_ar4_h1', 'rf9_ar4_h2']
GOOD = SB[2:]


def tag(st):
    m = re.match(r'rf(\d)_ar4_h(\d)$', st)
    return f'r{m.group(1)}h{m.group(2)}'


def tint(x, level=0.90):
    x = np.asarray(x, float); n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return m, m - q * se, m + q * se


def values():
    V = {}

    def put(k, v, fmt, src):
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt, src=src)

    s = json.loads((F / 'summary.json').read_text()); a = s['analysis']
    ind = json.loads((ROOT / VR).read_text())
    # ---- independent recomputation must agree with the scorer ----
    for k, ki, f in (('C1', 'C1', 'effect'), ('C2', 'C2', 'effect'), ('C4', 'C4', 'effect'), ('C5', 'C5', 'slope'),
                     ('H3_NI', 'H3', 'effect')):
        assert abs(a[k][f] - ind[ki][f if ki != 'C5' else 'slope']) < 1e-9, k
    assert abs(a['C3']['F'] - ind['C3']['F']) < 1e-6
    assert abs(a['C5']['upper95'] - ind['C5']['upper95']) < 1e-9
    for c in ('C1', 'C2', 'C3', 'C4', 'C5'):
        assert abs(a['holm'][c]['p_holm'] - ind['Holm']['p_adj'][c]) < 1e-12 * max(1, ind['Holm']['p_adj'][c]) + 1e-15, c
    assert a['holm']['holm_status'] == 'complete' and s['selection']['key'] == ind['selected']['key']

    M = {x['job'][5:]: x for x in s['models']}

    def P(st, arm, L, key='P1'):
        return np.array([M[f'{st}_{arm}_s{k}_L{L}'][key] for k in SEEDS], float)

    def flag(st, arm, L):
        return np.array([M[f'{st}_{arm}_s{k}_L{L}']['nonstationary'] for k in SEEDS], bool)

    # ---- Holm family, C1-C5, H3 ----
    put('f.holm.n', 5, 'w', f'{SS} analysis.holm.m')
    for c, fm in (('C1', 'x1'), ('C2', 'x1'), ('C3', 'x1'), ('C4', '.3f'), ('C5', '.2f')):
        put(f'f.{c.lower()}.pholm', a['holm'][c]['p_holm'], fm, f'{SS} analysis.holm.{c}.p_holm')
    c1 = a['C1']; src = f'{SS} analysis.C1 (8-structure mean nllm_r1 - nllm, L128, P1)'
    put('f.c1.eff', c1['effect'], '+.4f', src); put('f.c1.mag', -c1['effect'], '.3f', src)
    put('f.c1.mag.lo', -c1['ci90'][1], '.3f', src); put('f.c1.mag.hi', -c1['ci90'][0], '.3f', src)
    put('f.c1.lo', c1['ci90'][0], '+.4f', src); put('f.c1.hi', c1['ci90'][1], '+.4f', src)
    ps = ind['C1']['per_seed']
    put('f.c1.seed.neg', int(np.sum(np.array(ps) < 0)), 'w', f'{VR} C1.per_seed < 0 (count)')
    put('f.c1.seed.min', min(ps), '.4f', f'{VR} C1.per_seed (min)'); put('f.c1.seed.max', max(ps), '.4f', f'{VR} C1.per_seed (max)')
    floor128 = M[f'{SB[0]}_nllm_s1_L128']['floor']
    put('f.floor128', floor128, '.4f', f'{SS} models floor at L128')
    put('f.c1.xfloor', -c1['effect'] / floor128, '.0f', 'C1 reduction / L128 reference floor')
    c2 = a['C2']; src = f'{SS} analysis.C2 (pp)'
    put('f.c2.eff', c2['effect'], '+.1f', src); put('f.c2.mag', -c2['effect'], '.1f', src)
    put('f.c2.mag.lo', -c2['ci90'][1], '.1f', src); put('f.c2.mag.hi', -c2['ci90'][0], '.1f', src)
    put('f.c2.lo', c2['ci90'][0], '.1f', src); put('f.c2.hi', c2['ci90'][1], '.1f', src)
    ps = ind['C2']['per_seed']
    put('f.c2.seed.neg', int(np.sum(np.array(ps) < 0)), 'w', f'{VR} C2.per_seed < 0 (count)')
    put('f.c2.seed.min', min(ps), '.1f', f'{VR} C2.per_seed (min)'); put('f.c2.seed.max', max(ps), '.1f', f'{VR} C2.per_seed (max)')
    for arm, t in (('nllm', 'm'), ('nllm_r1', 'mr')):
        put(f'f.b.mean.P1.{t}', np.mean([P(st, arm, 128).mean() for st in SB]), '.4f', f'{SS} models, 8-structure mean P1 L128 {arm}')
        put(f'f.b.mean.P2.{t}', np.mean([P(st, arm, 128, 'P2').mean() for st in SB]), '.1f', f'{SS} models, 8-structure mean P2 L128 {arm}')
    c3 = a['C3']
    put('f.c3.F', c3['F'], '.0f', f'{SS} analysis.C3.F'); put('f.c3.p', c3['p'], 'x1', f'{SS} analysis.C3.p')
    # descriptive: L64 P1 (arm nllm, seed and history mean) at AR1 and AR4 for each RF, and their ratio
    for rf in (3, 5, 7, 9):
        p1 = {ar: np.mean([P(f'rf{rf}_ar{ar}_h{h}', 'nllm', 64).mean() for h in (1, 2)]) for ar in (1, 4)}
        src = f'{SS} models rf{rf}_ar{{1,4}}_h{{1,2}}_nllm_s*_L64 P1, mean over seeds and history'
        put(f'f.a.r{rf}.ar1', p1[1], '.3f', src); put(f'f.a.r{rf}.ar4', p1[4], '.4f', src)
        put(f'f.a.r{rf}.x', p1[1] / p1[4], '.1f' if rf == 3 else '.0f', src + ' (AR1 / AR4)')
    a1 = [V[f'f.a.r{rf}.ar1']['v'] for rf in (3, 5, 7, 9)]; xg = [V[f'f.a.r{rf}.x']['v'] for rf in (5, 7, 9)]
    put('f.a.ar1.min', min(a1), '.2f', 'min over RF of f.a.r*.ar1'); put('f.a.ar1.max', max(a1), '.2f', 'max over RF of f.a.r*.ar1')
    put('f.a.x.good.min', min(xg), '.0f', 'min over RF>=5 of AR1/AR4'); put('f.a.x.good.max', max(xg), '.0f', 'max over RF>=5 of AR1/AR4')
    c4 = a['C4']; src = f'{SS} analysis.C4 (hist2 - hist1, AR4, RF5-9, nllm, L64)'
    put('f.c4.eff', c4['effect'], '+.4f', src); put('f.c4.lo', c4['ci90'][0], '+.4f', src); put('f.c4.hi', c4['ci90'][1], '+.4f', src)
    put('f.c4.delta', c4['delta'], '.4f', f'{SS} analysis.C4.delta')
    d = P('rf3_ar4_h2', 'nllm', 64) - P('rf3_ar4_h1', 'nllm', 64); m, lo, hi = tint(d)
    put('f.a.r3.hist', m, '+.3f', 'RF3 AR4 nllm L64: H2 - H1 paired'); put('f.a.r3.hist.lo', lo, '+.3f', '90% t'); put('f.a.r3.hist.hi', hi, '+.3f', '90% t')
    per = []
    for i in range(5):
        dd = [P(f'rf{rf}_ar4_h2', 'nllm', 64)[i] - P(f'rf{rf}_ar4_h1', 'nllm', 64)[i] for rf in (5, 7, 9)
              if not (flag(f'rf{rf}_ar4_h2', 'nllm', 64)[i] or flag(f'rf{rf}_ar4_h1', 'nllm', 64)[i])]
        per.append(np.mean(dd))
    m, lo, hi = tint(per)
    put('f.sens.c4', m, '+.4f', 'C4 excluding flagged (rf, seed) pairs at L64'); put('f.sens.c4.lo', lo, '+.4f', '90% t'); put('f.sens.c4.hi', hi, '+.4f', '90% t')
    nl = ind['C4_sens']['nll']
    put('f.c4.nll.eff', nl['effect'], '+.4f', f'{VR} C4_sens.nll'); put('f.c4.nll.lo', nl['ci90'][0], '+.4f', f'{VR} C4_sens.nll')
    put('f.c4.nll.hi', nl['ci90'][1], '+.4f', f'{VR} C4_sens.nll')
    c5 = a['C5']; src = f'{SS} analysis.C5 (nllm_r1, 8 structures, L16-128)'
    put('f.c5.slope', c5['slope'], '.4f', src); put('f.c5.up', c5['upper95'], '.4f', src); put('f.c5.delta', c5['delta'], '.4f', src)
    put('f.c5.xdelta', c5['slope'] / c5['delta'], '.0f', 'C5 slope / delta_slope')
    put('f.c5.seed.min', min(c5['per_seed']), '.4f', f'{SS} analysis.C5.per_seed'); put('f.c5.seed.max', max(c5['per_seed']), '.4f', f'{SS} analysis.C5.per_seed')
    ss = a['selected_slope']; src = f'{SS} analysis.selected_slope (descriptive)'
    put('f.sel.slope', ss['slope'], '.4f', src); put('f.sel.up', ss['upper95'], '.4f', src)
    h3 = a['H3_NI']; src = f'{SS} analysis.H3_NI (RF>=5, 6 structures)'
    put('f.h3.eff', h3['effect'], '+.4f', src); put('f.h3.lo', h3['ci90'][0], '+.4f', src); put('f.h3.hi', h3['ci90'][1], '+.4f', src)
    put('f.h3.seed.neg', int(np.sum(np.array(ind['H3']['per_seed']) < 0)), 'w', f'{VR} H3.per_seed < 0 (count)')
    put('f.h3.mag', -h3['effect'], '.4f', src); put('f.h3.mag.lo', -h3['ci90'][1], '.4f', src); put('f.h3.mag.hi', -h3['ci90'][0], '.4f', src)
    put('f.h3.delta', a['margins']['delta_ni'], '.4f', f'{SS} analysis.margins.delta_ni')
    # per-structure slopes of the stage-B R arm (descriptive): seed-wise OLS of P1 - floor on log2 L, mean over seeds
    Ls = (16, 32, 64, 128)
    for st in SB:
        y = np.array([[M[f'{st}_nllm_r1_s{k}_L{L}']['P1'] - M[f'{st}_nllm_r1_s{k}_L{L}']['floor'] for L in Ls] for k in SEEDS])
        sl = np.mean([np.polyfit(np.log2(Ls), yy, 1)[0] for yy in y])
        put(f'f.b.{tag(st)}.slope', sl, '.4f', f'{SS} models: seed-mean OLS slope of P1-floor vs log2 L, {st} nllm_r1')
    assert abs(np.mean([V[f'f.b.{tag(st)}.slope']['v'] for st in SB]) - c5['slope']) < 1e-9
    # post hoc: RF>=5 mean slope with R, seed-wise (mean over the six structures per seed), one-sided 95% upper limit
    sg = []
    for k in SEEDS:
        sg.append(np.mean([np.polyfit(np.log2(Ls), [M[f'{st}_nllm_r1_s{k}_L{L}']['P1'] - M[f'{st}_nllm_r1_s{k}_L{L}']['floor'] for L in Ls], 1)[0]
                           for st in GOOD]))
    m, lo, hi = tint(sg)
    put('f.b.slope.good', m, '.4f', 'post hoc: seed-wise mean slope over the six RF>=5 structures, nllm_r1')
    put('f.b.slope.good.up', hi, '.4f', 'post hoc: one-sided 95% upper limit (90% two-sided t, df 4)')
    d2 = [np.mean([P(st, 'nllm_r1', 128, 'P2')[i] - P(st, 'nllm', 128, 'P2')[i] for st in GOOD]) for i in range(5)]
    m, lo, hi = tint(d2)
    put('f.b.good.d2', m, '+.1f', 'post hoc: RF>=5 mean P2 change (pp)'); put('f.b.good.d2lo', lo, '+.1f', '90% t'); put('f.b.good.d2hi', hi, '+.1f', '90% t')
    slr = [V[f'f.b.{tag(st)}.slope']['v'] for st in GOOD]
    put('f.b.slope.good.min', min(slr), '.4f', 'min over RF>=5 stage-B structures'); put('f.b.slope.good.max', max(slr), '.4f', 'max over RF>=5 stage-B structures')

    # ---- stage-B table: per structure, both arms ----
    for st in SB:
        t = tag(st)
        for arm, at in (('nllm', 'm'), ('nllm_r1', 'mr')):
            for key, fm in (('P1', '.4f'), ('P2', '.1f')):
                x = P(st, arm, 128, key)
                put(f'f.b.{t}.{at}.{key}', x.mean(), fm, f'{SS} models {st}_{arm}_s*_L128 {key} seed mean')
                put(f'f.b.{t}.{at}.{key}sd', x.std(ddof=1), fm, f'{SS} models {st}_{arm}_s*_L128 {key} seed SD')
            put(f'f.b.{t}.{at}.flag', int(flag(st, arm, 128).sum()), 'd', f'{SS} models nonstationary count')
            put(f'f.b.{t}.{at}.ok', int(np.sum((P(st, arm, 128) < 0.03) & (P(st, arm, 128, 'P2') < 5) & ~flag(st, arm, 128))), 'd',
                f'{SS} models: seeds with P1<0.03, P2<5 pp, not flagged')
            if arm == 'nllm_r1':
                d1 = P(st, 'nllm_r1', 128) - P(st, 'nllm', 128); m, lo, hi = tint(d1)
                put(f'f.b.{t}.d1', m, '+.4f', f'paired seed difference P1 {st}'); put(f'f.b.{t}.d1lo', lo, '+.4f', '90% t interval, df 4')
                put(f'f.b.{t}.d1hi', hi, '+.4f', '90% t interval, df 4')
                d2 = P(st, 'nllm_r1', 128, 'P2') - P(st, 'nllm', 128, 'P2'); m, lo, hi = tint(d2)
                put(f'f.b.{t}.d2', m, '+.1f', f'paired seed difference P2 {st}'); put(f'f.b.{t}.d2lo', lo, '+.1f', '90% t interval, df 4')
                put(f'f.b.{t}.d2hi', hi, '+.1f', '90% t interval, df 4')
    a_, b_ = P('rf9_ar4_h2', 'nllm', 128), P('rf9_ar4_h2', 'nllm_r1', 128)
    put('f.sel.noR.lowerP1', int(np.sum(a_ < b_)), 'w', 'seeds in which rf9_ar4_h2 without R has lower P1 than with R')
    bad = [(P('rf9_ar4_h2', 'nllm', 128, 'P2')[i], a_[i]) for i in range(5) if not (a_[i] < 0.03 and P('rf9_ar4_h2', 'nllm', 128, 'P2')[i] < 5)]
    assert len(bad) == 1 and bad[0][1] < 0.03  # the one excluded seed fails on P2 only
    put('f.sel.noR.missP2', bad[0][0], '.1f', 'rf9_ar4_h2 nllm: P2 of the one seed outside the reference scales')
    sel = s['selection']
    assert sel['key'] == 'rf9_ar4_h2|nllm_r1'
    selP2 = P('rf9_ar4_h2', 'nllm_r1', 128, 'P2')
    put('f.sel.P2.max', selP2.max(), '.1f', f'{SS} models selected cell max P2 over seeds')
    put('f.sel.P1.max', P('rf9_ar4_h2', 'nllm_r1', 128).max(), '.4f', f'{SS} models selected cell max P1 over seeds')
    ok = [(st, arm) for st in SB for arm in ('nllm', 'nllm_r1') if V[f'f.b.{tag(st)}.{"m" if arm == "nllm" else "mr"}.ok']['v'] == 5]
    assert ok == [('rf9_ar4_h2', 'nllm_r1')], ok
    alt = [V[k]['v'] for k in ('f.b.r5h2.mr.ok', 'f.b.r7h1.mr.ok', 'f.b.r9h2.m.ok')]
    others = [V[f'f.b.{tag(st)}.{at}.ok']['v'] for st in SB for at in ('m', 'mr')
              if (st, at) not in (('rf5_ar4_h2', 'mr'), ('rf7_ar4_h1', 'mr'), ('rf9_ar4_h2', 'm'), ('rf9_ar4_h2', 'mr'))]
    assert len(set(alt)) == 1 and max(others) < alt[0]  # text: the three closest alternatives, each with the same count
    put('f.b.alt.ok', alt[0], 'w', 'seeds inside both scales for the three closest alternative cells (equal)')
    put('f.b.allok.n', len(ok), 'w', 'stage-B cells with all five seeds inside both reference scales and unflagged')
    put('f.b.cells.n', 2 * len(SB), 'd', 'stage-B cells')

    # ---- flagged evaluations; sensitivity excluding flagged structure-seed pairs (both arms) ----
    nst = [x for x in s['models'] if x['nonstationary']]
    put('f.flag.n', len(nst), 'd', f'{SS} models nonstationary'); put('f.eval.n', len(s['models']), 'd', f'{SS} models')
    put('f.flag.nle64', sum(not x['job'].endswith('_L128') for x in nst), 'd', f'{SS} models nonstationary at L<=64')
    put('f.flag.n128', sum(x['job'].endswith('_L128') for x in nst), 'w', f'{SS} models nonstationary at L128')
    put('f.eval.n128', sum(x['job'].endswith('_L128') for x in s['models']), 'd', f'{SS} models at L128')

    def sens(structs, key):
        per = []
        for i, k in enumerate(SEEDS):
            d = [P(st, 'nllm_r1', 128, key)[i] - P(st, 'nllm', 128, key)[i] for st in structs
                 if not (flag(st, 'nllm', 128)[i] or flag(st, 'nllm_r1', 128)[i])]
            per.append(np.mean(d))
        return tint(per)
    m, lo, hi = sens(SB, 'P1'); put('f.sens.c1', m, '+.4f', 'C1 excluding flagged structure-seed pairs')
    put('f.sens.c1.hi', hi, '.4f', 'C1 sensitivity 90% upper limit')
    m, lo, hi = sens(SB, 'P2'); put('f.sens.c2', m, '+.1f', 'C2 excluding flagged structure-seed pairs')
    m, lo, hi = sens(GOOD, 'P1'); put('f.sens.h3.hi', hi, '+.4f', 'H3 excluding flagged pairs, 90% upper limit (= one-sided 95%)')
    assert abs(V['f.sens.c1']['v'] - (-0.01582)) < 5e-5 and abs(V['f.sens.h3.hi']['v'] - (-0.00430)) < 5e-5  # REPORT.md values

    # ---- selection ----
    sj = json.loads((F / 'select/selection.json').read_text())
    put('f.sel.score', sj['chosen']['score'], '.3f', 'out_full/select/selection.json chosen.score (seed-mean unbiased R, L24)')
    put('f.sel.ties', len(sj['tie_set']), 'w', 'selection.json tie_set size')
    assert len(sj['ineligible']) == 0 and not any('inadmissible' in v for v in sj['table'].values())  # text: 'No cell was inadmissible'
    put('f.sel.inadm', len(sj['ineligible']), 'w', 'selection.json ineligible')
    put('f.sel.nllm.score', sj['table']['rf9_ar4_h2|nllm']['score'], '.3f', 'selection.json table rf9_ar4_h2|nllm.score')
    dn = [abs(sj['table'][f'{st}|{r}']['nll_Tc'] - sj['table'][f'{st}|{c}']['nll_Tc'])
          for st in {k.split('|')[0] for k in sj['table']} for r, c in (('r1', 'nll'), ('nllm_r1', 'nllm'))]
    rng_ = [max(sj['table'][f'{st}|{a}']['nll_Tc'] for a in ('nll', 'r1', 'nllm', 'nllm_r1')) -
            min(sj['table'][f'{st}|{a}']['nll_Tc'] for a in ('nll', 'r1', 'nllm', 'nllm_r1')) for st in {k.split('|')[0] for k in sj['table']}]
    put('f.sel.nllrange.max', max(rng_), 'x1', 'selection.json: max over structures of the range of nll_Tc over the four arms')
    put('f.sel.dnll.max', max(dn), 'x1', 'selection.json max |nll_Tc(R cell) - nll_Tc(control)| over 48 pairs (nat/site)')

    # ---- structural controls (L64, nllm, ar4 h1) ----
    def m64(st):
        return P(st, 'nllm', 64).mean()
    for st, k in (('rf3_ar4_h1', 'std3'), ('rf5_ar4_h1', 'std5'), ('rf7_ar4_h1', 'std7'), ('rf9_ar4_h1', 'std9'),
                  ('rf3_ar4_h1_fixeddepth4', 'fd3'), ('rf5_ar4_h1_fixeddepth4', 'fd5'), ('rf7_ar4_h1_fixeddepth4', 'fd7'),
                  ('rf3_ar4_h1_w179', 'w3'), ('rf9_ar4_h1_w40', 'w9'), ('rf5_ar4_h1_kernel', 'k5'), ('rf9_ar4_h1_kernel', 'k9')):
        put(f'f.ctl.{k}', m64(st), '.4f', f'{SS} models {st}_nllm_s*_L64 P1 seed mean')
    put('f.ctl.n', sum(1 for j in M if re.search(r'(fixeddepth4|_w\d+|_kernel)_nllm_s\d_L64$', j)), 'd', 'control models (L64 records)')

    # ---- H5: rank correlation of held-out NLL and L64 P1 over 96 cells; seeds resampled jointly ----
    cells = [(f'rf{rf}_ar{ar}_h{h}', arm) for rf in (3, 5, 7, 9) for ar in (1, 2, 4) for h in (1, 2)
             for arm in ('nll', 'r1', 'nllm', 'nllm_r1')]
    nll = np.array([[json.loads((F / f'done/fine_{st}_{arm}_s{k}.json').read_text())['val_nll'] for k in SEEDS] for st, arm in cells])
    p64 = np.array([P(st, arm, 64) for st, arm in cells])
    rho = stats.spearmanr(nll.mean(1), p64.mean(1)).statistic
    rng = np.random.default_rng(20261109); bs = []
    for _ in range(4000):
        i = rng.integers(0, 5, 5); bs.append(stats.spearmanr(nll[:, i].mean(1), p64[:, i].mean(1)).statistic)
    se = [json.loads((F / f'done/fine_{st}_{arm}_s{k}.json').read_text())['val_nll_Tc_se'] for st, arm in cells for k in SEEDS]
    put('f.nll.seTc.med', np.median(se), '.4f', 'fine markers val_nll_Tc_se, median over 480 runs')
    put('f.h5.n', len(cells), 'd', 'H5 cells'); put('f.h5.rho', rho, '.2f', 'Spearman seed-mean val_nll (fine markers) vs L64 P1')
    put('f.h5.lo', np.percentile(bs, 5), '.2f', 'H5 joint seed bootstrap 5th percentile (4000, rng 20261109)')
    put('f.h5.hi', np.percentile(bs, 95), '.2f', 'H5 joint seed bootstrap 95th percentile')
    gi = [i for i, (st, arm) in enumerate(cells) if '_ar4_' in st and not st.startswith('rf3')]
    put('f.h5.good', stats.spearmanr(nll[gi].mean(1), p64[gi].mean(1)).statistic, 'z+.2f', 'Spearman over the 24 AR4 RF>=5 cells; z: no sign on a rounded zero (Audit postfix M11)')
    a1 = [i for i, (st, arm) in enumerate(cells) if '_ar1_' in st]
    put('f.h5.ar1', stats.spearmanr(nll[a1].mean(1), p64[a1].mean(1)).statistic, '+.2f', 'Spearman over the 32 AR1 cells')
    # within structure: does NLL rank the four arms? (Spearman over arms, mean over 24 structures)
    win = [stats.spearmanr(nll[4 * j:4 * j + 4].mean(1), p64[4 * j:4 * j + 4].mean(1)).statistic for j in range(24)]
    put('f.h5.within', np.nanmean(win), '+.2f', 'mean over 24 structures of Spearman across the four arms')
    put('f.h5.within.neg', int(np.sum(np.array(win) < 0)), 'd', 'structures (of 24) whose Spearman across the four arms (val_nll over the training temperatures vs L64 P1) is negative')
    # secondary contrast NLL+R - NLL (data allocation also changes), L64 P1: all 24 structures and the six AR4 RF>=5 ones
    ci = {c: i for i, c in enumerate(cells)}
    for key, sts in (('all', sorted({c[0] for c in cells})), ('good', [c[0] for c in cells if c[1] == 'nll' and '_ar4_' in c[0] and not c[0].startswith('rf3')])):
        dsec = np.mean([p64[ci[(st, 'r1')]] - p64[ci[(st, 'nll')]] for st in sts], 0)
        m, lo, hi = tint(dsec)
        assert hi < 0  # text: reduction
        put(f'f.sec.{key}.eff', m, '+.4f', f'secondary contrast r1 - nll, L64 P1, seed-wise mean over {len(sts)} structures')
        put(f'f.sec.{key}.lo', lo, '.4f', '90% t interval (df 4)'); put(f'f.sec.{key}.hi', hi, '.4f', '90% t interval (df 4)')
    # reference noise floors used by the analysis (per size)
    for L in (16, 32, 64):
        fl = {M[j]['floor'] for j in M if j.endswith(f'_L{L}')}
        assert len(fl) == 1
        put(f'f.floor{L}', fl.pop(), '.4f', f'{SS} models floor at L{L}')
    # size slopes without the rollout term (arm nllm), stage-B structures: seed-wise OLS of P1 - floor on log2 L
    def slopes(st, arm):
        return np.array([np.polyfit(np.log2(Ls), [M[f'{st}_{arm}_s{k}_L{L}']['P1'] - M[f'{st}_{arm}_s{k}_L{L}']['floor'] for L in Ls], 1)[0] for k in SEEDS])
    for st in ('rf9_ar4_h1', 'rf9_ar4_h2'):
        put(f'f.b.{tag(st)}.slope0', slopes(st, 'nllm').mean(), 'z+.4f', f'{SS} models: seed-mean OLS slope of P1-floor vs log2 L, {st} nllm (no R); z: no sign on a rounded zero')
        assert abs(slopes(st, 'nllm').mean()) < 0.0005 < slopes(st, 'nllm_r1').mean()  # text: flat without R, positive with R
    m, lo, hi = tint(slopes('rf9_ar4_h2', 'nllm_r1') - slopes('rf9_ar4_h2', 'nllm'))
    assert lo > 0
    put('f.b.r9h2.dslope', m, '+.4f', 'RF9 H2: paired seed-wise slope difference, with minus without R')
    put('f.b.r9h2.dslope.lo', lo, '+.4f', '90% t interval (df 4)'); put('f.b.r9h2.dslope.hi', hi, '+.4f', '90% t interval (df 4)')
    # supplementary tab:factslope (external review 2026-11-26, Q6): the same quantities for every stage-B structure
    put('f.c5.slope.s', V['f.c5.slope']['v'], '+.4f', 'f.c5.slope with sign (tab:factslope)'); put('f.b.slope.good.s', V['f.b.slope.good']['v'], '+.4f', 'f.b.slope.good with sign (tab:factslope)')
    for st in SB:
        assert abs(slopes(st, 'nllm_r1').mean() - V[f'f.b.{tag(st)}.slope']['v']) < 1e-9   # same estimator as the with-R slope
        put(f'f.b.{tag(st)}.slope.s', V[f'f.b.{tag(st)}.slope']['v'], '+.4f', f'f.b.{tag(st)}.slope with sign (tab:factslope)')
        if st not in ('rf9_ar4_h1', 'rf9_ar4_h2'):
            put(f'f.b.{tag(st)}.slope0', slopes(st, 'nllm').mean(), '+.4f', f'{SS} models: seed-mean OLS slope of P1-floor vs log2 L, {st} nllm (no R)')
        if st != 'rf9_ar4_h2':
            m, lo, hi = tint(slopes(st, 'nllm_r1') - slopes(st, 'nllm'))
            put(f'f.b.{tag(st)}.dslope', m, '+.4f', f'{st}: paired seed-wise slope difference, with minus without R')
            put(f'f.b.{tag(st)}.dslope.lo', lo, '+.4f', '90% t interval (df 4)'); put(f'f.b.{tag(st)}.dslope.hi', hi, '+.4f', '90% t interval (df 4)')

    # ---- rollout diagnostics of the 240 fine-tuning runs with R ----
    runs = [(st, arm, k) for st, _ in {(c[0], 0) for c in cells} for arm in ('r1', 'nllm_r1') for k in SEEDS]
    ratio, ema, cos, r0, r1, rf_of = [], [], [], [], [], []
    acc0, acc1, peak = [], [], []
    it_ratio = []
    for st, arm, k in runs:
        d = json.loads((F / f'done/fine_{st}_{arm}_s{k}.json').read_text())
        ratio.append(d['mean_grad_ratio']); ema.append(d['ema_grad_ratio_final'])
        lg = json.loads((F / f'fine_{st}_{arm}_s{k}/trainlog.json').read_text())
        it_ratio.append(np.mean([x['ratio'] for x in lg]))
        cos.append(np.mean([x['cos'] for x in lg])); r0.append(np.mean([x['R_unbiased'] for x in lg[:50]]))
        r1.append(np.mean([x['R_unbiased'] for x in lg[-50:]])); rf_of.append(int(st[2]))
        if '_ar4_' in st and int(st[2]) >= 5:
            R = np.array([x['R_unbiased'] for x in lg]); acc0.append(R[0]); acc1.append(R[-50:].mean()); peak.append(R[1:21].max())
    ratio, ema, cos, r0, r1, rf_of = map(np.array, (ratio, ema, cos, r0, r1, rf_of))
    put('f.diag.n', len(runs), 'd', 'fine-tuning runs with R')
    put('f.diag.ratio.med', np.median(ratio), '.2f', 'fine markers mean_grad_ratio, median')
    put('f.diag.ratio.lo', np.percentile(ratio, 10), '.2f', 'mean_grad_ratio 10th percentile')
    put('f.diag.ratio.hi', np.percentile(ratio, 90), '.2f', 'mean_grad_ratio 90th percentile')
    put('f.diag.ema.med', np.median(ema), '.2f', 'fine markers ema_grad_ratio_final, median')
    put('f.diag.cos.med', np.median(cos), '+.2f', 'trainlog cos, per-run mean over 1000 iterations, median over runs')
    put('f.diag.cos.absmax', np.max(np.abs(cos)), '.2f', 'max |per-run mean cos|')
    for g, sel_ in (('r3', rf_of == 3), ('good', rf_of >= 5)):
        put(f'f.diag.{g}.R0', np.median(r0[sel_]), '.1f', f'trainlog R_unbiased mean of first 50 iterations, median ({g})')
        put(f'f.diag.{g}.R1', np.median(r1[sel_]), '.1f', f'trainlog R_unbiased mean of last 50 iterations, median ({g})')
    acc0, acc1, peak = map(np.array, (acc0, acc1, peak))
    put('f.diag.acc.n', len(acc0), 'd', 'runs with R in AR4 RF>=5 structures')
    put('f.diag.acc.R0', np.median(acc0), '.2f', 'AR4 RF>=5: median R_unbiased at iteration 0')
    put('f.diag.acc.R1', np.median(acc1), '.2f', 'AR4 RF>=5: median over runs of last-50 mean R_unbiased')
    put('f.diag.acc.R1min', acc1.min(), '+.2f', 'AR4 RF>=5: min last-50 mean'); put('f.diag.acc.R1max', acc1.max(), '.2f', 'AR4 RF>=5: max last-50 mean')
    put('f.diag.acc.spike', int(np.sum(peak > 100)), 'd', 'AR4 RF>=5 runs with R_unbiased > 100 in iterations 1-20')
    put('f.diag.acc.peak', np.median(peak), '.0f', 'AR4 RF>=5: median max R_unbiased over iterations 1-20')
    put('f.diag.good.neg', int(np.sum(r1[rf_of >= 5] < 0)), 'd', 'RF>=5 runs whose last-50 mean unbiased R is negative')
    put('f.diag.good.n', int(np.sum(rf_of >= 5)), 'd', 'RF>=5 runs with R')
    # per-iteration gradient-norm ratio (trainlog 'ratio', run mean); mean_grad_ratio above is the ratio of run-accumulated gradients
    put('f.diag.iter.med', np.median(it_ratio), '.2f', "trainlog ratio (per-iteration ||c g_R|| / ||g_NLL||), run mean, median over runs")
    put('f.diag.iter.lo', np.percentile(it_ratio, 10), '.2f', 'same, 10th percentile'); put('f.diag.iter.hi', np.percentile(it_ratio, 90), '.2f', 'same, 90th percentile')
    # accurate structures: RMS standardized discrepancy sqrt(R) at the end of fine-tuning (estimator check: mismatch 0.2 failed, 1.0 passed)
    assert acc1.min() > 0 and acc1.max() < 1.0  # text: all below the passed setting
    put('f.diag.acc.mis.med', np.median(np.sqrt(acc1)), '.2f', 'AR4 RF>=5: median over runs of sqrt(last-50 mean R_unbiased)')
    put('f.diag.acc.mis.min', np.sqrt(acc1.min()), '.2f', 'AR4 RF>=5: min sqrt(last-50 mean R_unbiased)')
    put('f.diag.acc.mis.max', np.sqrt(acc1.max()), '.2f', 'AR4 RF>=5: max sqrt(last-50 mean R_unbiased)')
    put('f.diag.acc.mis.below', int(np.sum(acc1 <= 0.04)), 'd', 'AR4 RF>=5 runs whose last-50 mean R_unbiased is at or below 0.04 (mismatch 0.2)')
    # final-form pass 2026-11-27 (FINALFORM_LOG.md): statements that replace the practical-scale comparisons in the supplement
    assert V['f.h3.hi']['v'] < 0  # text: 'The Q1 interval lies below zero' (six RF >= 5 structures, stage B)
    for a_ in ('m', 'mr'):  # text: RF = 3 'errors remain the largest of the eight structures with or without R'
        for q_ in ('P1', 'P2'):
            rf3 = min(V[f'f.b.{t_}.{a_}.{q_}']['v'] for t_ in ('r3h1', 'r3h2'))
            assert rf3 > max(V[f'f.b.{t_}.{a_}.{q_}']['v'] for t_ in ('r5h1', 'r5h2', 'r7h1', 'r7h2', 'r9h1', 'r9h2')), (a_, q_)
    assert abs(V['f.c4.delta']['v'] - V['f.floor64']['v']) < 1e-12  # tab:facthist caption now quotes the L = 64 noise floor itself
    assert V['f.c4.lo']['v'] > -V['f.floor64']['v'] and V['f.c4.hi']['v'] < V['f.floor64']['v']  # NLL_m history interval inside one noise floor
    assert V['f.sens.c4.lo']['v'] < -V['f.floor64']['v']  # text: with flagged evaluations excluded 'a history effect of about one noise floor is not excluded'
    return V
