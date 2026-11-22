import json
import re
from pathlib import Path
import numpy as np
from scipy import stats
from verify.common import results_root
from verify.extracts import trainlog
ROOT = results_root()
F = ROOT / 'structure_objective_factorial/main'
SS = 'structure_objective_factorial/main/summary.json'
VR = 'structure_objective_factorial/recompute/results.json'
SEEDS = (1, 2, 3, 4, 5)
SB = ['rf3_ar4_h1', 'rf3_ar4_h2', 'rf5_ar4_h1', 'rf5_ar4_h2', 'rf7_ar4_h1', 'rf7_ar4_h2', 'rf9_ar4_h1', 'rf9_ar4_h2']
GOOD = SB[2:]

def tag(st):
    m = re.match('rf(\\d)_ar4_h(\\d)$', st)
    return f'r{m.group(1)}h{m.group(2)}'

def tint(x, level=0.9):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return (m, m - q * se, m + q * se)

def values(level=1):
    V = {}

    def put(k, v, fmt):
        assert k not in V
        V[k] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt)
    s = json.loads((F / 'summary.json').read_text())
    a = s['analysis']
    ind = json.loads((ROOT / VR).read_text())
    for (k, ki, f) in (('C1', 'C1', 'effect'), ('C2', 'C2', 'effect'), ('C4', 'C4', 'effect'), ('C5', 'C5', 'slope'), ('H3_NI', 'H3', 'effect')):
        assert abs(a[k][f] - ind[ki][f if ki != 'C5' else 'slope']) < 1e-09
    assert abs(a['C3']['F'] - ind['C3']['F']) < 1e-06
    assert abs(a['C5']['upper95'] - ind['C5']['upper95']) < 1e-09
    for c in ('C1', 'C2', 'C3', 'C4', 'C5'):
        assert abs(a['holm'][c]['p_holm'] - ind['Holm']['p_adj'][c]) < 1e-12 * max(1, ind['Holm']['p_adj'][c]) + 1e-15
    assert a['holm']['holm_status'] == 'complete' and s['selection']['key'] == ind['selected']['key']
    M = {x['job'][5:]: x for x in s['models']}

    def P(st, arm, L, key='P1'):
        return np.array([M[f'{st}_{arm}_s{k}_L{L}'][key] for k in SEEDS], float)

    def flag(st, arm, L):
        return np.array([M[f'{st}_{arm}_s{k}_L{L}']['nonstationary'] for k in SEEDS], bool)
    put('factorial.holm.n', 5, 'w')
    for (c, fm) in (('C1', 'x1'), ('C2', 'x1'), ('C3', 'x1'), ('C4', '.3f'), ('C5', '.2f')):
        put(f'factorial.{c.lower()}.pholm', a['holm'][c]['p_holm'], fm)
    c1 = a['C1']
    put('factorial.c1.eff', c1['effect'], '+.4f')
    put('factorial.c1.mag', -c1['effect'], '.3f')
    put('factorial.c1.mag.lo', -c1['ci90'][1], '.3f')
    put('factorial.c1.mag.hi', -c1['ci90'][0], '.3f')
    put('factorial.c1.lo', c1['ci90'][0], '.4f')
    put('factorial.c1.hi', c1['ci90'][1], '.4f')
    ps = ind['C1']['per_seed']
    put('factorial.c1.seed.neg', int(np.sum(np.array(ps) < 0)), 'w')
    put('factorial.c1.seed.min', min(ps), '.4f')
    put('factorial.c1.seed.max', max(ps), '.4f')
    floor128 = M[f'{SB[0]}_nllm_s1_L128']['floor']
    put('factorial.floor128', floor128, '.4f')
    put('factorial.c1.xfloor', -c1['effect'] / floor128, '.0f')
    c2 = a['C2']
    put('factorial.c2.eff', c2['effect'], '+.1f')
    put('factorial.c2.mag', -c2['effect'], '.1f')
    put('factorial.c2.mag.lo', -c2['ci90'][1], '.1f')
    put('factorial.c2.mag.hi', -c2['ci90'][0], '.1f')
    put('factorial.c2.lo', c2['ci90'][0], '.1f')
    put('factorial.c2.hi', c2['ci90'][1], '.1f')
    ps = ind['C2']['per_seed']
    put('factorial.c2.seed.neg', int(np.sum(np.array(ps) < 0)), 'w')
    put('factorial.c2.seed.min', min(ps), '.1f')
    put('factorial.c2.seed.max', max(ps), '.1f')
    for (arm, t) in (('nllm', 'm'), ('nllm_r1', 'mr')):
        put(f'factorial.b.mean.P1.{t}', np.mean([P(st, arm, 128).mean() for st in SB]), '.4f')
        put(f'factorial.b.mean.P2.{t}', np.mean([P(st, arm, 128, 'P2').mean() for st in SB]), '.1f')
    c3 = a['C3']
    put('factorial.c3.F', c3['F'], '.0f')
    put('factorial.c3.p', c3['p'], 'x1')
    for rf in (3, 5, 7, 9):
        p1 = {ar: np.mean([P(f'rf{rf}_ar{ar}_h{h}', 'nllm', 64).mean() for h in (1, 2)]) for ar in (1, 4)}
        put(f'factorial.a.r{rf}.ar1', p1[1], '.3f')
        put(f'factorial.a.r{rf}.ar4', p1[4], '.4f')
        put(f'factorial.a.r{rf}.x', p1[1] / p1[4], '.1f' if rf == 3 else '.0f')
    a1 = [V[f'factorial.a.r{rf}.ar1']['v'] for rf in (3, 5, 7, 9)]
    xg = [V[f'factorial.a.r{rf}.x']['v'] for rf in (5, 7, 9)]
    put('factorial.a.ar1.min', min(a1), '.2f')
    put('factorial.a.ar1.max', max(a1), '.2f')
    put('factorial.a.x.good.min', min(xg), '.0f')
    put('factorial.a.x.good.max', max(xg), '.0f')
    c4 = a['C4']
    put('factorial.c4.eff', c4['effect'], '+.4f')
    put('factorial.c4.lo', c4['ci90'][0], '.4f')
    put('factorial.c4.hi', c4['ci90'][1], '.4f')
    put('factorial.c4.delta', c4['delta'], '.4f')
    d = P('rf3_ar4_h2', 'nllm', 64) - P('rf3_ar4_h1', 'nllm', 64)
    (m, lo, hi) = tint(d)
    put('factorial.a.r3.hist', m, '+.3f')
    put('factorial.a.r3.hist.lo', lo, '+.3f')
    put('factorial.a.r3.hist.hi', hi, '+.3f')
    per = []
    for i in range(5):
        dd = [P(f'rf{rf}_ar4_h2', 'nllm', 64)[i] - P(f'rf{rf}_ar4_h1', 'nllm', 64)[i] for rf in (5, 7, 9) if not (flag(f'rf{rf}_ar4_h2', 'nllm', 64)[i] or flag(f'rf{rf}_ar4_h1', 'nllm', 64)[i])]
        per.append(np.mean(dd))
    (m, lo, hi) = tint(per)
    put('factorial.sens.c4', m, '+.4f')
    put('factorial.sens.c4.lo', lo, '.4f')
    put('factorial.sens.c4.hi', hi, '.4f')
    nl = ind['C4_sens']['nll']
    put('factorial.c4.nll.eff', nl['effect'], '+.4f')
    put('factorial.c4.nll.lo', nl['ci90'][0], '.4f')
    put('factorial.c4.nll.hi', nl['ci90'][1], '.4f')
    c5 = a['C5']
    put('factorial.c5.slope', c5['slope'], '.4f')
    put('factorial.c5.up', c5['upper95'], '.4f')
    put('factorial.c5.delta', c5['delta'], '.4f')
    put('factorial.c5.xdelta', c5['slope'] / c5['delta'], '.0f')
    put('factorial.c5.seed.min', min(c5['per_seed']), '.4f')
    put('factorial.c5.seed.max', max(c5['per_seed']), '.4f')
    ss = a['selected_slope']
    put('factorial.sel.slope', ss['slope'], '.4f')
    put('factorial.sel.up', ss['upper95'], '.4f')
    h3 = a['H3_NI']
    put('factorial.h3.eff', h3['effect'], '+.4f')
    put('factorial.h3.lo', h3['ci90'][0], '.4f')
    put('factorial.h3.hi', h3['ci90'][1], '.4f')
    put('factorial.h3.seed.neg', int(np.sum(np.array(ind['H3']['per_seed']) < 0)), 'w')
    put('factorial.h3.mag', -h3['effect'], '.4f')
    put('factorial.h3.mag.lo', -h3['ci90'][1], '.4f')
    put('factorial.h3.mag.hi', -h3['ci90'][0], '.4f')
    put('factorial.h3.delta', a['margins']['delta_ni'], '.4f')
    Ls = (16, 32, 64, 128)
    for st in SB:
        y = np.array([[M[f'{st}_nllm_r1_s{k}_L{L}']['P1'] - M[f'{st}_nllm_r1_s{k}_L{L}']['floor'] for L in Ls] for k in SEEDS])
        sl = np.mean([np.polyfit(np.log2(Ls), yy, 1)[0] for yy in y])
        put(f'factorial.b.{tag(st)}.slope', sl, '.4f')
    assert abs(np.mean([V[f'factorial.b.{tag(st)}.slope']['v'] for st in SB]) - c5['slope']) < 1e-09
    sg = []
    for k in SEEDS:
        sg.append(np.mean([np.polyfit(np.log2(Ls), [M[f'{st}_nllm_r1_s{k}_L{L}']['P1'] - M[f'{st}_nllm_r1_s{k}_L{L}']['floor'] for L in Ls], 1)[0] for st in GOOD]))
    (m, lo, hi) = tint(sg)
    put('factorial.b.slope.good', m, '.4f')
    put('factorial.b.slope.good.up', hi, '.4f')
    d2 = [np.mean([P(st, 'nllm_r1', 128, 'P2')[i] - P(st, 'nllm', 128, 'P2')[i] for st in GOOD]) for i in range(5)]
    (m, lo, hi) = tint(d2)
    put('factorial.b.good.d2', m, '+.1f')
    put('factorial.b.good.d2lo', lo, '+.1f')
    put('factorial.b.good.d2hi', hi, '+.1f')
    slr = [V[f'factorial.b.{tag(st)}.slope']['v'] for st in GOOD]
    put('factorial.b.slope.good.min', min(slr), '.4f')
    put('factorial.b.slope.good.max', max(slr), '.4f')
    for st in SB:
        t = tag(st)
        for (arm, at) in (('nllm', 'm'), ('nllm_r1', 'mr')):
            for (key, fm) in (('P1', '.4f'), ('P2', '.1f')):
                x = P(st, arm, 128, key)
                put(f'factorial.b.{t}.{at}.{key}', x.mean(), fm)
                put(f'factorial.b.{t}.{at}.{key}sd', x.std(ddof=1), fm)
            put(f'factorial.b.{t}.{at}.flag', int(flag(st, arm, 128).sum()), 'd')
            put(f'factorial.b.{t}.{at}.ok', int(np.sum((P(st, arm, 128) < 0.03) & (P(st, arm, 128, 'P2') < 5) & ~flag(st, arm, 128))), 'd')
            if arm == 'nllm_r1':
                d1 = P(st, 'nllm_r1', 128) - P(st, 'nllm', 128)
                (m, lo, hi) = tint(d1)
                put(f'factorial.b.{t}.d1', m, '+.4f')
                put(f'factorial.b.{t}.d1lo', lo, '+.4f')
                put(f'factorial.b.{t}.d1hi', hi, '+.4f')
                d2 = P(st, 'nllm_r1', 128, 'P2') - P(st, 'nllm', 128, 'P2')
                (m, lo, hi) = tint(d2)
                put(f'factorial.b.{t}.d2', m, '+.1f')
                put(f'factorial.b.{t}.d2lo', lo, '+.1f')
                put(f'factorial.b.{t}.d2hi', hi, '+.1f')
    (a_, b_) = (P('rf9_ar4_h2', 'nllm', 128), P('rf9_ar4_h2', 'nllm_r1', 128))
    put('factorial.sel.noR.lowerP1', int(np.sum(a_ < b_)), 'w')
    bad = [(P('rf9_ar4_h2', 'nllm', 128, 'P2')[i], a_[i]) for i in range(5) if not (a_[i] < 0.03 and P('rf9_ar4_h2', 'nllm', 128, 'P2')[i] < 5)]
    assert len(bad) == 1 and bad[0][1] < 0.03
    put('factorial.sel.noR.missP2', bad[0][0], '.1f')
    sel = s['selection']
    assert sel['key'] == 'rf9_ar4_h2|nllm_r1'
    selP2 = P('rf9_ar4_h2', 'nllm_r1', 128, 'P2')
    put('factorial.sel.P2.max', selP2.max(), '.1f')
    put('factorial.sel.P1.max', P('rf9_ar4_h2', 'nllm_r1', 128).max(), '.4f')
    ok = [(st, arm) for st in SB for arm in ('nllm', 'nllm_r1') if V[f"factorial.b.{tag(st)}.{('m' if arm == 'nllm' else 'mr')}.ok"]['v'] == 5]
    assert ok == [('rf9_ar4_h2', 'nllm_r1')]
    alt = [V[k]['v'] for k in ('factorial.b.r5h2.mr.ok', 'factorial.b.r7h1.mr.ok', 'factorial.b.r9h2.m.ok')]
    others = [V[f'factorial.b.{tag(st)}.{at}.ok']['v'] for st in SB for at in ('m', 'mr') if (st, at) not in (('rf5_ar4_h2', 'mr'), ('rf7_ar4_h1', 'mr'), ('rf9_ar4_h2', 'm'), ('rf9_ar4_h2', 'mr'))]
    assert len(set(alt)) == 1 and max(others) < alt[0]
    put('factorial.b.alt.ok', alt[0], 'w')
    put('factorial.b.allok.n', len(ok), 'w')
    put('factorial.b.cells.n', 2 * len(SB), 'd')
    nst = [x for x in s['models'] if x['nonstationary']]
    put('factorial.flag.n', len(nst), 'd')
    put('factorial.eval.n', len(s['models']), 'd')
    put('factorial.flag.nle64', sum((not x['job'].endswith('_L128') for x in nst)), 'd')
    put('factorial.flag.n128', sum((x['job'].endswith('_L128') for x in nst)), 'w')
    put('factorial.eval.n128', sum((x['job'].endswith('_L128') for x in s['models'])), 'd')

    def sens(structs, key):
        per = []
        for (i, k) in enumerate(SEEDS):
            d = [P(st, 'nllm_r1', 128, key)[i] - P(st, 'nllm', 128, key)[i] for st in structs if not (flag(st, 'nllm', 128)[i] or flag(st, 'nllm_r1', 128)[i])]
            per.append(np.mean(d))
        return tint(per)
    (m, lo, hi) = sens(SB, 'P1')
    put('factorial.sens.c1', m, '+.4f')
    put('factorial.sens.c1.hi', hi, '.4f')
    (m, lo, hi) = sens(SB, 'P2')
    put('factorial.sens.c2', m, '+.1f')
    (m, lo, hi) = sens(GOOD, 'P1')
    put('factorial.sens.h3.hi', hi, '+.4f')
    assert abs(V['factorial.sens.c1']['v'] - -0.01582) < 5e-05 and abs(V['factorial.sens.h3.hi']['v'] - -0.0043) < 5e-05
    sj = json.loads((F / 'select/selection.json').read_text())
    put('factorial.sel.score', sj['chosen']['score'], '.3f')
    put('factorial.sel.ties', len(sj['tie_set']), 'w')
    assert len(sj['ineligible']) == 0 and (not any(('inadmissible' in v for v in sj['table'].values())))
    put('factorial.sel.inadm', len(sj['ineligible']), 'w')
    put('factorial.sel.nllm.score', sj['table']['rf9_ar4_h2|nllm']['score'], '.3f')
    dn = [abs(sj['table'][f'{st}|{r}']['nll_Tc'] - sj['table'][f'{st}|{c}']['nll_Tc']) for st in {k.split('|')[0] for k in sj['table']} for (r, c) in (('r1', 'nll'), ('nllm_r1', 'nllm'))]
    rng_ = [max((sj['table'][f'{st}|{a}']['nll_Tc'] for a in ('nll', 'r1', 'nllm', 'nllm_r1'))) - min((sj['table'][f'{st}|{a}']['nll_Tc'] for a in ('nll', 'r1', 'nllm', 'nllm_r1'))) for st in {k.split('|')[0] for k in sj['table']}]
    put('factorial.sel.nllrange.max', max(rng_), 'x1')
    put('factorial.sel.dnll.max', max(dn), 'x1')

    def m64(st):
        return P(st, 'nllm', 64).mean()
    for (st, k) in (('rf3_ar4_h1', 'std3'), ('rf5_ar4_h1', 'std5'), ('rf7_ar4_h1', 'std7'), ('rf9_ar4_h1', 'std9'), ('rf3_ar4_h1_fixeddepth4', 'fd3'), ('rf5_ar4_h1_fixeddepth4', 'fd5'), ('rf7_ar4_h1_fixeddepth4', 'fd7'), ('rf3_ar4_h1_w179', 'w3'), ('rf9_ar4_h1_w40', 'w9'), ('rf5_ar4_h1_kernel', 'k5'), ('rf9_ar4_h1_kernel', 'k9')):
        put(f'factorial.ctl.{k}', m64(st), '.4f')
    put('factorial.ctl.n', sum((1 for j in M if re.search('(fixeddepth4|_w\\d+|_kernel)_nllm_s\\d_L64$', j))), 'd')
    cells = [(f'rf{rf}_ar{ar}_h{h}', arm) for rf in (3, 5, 7, 9) for ar in (1, 2, 4) for h in (1, 2) for arm in ('nll', 'r1', 'nllm', 'nllm_r1')]
    nll = np.array([[json.loads((F / f'done/fine_{st}_{arm}_s{k}.json').read_text())['val_nll'] for k in SEEDS] for (st, arm) in cells])
    p64 = np.array([P(st, arm, 64) for (st, arm) in cells])
    rho = stats.spearmanr(nll.mean(1), p64.mean(1)).statistic
    rng = np.random.default_rng(20261109)
    bs = []
    for _ in range(4000):
        i = rng.integers(0, 5, 5)
        bs.append(stats.spearmanr(nll[:, i].mean(1), p64[:, i].mean(1)).statistic)
    se = [json.loads((F / f'done/fine_{st}_{arm}_s{k}.json').read_text())['val_nll_Tc_se'] for (st, arm) in cells for k in SEEDS]
    put('factorial.nll.seTc.med', np.median(se), '.4f')
    put('factorial.h5.n', len(cells), 'd')
    put('factorial.h5.rho', rho, '.2f')
    put('factorial.h5.lo', np.percentile(bs, 5), '.2f')
    put('factorial.h5.hi', np.percentile(bs, 95), '.2f')
    gi = [i for (i, (st, arm)) in enumerate(cells) if '_ar4_' in st and (not st.startswith('rf3'))]
    put('factorial.h5.good', stats.spearmanr(nll[gi].mean(1), p64[gi].mean(1)).statistic, '+.2f')
    a1 = [i for (i, (st, arm)) in enumerate(cells) if '_ar1_' in st]
    put('factorial.h5.ar1', stats.spearmanr(nll[a1].mean(1), p64[a1].mean(1)).statistic, '+.2f')
    win = [stats.spearmanr(nll[4 * j:4 * j + 4].mean(1), p64[4 * j:4 * j + 4].mean(1)).statistic for j in range(24)]
    put('factorial.h5.within', np.nanmean(win), '+.2f')
    put('factorial.h5.within.neg', int(np.sum(np.array(win) < 0)), 'd')
    ci = {c: i for (i, c) in enumerate(cells)}
    for (key, sts) in (('all', sorted({c[0] for c in cells})), ('good', [c[0] for c in cells if c[1] == 'nll' and '_ar4_' in c[0] and (not c[0].startswith('rf3'))])):
        dsec = np.mean([p64[ci[st, 'r1']] - p64[ci[st, 'nll']] for st in sts], 0)
        (m, lo, hi) = tint(dsec)
        assert hi < 0
        put(f'factorial.sec.{key}.eff', m, '+.4f')
        put(f'factorial.sec.{key}.lo', lo, '.4f')
        put(f'factorial.sec.{key}.hi', hi, '.4f')
    for L in (16, 32, 64):
        fl = {M[j]['floor'] for j in M if j.endswith(f'_L{L}')}
        assert len(fl) == 1
        put(f'factorial.floor{L}', fl.pop(), '.4f')

    def slopes(st, arm):
        return np.array([np.polyfit(np.log2(Ls), [M[f'{st}_{arm}_s{k}_L{L}']['P1'] - M[f'{st}_{arm}_s{k}_L{L}']['floor'] for L in Ls], 1)[0] for k in SEEDS])
    for st in ('rf9_ar4_h1', 'rf9_ar4_h2'):
        put(f'factorial.b.{tag(st)}.slope0', slopes(st, 'nllm').mean(), '+.4f')
        assert abs(slopes(st, 'nllm').mean()) < 0.0005 < slopes(st, 'nllm_r1').mean()
    (m, lo, hi) = tint(slopes('rf9_ar4_h2', 'nllm_r1') - slopes('rf9_ar4_h2', 'nllm'))
    assert lo > 0
    put('factorial.b.r9h2.dslope', m, '+.4f')
    put('factorial.b.r9h2.dslope.lo', lo, '.4f')
    put('factorial.b.r9h2.dslope.hi', hi, '.4f')
    diagnostics(put, cells, level)
    return V


def diagnostics(put, cells, level):
    """Rollout-term training diagnostics of the 240 fine-tuning runs with R: run markers (level 1) and per-iteration
    training logs (level 2, record A extract)."""
    runs = [(st, arm, k) for (st, _) in {(c[0], 0) for c in cells} for arm in ('r1', 'nllm_r1') for k in SEEDS]
    ratio, ema, rf_of = [], [], []
    for (st, arm, k) in runs:
        d = json.loads((F / f'done/fine_{st}_{arm}_s{k}.json').read_text())
        ratio.append(d['mean_grad_ratio'])
        ema.append(d['ema_grad_ratio_final'])
        rf_of.append(int(st[2]))
    ratio, ema, rf_of = map(np.array, (ratio, ema, rf_of))
    put('factorial.diag.n', len(runs), 'd')
    put('factorial.diag.ratio.med', np.median(ratio), '.2f')
    put('factorial.diag.ratio.lo', np.percentile(ratio, 10), '.2f')
    put('factorial.diag.ratio.hi', np.percentile(ratio, 90), '.2f')
    put('factorial.diag.ema.med', np.median(ema), '.2f')
    if level < 2:
        return
    cos, r0, r1, acc0, acc1, peak, it_ratio = [], [], [], [], [], [], []
    for (st, arm, k) in runs:
        lg = trainlog(f'fine_{st}_{arm}_s{k}')
        it_ratio.append(np.mean(lg['ratio']))
        cos.append(np.mean(lg['cos']))
        r0.append(np.mean(lg['R_unbiased'][:50]))
        r1.append(np.mean(lg['R_unbiased'][-50:]))
        if '_ar4_' in st and int(st[2]) >= 5:
            R = np.asarray(lg['R_unbiased'], float)
            acc0.append(R[0])
            acc1.append(R[-50:].mean())
            peak.append(R[1:21].max())
    cos, r0, r1 = map(np.array, (cos, r0, r1))
    put('factorial.diag.cos.med', np.median(cos), '+.2f')
    put('factorial.diag.cos.absmax', np.max(np.abs(cos)), '.2f')
    for (g, sel_) in (('r3', rf_of == 3), ('good', rf_of >= 5)):
        put(f'factorial.diag.{g}.Rfirst', np.median(r0[sel_]), '.1f')
        put(f'factorial.diag.{g}.Rlast', np.median(r1[sel_]), '.1f')
    acc0, acc1, peak = map(np.array, (acc0, acc1, peak))
    put('factorial.diag.acc.n', len(acc0), 'd')
    put('factorial.diag.acc.Rfirst', np.median(acc0), '.2f')
    put('factorial.diag.acc.Rlast', np.median(acc1), '.2f')
    put('factorial.diag.acc.Rlastmin', acc1.min(), '+.2f')
    put('factorial.diag.acc.Rlastmax', acc1.max(), '.2f')
    put('factorial.diag.acc.spike', int(np.sum(peak > 100)), 'd')
    put('factorial.diag.acc.peak', np.median(peak), '.0f')
    put('factorial.diag.good.neg', int(np.sum(r1[rf_of >= 5] < 0)), 'd')
    put('factorial.diag.good.n', int(np.sum(rf_of >= 5)), 'd')
    put('factorial.diag.iter.med', np.median(it_ratio), '.2f')
    put('factorial.diag.iter.lo', np.percentile(it_ratio, 10), '.2f')
    put('factorial.diag.iter.hi', np.percentile(it_ratio, 90), '.2f')
    assert acc1.min() > 0 and acc1.max() < 1.0
    put('factorial.diag.acc.mis.med', np.median(np.sqrt(acc1)), '.2f')
    put('factorial.diag.acc.mis.min', np.sqrt(acc1.min()), '.2f')
    put('factorial.diag.acc.mis.max', np.sqrt(acc1.max()), '.2f')
    put('factorial.diag.acc.mis.below', int(np.sum(acc1 <= 0.04)), 'd')
