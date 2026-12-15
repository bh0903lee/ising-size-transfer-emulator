"""Stage order of AR4-RF5 (does the order in which the four colour classes are sampled matter under the drive?):
numbers for the data-set-matched-structures section of the supplement (sec:contractmatched, tab:structcontrast block G).

Reads only frozen outputs (nothing is written); sha256 pinned below:
  studies/stage_order/OUT/sto_score.json   driven metrics per unit, contrasts X - A, gap ratios (X - A) / (AR1 - A)
  studies/stage_order/OUT/nll_rank.json    held-out teacher-forced NLL by stage rank on the validation chains
  studies/stage_order/OUT/LOCK.json        prediction and network hashes of this study
  studies/stage_order/OUT/sto_score.md     human-readable report built from the two JSON files and the lock
Design (PLAN.md): AR4-RF5 retrained on data set 0 with stage orders 1243 and 1423 (colour classes 1-4 = coarse sites
(0,0), (0,1), (1,0), (1,1) of each 2x2 cell; the standard order is 1234), model seeds 1-3, the recipe, candidate grid and
rollout-validation selection of the data-set-matched structures. Translation and transposition of the lattice give three
order types; one representative of each is evaluated (1234, 1243, 1423), the two orientations of one type are not compared.
Periodic drive T(t) = 2.27 + 0.25 sin(2 pi t / P), P = 200, 400, 1600, L = 128, 1320 chains, scored by the frozen N13
scorer against the data-set-0 reference of drive_structure/OUT (generated before these models were trained; reused
unchanged, binding asserted). A = the AR4-RF5 of the data-set-matched structures (order 1234, 'AR4-RF5-retrain'), seeds
1-3; AR1-RF5 (same data set, seeds 1-3) is the denominator of the gap ratio.

Keys (o = o1243, o1423; P = 200, 400, 1600; X = E (E_m2_phase), r (|r|)):
  sto.p<P>.<o>.<X>{,.lo,.hi}   seed mean of X(order o) - X(A) over model seeds 1-3 (all units), seed-level t 95% (df 2)
  sto.p<P>.<o>.<X>.n           model seeds whose comparisons are steady state for both models (of three)
  sto.p200.o1243.<X>.ss        the same contrast over the steady-state seeds only (one seed: no interval)
  sto.p<P>.<o>.g{,.lo,.hi}     gap ratio (X - A) / (AR1 - A) in E_m2_phase, all units, nominal seed-level 95% interval
                               (paired moment covariance + bounded Fieller, df 2)
  sto.c.absmax                 largest |contrast| over P, order and metric;  sto.g.lo.min, sto.g.hi.max: range of the
                               gap-ratio interval ends
  sto.nll.A.total, sto.nll.A.rank<k>   seed-mean held-out NLL of A (total and stage-rank term k)
  sto.nll.<o>.total{,.lo,.hi}  total NLL of order o minus A, seed mean and t 95% (df 2)
  sto.nll.<o>.rank<k>{,.lo,.hi} stage-rank term k of order o minus A
  sto.nll.o1243.rank.absmax    largest |rank-term contrast| of order 1243
  counts: sto.nseed, sto.nmodels, sto.nunits, sto.nsteady, sto.nfinite, sto.chains, sto.norders (24), sto.norder (3,
          computed as orbits under translations by one coarse site and transposition)
"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
D = 'studies/stage_order'
O = f'{D}/OUT'
PINS = {
    f'{O}/sto_score.json': '490797bbdd68a1e1dfd063c18122616c05d8cbc6f85fa2d6402d22d8e256f94a',
    f'{O}/nll_rank.json': 'd01b97d02c8b708f7fded439e6ba8cd88eceeeda0a0410876fc32a2515dfb160',
    f'{O}/LOCK.json': 'e249c8376efb173a666f605ec9b49661613570cc13eb135f21cb360fc40e79bf',
    f'{O}/sto_score.md': '39754b1166820f7b73817f1d784b2ee19257e774227522a2080e9e208196c617',
    f'{O}/STATUS.json': 'c3bce004d151f210438b63249bf1c2a17fc6fab178c35acc337f9f9cf69d1d54',
    f'{D}/PLAN.md': '0d5baf2451528f2a178de1ee5e4c5803ed163b837ec6e3cec9e831bcf1f5c436',
    f'{D}/sto_score.py': 'ed7671e62f08a1308a31b078030d999469dce34976d7497b95f59ce94399d179',
    f'{D}/sto.py': 'c3ad6894d3c6a4fe9577e6530a0d767b1d0eeb9c41c9b26c43e673e3a4e4bcac',
}
# reference: the data-set-0 output of the data-set-matched structures (pins as in n13_structure.py)
REF_LOCK = 'd6a7d9ce8961ca4d96108fe307d7a260fffcb4845d57365f914a9473719bf3ab'
REF_SCORE = 'b9c4e6f744e9bd556ba5a6fc904b50266b2dcc90d40cf0b38fcc0ff08cd0f3d2'
PS = (200, 400, 1600)
ORD = {'AR4-RF5-o1243': ('o1243', [0, 1, 3, 2]), 'AR4-RF5-o1423': ('o1423', [0, 3, 1, 2])}
A, AR1 = 'AR4-RF5-retrain', 'AR1-RF5'
SEEDS = [1, 2, 3]
MET = {'E': 'E_m2_phase', 'r': 'abs_r'}
# steady-state seeds per (P, order): only order 1243 at P = 200 has finite-window units (model side, seeds 1 and 3)
NSTEADY = {(200, 'AR4-RF5-o1243'): 1}


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def rd(rel):
    return json.loads((ROOT / rel).read_text())


def tci(x):
    x = np.asarray(x, float)
    m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def values():
    for rel, h in PINS.items():
        assert sha(rel) == h, f'pinned input changed: {rel}'
    S = rd(f'{O}/sto_score.json'); N = rd(f'{O}/nll_rank.json'); L = rd(f'{O}/LOCK.json'); St = rd(f'{O}/STATUS.json')
    lsha = PINS[f'{O}/LOCK.json']
    # --- binding and completeness ---
    assert S['lock_sha256'] == N['lock_sha256'] == lsha
    assert S['stride'] == N['stride'] == N['cfg_stride'] == 3 and S['plan'] == f'{D}/PLAN.md'
    assert (ROOT / O / 'DONE').exists() and not any((ROOT / O / 'fail').iterdir())
    assert rd(f'{O}/pred/FAILED_KEYS.json')['keys'] == {}
    assert St['stage'] == 'done' and St['jobs_done'] == St['jobs_total'] == 24
    assert St['jobs']['train']['done'] == 6 and St['jobs']['emu']['done'] == 18 and not any(j['failed'] for j in St['jobs'].values())
    md = (ROOT / O / 'sto_score.md').read_text()
    assert f"sto_score.json sha256 {PINS[f'{O}/sto_score.json']}" in md and f"nll_rank.json sha256 {PINS[f'{O}/nll_rank.json']}" in md and lsha in md
    ref = S['reference']
    assert ref['A'] == A and ref['AR1'] == AR1 and ref['seeds'] == SEEDS
    assert ref['lock_sha256'] == ref['binding']['lock_sha256'] == REF_LOCK == sha('studies/drive_structure/OUT/LOCK.json')
    assert ref['binding']['score_sha256'] == REF_SCORE == sha('studies/drive_structure/OUT/score.json')
    assert {k: (v['name'], v['order']) for k, v in S['orders'].items()} == {k: (o[1:], od) for k, (o, od) in ORD.items()}
    # every prediction of this study is in the lock, and its done record carries the locked hash
    note = json.loads(L['note'])
    npz = {k: h for k, h in L['predictions'].items() if k.endswith('.npz')}
    assert len(npz) == 18
    for m in ORD:
        for s in SEEDS:
            assert L['predictions'][f'pred/models/{m}_s{s}/net.pt'] == note['net_sha256'][f'{m}_s{s}']
            for P in PS:
                k = f'{m}_s{s}_P{P}_L128'
                dn = rd(f'{O}/done/{k}.json')
                assert dn['sha256'] == npz[f'pred/{k}.npz'] and dn['chains'] == 1320 and dn['net_sha256'] == note['net_sha256'][f'{m}_s{s}']
    # all nine models (six reordered + three A) in the NLL file and the selection records
    models = [f'{m}_s{s}' for m in list(ORD) + [A] for s in SEEDS]
    assert sorted(N['models']) == sorted(models) and set(models) <= set(S['selection'])
    for m in ORD:
        for s in SEEDS:
            assert N['models'][f'{m}_s{s}']['net_sha256'] == note['net_sha256'][f'{m}_s{s}']
    for k in models:
        e = N['models'][k]
        assert abs(sum(e['rank']) - e['total']) < 1e-9 and abs(e['total_minus_selection_val_nll']) < 1e-6
        assert e['order'] == (ORD[e['key']][1] if e['key'] in ORD else [0, 1, 2, 3])
        assert abs(e['selection_val_nll'] - S['selection'][k]['val_nll']) < 1e-12

    V = {}

    def put(k, v, fmt, src):
        k = f'sto.{k}'
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=f'{O}/{src}')

    put('nseed', len(SEEDS), 'w', 'sto_score.json reference.seeds (model seeds 1-3)')
    put('nmodels', len(ORD) * len(SEEDS), 'd', 'LOCK.json note.net_sha256 (models trained with the two other orders)')
    # order types: orbits of the 24 stage orders under the 8-element group generated by translations by one coarse site
    # and transposition, acting on the colour classes 1-4 = sites (0,0), (0,1), (1,0), (1,1) of the 2x2 cell
    pos = {1: (0, 0), 2: (0, 1), 3: (1, 0), 4: (1, 1)}; lab = {v: k for k, v in pos.items()}
    grp = [lambda p, a=a, b=b, t=t: ((p[1] + a) % 2, (p[0] + b) % 2) if t else ((p[0] + a) % 2, (p[1] + b) % 2)
           for a in (0, 1) for b in (0, 1) for t in (False, True)]
    orders = list(itertools.permutations((1, 2, 3, 4)))
    orbit = lambda o: frozenset(tuple(lab[g(pos[c])] for c in o) for g in grp)
    orbs = {orbit(o) for o in orders}
    assert len(orders) == 24 and len(orbs) == 3 and all(len(x) == 8 for x in orbs)
    reps = [(1, 2, 3, 4), (1, 2, 4, 3), (1, 4, 2, 3)]
    assert len({orbit(o) for o in reps}) == 3                    # one representative of each type
    step = lambda o: ['axis' if sum(abs(x - y) for x, y in zip(pos[c], pos[d])) == 1 else 'diagonal' for c, d in zip(o, o[1:])]
    assert [step(o) for o in reps] == [['axis', 'diagonal', 'axis'], ['axis'] * 3, ['diagonal', 'axis', 'diagonal']]
    assert [tuple(c + 1 for c in ORD[m][1]) for m in ORD] == reps[1:]
    put('norders', len(orders), 'd', 'stage orders of four colour classes (4!)')
    put('norder', len(orbs), 'w', 'order types: orbits of the 24 orders under translations by one coarse site and transposition (computed)')
    put('chains', 1320, ',d', 'done records: chains per run')

    # --- units: eligibility counts ---
    nun = nst = 0
    for P in PS:
        b = S['P'][str(P)]
        assert b['truth']['stationarity']['passed']
        assert sorted(b['units']) == sorted(f'{m}_s{s}' for m in list(ORD) + [A, AR1] for s in SEEDS)
        for m in list(ORD) + [A, AR1]:
            el = b['eligibility'][m]
            assert el['n'] == 3 and el['n_eligible'] == NSTEADY.get((P, m), 3), (P, m)
            assert el['n_eligible'] == sum(b['units'][f'{m}_s{s}']['eligible'] for s in SEEDS)
        for m in ORD:
            for s in SEEDS:
                nun += 1; nst += b['units'][f'{m}_s{s}']['eligible']
    put('nunits', nun, 'd', 'sto_score.json P.*.units of the reordered models (6 models x 3 periods)')
    put('nsteady', nst, 'd', 'of these, units with periodic stationarity of model and reference (steady-state comparisons)')
    put('nfinite', nun - nst, 'w', 'finite-window units of the reordered models (nunits - nsteady)')
    assert nun - nst == 2

    # --- contrasts X(order) - X(A), all units, seed-level t ---
    cabs = []
    for P in PS:
        b = S['P'][str(P)]
        for m, (o, _) in ORD.items():
            c = b['contrasts'][f'{m}_minus_A']
            for x, met in MET.items():
                mm = c[met]['mean']; au = c[met]['all_units']; ss = c[met]['steady_state']
                assert mm['seeds'] == au['seeds'] == SEEDS and mm['n_seeds'] == 3 and mm['seed_t']['df'] == 2
                assert mm['seed_t'] == au['seed_t']
                # recompute: per-seed contrast = unit(X) - unit(A); seed-level t over the three seeds
                per = [b['units'][f'{m}_s{s}'][met]['point'] - b['units'][f'{A}_s{s}'][met]['point'] for s in SEEDS]
                assert all(abs(per[i] - c[met]['per_seed'][str(s)]['point']) < 1e-12 for i, s in enumerate(SEEDS))
                t = tci(per)
                assert np.allclose(t, [mm['seed_t']['point'], *mm['seed_t']['ci95']], atol=1e-12)
                assert t[1] < 0 < t[2], (P, m, x)        # text: every seed-level interval includes zero
                n = ss['n_seeds']
                assert n == NSTEADY.get((P, m), 3) and (mm['class'] == 'steady_state') == (n == 3)
                k = f'p{P}.{o}.{x}'
                src = f'sto_score.json P.{P}.contrasts.{m}_minus_A.{met}.mean.seed_t (all units, df 2)'
                put(k, t[0], 'z+.3f', src); put(f'{k}.lo', t[1], 'z+.3f', src + ' ci95 lo'); put(f'{k}.hi', t[2], 'z+.3f', src + ' ci95 hi')
                put(f'{k}.n', n, 'd', f'sto_score.json P.{P}.contrasts.{m}_minus_A.{met}.steady_state.n_seeds')
                if n < 3:
                    put(f'{k}.ss', ss['boot']['point'], 'z+.3f', f'sto_score.json P.{P}.contrasts.{m}_minus_A.{met}.steady_state (seeds {ss["seeds"]}, no interval)')
                cabs.append(abs(t[0]))
    put('c.absmax', max(cabs), '.3f', 'max |seed-mean contrast| over periods, orders and the two metrics')

    # --- gap ratio (X - A) / (AR1 - A) in E_m2_phase, all units ---
    los, his = [], []
    for P in PS:
        for m, (o, _) in ORD.items():
            g = S['P'][str(P)]['gap_ratio'][m]['E_m2_phase']; sl = g['seed_level']
            assert g['seeds_num'] == g['seeds_den'] == SEEDS and g['seed_interval_status'] == 'evaluated' and g['gap_resolved']
            assert sl['bounded'] and sl['df'] == 2 and sl['n_seeds'] == 3 and sl['ci95'][0] < 0 < sl['ci95'][1]
            assert sl['denominator_ci95'][0] > 1           # AR1-RF5 far from A: the ratio is resolved
            # text: covariance projected onto the PSD matrices at P = 200 and 400 (one small negative eigenvalue), not at 1600
            assert sl['psd_projection']['clipped'] == (P != 1600) and sl['psd_projection']['n_negative'] == (P != 1600)
            k = f'p{P}.{o}.g'
            src = f'sto_score.json P.{P}.gap_ratio.{m}.E_m2_phase'
            put(k, g['point'], 'z+.2f', src + '.point'); put(f'{k}.lo', sl['ci95'][0], 'z+.2f', src + '.seed_level.ci95 lo (bounded Fieller, df 2)')
            put(f'{k}.hi', sl['ci95'][1], 'z+.2f', src + '.seed_level.ci95 hi')
            los.append(sl['ci95'][0]); his.append(sl['ci95'][1])
    put('g.lo.min', min(los), 'z+.2f', 'smallest lower end of the gap-ratio intervals (E_m2_phase) over P and order')
    put('g.hi.max', max(his), 'z+.2f', 'largest upper end of the gap-ratio intervals (E_m2_phase) over P and order')

    # --- held-out NLL by stage rank ---
    nA = np.array([N['models'][f'{A}_s{s}']['rank'] for s in SEEDS])
    put('nll.A.total', nA.sum(1).mean(), '.4f', f'nll_rank.json models.{A}_s1-3 total, seed mean')
    for r in range(4):
        put(f'nll.A.rank{r + 1}', nA[:, r].mean(), '.4f', f'nll_rank.json models.{A}_s1-3 rank[{r}], seed mean')
    for m, (o, _) in ORD.items():
        c = N['contrasts'][f'{m}_minus_A']
        assert c['seeds'] == SEEDS
        X = np.array([N['models'][f'{m}_s{s}']['rank'] for s in SEEDS])
        tt = tci(X.sum(1) - nA.sum(1))
        assert np.allclose(tt, [c['total']['mean'], *c['total']['ci95']], atol=1e-12) and tt[1] < 0 < tt[2]
        src = f'nll_rank.json contrasts.{m}_minus_A'
        put(f'nll.{o}.total', tt[0], 'z+.4f', src + '.total (seed mean)'); put(f'nll.{o}.total.lo', tt[1], 'z+.4f', src + '.total ci95 lo (t, df 2)')
        put(f'nll.{o}.total.hi', tt[2], 'z+.4f', src + '.total ci95 hi')
        rk = []
        for r in range(4):
            tr = tci(X[:, r] - nA[:, r])
            assert np.allclose(tr, [c['rank'][r]['mean'], *c['rank'][r]['ci95']], atol=1e-12)
            put(f'nll.{o}.rank{r + 1}', tr[0], 'z+.4f', f'{src}.rank[{r}] (seed mean)')
            put(f'nll.{o}.rank{r + 1}.lo', tr[1], 'z+.4f', f'{src}.rank[{r}] ci95 lo'); put(f'nll.{o}.rank{r + 1}.hi', tr[2], 'z+.4f', f'{src}.rank[{r}] ci95 hi')
            rk.append(tr)
        if o == 'o1243':
            assert all(x[1] < 0 < x[2] for x in rk)
            put('nll.o1243.rank.absmax', max(abs(x[0]) for x in rk), 'z.5f', f'{src}: max |rank-term contrast|')
        else:
            # text: order 1423 moves NLL from the third to the second stage; first and fourth unchanged
            assert rk[1][1] > 0 and rk[2][2] < 0 and rk[0][1] < 0 < rk[0][2] and rk[3][1] < 0 < rk[3][2]
            assert abs(rk[1][0] + rk[2][0]) < 0.05 * rk[1][0]
    return V
