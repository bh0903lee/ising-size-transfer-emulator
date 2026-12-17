"""N13 drive_structure (contract-matched structure comparison under periodic driving), contracts 0, 1 and 2:
numbers for the structural-effects section of the manuscript (section sec:mechanism) and the supplementary table.

Reads only frozen outputs (nothing is written):
  studies/drive_structure/OUT/score.json      contract 0 (frozen dstr.py score; PLAN.md r2c)
  studies/drive_structure/OUT_c1/score.json   contract 1 (same scorer)
  studies/drive_structure/OUT_c2/score.json   contract 2 (same scorer)

Binding: score.binding.lock_sha256 == sha256(OUT*/LOCK.json); scorer_sha256 == sha256(dstr.py); plan_sha256 ==
sha256(PLAN.md); lock ok (no changed or unlocked predictions, no reference file generated before the lock); truth manifest
ok and bound to the lock; no failed keys; OUT*/DONE present, OUT*/fail empty, STATUS.json stage done with no failed job. score.json, LOCK.json
and DONE of every contract are pinned to the sha256 read when this source was written.

Design (PLAN.md r2c): AR4-RF5 (H1) and the structures AR1-RF{3,5,7,9}, AR4-RF{3,7,9}, AR4-RF5-H2, AR4-RF9-H2 trained on the
contract data of one NN contract (L = 16, 24 equilibrium + quench frames), model seeds 1-6, checkpoint chosen by the frozen
rollout-validation criterion on the contract validation chains (L = 16, 24). Periodic drive T(t) = 2.27 + 0.25 sin(2 pi t/P),
P = 200, 400, 1600, L = 128, 1320 chains, reference generated after the predictions were hashed.
In contract 0 the AR4-RF5 cell of the structure comparison is the six-seed retrained AR4-RF5 ('AR4-RF5-retrain'); in
contracts 1 and 2 it is 'AR4-RF5'. Contracts 1 and 2 train only the AR4 structures with RF >= 5.

Keys (c = c0, c1, c2):
  n13.<c>.val.<s>.{mean,sd,n}    small-system rollout-validation score (the checkpoint-selection criterion; L = 16, 24),
                                 seed mean and SD, s in {rf5, rf7, rf9, rf5h2, rf9h2} (+ ar1rf3..ar1rf9, ar4rf3 for c0)
  n13.<c>.val.floor.{mean,sd}    noise floor of that criterion (contract only)
  n13.<c>.val.ar4.{min,max}      range of the seed-mean criterion over the AR4 structures with RF >= 5 (H1 and H2)
  n13.c0.val.ar1.{min,max}       range of the seed-mean criterion over the four AR1 structures
  n13.<c>.d.<s>.p<P>.<X>{,.lo,.hi,.n}
                                 X(s) - X(AR4-RF5), seed mean over the common steady-state seeds with the seed-level 95% t
                                 interval (negative: s is closer to the reference); X = r (|r|) or E (E_m2_phase)
  n13.c0.m2r.<g>.{min,max}       window-mean m^2 ratio (model / reference) over all steady-state units of group g at the
                                 three periods: g = ar1 (AR1, all RF), ar4rf3, ar4ge5 (AR4, RF >= 5, H1 and H2)
  n13.<c>.ar4ge5.absr.max        largest |r| over all steady-state AR4 RF >= 5 units at the three periods
  n13.c0.ar1.r.min.p200p400, n13.c0.ar4rf3.r.min.p200p400   smallest r of the group at P = 200 and 400
  n13.<c>.nsteady.<s>.p<P>       steady-state seeds of structure s at period P (of six)
Counts across the three contracts (contracts are the independent units; intervals stay within a contract):
  n13.nc                         number of contracts (3)
  n13.c12.ar4ge5.absr.max        largest |r| over the steady-state AR4 RF >= 5 units of contracts 1 and 2
  n13.h2.p400p1600.nbelow        contracts in which the H2 - H1 interval (AR4-RF5-H2 minus AR4-RF5) lies below zero in
                                 both |r| and E_m2_phase at both P = 400 and 1600 (asserted: all contracts)
  n13.h2.p200.r.nbelow           contracts in which that interval lies below zero in |r| at P = 200
  n13.h2.p200.r.ninc             contracts in which it includes zero there
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
E = 'studies/drive_structure'
PIN = {'OUT': 'b9c4e6f744e9bd556ba5a6fc904b50266b2dcc90d40cf0b38fcc0ff08cd0f3d2',
       'OUT_c1': '311ffec0fff67a71ed97d31b9ab3702cccf4d791872bf6186ffa490f17895e42',
       'OUT_c2': 'def2f3619c5b4ba5c4d26daaf2b00e03a9c966bde00781923263716ec9792032'}
PIN_LOCK = {'OUT': 'd6a7d9ce8961ca4d96108fe307d7a260fffcb4845d57365f914a9473719bf3ab',
            'OUT_c1': '25229c26bd95bb5ab2387e8f50e8cdd4d7f6a21c09cde5542a2764477fa55a0e',
            'OUT_c2': '9b4d3be90bbca9a8eb9821be4de5a05c66ce792abe3eeb0073f4bce0096ca1b8'}
PIN_DONE = {'OUT': '3b6028d6dcfd6298751c0a18dd60659cb0a501092629536b7caf5bd47dcbca94',
            'OUT_c1': '20e8bbc3505ec24002c4aa50557369cdf73b71d039487e5d6320c6dbaae4ddf8',
            'OUT_c2': '332e734773da5671fa8b88eb828ddff1cead2364bf2d57edb13be286cedbf8d5'}
TAG = {'OUT': 'c0', 'OUT_c1': 'c1', 'OUT_c2': 'c2'}
PS = ('200', '400', '1600')
XS = {'r': 'abs_r', 'E': 'E_m2_phase'}
SN = {'AR4-RF5': 'rf5', 'AR4-RF7': 'rf7', 'AR4-RF9': 'rf9', 'AR4-RF5-H2': 'rf5h2', 'AR4-RF9-H2': 'rf9h2',
      'AR1-RF3': 'ar1rf3', 'AR1-RF5': 'ar1rf5', 'AR1-RF7': 'ar1rf7', 'AR1-RF9': 'ar1rf9', 'AR4-RF3': 'ar4rf3'}
GE5 = ('AR4-RF5', 'AR4-RF7', 'AR4-RF9', 'AR4-RF5-H2', 'AR4-RF9-H2')


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def values():
    V = {}

    def put(k, v, fmt, src):
        k = f'n13.{k}'
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    h2 = {}            # per contract: H2 - H1 intervals (|r|, E) for the cross-contract counts
    for out, tag in TAG.items():
        sp = f'{E}/{out}/score.json'
        assert sha(sp) == PIN[out], f'{sp} changed since n13_structure.py was written'
        assert sha(f'{E}/{out}/LOCK.json') == PIN_LOCK[out] and sha(f'{E}/{out}/DONE') == PIN_DONE[out], out
        assert not any((ROOT / E / out / 'fail').iterdir()) and not (ROOT / E / out / 'FAILED').exists(), out
        st = json.loads((ROOT / E / out / 'STATUS.json').read_text())
        assert st['stage'] == 'done' and st['jobs_done'] == st['jobs_total'] and not any(j['failed'] for j in st['jobs'].values()), out
        d = json.loads((ROOT / sp).read_text())
        b = d['binding']
        assert b['lock_sha256'] == d['lock']['lock_sha256'] == sha(f'{E}/{out}/LOCK.json')
        assert b['scorer_sha256'] == sha(f'{E}/dstr.py') and b['plan_sha256'] == sha(f'{E}/PLAN.md')
        lk = d['lock']
        assert lk['ok'] and not lk['changed_predictions'] and not lk['unlocked_predictions'] and not lk['truth_not_after_lock']
        assert d['truth_manifest']['ok'] and d['truth_manifest']['lock_match'] and not d['failed_keys']['keys']
        assert d['plan'] == 'studies/drive_structure/PLAN.md r2c' and list(d['P']) == list(PS)
        rule = d['selection_rule']
        cell = rule['cell']
        assert cell == {'c0': 'AR4-RF5-retrain', 'c1': 'AR4-RF5', 'c2': 'AR4-RF5'}[tag]
        if tag != 'c0':
            sg = d['stage']
            assert sg['contract'] == int(tag[1]) and sg['from_score_sha256'] == PIN['OUT'] and sg['stage1_lock_sha256'] == PIN_LOCK['OUT']
        assert rule['class'] == 'steady_state' and rule['eligible_periods'] == list(PS) and not rule['left_out']
        src = f'{sp} selection_rule (criterion selection, steady state)'
        by = rule['by']['selection']
        # small-system rollout-validation criterion
        for s, e in by['structures'].items():
            put(f'{tag}.val.{SN[s]}.mean', e['mean'], '.4f', src)
            put(f'{tag}.val.{SN[s]}.sd', e['sd'], '.4f', src)
            put(f'{tag}.val.{SN[s]}.n', e['n'], 'd', src)
        assert set(GE5) <= set(by['structures'])
        ge = [by['structures'][s]['mean'] for s in GE5]
        put(f'{tag}.val.ar4.min', min(ge), '.4f', src); put(f'{tag}.val.ar4.max', max(ge), '.4f', src)
        fs = d['selection_summary'][cell]
        assert fs['criterion_sizes'] == [16, 24]
        put(f'{tag}.val.floor.mean', fs['floor_mean'], '.4f', f'{sp} selection_summary[{cell}]')
        put(f'{tag}.val.floor.sd', fs['floor_sd'], '.4f', f'{sp} selection_summary[{cell}]')
        # the ordering statement of the text: every AR4 RF >= 5 structure lies within 0.003 of the others, AR1 / AR4-RF3 far above
        assert max(ge) - min(ge) < 0.003
        if tag == 'c0':
            assert min(by['structures'][s]['mean'] for s in SN if s.startswith('AR1') or s == 'AR4-RF3') > 10 * max(ge)
            a1 = [by['structures'][s]['mean'] for s in SN if s.startswith('AR1')]
            put('c0.val.ar1.min', min(a1), '.2f', src); put('c0.val.ar1.max', max(a1), '.2f', src)
        # driven contrasts X(other) - X(AR4-RF5) on the common steady-state seeds (step 1 stores X(S) - X(other))
        oth = by['step1']['others']
        for s, cmp_ in oth.items():
            for P in PS:
                for x, m in XS.items():
                    c = cmp_[f'P{P}|{m}']
                    lo, hi = c['ci95']
                    k = f'{tag}.d.{SN[s]}.p{P}.{x}'
                    put(k, -c['mean'], '+.3f', f'{src} step1 {s} P{P}|{m}, sign reversed')
                    put(k + '.lo', -hi, '+.3f', f'{src} step1 {s} P{P}|{m}, sign reversed')
                    put(k + '.hi', -lo, '+.3f', f'{src} step1 {s} P{P}|{m}, sign reversed')
                    put(k + '.n', c['n'], 'd', f'{src} step1 {s} P{P}|{m}')
        # text statements (asserted): H2 is closer than H1 on |r| and E_m2_phase at P = 400 and 1600, interval below zero
        # (step 1 stores X(AR4-RF5) - X(other): positive lower end = interval of X(other) - X(AR4-RF5) below zero);
        # the same for AR4-RF9-H2 in |r| ("contrasts with AR4-RF5 of the same size")
        for P in ('400', '1600'):
            for m in XS.values():
                c = oth['AR4-RF5-H2'][f'P{P}|{m}']
                assert c['mean'] > 0 and c['ci95'][0] > 0 and c['n'] >= 5, (tag, P, m)
            assert oth['AR4-RF9-H2'][f'P{P}|abs_r']['ci95'][0] > 0, (tag, P, 'rf9h2')
        h2[tag] = {(P, x): oth['AR4-RF5-H2'][f'P{P}|{m}']['ci95'] for P in PS for x, m in XS.items()}
        # stationarity per structure and period
        for P in PS:
            u = d['P'][P]['units']
            assert d['P'][P]['truth']['stationarity']['passed'] and d['stationarity_summary'][P]['truth'] is True
            for s in GE5:
                key = cell if s == 'AR4-RF5' else s
                n = sum(1 for v in u.values() if v['key'] == key and v['class'] == 'steady_state')
                put(f'{tag}.nsteady.{SN[s]}.p{P}', n, 'd', f'{sp} P[{P}].units class')
        # groups over all steady-state units at the three periods
        grp = {}
        for P in PS:
            for v in d['P'][P]['units'].values():
                if v['class'] != 'steady_state':
                    continue
                s = v['key']
                g = 'ar1' if s.startswith('AR1') else 'ar4rf3' if s == 'AR4-RF3' else 'ar4ge5' if (s in GE5 and s != 'AR4-RF5') or s == cell else None   # plotted rows only: the original three-seed AR4-RF5 units are not in the group
                if g is None:
                    continue
                grp.setdefault(g, []).append((P, v['r']['point'], v['m2_ratio']['point']))
        assert set(grp) == ({'ar1', 'ar4rf3', 'ar4ge5'} if tag == 'c0' else {'ar4ge5'})
        if tag == 'c0':
            # supplement (reduction pass 2026-12-15): denominator of the AR4, RF >= 5 window-mean m^2 range
            nall = sum(1 for P in PS for v in d['P'][P]['units'].values() if (v['key'] in GE5 and v['key'] != 'AR4-RF5') or v['key'] == cell)
            put('c0.m2r.ar4ge5.n', len(grp['ar4ge5']), 'd', f'{sp} P[*].units: steady-state units of group ar4ge5 (AR4, RF >= 5, H1 and H2; three periods)')
            put('c0.m2r.ar4ge5.nall', nall, 'd', f'{sp} P[*].units: all units of group ar4ge5')
        for g, L in grp.items():
            if tag == 'c0':
                put(f'c0.m2r.{g}.min', min(x[2] for x in L), '.2f', f'{sp} P[*].units m2_ratio, steady state, group {g}')
                put(f'c0.m2r.{g}.max', max(x[2] for x in L), '.2f', f'{sp} P[*].units m2_ratio, steady state, group {g}')
            if g == 'ar4ge5':
                put(f'{tag}.ar4ge5.absr.max', max(abs(x[1]) for x in L), '.3f', f'{sp} P[*].units r, steady state, AR4 RF>=5')
            else:
                rr = [x[1] for x in L if x[0] in ('200', '400')]
                put(f'c0.{g}.r.min.p200p400', min(rr), '+.2f', f'{sp} P[200,400].units r, steady state, group {g}')
        if tag == 'c0':
            # text: AR1 and AR4-RF3 window-mean m^2 more than twice the reference at every period; AR4 RF >= 5 within 20 %
            assert min(x[2] for x in grp['ar1'] + grp['ar4rf3']) > 2
            assert all(0.8 < x[2] < 1.2 for x in grp['ar4ge5'])   # main text m5: 'tracks the reference in the steady-state comparisons'
            assert min(x[1] for x in grp['ar1'] + grp['ar4rf3'] if x[0] in ('200', '400')) > 0.5
        if tag == 'c0':
            c0_extra(d, sp, put, V)
    # ---- counts across the three contracts (independent units; intervals stay within a contract)
    src = f'{E}/OUT, OUT_c1, OUT_c2 score.json selection_rule.by.selection.step1.others[AR4-RF5-H2]'
    put('nc', len(TAG), 'w', f'{E}/OUT, OUT_c1, OUT_c2 (contracts 0, 1, 2)')
    put('c12.ar4ge5.absr.max', max(V['n13.c1.ar4ge5.absr.max']['v'], V['n13.c2.ar4ge5.absr.max']['v']), '.3f',
        'max of n13.c1/c2.ar4ge5.absr.max')
    nb = sum(all(h2[t][P, x][0] > 0 for P in ('400', '1600') for x in XS) for t in h2)
    assert nb == len(TAG)                            # text: below zero at 400 and 1600 on all contracts
    put('h2.p400p1600.nbelow', nb, 'w', src + ': |r| and E at P = 400, 1600, interval below zero')
    b200 = [t for t in h2 if h2[t]['200', 'r'][0] > 0]
    i200 = [t for t in h2 if h2[t]['200', 'r'][0] <= 0 <= h2[t]['200', 'r'][1]]
    assert b200 == ['c1', 'c2'] and i200 == ['c0']   # text: below zero on contracts 1 and 2, includes zero on contract 0
    put('h2.p200.r.nbelow', len(b200), 'w', src + ': |r| at P = 200, interval below zero')
    put('h2.p200.r.ninc', len(i200), 'w', src + ': |r| at P = 200, interval includes zero')
    return V


def seed_t(c, m):
    """Seed mean and seed-level 95% t interval of contrast c (score.json P.<P>.contrasts.<name>) in metric m over the model
    seeds flagged eligible, i.e. whose units are steady-state comparisons for every structure of the contrast (the
    convention of the structure contrasts in the text; the scorer's own 'mean' block also uses finite-window seeds)."""
    x = [v['point'] for v in c[m]['per_seed'].values() if v['eligible']]
    n = len(x); mu = float(np.mean(x))
    if n < 2:
        return mu, float('nan'), float('nan'), n
    h = stats.t.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n)
    return mu, mu - h, mu + h, n


def c0_extra(d, sp, put, V):
    """Contract 0 only (added 2026-12-05 for the manuscript): retrained-vs-original reproducibility, the training-size (E10)
    and quench-data (E6) ablations with the L <= 16 small-system extrapolations, the matched-depth / matched-parameter
    receptive-field contrasts and the interaction contrast Delta_int (PLAN.md r2c sections 3.5-3.7, 3.9, 4).
    Keys (P in 200, 400, 1600; X = r (|r|) or E (E_m2_phase); intervals: seed-level 95% t over the eligible seeds):
      n13.c0.rr.p<P>.<X>{,.lo,.hi,.n}       retrained AR4-RF5 minus the original checkpoints (seeds 1-3)
      n13.c0.rr.<X>.absmax                  largest |seed mean| of rr over the three periods
      n13.c0.{ret,e10,e6}.p<P>.{absr,E}.{min,max}   range over model seeds 1-3 of the retrained L <= 24 model, the L = 16-only
                                            model (E10) and the model without quench data (E6); units all steady state
      n13.c0.{e10,e6}.{absr,E}.{min,max}    the same ranges over the three periods
      n13.c0.{e10,e6}.d.p<P>.<X>{,.lo,.hi,.n}   E10 (E6) minus retrained L <= 24 model
      n13.c0.lle16.p<P>.<b>.{r,E}           small-system extrapolations fitted to the drive runs at L = 8, 16 (b = fss, sa, two, cross)
      n13.c0.lle16.E.{min,max}              range of their phase-curve error over the four forms and three periods
      n13.c0.lle16.np, .np.steady           paired contrasts per metric with the E10 seeds (4 forms x 3 seeds x 3 periods), steady-state
      n13.c0.lle16.E.emu                    steady-state E contrasts with interval above zero (favour the E10 model)
      n13.c0.lle16.r.emu                    steady-state |r| contrasts with interval above zero
      n13.c0.lle16.r.fssbetter, .r.fssunres time-resolved FSS at P = 1600: |r| contrasts favouring FSS / unresolved
      n13.c0.m.<fam>.<c>.p<P>.r{,.lo,.hi,.n} receptive-field contrast c (rf5v3, rf7v5, rf9v5) of |r| within family fam:
                                            std (AR4 standard structures), d4 (four hidden layers, width 64), d4p (four hidden
                                            layers, parameter count matched to AR4-RF9)
      n13.c0.val.{d4rf3,d4prf3,d4rf5,d4prf5}.{mean,sd}   rollout-validation score of the matched structures
      n13.c0.dint.p<P>.<X>{,.lo,.hi,.n}     interaction contrast Delta_int (score.json primary_family, steady-state seeds)
    """
    P_ = d['P']
    src0 = f'{sp} P[*].contrasts'
    E_ = {'r': 'abs_r', 'E': 'E_m2_phase'}
    # ---- retrained minus original checkpoints (seeds 1-3); text: every seed-level interval includes zero
    am = {'r': 0.0, 'E': 0.0}
    for P in PS:
        for x, m in E_.items():
            mu, lo, hi, n = seed_t(P_[P]['contrasts']['retrain_minus_reused'], m)
            assert lo < 0 < hi and n >= 2, (P, m, lo, hi, n)
            k = f'c0.rr.p{P}.{x}'
            s = f'{src0}.retrain_minus_reused.{m}.per_seed (eligible seeds), seed-level 95% t'
            put(k, mu, '+.3f', s); put(k + '.lo', lo, '+.3f', s); put(k + '.hi', hi, '+.3f', s); put(k + '.n', n, 'd', s)
            am[x] = max(am[x], abs(mu))
    put('c0.rr.r.absmax', am['r'], '.3f', f'{src0}.retrain_minus_reused.abs_r: largest |seed mean| over the three periods')
    put('c0.rr.E.absmax', am['E'], '.3f', f'{src0}.retrain_minus_reused.E_m2_phase: same')
    # ---- E10 / E6 unit ranges (seeds 1-3, all steady state) and contrasts with the retrained L <= 24 model
    ARM = {'ret': 'AR4-RF5-retrain', 'e10': 'AR4-RF5-Ltr16', 'e6': 'AR4-RF5-noq'}
    rng = {}
    for P in PS:
        u = P_[P]['units']
        for a, key in ARM.items():
            us = [u[f'{key}_s{s}'] for s in (1, 2, 3)]
            assert all(v['key'] == key and v['class'] == 'steady_state' for v in us), (P, a)
            for q, m in (('absr', 'abs_r'), ('E', 'E_m2_phase')):
                xs = [v[m]['point'] for v in us]
                s = f'{sp} P[{P}].units {key}_s1..3 {m}'
                put(f'c0.{a}.p{P}.{q}.min', min(xs), '.3f', s + ', min'); put(f'c0.{a}.p{P}.{q}.max', max(xs), '.3f', s + ', max')
                rng.setdefault((a, q), []).extend(xs)
    for a in ('e10', 'e6'):
        for q in ('absr', 'E'):
            s = f'{sp} P[200,400,1600].units {ARM[a]}_s1..3'
            put(f'c0.{a}.{q}.min', min(rng[a, q]), '.3f', s + ', min'); put(f'c0.{a}.{q}.max', max(rng[a, q]), '.3f', s + ', max')
    for a, cn in (('e10', 'E10_Ltr16_minus_retrain'), ('e6', 'E6_noq_minus_retrain')):
        for P in PS:
            c = P_[P]['contrasts'][cn]
            for x, m in E_.items():
                mu, lo, hi, n = seed_t(c, m)
                st = c[m]['mean']
                # all units steady state: the eligible-seed mean equals the scorer's seed_t block
                assert st['class'] == 'steady_state' and n == 3 and abs(mu - st['seed_t']['point']) < 1e-12 and abs(lo - st['seed_t']['ci95'][0]) < 1e-9
                assert lo < 0 < hi, (a, P, m)          # text: every interval includes zero
                k = f'c0.{a}.d.p{P}.{x}'; s = f'{src0}.{cn}.{m}.mean.seed_t (df 2)'
                put(k, mu, 'z+.3f', s + '; z: no sign on a rounded zero'); put(k + '.lo', lo, '+.3f', s); put(k + '.hi', hi, '+.3f', s); put(k + '.n', n, 'd', s)
    # ---- small-system extrapolations with the same L <= 16 information (drive runs at L = 8, 16)
    BN = {'fss_t': 'fss', 'sa': 'sa', 'two': 'two', 'cross': 'cross'}
    Es, Es_st = [], []
    npair = npair_st = nE = nR = nfb = nfu = 0
    for P in PS:
        b = P_[P]['baselines']['Lle16']
        assert b['sizes'] == [8, 16] and b['sa_L'] == 16 and b['compare'] == ['AR4-RF5-Ltr16']
        for bk, bn in BN.items():
            e = b[bk]; s = f'{sp} P[{P}].baselines.Lle16.{bk}'
            put(f'c0.lle16.p{P}.{bn}.r', e['r']['point'], '+.3f', s + '.r'); put(f'c0.lle16.p{P}.{bn}.E', e['E_m2_phase']['point'], '.2f', s + '.E_m2_phase')
            Es.append(e['E_m2_phase']['point'])
            if e['stationarity_m']:
                Es_st.append(e['E_m2_phase']['point'])
            else:
                assert (P, bk) == ('1600', 'cross')   # text: the only extrapolation without periodic stationarity
            for sd in (1, 2, 3):
                pp = e['paired'][f'AR4-RF5-Ltr16_s{sd}']
                npair += 1
                if not e['stationarity_m']:
                    continue
                npair_st += 1
                nE += pp['dE_m2_phase']['label'] == 'baseline worse'
                lr = pp['d_abs_r']['label']
                nR += lr == 'baseline worse'
                if lr != 'baseline worse':
                    assert (P, bk) == ('1600', 'fss_t'), (P, bk, lr)
                    nfb += lr == 'baseline better'; nfu += lr.startswith('difference unresolved')
    assert min(Es) == min(Es_st) and max(Es) == max(Es_st)   # the range does not depend on the finite-window form
    s = f'{sp} P[*].baselines.Lle16.*.E_m2_phase (four forms, three periods)'
    put('c0.lle16.E.min', min(Es), '.2f', s + ', min'); put('c0.lle16.E.max', max(Es), '.2f', s + ', max')
    s = f'{sp} P[*].baselines.Lle16.*.paired.AR4-RF5-Ltr16_s*'
    put('c0.lle16.np', npair, 'd', s + ': paired contrasts per metric'); put('c0.lle16.np.steady', npair_st, 'd', s + ': steady-state (both curves periodic-stationary)')
    put('c0.lle16.E.emu', nE, 'd', s + '.dE_m2_phase: steady state, labelled baseline worse (interval above zero)')
    put('c0.lle16.r.emu', nR, 'd', s + '.d_abs_r: steady state, labelled baseline worse')
    put('c0.lle16.r.fssbetter', nfb, 'd', s + '.d_abs_r: fss_t at P = 1600, labelled baseline better')
    put('c0.lle16.r.fssunres', nfu, 'd', s + '.d_abs_r: fss_t at P = 1600, interval includes zero')
    assert nE == npair_st and nR + nfb + nfu == npair_st and nfb + nfu == 3
    # text: at P = 1600 time-resolved FSS (L <= 16) has a smaller |r| than every E10 seed but a much larger phase-curve error
    f16 = P_['1600']['baselines']['Lle16']['fss_t']
    assert abs(f16['r']['point']) < V['n13.c0.e10.p1600.absr.min']['v'] and f16['E_m2_phase']['point'] > 10 * V['n13.c0.e10.p1600.E.max']['v']
    # ---- receptive-field contrasts with depth / depth and parameter count matched (|r|, eligible seeds)
    FAM = {'std': ('AR4_RF5v3', 'AR4_RF7v5', 'AR4_RF9v5'), 'd4': ('M-D4_RF5v3', 'M-D4_RF7v5', 'M-D4_RF9v5'),
           'd4p': ('M-D4P_RF5v3', 'M-D4P_RF7v5', 'M-D4P_RF9v5')}
    for fam, cs in FAM.items():
        for cn, tg in zip(cs, ('rf5v3', 'rf7v5', 'rf9v5')):
            for P in PS:
                c = P_[P]['contrasts'][cn]
                assert c['seeds'] == [1, 2, 3, 4, 5, 6]
                mu, lo, hi, n = seed_t(c, 'abs_r')
                k = f'c0.m.{fam}.{tg}.p{P}.r'; s = f'{src0}.{cn}.abs_r.per_seed (eligible seeds), seed-level 95% t'
                put(k, mu, '+.3f', s); put(k + '.lo', lo, '+.3f', s); put(k + '.hi', hi, '+.3f', s); put(k + '.n', n, 'd', s)
                if tg == 'rf5v3':
                    assert hi < 0, (fam, P)            # text: RF 5 closer than RF 3 in every family and at every period
                if fam == 'std' and tg != 'rf5v3':     # same contrast as the step-1 keys n13.c0.d.rf7 / rf9 (common steady-state seeds)
                    ref = V[f"n13.c0.d.{tg[:3]}.p{P}.r"]['v']
                    assert abs(ref - mu) < 1e-9 and V[f"n13.c0.d.{tg[:3]}.p{P}.r.n"]['v'] == n, (tg, P, ref, mu)
    # text: beyond RF 5 the matched families give small contrasts: RF 9 farther than RF 5 at P = 400 and 1600 (both matched
    # families, interval above zero), RF 7 not distinguishable from RF 5 (every interval includes zero)
    for fam in ('d4', 'd4p'):
        assert all(V[f'n13.c0.m.{fam}.rf9v5.p{P}.r.lo']['v'] > 0 for P in ('400', '1600'))
        assert all(V[f'n13.c0.m.{fam}.rf7v5.p{P}.r.lo']['v'] < 0 < V[f'n13.c0.m.{fam}.rf7v5.p{P}.r.hi']['v'] for P in PS)
    ss = d['selection_summary']
    for nm, k in (('AR4-RF3-D4', 'd4rf3'), ('AR4-RF3-D4P', 'd4prf3'), ('AR4-RF5-D4', 'd4rf5'), ('AR4-RF5-D4P', 'd4prf5')):
        e = ss[nm]; assert e['n_seeds'] == 6 and e['criterion_sizes'] == [16, 24]
        put(f'c0.val.{k}.mean', e['score_mean'], '.4f', f'{sp} selection_summary[{nm}].score_mean')
        put(f'c0.val.{k}.sd', e['score_sd'], '.4f', f'{sp} selection_summary[{nm}].score_sd')
    # text: the matched RF 3 structures fit the small systems as poorly as AR4-RF3, the matched RF 5 ones as well as AR4-RF5
    assert min(ss['AR4-RF3-D4']['score_mean'], ss['AR4-RF3-D4P']['score_mean']) > 10 * max(ss['AR4-RF5-D4']['score_mean'], ss['AR4-RF5-D4P']['score_mean'])
    # ---- interaction contrast Delta_int (steady-state seeds; AR4-RF5 cell = retrained model)
    pf = d['primary_family']
    assert pf['family_size'] == 6 and not pf['missing']
    for P in PS:
        for x, m in E_.items():
            t = pf['tests'][f'D_int|P{P}|{m}']
            c = P_[P]['contrasts']['D_int']
            mu, lo, hi, n = seed_t(c, m)                # independent check of the stored test from the per-seed values
            assert abs(mu - t['point']) < 1e-9 and abs(lo - t['ci95'][0]) < 1e-9 and n == t['n_seeds'] == t['df'] + 1
            assert t['ci95'][1] < 0                     # text: all six intervals below zero
            k = f'c0.dint.p{P}.{x}'; s = f"{sp} primary_family.tests['D_int|P{P}|{m}'] (steady-state seeds, seed-level 95% t)"
            put(k, t['point'], '+.2f', s); put(k + '.lo', t['ci95'][0], '+.2f', s); put(k + '.hi', t['ci95'][1], '+.2f', s); put(k + '.n', t['n_seeds'], 'd', s)


if __name__ == '__main__':
    for k, e in values().items():
        print(k, format(e['v'], e['fmt']) if e['fmt'] not in ('d', 'w') else e['v'])
