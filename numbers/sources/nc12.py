"""nc12 backbone_nn_c12: the MPNN (alternative learned backbone of N3, same frozen configuration) trained on NN data sets 1
and 2 (three model seeds each) and scored on the ten temperature protocols against the emulator and the classical
extrapolations of the same data set (main text sec:drive-backbones, fig:protocol, fig:backbones; supplementary
sec:backbones, tab:protocoldata, tab:units, tab:h2h footnote b; result doc docs/139; independent verification
studies/backbone_nn_c12/review/VERIFY_RESULT_20261211.md: agrees).

Reads only frozen outputs (nothing is written), pinned by sha256:
  studies/backbone_nn_c12/SUMMARY.json                   nc_summary.py (MODE=final): rows (60 = 2 data sets x 3 seeds x
                                                             10 protocols), seed_stats, per_protocol counts
  studies/backbone_nn_c12/OUT_nc{1,2}/i9/score_i9.json   frozen mlb score (r, periodic-stationarity verdicts, E_m2)
  studies/backbone_nn_c12/OUT_nc{1,2}/i9/nc_post.json    post-processing (paired contrasts on every protocol, phase metrics)
  studies/protocol/REP_OUT_s{1,2}/score.json             emulator scores of the same data sets (cs.tp.nn{1,2}.*; read to
                                                             check that the rescored emulator E_m2 is the same)
  studies/ml_baselines/MAIN_OUT/i9/score_i9.json         NN data set 0 (N3): MPNN versus time-resolved FSS (count only)
Signs (as in n3_ml and g1_backbones): D_E = E_m2(MPNN) - E_m2(emulator, same data set and model seed); D_r = |r_MPNN| -
|r_emu| (positive favours the emulator). Intervals: paired bootstrap, point +- 1.96 SD (nc_post / frozen score primaries).
Seed means of |r| use the steady-state units of each method separately (not a paired set; the paired comparison is D_r).
Counts of intervals off zero can move by one under a different bootstrap draw (verification section 3); they are
reported as computed.
Keys: nc12.<k>.<p>.mpnn.{min,max} (E_m2 range over model seeds, tab:protocoldata), nc12.<k>.r<P>.s<j> (signed r of a
steady-state unit), nc12.<k>.r200.d.s<j>[.lo,.hi] (D_r), counts below; k in d1, d2; p as in claim_scope (r400 ...).
"""
import hashlib
import json
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
B = 'studies/backbone_nn_c12'
SUM = f'{B}/SUMMARY.json'
SHA = {SUM: 'e04b30ece4845d79b6c3dd6bd19478907ef62c7c87d850b4aea273174632a52b',
       f'{B}/OUT_nc1/i9/score_i9.json': '2df0d98de4f85a6126cd2597cb0d7a9c837673f1e795ef0aa462a54592c7ec7c',
       f'{B}/OUT_nc2/i9/score_i9.json': 'be58c72bd64ba59d66d54e886dbf49a3c7a991ffe16adc499c46f42736de3b21',
       f'{B}/OUT_nc1/i9/nc_post.json': '96989396183233d4ffb3e232c7bbd13fab8d0f9a30fd1fe60b1be867031a2424',
       f'{B}/OUT_nc2/i9/nc_post.json': '1ede197807f503bbc2235d9dbe64b2d0c2ce79462fab3c06b557b9b10782860d'}   # pinned 2026-12-11
SEEDS = (1, 2, 3)
EMU = {1: 'emu', 2: 'emu_s2', 3: 'emu_s3'}
PROT = [('kz_lin_r400_L128', 'r400'), ('kz_lin_r1000_L128', 'r1000'), ('kz_lin_r2500_L128', 'r2500'), ('kz_lin_r6000_L128', 'r6000'),
        ('pow3_L128', 'pow3'), ('pulse_L128', 'pulse'), ('hyst_L128', 'hyst'), ('hystslow_L128', 'hystslow'),
        ('slowramp_L64', 'slowramp'), ('smallpulse_L64', 'smallpulse')]
PERIODIC = ('hyst_L128', 'hystslow_L128')


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def js(p):
    return json.loads((ROOT / p).read_text())


def load():
    for p, h in SHA.items():
        assert sha(p) == h, f'{p} changed'
    S = js(SUM)
    assert S['schema'] == 'nc12_summary_v3' and S['n_planned'] == 6 and S['n_rows'] == 60 and len(S['rows']) == 60
    for t in S['tasks']:
        assert t['production'] and t['training_failed'] == [] and t['unverified_failure_markers'] == []
        assert t['missing'] == [] and t['problems'] == [] and t['notes'] == [] and t['n_rows'] == 30
        assert t['gate']['passed'] and t['gate']['max_abs_diff'] == 0 and t['gate']['n'] == 240
        va = t['verdict_agreement']
        assert va['n_compared'] == 16 and va['disagreements'] == []
    assert all(r['status'] == 'ok' and not r['training_failed'] for r in S['rows'])
    rows = {(r['contract'], r['protocol'], r['seed']): r for r in S['rows']}
    assert sorted(rows) == sorted((k, p, j) for k in (1, 2) for p, _ in PROT for j in SEEDS)
    sc, post = {}, {}
    for k in (1, 2):
        sc[k] = js(f'{B}/OUT_nc{k}/i9/score_i9.json')
        post[k] = js(f'{B}/OUT_nc{k}/i9/nc_post.json')
        assert sc[k]['frozen_point_reproduction']['passed'] and sc[k]['frozen_point_reproduction']['max_abs_diff'] == 0
        assert post[k]['provenance']['inputs']['score_sha256'] == SHA[f'{B}/OUT_nc{k}/i9/score_i9.json']
        assert post[k]['phase']['score_sha256'] == SHA[f'{B}/OUT_nc{k}/i9/score_i9.json']
        assert post[k]['provenance']['inputs']['external_run'].endswith(f'studies/protocol/REP_OUT_s{k}')
    return S, rows, sc, post


def values():
    S, rows, sc, post = load()
    V = {}

    def put(k, v, fmt, src):
        k = f'nc12.{k}'
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    unit = lambda k, j: f'n{k}mpnn_s{j}'
    # ---- E_m2 along each protocol: rows = score summary = nc_post; the rescored emulator equals the protocol study's score
    emu_lower, mpnn_lower = {1: [], 2: []}, {1: [], 2: []}
    for k in (1, 2):
        rep = js(f'studies/protocol/REP_OUT_s{k}/score.json')['protocols']
        for pk, p in PROT:
            summ = sc[k]['protocols'][pk]['summary']
            x = []
            for j in SEEDS:
                r = rows[k, pk, j]
                assert r['unit'] == unit(k, j) and r['emulator_unit'] == EMU[j] and r['D_E_emu']['emulator_unit'] == EMU[j]
                e = r['E_m2_full_record']['point']
                assert abs(e - summ[unit(k, j)]['E_m2']['point']) < 1e-12
                assert abs(r['E_m2_full_record_emulator']['point'] - rep[pk]['summary'][EMU[j]]['E_m2']['point']) < 1e-6
                assert abs(r['D_E_emu']['point'] - (e - r['E_m2_full_record_emulator']['point'])) < 1e-6
                x.append(e)
            put(f'd{k}.{p}.mpnn.min', min(x), '.3f', f'{SUM} rows contract {k} {pk} E_m2_full_record (min over model seeds)')
            put(f'd{k}.{p}.mpnn.max', max(x), '.3f', f'{SUM} rows contract {k} {pk} E_m2_full_record (max over model seeds)')
            st = S['seed_stats'][f'contract_{k}'][pk]
            assert st['E_m2_mpnn']['n'] == st['E_m2_emulator_same_seed']['n'] == 3
            (emu_lower if st['E_m2_emulator_same_seed']['mean'] < st['E_m2_mpnn']['mean'] else mpnn_lower)[k].append(pk)
        put(f'd{k}.p.emulower', len(emu_lower[k]), 'w', f'{SUM} seed_stats contract_{k}: protocols with emulator seed-mean E_m2 below the MPNN seed-mean')
        put(f'd{k}.p.mpnnlower', len(mpnn_lower[k]), 'w', f'{SUM} seed_stats contract_{k}: protocols with MPNN seed-mean E_m2 below the emulator seed-mean')
        # text: both periodic drives favour the emulator on every NN data set; the MPNN is lower only on non-periodic protocols
        assert all(p in emu_lower[k] for p in PERIODIC) and not any(p in PERIODIC for p in mpnn_lower[k])
    put('p.nonper', len(PROT) - len(PERIODIC), 'w', 'non-periodic protocols of the ten (six at L = 128, two L = 64 controls)')
    assert mpnn_lower[1] == ['kz_lin_r400_L128', 'kz_lin_r1000_L128', 'kz_lin_r2500_L128', 'kz_lin_r6000_L128', 'pow3_L128', 'pulse_L128'], mpnn_lower[1]
    assert mpnn_lower[2] == ['kz_lin_r400_L128', 'kz_lin_r1000_L128', 'kz_lin_r2500_L128', 'kz_lin_r6000_L128', 'pow3_L128', 'smallpulse_L64'], mpnn_lower[2]

    # ---- paired E_m2 contrast under the period-200 drive (all six units; needs no periodic stationarity)
    dh = [rows[k, 'hyst_L128', j]['D_E_emu'] for k in (1, 2) for j in SEEDS]
    put('hyst.dE.n', len(dh), 'd', f'{SUM} rows hyst_L128: units with D_E_emu')
    put('hyst.dE.pos', sum(d['point'] > 0 for d in dh), 'd', 'same: D_E_emu > 0 (MPNN farther from the reference)')
    put('hyst.dE.pos.res', sum(d['ci95'][0] > 0 for d in dh), 'd', 'same: interval entirely above zero')
    pa = S['per_protocol']['hyst_L128']['all']
    assert (pa['D_E_emu_positive'], pa['D_E_emu_ci_above_0']) == (V['nc12.hyst.dE.pos']['v'], V['nc12.hyst.dE.pos.res']['v']) == (5, 5)
    # main text: 'all with the interval above zero'
    assert V['nc12.hyst.dE.pos.res']['v'] == V['nc12.hyst.dE.pos']['v']
    # the periodic drive of period 400 (all six units)
    d4 = [rows[k, 'hystslow_L128', j]['D_E_emu'] for k in (1, 2) for j in SEEDS]
    put('hystslow.dE.pos', sum(d['point'] > 0 for d in d4), 'd', f'{SUM} rows hystslow_L128: D_E_emu > 0')
    put('hystslow.dE.pos.res', sum(d['ci95'][0] > 0 for d in d4), 'd', 'same: interval entirely above zero')
    # the eight non-periodic protocols (six units each)
    dn = [rows[k, pk, j]['D_E_emu'] for k in (1, 2) for pk, _ in PROT if pk not in PERIODIC for j in SEEDS]
    put('nonper.dE.n', len(dn), 'd', f'{SUM} rows, non-periodic protocols: units x protocols with D_E_emu')
    put('nonper.dE.neg', sum(d['point'] < 0 for d in dn), 'd', 'same: D_E_emu < 0 (MPNN closer)')
    put('nonper.dE.neg.res', sum(d['ci95'][1] < 0 for d in dn), 'd', 'same: interval entirely below zero')
    put('nonper.dE.pos.res', sum(d['ci95'][0] > 0 for d in dn), 'd', 'same: interval entirely above zero')
    for k in (1, 2):   # seed mean +- SD of E_m2 under the period-200 drive (text)
        for f, key in (('mpnn', 'E_m2_mpnn'), ('emu', 'E_m2_emulator_same_seed')):
            s = S['seed_stats'][f'contract_{k}']['hyst_L128'][key]
            put(f'd{k}.hyst.E.{f}.m', s['mean'], '.3f', f'{SUM} seed_stats contract_{k} hyst_L128 {key} mean (n = 3)')
            put(f'd{k}.hyst.E.{f}.sd', s['sd'], '.3f', f'{SUM} seed_stats contract_{k} hyst_L128 {key} sd (ddof 1)')

    # ---- versus time-resolved FSS on every protocol and unit (data sets 1, 2) and on data set 0 (N3 score)
    fs = [rows[k, pk, j]['D_E_fss'] for k in (1, 2) for pk, _ in PROT for j in SEEDS]
    assert all(d['point'] < 0 and d['ci95'][1] < 0 for d in fs)
    s9 = js('studies/ml_baselines/MAIN_OUT/i9/score_i9.json')['protocols']
    n0 = 0
    for pk, _ in PROT:
        sm = s9[pk]['summary']
        for j in SEEDS:
            assert sm[f'mpnn_s{j}']['E_m2']['point'] < sm['fss_t']['E_m2']['point']
            n0 += 1
    put('fss.n', len(fs) + n0, 'd', 'units x protocols, NN data sets 0-2: MPNN E_m2 below time-resolved FSS (data sets 1, 2: paired interval below zero)')

    # ---- loop area r at P = 200 and 400 (score_i9 verdicts; class steady_state = reference and unit periodic-stationary)
    for k in (1, 2):
        for pk, tag in (('hyst_L128', 'r200'), ('hystslow_L128', 'r400')):
            cyc = sc[k]['protocols'][pk]['cycles']
            for j in SEEDS:
                r = rows[k, pk, j]
                m = cyc['methods'][unit(k, j)]
                ok = cyc['truth_test']['passed'] and m['stationary_test']['passed']
                assert (r['class'] == 'steady_state') == ok and r['reference_stationary'] == cyc['truth_test']['passed']
                if ok:
                    assert abs(r['r'] - m['rel_A_m']) < 1e-12
                    put(f'd{k}.{tag}.s{j}', r['r'], '+.3f', f'{B}/OUT_nc{k}/i9/score_i9.json {pk} cycles.methods.{unit(k, j)}.rel_A_m (steady state)')
                else:
                    assert r['r'] is None
                d = r['D_r_emu']
                if d.get('point') is not None:
                    assert ok
                    me = cyc['methods'][EMU[j]]
                    assert me['stationary_test']['passed'] and abs(d['point'] - (abs(m['rel_A_m']) - abs(me['rel_A_m']))) < 1e-9
                    put(f'd{k}.{tag}.d.s{j}', d['point'], '+.3f', f'{SUM} rows contract {k} {pk} {unit(k, j)} D_r_emu.point ({r["D_r_emu_source"]})')
                    put(f'd{k}.{tag}.d.s{j}.lo', d['ci95'][0], '+.3f', 'same, ci95[0]')
                    put(f'd{k}.{tag}.d.s{j}.hi', d['ci95'][1], '+.3f', 'same, ci95[1]')
    # structure the text relies on: data set 1 at P = 200 has no steady-state reference; at P = 200 only (d2, s2) has a contrast
    assert not sc[1]['protocols']['hyst_L128']['cycles']['truth_test']['passed'] and sc[2]['protocols']['hyst_L128']['cycles']['truth_test']['passed']
    d200 = [(k, j) for k in (1, 2) for j in SEEDS if f'nc12.d{k}.r200.d.s{j}' in V]
    assert d200 == [(2, 2)]
    d400 = [(k, j) for k in (1, 2) for j in SEEDS if f'nc12.d{k}.r400.d.s{j}' in V]
    g = lambda k, j, t, s='': V[f'nc12.d{k}.{t}.d.s{j}{s}']['v']
    for t, dl in (('r200', d200), ('r400', d400)):
        put(f'{t}.d.n', len(dl), 'w' if len(dl) <= 12 else 'd', f'{SUM}: units with a paired loop-area contrast D_r, {t}')
        put(f'{t}.d.pos', sum(g(k, j, t) > 0 for k, j in dl), 'w', f'same, D_r > 0 (MPNN farther), {t}')
        put(f'{t}.d.pos.res', sum(g(k, j, t, '.lo') > 0 for k, j in dl), 'w', f'same, interval above zero, {t}')
        put(f'{t}.d.neg', sum(g(k, j, t) < 0 for k, j in dl), 'w', f'same, D_r < 0 (MPNN closer), {t}')
        put(f'{t}.d.neg.res', sum(g(k, j, t, '.hi') < 0 for k, j in dl), 'w', f'same, interval below zero, {t}')
    pa4 = S['per_protocol']['hystslow_L128']['all']
    assert (pa4['D_r_emu_negative'], pa4['D_r_emu_positive'], pa4['D_r_emu_ci_excludes_0']) == (2, 2, 2)
    assert V['nc12.r400.d.neg.res']['v'] == V['nc12.r400.d.neg']['v'] == 2 and V['nc12.r400.d.pos.res']['v'] == 0   # text: the other contrasts include zero
    # NN data sets 0-2 together at P = 200 (data set 0: n3_ml n3.i9.mpnn.d.*, same sign convention)
    import n3_ml
    n3 = n3_ml.values()
    put('nn.r200.d.n', n3['n3.i9.mpnn.d.n']['v'] + len(d200), 'd', 'n3.i9.mpnn.d.n + nc12.r200.d.n (NN data sets 0-2)')
    put('nn.r200.d.pos', n3['n3.i9.mpnn.d.pos']['v'] + V['nc12.r200.d.pos']['v'], 'd', 'n3.i9.mpnn.d.pos + nc12.r200.d.pos')
    put('nn.r200.d.pos.res', n3['n3.i9.mpnn.d.pos.res']['v'] + V['nc12.r200.d.pos.res']['v'], 'd', 'n3.i9.mpnn.d.pos.res + nc12.r200.d.pos.res')
    # every steady-state MPNN unit reproduces the suppression: |r| below |r| of time-resolved FSS of its data set
    for k in (1, 2):
        for pk, tag in (('hyst_L128', 'r200'), ('hystslow_L128', 'r400')):
            rf = sc[k]['protocols'][pk]['cycles']['methods']['fss_t']
            for j in SEEDS:
                if f'nc12.d{k}.{tag}.s{j}' in V:
                    assert rf['stationary_test']['passed'] and abs(V[f'nc12.d{k}.{tag}.s{j}']['v']) < 0.2 < 5 < abs(rf['rel_A_m'])
    ar = [abs(V[f'nc12.d{k}.{t}.s{j}']['v']) for k in (1, 2) for t in ('r200', 'r400') for j in SEEDS if f'nc12.d{k}.{t}.s{j}' in V]
    put('absr.max', max(ar), '.2f', 'max |r| over the steady-state MPNN units at P = 200 and 400, NN data sets 1, 2')
    put('r.n', sum(f'nc12.d{k}.{t}.s{j}' in V for k in (1, 2) for t in ('r200', 'r400') for j in SEEDS), 'd',
        'steady-state MPNN units at P = 200 and 400, NN data sets 1, 2')
    return V


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for k, e in values().items():
        print(k, format(e['v'], e['fmt'] if e['fmt'] != 'w' else 'd'))
