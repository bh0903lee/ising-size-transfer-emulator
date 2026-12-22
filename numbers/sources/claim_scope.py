"""Numbers added by the claim-scope revision of 2026-11-12 (paper/manuscript/review/claim_scope_review_20261112):
the aggregate loop-area statement over all scored periodic-drive units, the cells of the restructured tab:replication
(emulator error and comparator error side by side instead of the paired contrast), the temperature-gradient
robustness contrasts quoted in the main text, and the merged period-scan range of the abstract.

Reads only frozen score outputs (nothing is written). Every count or universal statement that the prose makes with
these numbers is asserted here, so a changed result stops the build instead of leaving a wrong sentence.

  cs.drive.*  studies/protocol/{MAIN_OUT,REP_OUT_s1,REP_OUT_s2}/score.json           NN contracts 0-2, period 200
              studies/protocol_j2/I9_OUT_s{0,1,2}/score.json                         J2 = 0.5 contracts 0-2
              studies/potts/MAIN_OUT_proto/score.json                                three-state Potts contract
  cs.rep.*    same files: per-contract emulator r range, time-resolved FSS r, scored seeds (tab:replication)
  cs.grad.*   studies/inhomog/{MAIN_OUT,REP_OUT_s1,REP_OUT_s2}/score.json            gradient E_a and robustness contrasts
  cs.scan.*   driven_xi.py (dxi.*)                                                       merged L = 128 / L = 256 range
r = A/A_ref - 1 is the relative error of the hysteresis-loop area over the scored cycle window (rel_A_m); a unit is
scored only if rel_A_m exists, i.e. periodic stationarity of the reference and of the unit was established.
"""
import json
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
N = 'studies'
SEEDS = ('emu', 'emu_s2', 'emu_s3')
DRIVE = {'nn0': f'{N}/protocol/MAIN_OUT', 'nn1': f'{N}/protocol/REP_OUT_s1', 'nn2': f'{N}/protocol/REP_OUT_s2',
         'j0': f'{N}/protocol_j2/I9_OUT_s0', 'j1': f'{N}/protocol_j2/I9_OUT_s1', 'j2': f'{N}/protocol_j2/I9_OUT_s2',
         'potts': f'{N}/potts/MAIN_OUT_proto', 'potts1': f'{N}/potts_c12/OUT_p1_proto', 'potts2': f'{N}/potts_c12/OUT_p2_proto'}
POTTS = ('potts', 'potts1', 'potts2')   # Potts datasets 1-3 (contracts 0-2; docs/144); score files pinned in potts_c12.py
GRAD = {0: f'{N}/inhomog/MAIN_OUT', 1: f'{N}/inhomog/REP_OUT_s1', 2: f'{N}/inhomog/REP_OUT_s2'}


def J(p):
    return json.loads((ROOT / p / 'score.json').read_text())


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'cs.{k}' not in V, k
        V[f'cs.{k}'] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt, src=src)

    # ------------------------------------------------------------------ periodic drive, period 200, L = 128
    R = {}
    for tag, path in DRIVE.items():
        m = J(path)['protocols']['hyst_L128']['cycles']['methods']
        R[tag] = dict(emu=[m[s]['rel_A_m'] for s in SEEDS if 'rel_A_m' in m[s]],
                      fss=m['fss_t'].get('rel_A_m'), ci=[m[s]['rel_A_m_ci95'] for s in SEEDS if 'rel_A_m' in m[s]])
        src = f'{path}/score.json protocols.hyst_L128.cycles.methods'
        put(f'rep.{tag}.nsc', len(R[tag]['emu']), 'd', f'{src}: emulator seeds with a scored loop area (of three)')
        if R[tag]['emu']:
            put(f'rep.{tag}.r.min', min(R[tag]['emu']), '+.3f', f'{src}.emu*.rel_A_m (min over scored seeds)')
            put(f'rep.{tag}.r.max', max(R[tag]['emu']), '+.3f', f'{src}.emu*.rel_A_m (max over scored seeds)')
            put(f'rep.{tag}.fss', R[tag]['fss'], '+.2f', f'{src}.fss_t.rel_A_m')
        for i, s in enumerate(SEEDS, 1):   # per-unit values for the supplementary unit table (tab:units; structure review 2026-12-09)
            if 'rel_A_m' in m[s]:
                put(f'rep.{tag}.s{i}.r', m[s]['rel_A_m'], '+.3f', f'{src}.{s}.rel_A_m')
    # scored units: NN contract 0 three, contract 1 none (reference not periodically stationary), contract 2 two;
    # J2 = 0.5 nine of nine; Potts nine of nine
    assert [len(R[t]['emu']) for t in DRIVE] == [3, 0, 2, 3, 3, 3, 3, 3, 3]
    assert R['nn1']['fss'] is None
    allr = [r for t in DRIVE for r in R[t]['emu']]
    nn = R['nn0']['emu'] + R['nn2']['emu']
    j2 = R['j0']['emu'] + R['j1']['emu'] + R['j2']['emu']
    pts = [r for t in POTTS for r in R[t]['emu']]
    put('drive.nscored', len(allr), 'd', 'scored emulator units, period-200 drive: NN contracts 0 and 2, J2 = 0.5 contracts 0-2, Potts contracts 0-2')
    put('drive.nplanned', 3 * len(DRIVE), 'd', 'trained emulator units of the period-200 drive (nine contracts x three model seeds)')
    put('drive.ndatasets', len(DRIVE), 'w', 'datasets of the period-200 drive (NN 3, J2 = 0.5 3, Potts 3)')
    put('drive.nn.nscored', len(nn), 'w', 'scored NN units (contracts 0 and 2)')
    put('drive.nn.absmax', max(abs(r) for r in nn), '.2f', 'largest |r| over the scored NN units (contracts 0 and 2); abstract')
    put('drive.j2.nscored', len(j2), 'w', 'scored J2 = 0.5 units')
    assert len(allr) == 23 and len(nn) == 5 and len(j2) == 9 and len(pts) == 9
    put('drive.nopilot.nscored', len(j2) + len(pts), 'd', 'scored units on systems that never entered a pilot (J2 = 0.5 and Potts)')
    assert len(j2) + len(pts) == 18
    # text: 'all 23 scored units within 0.004-0.11' (table tab:map)
    assert 0.0035 < min(abs(r) for r in allr) and max(abs(r) for r in allr) < 0.1105
    # text: the emulator underestimates the area in every scored NN and Potts unit (point estimates); on J2 = 0.5 the sign varies
    assert all(r < 0 for r in nn) and all(r < 0 for r in pts)
    npos = sum(r > 0 for r in j2)
    assert 0 < npos < 9
    put('drive.j2.npos', npos, 'w', 'J2 = 0.5 units with a positive loop-area error (of nine)')
    # text: time-resolved FSS overpredicts the area more than twelvefold on every scored contract
    fss = [R[t]['fss'] for t in DRIVE if R[t]['fss'] is not None]
    assert len(fss) == 8 and min(fss) > 12
    put('drive.fss.min', min(fss), '+.1f', 'time-resolved FSS rel_A_m, min over the eight scored contracts')
    put('drive.fss.max', max(fss), '+.1f', 'time-resolved FSS rel_A_m, max over the eight scored contracts')
    put('drive.fss.ndatasets', len(fss), 'w', 'scored datasets with a time-resolved FSS loop area (v2 revision 2026-12-17)')
    # abstract (2026-12-21, co-author comment coverage: size of the advantage): 'predicts 13.6--19.3 times the reference loop
    # area on all eight scored datasets' (fold = 1 + r, the same eight contracts as drive.fss.min/max)
    put('drive.fss.fold.min', 1 + min(fss), '.1f', 'time-resolved FSS predicted / reference loop area (1 + r), min over the eight scored contracts')
    put('drive.fss.fold.max', 1 + max(fss), '.1f', 'time-resolved FSS predicted / reference loop area (1 + r), max over the eight scored contracts')
    assert 1 + min(fss) > 13 and 1 + max(fss) < 20
    for t in POTTS:
        put(f'rep.{t}.relax', J(DRIVE[t])['protocols']['hyst_L128']['cycles']['methods']['relax']['rel_A_m'], '+.2f',
            f"{DRIVE[t]}/score.json relax.rel_A_m")
    # paired contrast of the periodic drive, manuscript convention: comparator minus emulator, |r_FSS| - |r_emu|
    # (positive = emulator more accurate). The scored files store |r_emu| - |r_FSS|; the keys below are its negation
    # (interval ends swapped), asserted against the stored values.
    for tag, path in DRIVE.items():
        p = J(path)['protocols']['hyst_L128']['cycles']['primary']
        if 'point' in p:
            assert p['statistic'].startswith('|rel_emu| - |rel_fss_t|')
            src = f'{path}/score.json protocols.hyst_L128.cycles.primary (stored as |r_emu| - |r_FSS|; sign flipped)'
            c, lo, hi = -p['point'], -p['ci95'][1], -p['ci95'][0]
            assert c + p['point'] == 0 and lo + p['ci95'][1] == 0 and hi + p['ci95'][0] == 0 and lo < c < hi
            put(f'rep.{tag}.c', c, '+.2f', f'{src}: -point (|r_FSS| - |r_emu|, model seed 1)')
            put(f'rep.{tag}.c.lo', lo, '.2f', f'{src}: -ci95[1]')
            put(f'rep.{tag}.c.hi', hi, '.2f', f'{src}: -ci95[0]')
            assert lo > 0   # every scored contract: interval above zero (favours the emulator)
            # per model seed (tab:units column; structure review 2026-12-11): same statistic, stored per unit, sign flipped
            pdist = J(path)['protocols']['hyst_L128']['cycles']['primary_distribution']
            assert pdist['statistic'].startswith('|rel_u| - |rel_fss_t|')
            byu = {u['method']: u for u in pdist['units']}
            assert abs(byu['emu']['delta'] - p['point']) < 1e-12   # model seed 1 = the primary contrast
            for i, s in enumerate(SEEDS, 1):
                if s in byu and byu[s]['delta'] is not None:
                    u = byu[s]; cu, lu, hu = -u['delta'], -u['ci95'][1], -u['ci95'][0]
                    assert lu < cu < hu and lu > 0
                    psrc = f'{path}/score.json protocols.hyst_L128.cycles.primary_distribution.units[{s}] (sign flipped)'
                    put(f'rep.{tag}.s{i}.c', cu, '.1f', f'{psrc}: -delta (|r_FSS| - |r_emu|)')
                    put(f'rep.{tag}.s{i}.c.lo', lu, '.1f', f'{psrc}: -ci95[1]')
                    put(f'rep.{tag}.s{i}.c.hi', hu, '.1f', f'{psrc}: -ci95[0]')
            assert sorted(s for s in byu if byu[s]['delta'] is not None) == sorted(s for s in SEEDS if 'rel_A_m' in J(path)['protocols']['hyst_L128']['cycles']['methods'][s])
        else:
            assert tag == 'nn1'
    assert min(V[f'cs.rep.{t}.c.lo']['v'] for t in ('j0', 'j1', 'j2')) > 12.4   # text: J2 lower limits above 12.4
    import n3_ml
    W = n3_ml.values()   # n3.fss.* are stored as |r_model| - |r_FSS|
    for k, kk in (('', ''), ('.lo', '.hi'), ('.hi', '.lo'), ('.min', '.max'), ('.max', '.min')):
        put(f'con.mpnn.fss{k}', -W[f'n3.fss.mpnn{kk}']['v'], '+.2f' if k == '' else '.2f',
            f'-n3.fss.mpnn{kk} (n3_ml.py; |r_FSS| - |r_MPNN|, sign flipped)')
    assert abs(V['cs.rep.nn0.c']['v'] + W['n3.fss.emu']['v']) < 1e-12
    assert V['cs.con.mpnn.fss.lo']['v'] > 0
    # r is reported as a fraction everywhere (never in per cent)
    for key, xs in (('drive', allr), ('drive.nn0', R['nn0']['emu']), ('drive.nn2', R['nn2']['emu']), ('drive.j2', j2), ('drive.potts', pts)):
        # the smallest |r| (Potts dataset 3, model seed 3) is printed with three decimals
        put(f'{key}.absmin', min(abs(r) for r in xs), '.3f' if min(abs(r) for r in xs) < 0.01 else '.2f', f'min |rel_A_m|, {key} (fraction)')
        put(f'{key}.absmax', max(abs(r) for r in xs), '.2f', f'max |rel_A_m|, {key} (fraction)')
    # window-mean m^2 of the scored units over the reference (cycles 8-23), main-text Table 1, first row
    # (2026-12-21, audit/structure_review_20261221/JUDGE_SCI.md M1)
    import numpy as np
    m2r = []
    for tag, path in DRIVE.items():
        h = J(path)['protocols']['hyst_L128']; sc = [s for s in SEEDS if 'rel_A_m' in h['cycles']['methods'][s]]
        if tag in POTTS:   # |m|^2 chain mean from the locked npz, as n4_potts.py / potts_c12.py (window cycles 8-23)
            def wm(f):
                with np.load(ROOT / path / f) as z:
                    cyc = ((z['t'].astype(float) - 1) // 200).astype(int); w = (cyc >= 8) & (cyc <= 23)
                    return float((z['m'].astype(np.float64) ** 2).mean(1)[w].mean())
            tr = wm('truth/truth_hyst_L128.npz'); m2r += [wm(f'pred/{s}_hyst_L128.npz') / tr for s in sc]
        else:   # Ising: score.json curves, same window as main_hand.py mt.drv.wm2.*
            cv = h['curves']; t = np.array(cv['t']); w = (t > 8 * 200) & (t <= 24 * 200)
            assert w.sum() == 800
            tr = float(np.mean(np.array(cv['truth_m2'])[w])); m2r += [float(np.mean(np.array(cv[f'{s}_m2'])[w])) / tr for s in sc]
    assert len(m2r) == len(allr) == 23 and 0.9 < min(m2r) and max(m2r) < 1.2
    put('drive.m2r.min', min(m2r), '.2f', 'window-mean m^2 / reference window-mean m^2 (cycles 8-23, L = 128, period 200), scored units, min')
    put('drive.m2r.max', max(m2r), '.2f', 'same, max')
    # the four unscored NN units (contract 1, all model seeds; contract 2, model seed 3), described post hoc with the
    # same ratio over the same cycle window, r = sum_w A / sum_w A_ref - 1 (not a scored result: periodic stationarity
    # of the reference or the unit is not established). The same formula reproduces every scored rel_A_m.
    def window_r(path, s):
        c = J(path)['protocols']['hyst_L128']['cycles']
        w = c['pilot_window']
        return sum(c['methods'][s]['A_m'][i] for i in w) / sum(c['truth_A_m'][i] for i in w) - 1
    for tag in ('nn0', 'nn2'):
        m = J(DRIVE[tag])['protocols']['hyst_L128']['cycles']['methods']
        for s in SEEDS:
            if 'rel_A_m' in m[s]:
                assert abs(window_r(DRIVE[tag], s) - m[s]['rel_A_m']) < 1e-9
    uns = [window_r(DRIVE['nn1'], s) for s in SEEDS] + [window_r(DRIVE['nn2'], 'emu_s3')]
    assert 'rel_A_m' not in J(DRIVE['nn2'])['protocols']['hyst_L128']['cycles']['methods']['emu_s3']
    put('unsc.n', len(uns), 'w', 'unscored NN units of the period-200 drive (contract 1 x3, contract 2 model seed 3)')
    put('unsc.absmin', min(abs(r) for r in uns), '.2f', 'protocol REP_OUT_s1/s2 score.json cycles: sum_w A_m / sum_w truth_A_m - 1, unscored units (min |r|)')
    put('unsc.absmax', max(abs(r) for r in uns), '.2f', 'same (max |r|)')
    assert all(r < 0 for r in uns) and min(abs(r) for r in allr) <= min(abs(r) for r in uns) and max(abs(r) for r in uns) <= max(abs(r) for r in allr)
    fss1 = window_r(DRIVE['nn1'], 'fss_t')
    assert fss1 > 12
    put('unsc.nn1.fss', fss1, '+.1f', 'same ratio for time-resolved FSS on NN contract 1 (descriptive)')
    # NN dataset 2 alone (row of the supplementary unit table; full review 2026-12-22, R-20a): range over its three model seeds
    r1 = uns[:3]
    put('unsc.nn1.r.min', min(r1), '+.3f', 'protocol REP_OUT_s1 score.json cycles: sum_w A_m / sum_w truth_A_m - 1, model seeds 1-3 (finite-window values), min')
    put('unsc.nn1.r.max', max(r1), '+.3f', 'same, max')
    assert abs(min(r1) + 0.0707) < 5e-5 and abs(max(r1) + 0.0624) < 5e-5   # review report R-20a: -0.0707, -0.0624, -0.0638
    # period-400 drive on the three NN contracts (scored units; contract 1 has a periodically stationary reference here)
    p4 = []
    for tag in ('nn0', 'nn1', 'nn2'):
        m = J(DRIVE[tag])['protocols']['hystslow_L128']['cycles']['methods']
        p4 += [m[s]['rel_A_m'] for s in SEEDS if 'rel_A_m' in m[s]]
        assert m['fss_t']['rel_A_m'] > 10
    assert len(p4) == 8 and all(r < 0 for r in p4)
    put('p400.nscored', len(p4), 'w', 'scored NN units at period 400 (contracts 0-2, of nine)')
    put('p400.absmin', min(abs(r) for r in p4), '.2f', 'protocol {MAIN_OUT,REP_OUT_s1,REP_OUT_s2} score.json hystslow_L128 emu*.rel_A_m (min |r|)')
    put('p400.absmax', max(abs(r) for r in p4), '.2f', 'same (max |r|)')
    # predicted / reference loop area = 1 + r for the NN primary-contract baselines
    m0 = J(DRIVE['nn0'])['protocols']['hyst_L128']['cycles']['methods']
    base = {k: m0[k]['rel_A_m'] for k in ('m3', 'm3c4', 'relax', 'fss_t')}
    assert min(base, key=base.get) == 'm3' and max(base, key=base.get) == 'relax'   # +2.8 (18-parameter kernel) to +23.6 (relaxation)
    assert abs(base['m3'] - 2.80) < 0.005 and abs(base['relax'] - 23.57) < 0.005 and abs(base['m3c4'] - 8.38) < 0.005
    put('drive.fold.min', 1 + base['m3'], '.1f', 'NN contract 0: smallest predicted/reference loop area of the four baselines (1 + r, 18-parameter kernel)')
    put('drive.fold.max', 1 + base['relax'], '.1f', 'NN contract 0: largest predicted/reference loop area (1 + r, relaxation model)')
    put('drive.nn0.fss.fold', 1 + base['fss_t'], '.1f', 'NN contract 0: time-resolved FSS predicted/reference loop area (1 + r)')
    # phase statistic of the unscored third seed of NN contract 2 and the bound of the phase-curve test
    T = json.loads((ROOT / 'paper/figures/T_replication_numbers.json').read_text())['rows']
    r2 = next(x for x in T if x['experiment'] == 'I9_NN' and x['contract_seed'] == 2)
    r1 = next(x for x in T if x['experiment'] == 'I9_NN' and x['contract_seed'] == 1)
    assert r2['units_failing_stationarity'] == ['emu_s3'] and r1['reference_stationary'] is False
    put('rep.nn2.s3.phase', r2['phase_change_m_upper']['emu_s3'], '.4f', 'paper/figures/T_replication_numbers.json I9_NN contract 2 phase_change_m_upper.emu_s3 (upper 95% limit)')
    put('rep.phase.bound', r1['reference_test']['tolerances']['delta_phase'], '.2f', 'same file, reference_test.tolerances.delta_phase')
    assert r2['phase_change_m_upper']['emu_s3'] > r1['reference_test']['tolerances']['delta_phase']
    # head-to-head: emulator E_m2 at L = 128 on its full grid, single units and contract means per model seed
    H = {c: J(f'{N}/headtohead/MAIN_OUT/s{c}')['equilibrium']['summary'] for c in (0, 1, 2)}
    unit = [H[c][f'emu_s{s}']['E_m2_L128']['point'] for c in H for s in (1, 2, 3)]
    cmean = [sum(H[c][f'emu_s{s}']['E_m2_L128']['point'] for c in H) / 3 for s in (1, 2, 3)]
    assert abs(min(cmean) - 0.029) < 5e-4 and abs(max(cmean) - 0.035) < 6e-4   # 0.029-0.035 typed in the text
    put('h2h.full.unit.min', min(unit), '.3f', 'headtohead/MAIN_OUT/s*/score.json equilibrium.summary.emu_s*.E_m2_L128 (min over nine units)')
    put('h2h.full.unit.max', max(unit), '.3f', 'same (max over nine units)')
    put('h2h.full.cmean.min', min(cmean), '.3f', 'same: contract mean per model seed (min over three model seeds)')
    put('h2h.full.cmean.max', max(cmean), '.3f', 'same: contract mean per model seed (max)')
    # declared support of the head-to-head comparison: emulator grid and common declared support with GP-FSS (equal for every unit of a contract)
    sup = {}
    for c in (0, 1, 2):
        pc = J(f'{N}/headtohead/MAIN_OUT/s{c}')['equilibrium']['pair_contrasts']
        for s_ in (1, 2, 3):
            for L in (64, 128):
                for q in ('E_m2', 'E_U4'):
                    x = pc[f'emu_s{s_}__vs__gpfss'][f'{q}_L{L}']
                    assert x['n_common'] == sum(x['mask'])
                    assert sup.setdefault((c, L), (len(x['mask']), x['n_common'])) == (len(x['mask']), x['n_common'])
    assert len({sup[c, 128] for c in (0, 1, 2)}) == 1
    put('h2h.sup.l128.emu', sup[0, 128][0], 'd', 'headtohead/MAIN_OUT/s*/score.json equilibrium.pair_contrasts.emu_s*__vs__gpfss.E_*_L128.mask: grid points of the emulator at L=128 (equal in every unit)')
    put('h2h.sup.l128.common', sup[0, 128][1], 'd', 'same, n_common: common declared support with GP-FSS at L=128 (equal in every unit)')
    put('h2h.sup.l64.common.min', min(sup[c, 64][1] for c in (0, 1, 2)), 'd', 'same, n_common at L=64: min over contracts')
    put('h2h.sup.l64.common.max', max(sup[c, 64][1] for c in (0, 1, 2)), 'd', 'same, max over contracts')

    # ------------------------------------------------------------------ temperature gradient (gentle profile, site reference)
    emu_all, lea_all = [], []
    for c, path in GRAD.items():
        g = J(path)['geometries']
        S = g['gentle']['primary']['summary']
        e = [S[s]['E_a']['point'] for s in SEEDS]
        src = f'{path}/score.json geometries.gentle.primary.summary'
        put(f'grad.c{c}.emu.min', min(e), '.3f', f'{src}.emu*.E_a (min over model seeds)')
        put(f'grad.c{c}.emu.max', max(e), '.3f', f'{src}.emu*.E_a (max over model seeds)')
        put(f'grad.c{c}.lea', S['lea_fair']['E_a']['point'], '.3f', f'{src}.lea_fair.E_a')
        assert max(e) < S['lea_fair']['E_a']['point'] / 8   # every unit at least eight times closer than LEA
        pv = g['gentle']['primary']['paired_vs_classical']['lea_fair']
        assert all(pv[s]['ci95'][0] > 0 for s in SEEDS)     # paired advantage: interval above zero in every unit
        put(f'grad.c{c}.d', pv['emu']['delta'], '+.3f', f'{src[:-8]}.paired_vs_classical.lea_fair.emu.delta (E_a(LEA) - E_a(emu), model seed 1)')
        put(f'grad.c{c}.d.lo', pv['emu']['ci95'][0], '.3f', 'same, ci95[0]')
        put(f'grad.c{c}.d.hi', pv['emu']['ci95'][1], '.3f', 'same, ci95[1]')
        emu_all += e; lea_all.append(S['lea_fair']['E_a']['point'])
    put('grad.emu.min', min(emu_all), '.3f', 'gentle-profile E_a of the emulator, min over nine units')
    put('grad.emu.max', max(emu_all), '.3f', 'gentle-profile E_a of the emulator, max over nine units')
    put('grad.lea.min', min(lea_all), '.3f', 'gentle-profile E_a of LEA, min over three contracts')
    put('grad.lea.max', max(lea_all), '.3f', 'gentle-profile E_a of LEA, max over three contracts')
    assert len(emu_all) == 9
    # robustness contrasts on contract 0, model seed 1: E_a(comparator) - E_a(emulator), all intervals above zero
    g0 = J(GRAD[0])['geometries']
    src = f'{GRAD[0]}/score.json geometries'
    rob = {'smooth': g0['gentle']['primary']['paired_vs_classical']['lea_xi']['emu'],       # smoothed LEA, gentle
           'exact': g0['gentle']['primary']['deltas_vs_ref']['oracle_lea_rms']['E_a'],      # LEA on the exact same-size homogeneous curve
           'steep': g0['steep']['primary']['paired_vs_classical']['lea_fair']['emu'],
           'clamp': g0['clamp_nearTc']['primary']['paired_vs_classical']['lea_fair']['emu']}
    assert J(GRAD[0])['ref'] == 'emu'
    for k, x in rob.items():
        assert x['ci95'][0] > 0, k
        put(f'grad.rob.{k}', x['delta'], '+.3f', f'{src}: E_a({k} comparator) - E_a(emulator seed 1), contract 0')
        put(f'grad.rob.{k}.lo', x['ci95'][0], '.3f', 'same, ci95[0]')
        put(f'grad.rob.{k}.hi', x['ci95'][1], '.3f', 'same, ci95[1]')
    # typed values of the supplement (S6, temperature-gradient result) agree
    for k, t in (('smooth', 0.048), ('exact', 0.059), ('steep', 0.076), ('clamp', 0.088)):
        assert abs(rob[k]['delta'] - t) < 5e-4, k

    # ------------------------------------------------------------------ period scan: loop-area error as a fraction
    import driven_xi
    D = driven_xi.values()
    d = json.loads((ROOT / driven_xi.SC).read_text())
    BIGP = driven_xi.BIG
    r128 = [abs(d['P'][str(P)]['models'][m]['r']['point']) for P in BIGP for m in driven_xi.EMU]
    r256 = [abs(d['P'][str(P)]['models']['emu_s1_L256']['r']['point']) for P in BIGP]
    put('scan.l128.absmin', min(r128), '.2f', 'driven_xi score.json emu_s*_L128 |r|, P = 1600-6400 (min, fraction)')
    put('scan.l128.absmax', max(r128), '.2f', 'same (max, fraction)')
    put('scan.l256.absmin', min(r256), '.2f', 'driven_xi score.json emu_s1_L256 |r|, P = 1600-6400 (min, fraction)')
    put('scan.l256.absmax', max(r256), '.2f', 'same (max, fraction)')
    assert abs(100 * min(r128) - D['dxi.emu.absr.big.min']['v']) < 1e-9 and abs(100 * max(r256) - D['dxi.emu256.absr.max']['v']) < 1e-9
    put('scan.fold', D['dxi.Pmax']['v'] // 200, 'd', 'dxi.Pmax / 200')
    assert D['dxi.Pmax']['v'] == 6400
    # periodic stationarity in the scan (text and table caption): the scan reports every unit; stationarity is not
    # established for the L = 128 reference at P = 100 and 200, for all emulator seeds at P = 100, for emulator seed 2
    # at P = 200, and for the L = 256 emulator rollouts; it is established for everything else at L = 128 and for the
    # L = 256 reference at every period
    for P in driven_xi.PS:
        p = d['P'][str(P)]
        assert p['truth']['128']['stationarity']['passed'] is (P >= 400)
        assert p['truth']['256']['stationarity']['passed'] is True
        ok = [p['models'][m]['stationarity']['passed'] for m in driven_xi.EMU]
        assert ok == ([False, False, False] if P == 100 else [True, False, True] if P == 200 else [True, True, True]), P
        if P in BIGP:
            assert p['models']['emu_s1_L256']['stationarity']['passed'] is False
            # the L = 256 reference length exceeds 24 only on part of the cycle
            assert 0 < D[f'dxi.p{P}.l256.n24']['v'] < D[f'dxi.p{P}.l256.nphase']['v']
    # ------------------------------------------------------------------ family model: one sign convention
    # (other method minus amortized; positive = amortized more accurate). family.py stores amortized minus oracle.
    import family
    F = family.values()
    for L in (32, 64):
        x = F[f'fam.amor.L{L}.med']['v']
        assert x > 0 and F[f'fam.amor.L{L}.pos']['v'] > F[f'fam.amor.L{L}.neg']['v']   # text: oracle more accurate
        put(f'fam.oram.L{L}.med', -x, 'x1', f'-fam.amor.L{L}.med (family.py; coupling oracle minus amortized, sign flipped)')
        assert V[f'cs.fam.oram.L{L}.med']['v'] + x == 0
    # ------------------------------------------------------------------ ten temperature protocols on NN contracts 1 and 2
    # (structure review 2026-12-09, AUDIT P3.9): the study ran all ten protocols on the three contracts; E^log_m2 of the
    # emulator per contract (range over the three model seeds) and the noise floor, with the per-contract baselines
    # (18- and 22-parameter kernels, relaxation model, time-resolved FSS; the TDGL model exists for contract 0 only).
    import hashlib
    from main_hand import PROT
    TPSHA = {'nn0': '9fb394232c94b801b65f4cfaebd265cfb1fc787f092e83b3d7510cd1824e3ba1',
             'nn1': '328a0ce02153353e74d6bd86f86e4ad306c60531b9d5bf07b918e8a670b2ef9a',
             'nn2': '847605ff98a5ba4236a84cee7519233cbb972b4c59b284947ee81e714761ff09'}   # pinned 2026-12-09
    fl12 = []
    for tag in ('nn0', 'nn1', 'nn2'):
        raw = (ROOT / DRIVE[tag] / 'score.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == TPSHA[tag], f'{DRIVE[tag]}/score.json changed'
        pr = json.loads(raw)['protocols']
        assert sorted(pr) == sorted(p for _, p in PROT)
        nlow = 0
        for k, p in PROT:
            sm = pr[p]['summary']
            e = [sm[m]['E_m2']['point'] for m in SEEDS]
            b = [sm[m]['E_m2']['point'] for m in ('m3', 'm3c4', 'relax', 'fss_t')]
            nlow += max(e) < min(b)
            src = f'{DRIVE[tag]}/score.json protocols.{p}.summary.emu*.E_m2.point'
            if tag != 'nn0':
                put(f'tp.{tag}.{k}.emu.min', min(e), '.3f', f'{src} (min over model seeds)')
                put(f'tp.{tag}.{k}.emu.max', max(e), '.3f', 'same, max')
                fl12.append(pr[p]['noise_floor']['E_m2']['rollout'])
        # text: on every protocol, every model seed of the emulator is below every baseline of the same contract
        assert nlow == len(PROT), (tag, nlow)
        put(f'tp.{tag}.nlowest', nlow, 'd', f'{DRIVE[tag]}/score.json: protocols on which every emulator seed has a lower E^log_m2 than every baseline')
    put('tp.c12.floor.min', min(fl12), '.3f', 'protocol REP_OUT_s1/s2 score.json protocols.*.noise_floor.E_m2.rollout (min over contracts 1, 2 and the ten protocols)')
    put('tp.c12.floor.max', max(fl12), '.3f', 'same, max')
    return V
