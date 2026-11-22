import csv
import json
import re
import numpy as np
from verify.common import results_root
ROOT = results_root()

def J(p):
    return json.loads((ROOT / p).read_text())

def values():
    V = {}

    def put(k, v, fmt):
        assert k not in V
        V[k] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt)
    SRC = 'diag_relaxation_modes/results.json'
    r = J(SRC)
    rows = r['rows']
    dec = r['decisions']
    units = sorted({(x['target'], x['sim']) for x in rows})
    assert len(units) == 6

    def sel(t, s, nz=True, Ls=(32, 64)):
        return [x for x in rows if x['target'] == t and x['sim'] == s and (x['L'] in Ls) and (x['cls'] != 'm0' or not nz)]

    def unit_mean(clock, nz):
        return np.array([np.mean([abs(x['e_' + clock]) for x in sel(t, s, nz)]) for (t, s) in units])
    for (clock, key) in (('scalar_k1', 'k1'), ('none', 'none'), ('mode_index', 'mode'), ('lambda_linear', 'lin')):
        put(f'relaxation.nz.{key}', unit_mean(clock, True).mean(), '.3f')
        assert abs(unit_mean(clock, False).mean() - dec['E_' + clock]['mean_abs_log_tau_ratio']) < 1e-12
    for (a, b) in (('k1', 0.057), ('none', 0.185), ('mode', 0.044), ('lin', 0.06)):
        c = dict(k1='scalar_k1', none='none', mode='mode_index', lin='lambda_linear')[a]
        assert abs(dec['E_' + c]['mean_abs_log_tau_ratio'] - b) < 0.0005
    assert V['relaxation.nz.k1']['v'] < V['relaxation.nz.mode']['v'] and V['relaxation.nz.k1']['v'] < V['relaxation.nz.lin']['v']
    mx = max((abs(x['e_scalar_k1']) for (t, s) in units for x in sel(t, s)))
    assert mx < 0.045
    put('relaxation.nz.k1.maxpct', 100 * mx, '.0f')
    put('relaxation.k0.all', dec['E_scalar_k0']['mean_abs_log_tau_ratio'], '.3f')
    p0 = int(np.sum(unit_mean('scalar_k0', False) <= 0.15))
    p1 = int(np.sum(unit_mean('scalar_k1', False) <= 0.15))
    assert p0 == 5 and p1 == 6
    put('relaxation.k1.pass', p1, 'w')
    rat = {(t, L, c): np.mean([np.exp(x['e_scalar_k1']) for x in rows if x['target'] == t and x['L'] == L and (x['cls'] == c)]) for t in ('NN', 'J050') for L in (32, 64, 128) for c in ('m1', 'm2', 'm3')}
    put('relaxation.l128.nn.maxpct', 100 * (max((rat['NN', 128, c] for c in ('m1', 'm2', 'm3'))) - 1), '.0f')
    sr = [abs(np.mean([np.exp(x['logS']) for x in rows if x['target'] == t and x['L'] == L and (x['cls'] == c)]) - 1) for t in ('NN', 'J050') for L in (32, 64) for c in ('m1', 'm2', 'm3')]
    put('relaxation.S.dev.min', 100 * min(sr), '.0f')
    put('relaxation.S.dev.max', 100 * max(sr), '.0f')
    k0 = [x for x in rows if x['L'] == 128 and x['cls'] == 'm0']
    nz = [x for x in rows if x['L'] == 128 and x['cls'] != 'm0']
    assert len(k0) == 6 and all((x['ok'] for x in nz))
    put('relaxation.l128.k0.ok', sum((bool(x['ok']) for x in k0)), 'w')
    SRC = 'diag_model_zoo/primary/results_NN.json'
    x = J(SRC)['A3_3']['rows']['xwl13']
    assert abs(x['diff'] - 0.0288) < 5e-05 and abs(x['diff'] / x['se'] - 2.1) < 0.05
    assert abs(x['se'] - (x['se_chain'] ** 2 + x['se_cal'] ** 2) ** 0.5) < 1e-12
    put('zoo.lazy.z.chain', x['diff'] / x['se_chain'], '.1f')
    SRC = 'diag_model_zoo/posthoc/baselines/rho_table.csv'
    T = {(a['set'], a['subset'], a['score']): a for a in csv.DictReader((ROOT / SRC).open())}
    a = T['A3b_NN', 'natural', 'S2']
    assert abs(float(a['d_score_minus_S1']) - 0.78) < 0.005 and float(a['dS1_lo']) > 0
    put('zoo.b.nat.d.lo', float(a['dS1_lo']), '.2f')
    put('zoo.b.nat.d.hi', float(a['dS1_hi']), '.2f')
    a = T['A3_J050', 'natural', 'S2']
    assert float(a['dS1_lo']) < 0 < float(a['dS1_hi'])
    put('zoo.j050.nat.d.lo', float(a['dS1_lo']), '.3f')
    put('zoo.j050.nat.d.hi', float(a['dS1_hi']), '.3f')
    SRC = 'diag_model_zoo/recalibration/results_NN.json'
    z = J(SRC)['zoos']['a3']
    put('zoo.rhoS1.A', z['rho_S1'], '.2f')
    put('zoo.rhoS1.B', z['secondary_E128_B']['rho_S1_E128B'], '.2f')
    SRC = 'diag_model_zoo/posthoc/family_sensitivity/family_sensitivity.json'
    fs = J(SRC)
    lo = min((v['all'][2] for g in ('by_iters', 'by_hidden') for v in fs['A3_NN'][g].values()))
    hi = max((v['natural'][1] for g in ('by_iters', 'by_hidden') for v in fs['A3_J050'][g].values()))
    put('zoo.fam.nn.s2.lo', lo, '.2f')
    put('zoo.fam.j050.nat.s1.hi', hi, '.2f')
    SRC = 'diag_quench/results.json'
    b = J(SRC)['targets']
    for (t, k, clocked) in (('NN', 'nn', 0.166), ('J050', 'j050', 0.148)):
        e = b[t]['errors']
        assert abs(e['M1|Q1|128|Em'] - clocked) < 0.0005
        put(f'quench.c1.{k}', e['M1c1|Q1|128|Em'], '.3f')
    assert b['NN']['errors']['M1c1|Q1|128|Em'] < b['NN']['errors']['M1|Q1|128|Em']
    assert b['J050']['errors']['M1c1|Q1|128|Em'] > b['J050']['errors']['M1|Q1|128|Em']
    assert all((b[t]['errors']['M1c1|Q2|128|ER'] > b[t]['errors']['M1|Q2|128|ER'] for t in b))
    SRC = 'pilot_unseen_observables/results.json'
    o = J(SRC)['eq']
    S = {s: o[f'C4r5_s{s}_L32'] for s in (1, 2, 3)}
    for k in ('e', 'c1', 'cd', 'clsize', 'clnum'):
        assert all((S[s]['scal'][k]['cls'] == 'matches' for s in S))
    assert all((S[s]['dist'][k]['cls'] == 'matches' for s in S for k in ('KS', 'TV_block')))
    for k in ('m2', 'cv', 'c2'):
        assert all((S[s]['scal'][k]['cls'] == 'biased' for s in S))
    assert all((S[s]['dist']['Sk_logrms']['cls'] == 'biased' for s in S))
    for (k, grp) in (('absm', 'scal'), ('U4', 'scal'), ('W1n', 'dist')):
        assert [S[s][grp][k]['cls'] for s in (1, 2, 3)] == ['matches', 'biased', 'biased']
    am = [100 * max((abs(v) for v in S[s]['scal']['absm']['rel'])) for s in (2, 3)]
    put('observables.absm.min', min(am), '.1f')
    put('observables.absm.max', max(am), '.1f')
    c2 = [100 * max((abs(v) for v in S[s]['scal']['c2']['rel'])) for s in (1, 2, 3)]
    put('observables.c2.min', min(c2), '.1f')
    put('observables.c2.max', max(c2), '.1f')
    w1 = [max(S[s]['dist']['W1n']['D']) for s in (1, 2, 3)]
    assert abs(min(w1) - 0.014) < 0.0005 and abs(max(w1) - 0.024) < 0.0005 and (sum((v > 0.02 for v in w1)) == 2)
    t64 = o['C4r5_s1_L64']
    tm = t64['tauint']['m2']
    assert abs(t64['Ts'][0] - 2.24) < 1e-09 and abs(t64['Ts'][1] - 2.269185) < 1e-05
    assert abs(tm['emu'][0] / tm['truth'][0] - 1.42) < 0.005 and abs(tm['ci'][0][0] - 1.18) < 0.005 and (abs(tm['ci'][0][1] - 1.73) < 0.005)
    put('observables.tau64.Tc', tm['emu'][1] / tm['truth'][1], '.2f')
    put('observables.tau64.Tc.lo', tm['ci'][1][0], '.2f')
    put('observables.tau64.Tc.hi', tm['ci'][1][1], '.2f')
    hrs = [int(m.group(1)) / 3600 for f in sorted((ROOT / 'pilot_large_size').glob('log_gpu*.txt')) for m in re.finditer('^C4r5_s\\d L128 104000/104000 (\\d+)s', f.read_text(), re.M)]
    if hrs:
        assert len(hrs) == 3 and max(hrs) - min(hrs) < 0.2
        put('pilots.l128.h', float(np.mean(hrs)), '.0f')
    SRC = 'pilot_output_structure/boot_summary.json'
    ci = J(SRC)['C4_s1']['D32_U4_ci']
    put('pilots.c4s1.D32.lo', ci[0], '.3f')
    put('pilots.c4s1.D32.hi', ci[1], '.3f')
    SRC = 'pilot_large_size/summary2b.json'
    put('pilots.c4r5s1.L16.Tc', 100 * J(SRC)['C4r5_s1_L16']['Tc_rel_m2'], '+.1f')
    SRC = 'structure_objective_factorial/estimator_check/recompute/r4_exact_blocklevel.json'
    g = J(SRC)
    g1 = g['r4_ar1_C384_K82_sh1.0_all']
    g4 = g['r4_ar4_C384_K92_sh1.0_all']
    nrep = {json.loads(l)['nrep'] for l in (ROOT / 'structure_objective_factorial/estimator_check/recompute/r4_exact_result.jsonl').read_text().splitlines() if l.strip()}
    assert nrep == {300}
    assert abs(g1['block_z2_mean'] - 3.97) < 0.005 and abs(g1['frac_absz_gt3'] - 0.078) < 0.0005
    assert abs(g1['bias'] + 0.059) < 0.0005 and abs(g1['bias_se_block'] - 0.027) < 0.0005 and (not g1['pass_a'])
    assert g1['block_z2_mean'] > g1['block_z2_limit'] and g4['pass_a'] is None and g4['pass_b'] and g4['pass_c']
    put('factorial.gate.ind.blocks', g1['blocks'], 'w')
    put('factorial.gate.ind.nrep', 300, 'd')
    put('factorial.gate.ind.z2lim', g1['block_z2_limit'], '.2f')
    put('factorial.gate.ind.ar4.blocks', g4['blocks'], 'w')
    put('factorial.gate.ind.ar4.bias', g4['bias'], '+.3f')
    put('factorial.gate.ind.ar4.se', g4['bias_se_block'], '.3f')
    SRC = 'structure_objective_factorial/estimator_check/exact_gate_r4.jsonl'
    G4 = {d['key']: d for d in map(json.loads, (ROOT / SRC).read_text().splitlines()) if 'key' in d and d.get('status') == 'complete'}
    G5 = [d for d in map(json.loads, (ROOT / 'structure_objective_factorial/estimator_check/exact_gate_r5.jsonl').read_text().splitlines()) if d.get('status') == 'complete']
    assert len(G5) == 1 and all((G5[0][k] == G4[G5[0]['key']][k] for k in ('bias_blocks', 'R_unbiased_mean', 'bias_along_exact')))
    assert all((d['blocks'] == 8 for d in G4.values()))
    d = G4['ar4_C384_K92_sh0.2_all']
    put('factorial.gate.ar4.sh02.R', d['R_unbiased_mean'], '.3f')
    put('factorial.gate.ar4.sh02.Rse', d['R_unbiased_se'], '.3f')
    for L in (16, 32, 64, 128):
        assert J(f'structure_objective_factorial/main/done/truth_L{L}.json')['pilot_equal'] is True
    H = 'matched_comparison'
    pd = J(f'{H}/aggregate/prereg_decision_E_m2_L128.json')
    m = re.search('n_better >= (\\d+) of n_planned=(\\d+)', pd['rule'])
    (need, npl) = (int(m.group(1)), int(m.group(2)))
    assert npl == 9 and pd['n_better'] == 5 and (pd['n_better'] < need) and (pd['headline']['contract_seed'] == 0) and (pd['headline']['method'] == 'emu_s1')
    put('matched.reg.need', need, 'w')
    sc = {c: J(f'{H}/contract{c}/score.json') for c in (0, 1, 2)}
    res = {}
    emu_common = []
    gp_common = []
    for c in sc:
        for s in (1, 2, 3):
            p = sc[c]['equilibrium']['pair_contrasts'][f'emu_s{s}__vs__gpfss']['E_m2_L128']
            (lo, hi) = (-p['ci95'][1], -p['ci95'][0])
            res[c, s] = 'emu' if lo > 0 else 'gp' if hi < 0 else 'unres'
            emu_common.append(p['variant_err'])
            gp_common.append(p['comparator_err'])
            if (c, s) == (0, 1):
                assert abs(p['delta'] - pd['headline']['delta_emu_minus_gpfss']) < 1e-12
                put('matched.head.d', -p['delta'], '+.3f')
                put('matched.head.lo', lo, '+.3f')
                put('matched.head.hi', hi, '+.3f')
    pos = {c: sum((-sc[c]['equilibrium']['pair_contrasts'][f'emu_s{s}__vs__gpfss']['E_m2_L128']['delta'] > 0 for s in (1, 2, 3))) for c in sc}
    assert pos == {0: 0, 1: 3, 2: 2}
    for k in ('emu', 'gp', 'unres'):
        put(f'matched.res.{k}', sum((v == k for v in res.values())), 'w')
    assert abs(np.mean(gp_common) - 0.055) < 0.0005
    put('matched.common.emu', np.mean(emu_common), '.3f')
    for L in (64, 128):
        n = 0
        for c in sc:
            q = sc[c]['quench']['summary']
            n += sum((q['m4'][f'Eq_L{L}']['point'] < q[f'emu_s{s}'][f'Eq_L{L}']['point'] for s in (1, 2, 3)))
        put(f'matched.q.L{L}.ds', n, 'w')
    q0 = sc[0]['quench']['summary']
    assert all((q0[f'emu_s{s}']['Eq_L64']['point'] < q0['m4']['Eq_L64']['point'] for s in (1, 2, 3)))
    ke = sum((bool(J(f'{H}/contract{c}/pred/{k}_selection.json')['edge_flags_final']) for c in sc for k in ('m3', 'm3c4')))
    ee = sum((bool(J(f'{H}/contract{c}/pred/emu_s{s}_selection.json')['edge_flags_final']) for c in sc for s in (1, 2, 3)))
    assert ee == 3
    put('matched.kern.edge', ke, 'w')
    SRC = 'matched_comparison/paired_val_nll_r4.json'
    zt = [v['z'] for v in J(SRC)['emu']['table'].values() if v['z'] and v['z'] > 0]
    assert len(zt) == 7 and all((v['n_chains'] == 396 for v in J(SRC)['emu']['table'].values()))
    put('matched.pilot.zmin', min(zt), '.0f')
    put('matched.pilot.zmax', max(zt), '.0f')
    SRC = 'driven_protocols/contract0/score.json'
    SRB = 'baseline_tdgl/contract0/score.json'
    s = J(SRC)['protocols']
    tb = J(SRB)['protocols']
    for (key, pr, mth) in (('r400.m3c4', 'kz_lin_r400_L128', 'm3c4'), ('r1000.relax', 'kz_lin_r1000_L128', 'relax'), ('pulse.m3c4', 'pulse_L128', 'm3c4'), ('hyst.relax', 'hyst_L128', 'relax')):
        put(f'protocols.c.{key}', s[pr]['summary'][mth]['E_m2']['point'], '.3f')
    assert len(s) == 10
    big = [p for p in s if tb[p]['summary']['tdgl']['E_m2']['point'] > max((s[p]['summary'][k]['E_m2']['point'] for k in ('m3', 'm3c4', 'relax', 'fss_t')))]
    assert sorted(set(s) - set(big)) == ['hyst_L128', 'hystslow_L128']
    assert all((s[p]['summary']['m3']['E_m2']['point'] > tb[p]['summary']['tdgl']['E_m2']['point'] for p in ('hyst_L128', 'hystslow_L128')))
    put('protocols.tdgl.nmax', len(big), 'w')
    rel = s['hyst_L128']['cycles']['methods']['relax']['rel_A_m']
    assert abs(rel - 23.57) < 0.005
    put('protocols.r.relax.fold', rel, '.0f')
    SRC = 'driven_protocols_j2/AMENDMENT_A1.json'
    am = J(SRC)
    assert am['registered_decision']['chains'] == 1320 and am['effective_decision']['chains'] == 1980
    assert am['effective_decision']['protocols']['hyst']['window_start'] == 8 and 'no contract, selection' in am['information_at_amendment']
    put('j2.reg.win', am['registered_decision']['protocols']['hyst']['window_start'], 'd')
    ups = [J(f'driven_protocols_j2/contract{c}/protocols/score.json')['primary_result']['ci95'][1] for c in (0, 1, 2)]
    assert max(ups) < -12.4
    ratios = []
    und = 0
    for d in ('contract0', 'contract1', 'contract2'):
        g = J(f'temperature_gradient/{d}/score.json')['geometries']
        Sg = g['gentle']['primary']['summary']
        ratios += [Sg['lea_fair']['E_a']['point'] / Sg[m_]['E_a']['point'] for m_ in ('emu', 'emu_s2', 'emu_s3')]
        ms = g['steep']['method_stationarity']
        und += sum(((ms[k] if isinstance(ms[k], str) else ms[k].get('status')) == 'undetermined' for k in ('m3', 'm3c4')))
    assert len(ratios) == 9 and min(ratios) > 8
    put('gradient.ratio.min', int(np.floor(min(ratios))), 'd')
    put('gradient.ratio.max', int(np.floor(max(ratios))), 'd')
    put('gradient.kern.steep.undet', und, 'w')
    SRC = 'learned_backbones/decision.json'
    ph = J(SRC)['_holm_family']['p_holm']
    assert ph['I9_mpnn'] == 1.0 and ph['I9_dilres'] == 1.0
    put('backbones.x.holm.protocols', 1, 'd')
    from verify.studies import backbones
    W = backbones.values()
    for m_ in ('mpnn', 'emu'):
        put(f'backbones.x.r.p400.{m_}.s1', abs(W[f'backbones.r.p400.{m_}.s1']['v']), '.3f')
    for tag in ('p200', 'p400'):
        assert [abs(W[f'backbones.r.{tag}.mpnn.s{i}']['v']) < abs(W[f'backbones.r.{tag}.emu.s{i}']['v']) for i in (1, 2, 3)] == [True, False, False]
    return V
