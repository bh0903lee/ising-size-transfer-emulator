"""Legacy hand-typed result numbers outside S4/S5/S9 (migration of 2026-12-05, Audit re-audit R12): S6f (tab:gate, the
credit window, the lambda pilot), S6b tab:repcontrast unit counts, main-text tab:replication gradient 'Scored' column,
S6e tab:h2h point and failure counts and the prose counts around it, the model-zoo bias floors (S2, S7), the refined
alignment error (S2) and the family context overlap (S6g).

Every input is pinned by sha256 (PIN; legacy_common.pinned). Every value is checked against the text that was typed
before the migration (Rec.put typed=...), so the routing changes no rendered number. Nothing is written.

Key families (prefix lgx):
  lgx.gate.<net>.<ar>.<mm>.{bias,bias.se,R,R.se}   tab:gate rows; net A = original network (exact_gate_r4.jsonl, eight
                                                  blocks of 500 updates), B = independently constructed network
                                                  (verification r4_exact_blocklevel.json); mm = mismatch (shift) 1.0 / 0.2
  lgx.gate.B.ar1.{z2,fz3}                         network B, AR1, mismatch 1.0: block-level mean z^2 and fraction |z| > 3
  lgx.fact.Wtau.min                               min over {microscopic, F3, C4r5} x L in {8, 16} of K_L / max tau_int
                                                  (credit window over the slowest observable; gate/tau_r4.jsonl, 20,000 steps)
  lgx.fact.lam.{0,0.1,0.3,1.0}                    lambda pilot: L = 24 validation R of the best structure (RF5-AR4-H1)
  lgx.rep.grad.c<c>.{nsc,nbetter}                 temperature gradient, gentle profile: emulator seeds with a score / with
                                                  E_a(LEA) - E_a(emu) > 0 (of three)
  lgx.rep.<sys>.nbetter                           period-200 drive: seeds whose |r_FSS| - |r_emu| > 0 (primary_distribution)
  lgx.rep.nn2.nbetter.w                           same for NN contract 2, as a word
  lgx.h2h.*                                       head-to-head grid sizes, failure counts, edge flags, per-contract signs
  lgx.zoo.*                                       minimum calibrated E128 (per cent) of the model zoos
  lgx.tc.v2                                       refined-alignment pooled E_m (per cent), shared/tc decisions.C1_pooled_E_m.v2
  lgx.fam.ctxoverlap                              expected context overlap between seeds within a realization (per cent)
"""
import json

from legacy_common import Rec, pinned

N = 'studies'
H = f'{N}/headtohead/MAIN_OUT'
PIN = {
    f'{N}/factorial/gate/exact_gate_r4.jsonl': '0eefa1c3542f1280a19771ed6e85437528c2c9f53f3d1e9e93baf8fc007c726d',
    f'{N}/verification/factorial/round4/r4_exact_blocklevel.json': '3ec3b89511025c053f85f3df3a48384348f8cd76a308697c072b7244ac191bed',
    f'{N}/factorial/gate/tau_r4.jsonl': '3ac8e4bea6579ff1418f1aad94327f50081606b971d0c30692c8ba4cbee73619',
    f'{N}/factorial/configs/full.json': '9f3f8d09c0bc7c99a425ddd9e0bf2714fc3175b46822799313e7417e4ff26ec9',
    f'{N}/factorial/out_rho_pilot/select/selection.json': 'b8f3d09d000cf6cd44e991ae6e5fa0eec5aa91ede68b86c44f94fb61c07ad2c5',
    f'{N}/protocol/MAIN_OUT/score.json': '9fb394232c94b801b65f4cfaebd265cfb1fc787f092e83b3d7510cd1824e3ba1',
    f'{N}/protocol/REP_OUT_s1/score.json': '328a0ce02153353e74d6bd86f86e4ad306c60531b9d5bf07b918e8a670b2ef9a',
    f'{N}/protocol/REP_OUT_s2/score.json': '847605ff98a5ba4236a84cee7519233cbb972b4c59b284947ee81e714761ff09',
    f'{N}/protocol_j2/I9_OUT_s0/score.json': '400b679326f4396ba8edfa0b0356d582fcaacdfb010c22984d73b6f4626e08cb',
    f'{N}/protocol_j2/I9_OUT_s1/score.json': 'd2172e03e44d7778d064137c97e72913053195aee2ae8a22cbae218e59bff792',
    f'{N}/protocol_j2/I9_OUT_s2/score.json': '1a271f2947eb74d875a7e90865f8c68e9f8b03ca8d86a8a45204fffba4ff282a',
    f'{N}/potts/MAIN_OUT_proto/score.json': 'aafc390343a18d2866eebee8d9be8599d13e20fc533bb52549277c8566d69422',
    f'{N}/inhomog/MAIN_OUT/score.json': '0e7a49b300e81273a41804eead050fc25101f97200e01d26947f8a186d4e8d98',
    f'{N}/inhomog/REP_OUT_s1/score.json': 'e02f072d1e60022cd642d4e1b1a70370d30a2fafee9d9dbcc29db010c51f6bfc',
    f'{N}/inhomog/REP_OUT_s2/score.json': 'd2a44c56d18050d434e53846f842db2ee8ba3405b82dd261ecb674a89cd85ccb',
    f'{H}/s0/score.json': '177999de0500a4a4be0fb8aae6129a06f9d136580d093342ede8072bc5bc04d6',
    f'{H}/s1/score.json': '6ff49d552a663c01a703f1b147db2b8a21e04b004437febf522ccb6acfb37b5f',
    f'{H}/s2/score.json': 'a75c9bcbc5f3d004712c7152a3d3aa0aa51a0528e6913c2d1714ada523e7f27f',
    f'{H}/aggregate/aggregate.json': 'd1bb53dc6c52f953942eef634728b8d1b67e5b54818a14893d19914cf2a9828c',
    f'{H}/s0/pred/emu_s1_selection.json': '489a6ce44c930d75ae29657e4b83c0be55e357cda24e09d4943c660a8cf3dc8d',
    f'{H}/s0/pred/emu_s2_selection.json': '66da248943750ab460b882d1c593cb12ccee5a8fb6a4db90fa00882320d5d938',
    f'{H}/s0/pred/emu_s3_selection.json': '179a0d22c66c6ad514093ea98c11f0f09b73ff5b79fc83aa51a5ed620e87d4bc',
    f'{H}/s1/pred/emu_s1_selection.json': '207d93d91701e93d5099c93316095f7e9b4d77e56663a7cbc113cf1323bb85c4',
    f'{H}/s1/pred/emu_s2_selection.json': '392e7e40f1f913e2c5a34562cc63e6caad8022151aab47907e661d908da46790',
    f'{H}/s1/pred/emu_s3_selection.json': '0a7e15c82ecdd34bda4eec661e83741afb71d94429e74c1741c0bff4123d9106',
    f'{H}/s2/pred/emu_s1_selection.json': 'c57e2fd6f033bcaab6b795df221499fdc157c1e2a317ce88ebb792737ed2f222',
    f'{H}/s2/pred/emu_s2_selection.json': 'f268834efd046a158aad674173dd4fc36d87fd4010d8f23cf5ef136ab3d26bd7',
    f'{H}/s2/pred/emu_s3_selection.json': 'a32f15bc9d98a9c429039ad3d5bee18e29cb248fa91fe9110c2ec823c7e2b9d5',
    f'{N}/ml_baselines/MAIN_OUT/s0/score_i5.json': '9aa1fa052377c10eb60caf0f4369dadbc7b7c7781f3503fc47f03c479e59a649',
    'shared/scale/out_a3/results_NN.json': 'b049e230d14440dd533b7cd5ecc097eee667740aef3b2d53c24957077fa108f1',
    'shared/scale/out_a3b/results_NN.json': '1beb2359dc9f46d0093d2702af70d6f1f5668e4fd2cda2f04b0588ccc82855c4',
    'shared/scale/out_a3/results_J050.json': '21e4c825b6ef5e32b4770e50e77d5bbf06eafce3130cee657d5df2a1395fcade',
    'shared/tc/out_tc/results.json': 'ca3f42ab98c06df4c707de9d7860a4c3a773365ed426ccb7a7ec287c1ed626b4',
    f'{N}/family/out_main/summary.json': 'a11434fb2c1b4a3d859740c0868ad0dff7a1a9f6b4c5f5bbddb088cc9da93cee',
    f'{N}/driven_xi/OUT/score.json': '83f0d1fb082b309bdb217dce009e9986c648b618b17d8729215dc505d0de376a',   # = driven_xi.SHA
}
SEEDS = ('emu', 'emu_s2', 'emu_s3')


def P(p):
    return pinned(p, PIN[p])


def PL(p):
    """pinned JSON-lines file -> list of records"""
    from legacy_common import pinned_text
    return [json.loads(l) for l in pinned_text(p, PIN[p]).splitlines() if l.strip()]


def values():
    R = Rec('lgx')
    put = R.put

    # ------------------------------------------------------------------ tab:gate (S6f), estimator check on the exact system
    SG = f'{N}/factorial/gate/exact_gate_r4.jsonl'
    G4 = {d['key']: d for d in PL(SG) if 'key' in d and d.get('status') == 'complete'}
    assert all(d['blocks'] == 8 for d in G4.values())          # network A: eight blocks (text)
    for ar, K in (('ar1', 82), ('ar4', 92)):
        for mm, typed in (('1.0', None), ('0.2', None)):
            d = G4[f'{ar}_C384_K{K}_sh{mm}_all']
            assert abs(d['R_exact'] - float(mm) ** 2) < 1e-9       # exact R = mismatch^2 (typed '(1)', '(.04)': design)
    T = {('ar1', '1.0'): ('0.001', '0.010', '1.02', '0.04'), ('ar4', '1.0'): ('0.002', '0.032', '0.96', '0.02'),
         ('ar1', '0.2'): ('-0.047', '0.070', '0.129', '0.020'), ('ar4', '0.2'): ('-0.22', '0.09', None, None)}
    for (ar, mm), t in T.items():
        d = G4[f'{ar}_C384_K{82 if ar == "ar1" else 92}_sh{mm}_all']
        k = f'gate.A.{ar}.m{mm.replace(".", "")}'
        nd = len(t[0].split('.')[1])
        put(f'{k}.bias', d['bias_along_exact'], f'.{nd}f', f'{SG} {d["key"]} bias_along_exact', typed=t[0])
        put(f'{k}.bias.se', d['bias_along_exact_se'], f'.{len(t[1].split(".")[1])}f', 'same, bias_along_exact_se (block SE)', typed=t[1])
        if t[2] is not None:   # AR4 at 0.2: R already keyed as gate.ar4.sh02.R/Rse (audit_fixes.py)
            put(f'{k}.R', d['R_unbiased_mean'], f'.{len(t[2].split(".")[1])}f', f'{SG} {d["key"]} R_unbiased_mean', typed=t[2])
            put(f'{k}.R.se', d['R_unbiased_se'], f'.{len(t[3].split(".")[1])}f', 'same, R_unbiased_se', typed=t[3])
    SB = f'{N}/verification/factorial/round4/r4_exact_blocklevel.json'
    g1 = P(SB)['r4_ar1_C384_K82_sh1.0_all']
    assert g1['block_z2_mean'] > g1['block_z2_limit'] and g1['pass_a'] is False
    put('gate.B.ar1.m10.bias', g1['bias'], '+.3f', f'{SB} r4_ar1_C384_K82_sh1.0_all bias', typed='-0.059')
    put('gate.B.ar1.m10.bias.se', g1['bias_se_block'], '.3f', 'same, bias_se_block', typed='0.027')
    put('gate.B.ar1.z2', g1['block_z2_mean'], '.2f', 'same, block_z2_mean (mean z^2 over blocks)', typed='3.97')
    put('gate.B.ar1.fz3', g1['frac_absz_gt3'], '.3f', 'same, frac_absz_gt3', typed='0.078')

    # ------------------------------------------------------------------ credit window in integrated autocorrelation times (S6f)
    ST, SC = f'{N}/factorial/gate/tau_r4.jsonl', f'{N}/factorial/configs/full.json'
    K = {int(k): v for k, v in P(SC)['train']['r1']['K'].items()}
    rat = [K[d['L']] / d['tau_max'] for d in PL(ST) if d['L'] in K]
    assert len(rat) == 6 and all(d['n'] == 20000 for d in PL(ST))   # {micro, F3, C4r5} x L = 8, 16; 20,000 steps (text)
    put('fact.Wtau.min', min(rat), '.1f', f'{SC} train.r1.K over {ST} tau_max (min over micro/F3/C4r5 x L = 8, 16)', typed='6.3')

    # ------------------------------------------------------------------ lambda pilot (S6f, weight of the rollout-statistics term)
    SL = f'{N}/factorial/out_rho_pilot/select/selection.json'
    tb = P(SL)['table']
    arms = ('nllm', 'nllm_r1_rho0.1', 'nllm_r1_rho0.3', 'nllm_r1_rho1.0')
    structs = sorted({v['struct'] for v in tb.values()})
    assert len(structs) == 4
    for s in structs:   # text: validation error decreases monotonically with lambda in every cell
        sc = [tb[f'{s}|{a}']['score'] for a in arms]
        assert all(x > y for x, y in zip(sc, sc[1:])), s
    best = min(structs, key=lambda s: tb[f'{s}|nllm']['score'])
    assert best == 'rf5_ar4_h1'
    for a, lab, typed in zip(arms, ('0', '0.1', '0.3', '1.0'), ('0.416', '0.236', '0.200', '0.189')):
        put(f'fact.lam.{lab}', tb[f'{best}|{a}']['score'], '.3f', f'{SL} table.{best}|{a}.score (L = 24 validation R, one seed)', typed=typed)
    dn = max(abs(tb[f'{s}|{a}']['nll_Tc'] - tb[f'{s}|nllm']['nll_Tc']) for s in structs for a in arms)
    assert dn <= 5e-5   # text: held-out NLL at Tc changes by at most 5e-5 nat/site (a bound, typed as text)

    # ------------------------------------------------------------------ replication unit counts (S6b tab:repcontrast, main tab:replication)
    for c, p in ((0, 'MAIN_OUT'), (1, 'REP_OUT_s1'), (2, 'REP_OUT_s2')):
        sp = f'{N}/inhomog/{p}/score.json'
        g = P(sp)['geometries']['gentle']['primary']
        pv = g['paired_vs_classical']['lea_fair']
        nsc = sum(g['summary'][s]['E_a']['point'] is not None for s in SEEDS)
        nb = sum(pv[s]['delta'] > 0 for s in SEEDS)
        assert all(pv[s]['ci95'][0] > 0 for s in SEEDS)   # text (S6b, m3): positive, interval above zero, in all nine units
        put(f'rep.grad.c{c}.nsc', nsc, 'd', f'{sp} geometries.gentle.primary.summary.emu*.E_a (seeds with a score)', typed='3')
        put(f'rep.grad.c{c}.nbetter', nb, 'd', f'{sp} geometries.gentle.primary.paired_vs_classical.lea_fair.emu*.delta > 0 (seeds)', typed='3')
    for tag, p, typed in (('nn0', 'protocol/MAIN_OUT', '3'), ('nn2', 'protocol/REP_OUT_s2', '2'), ('j0', 'protocol_j2/I9_OUT_s0', '3'),
                          ('j1', 'protocol_j2/I9_OUT_s1', '3'), ('j2', 'protocol_j2/I9_OUT_s2', '3'), ('potts', 'potts/MAIN_OUT_proto', '3')):
        sp = f'{N}/{p}/score.json'
        pd = P(sp)['protocols']['hyst_L128']['cycles']['primary_distribution']
        assert pd['n_units'] == 3
        nb = sum(u['delta'] is not None and u['delta'] < 0 for u in pd['units'])   # stored as |r_emu| - |r_FSS|
        put(f'rep.{tag}.nbetter', nb, 'd', f'{sp} protocols.hyst_L128.cycles.primary_distribution.units: delta < 0 (|r_FSS| - |r_emu| > 0)', typed=typed)
        if tag == 'nn2':
            put('rep.nn2.nbetter.w', nb, 'w', 'same, as a word', typed='two')
    assert P(f'{N}/protocol/REP_OUT_s1/score.json')['protocols']['hyst_L128']['cycles']['primary_distribution']['n_available'] == 0  # 'not scored'

    # ------------------------------------------------------------------ head-to-head (S6e tab:h2h and prose)
    import claim_scope
    cs = claim_scope.values()
    S = {c: P(f'{H}/s{c}/score.json')['equilibrium'] for c in (0, 1, 2)}
    I5 = P(f'{N}/ml_baselines/MAIN_OUT/s0/score_i5.json')['equilibrium']['summary']
    n128 = {S[c]['summary'][m]['n_cells_L128']['point'] for c in S for m in ('emu_s1', 'emu_s2', 'emu_s3', 'm3', 'm3c4')}
    n128 |= {I5[m]['n_cells_L128']['point'] for m in I5 if m.split('_')[0] in ('emu', 'dilres', 'mpnn')}
    assert n128 == {cs['cs.h2h.sup.l128.emu']['v']}   # every learned/kernel row: same full grid at L = 128 (column 'supported points')
    n64 = [S[c]['summary'][m]['n_cells_L64']['point'] for c in S for m in ('emu_s1', 'm3', 'm3c4')]
    assert all(S[c]['summary'][m]['n_cells_L64']['point'] == S[c]['summary']['emu_s1']['n_cells_L64']['point'] for c in S for m in ('emu_s2', 'emu_s3', 'm3', 'm3c4'))
    put('h2h.l64.grid.min', min(n64), 'd', f'{H}/s*/score.json equilibrium.summary.<emu,m3,m3c4>.n_cells_L64 (min over contracts)', typed='24')
    put('h2h.l64.grid.max', max(n64), 'd', 'same (max over contracts)', typed='27')
    assert all(S[c]['support_points']['L128'] == cs['cs.h2h.sup.l128.common']['v'] for c in S)   # GP-FSS own support = common support
    assert sorted(S[c]['support_points']['L64'] for c in S) == [18, 20, 21]   # = cs.h2h.sup.l64.common.min..max
    A = P(f'{H}/aggregate/aggregate.json')['equilibrium']
    for m in ('emu_s1', 'emu_s2', 'emu_s3', 'gpfss', 'm3', 'm3c4'):
        nf = sum(sum(A[m][f'n_fail_L{L}']['per_contract']) for L in (64, 128))
        put(f'h2h.fail.{m.replace("_", "")}', nf, 'd', f'{H}/aggregate/aggregate.json equilibrium.{m}.n_fail_L64/L128.per_contract (sum)', typed='0')
    # signs of Delta_HH (E_m2, L = 128) per contract: pair_contrasts delta is stored as E_emu - E_GP (h2h.head.d flips it)
    sg = {c: [-S[c]['pair_contrasts'][f'emu_s{s}__vs__gpfss']['E_m2_L128']['delta'] for s in (1, 2, 3)] for c in S}
    assert all(x < 0 for x in sg[0]) and all(x > 0 for x in sg[1])   # text: none of contract 0, all three of contract 1
    put('h2h.c2.npos', sum(x > 0 for x in sg[2]), 'w', f'{H}/s2/score.json equilibrium.pair_contrasts.emu_s*__vs__gpfss.E_m2_L128.delta < 0 (units favouring the emulator)', typed='two')
    # edge flags of the nine emulator selections after the grid extension
    fl = [P(f'{H}/s{c}/pred/emu_s{s}_selection.json')['edge_flags_final'] for c in (0, 1, 2) for s in (1, 2, 3)]
    put('h2h.emu.edge', sum(bool(f) for f in fl), 'w', f'{H}/s*/pred/emu_s*_selection.json edge_flags_final non-empty (of nine)', typed='three')
    put('h2h.emu.edge.iter', sum('iters_max' in f for f in fl), 'w', 'same, flag iters_max', typed='two')
    put('h2h.emu.edge.lr', sum('lr_max' in f for f in fl), 'w', 'same, flag lr_max', typed='one')
    assert all(not S[c]['truth_excluded_nonstationary'][f'L{L}'] for c in S for L in (64, 128))   # text: none excluded
    assert all(S[c]['truth_stationarity'][f'L{L}']['nonstationary'] == 0 for c in S for L in (64, 128))
    Q = P(f'{H}/s0/score.json')['quench']['summary']   # text: in contract 0 at L = 64 the emulator beats dynamic scaling in all three seeds
    assert all(Q[f'emu_s{s}']['Eq_L64']['point'] < Q['m4']['Eq_L64']['point'] for s in (1, 2, 3))

    # ------------------------------------------------------------------ model-zoo bias floors (S2 sec:calibration remark, S7 limitation)
    zmin = {}
    for tag, p in (('a3', 'shared/scale/out_a3/results_NN.json'), ('a3b', 'shared/scale/out_a3b/results_NN.json'), ('j050', 'shared/scale/out_a3/results_J050.json')):
        d = P(p); M = d['models']
        assert set(d['gate_set']) <= set(M)
        assert all(sum(M[m]['cells128']) < 0 for m in M)   # text: negative mean signed prediction bias in every model
        zmin[tag] = min(M[m]['E128'] for m in M)
        put(f'zoo.{tag}.minE', 100 * zmin[tag], '.1f', f'{p} min over models of E128 (calibrated L = 128 error, per cent)',
            typed={'a3': '12.1', 'a3b': '13.0', 'j050': '6.6'}[tag])
    put('zoo.nn.minE.int', 100 * min(zmin['a3'], zmin['a3b']), '.0f', 'min of lgx.zoo.a3.minE and lgx.zoo.a3b.minE (per cent, integer; "at least")', typed='12')
    tc = P('shared/tc/out_tc/results.json')['decisions']
    assert tc['C1_pooled_E_m']['v2'] == tc['reference']['v2_L128']['E_m']
    put('tc.v2', 100 * tc['C1_pooled_E_m']['v2'], '.1f', 'shared/tc/out_tc/results.json decisions.C1_pooled_E_m.v2 (35-unit pooled E_m, per cent)', typed='7.6')

    # ------------------------------------------------------------------ family context overlap (S6g)
    co = P(f'{N}/family/out_main/summary.json')['context_overlap']
    assert co['pool_pairs'] == 930 and co['ctx_eval'] == 512
    put('fam.ctxoverlap', 100 * co['expected_overlap'], '.0f', f'{N}/family/out_main/summary.json context_overlap.expected_overlap (per cent)', typed='55')

    # ------------------------------------------------------------------ period scan: MPNN seeds less accurate than every emulator seed (S6c)
    SX = f'{N}/driven_xi/OUT/score.json'
    import driven_xi
    assert driven_xi.SHA == PIN[SX]
    dx = P(SX)['P']
    E = lambda P_, m: dx[str(P_)]['models'][m]['E_m2']['point']
    worse = [s_ for s_ in (1, 2, 3) if all(E(P_, f'mpnn_s{s_}_L128') > max(E(P_, f'emu_s{e}_L128') for e in (1, 2, 3)) for P_ in (100, 200, 400))]
    assert worse == [1, 2]   # text: '(seeds 1 and 2)'
    # sentence-initial 'Two of the three MPNN seeds' stays text (no capitalized word format); asserted here instead
    hi_overlap = all(min(E(P_, f'mpnn_s{s_}_L128') for s_ in (1, 2, 3)) <= max(E(P_, f'emu_s{e}_L128') for e in (1, 2, 3))
                     and min(E(P_, f'emu_s{e}_L128') for e in (1, 2, 3)) <= max(E(P_, f'mpnn_s{s_}_L128') for s_ in (1, 2, 3)) for P_ in (800, 1600, 3200, 6400))
    assert hi_overlap   # text: at P >= 800 the ranges of the two models overlap

    return R.V
