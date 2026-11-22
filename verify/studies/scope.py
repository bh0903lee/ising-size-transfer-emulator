"""Aggregate statements of the main text: loop-area errors over all scored periodic-drive units, the replication table,
gradient robustness contrasts, the merged period-scan range and sign-flipped paired contrasts."""
import json
from verify.common import Missing, results_root
ROOT = results_root()
SEEDS = ('emu', 'emu_s2', 'emu_s3')
DRIVE = {'nn0': 'driven_protocols/contract0', 'nn1': 'driven_protocols/contract1', 'nn2': 'driven_protocols/contract2', 'j0': 'driven_protocols_j2/contract0/protocols', 'j1': 'driven_protocols_j2/contract1/protocols', 'j2': 'driven_protocols_j2/contract2/protocols', 'potts': 'potts/periodic'}
GRAD = {0: 'temperature_gradient/contract0', 1: 'temperature_gradient/contract1', 2: 'temperature_gradient/contract2'}

def J(p):
    return json.loads((ROOT / p / 'score.json').read_text())

def values(level=1):
    V = {}

    def put(k, v, fmt):
        assert f'scope.{k}' not in V
        V[f'scope.{k}'] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt)
    R = {}
    for (tag, path) in DRIVE.items():
        m = J(path)['protocols']['hyst_L128']['cycles']['methods']
        R[tag] = dict(emu=[m[s]['rel_A_m'] for s in SEEDS if 'rel_A_m' in m[s]], fss=m['fss_t'].get('rel_A_m'), ci=[m[s]['rel_A_m_ci95'] for s in SEEDS if 'rel_A_m' in m[s]])
        src = f'{path}/score.json protocols.hyst_L128.cycles.methods'
        put(f'rep.{tag}.nsc', len(R[tag]['emu']), 'd')
        if R[tag]['emu']:
            put(f'rep.{tag}.r.min', min(R[tag]['emu']), '+.3f')
            put(f'rep.{tag}.r.max', max(R[tag]['emu']), '+.3f')
            put(f'rep.{tag}.fss', R[tag]['fss'], '+.2f')
    assert [len(R[t]['emu']) for t in DRIVE] == [3, 0, 2, 3, 3, 3, 3]
    assert R['nn1']['fss'] is None
    allr = [r for t in DRIVE for r in R[t]['emu']]
    nn = R['nn0']['emu'] + R['nn2']['emu']
    j2 = R['j0']['emu'] + R['j1']['emu'] + R['j2']['emu']
    put('drive.nscored', len(allr), 'd')
    put('drive.nplanned', 3 * len(DRIVE), 'd')
    put('drive.nn.nscored', len(nn), 'w')
    put('drive.j2.nscored', len(j2), 'w')
    assert len(allr) == 17 and len(nn) == 5 and (len(j2) == 9)
    assert 0.0295 < min((abs(r) for r in allr)) and max((abs(r) for r in allr)) < 0.1105
    assert all((r < 0 for r in nn)) and all((r < 0 for r in R['potts']['emu']))
    npos = sum((r > 0 for r in j2))
    assert 0 < npos < 9
    put('drive.j2.npos', npos, 'w')
    fss = [R[t]['fss'] for t in DRIVE if R[t]['fss'] is not None]
    assert len(fss) == 6 and min(fss) > 12
    put('drive.fss.min', min(fss), '+.1f')
    put('drive.fss.max', max(fss), '+.1f')
    put('rep.potts.relax', J(DRIVE['potts'])['protocols']['hyst_L128']['cycles']['methods']['relax']['rel_A_m'], '+.2f')
    for (tag, path) in DRIVE.items():
        p = J(path)['protocols']['hyst_L128']['cycles']['primary']
        if 'point' in p:
            assert p['statistic'].startswith('|rel_emu| - |rel_fss_t|')
            src = f'{path}/score.json protocols.hyst_L128.cycles.primary (stored as |r_emu| - |r_FSS|; sign flipped)'
            (c, lo, hi) = (-p['point'], -p['ci95'][1], -p['ci95'][0])
            assert c + p['point'] == 0 and lo + p['ci95'][1] == 0 and (hi + p['ci95'][0] == 0) and (lo < c < hi)
            put(f'rep.{tag}.c', c, '+.2f')
            put(f'rep.{tag}.c.lo', lo, '.2f')
            put(f'rep.{tag}.c.hi', hi, '.2f')
            assert lo > 0
        else:
            assert tag == 'nn1'
    assert min((V[f'scope.rep.{t}.c.lo']['v'] for t in ('j0', 'j1', 'j2'))) > 12.4
    from verify.studies import backbones
    W = backbones.values()
    for (k, kk) in (('', ''), ('.lo', '.hi'), ('.hi', '.lo'), ('.min', '.max'), ('.max', '.min')):
        put(f'con.mpnn.fss{k}', -W[f'backbones.fss.mpnn{kk}']['v'], '+.2f' if k == '' else '.2f')
    assert abs(V['scope.rep.nn0.c']['v'] + W['backbones.fss.emu']['v']) < 1e-12
    assert V['scope.con.mpnn.fss.lo']['v'] > 0
    for (key, xs) in (('drive', allr), ('drive.nn0', R['nn0']['emu']), ('drive.nn2', R['nn2']['emu']), ('drive.j2', j2), ('drive.potts', R['potts']['emu'])):
        put(f'{key}.absmin', min((abs(r) for r in xs)), '.2f')
        put(f'{key}.absmax', max((abs(r) for r in xs)), '.2f')
    m0 = J(DRIVE['nn0'])['protocols']['hyst_L128']['cycles']['methods']
    base = {k: m0[k]['rel_A_m'] for k in ('m3', 'm3c4', 'relax', 'fss_t')}
    assert min(base, key=base.get) == 'm3' and max(base, key=base.get) == 'relax'
    assert abs(base['m3'] - 2.8) < 0.005 and abs(base['relax'] - 23.57) < 0.005 and (abs(base['m3c4'] - 8.38) < 0.005)
    put('drive.fold.min', 1 + base['m3'], '.1f')
    put('drive.fold.max', 1 + base['relax'], '.1f')
    put('drive.nn0.fss.fold', 1 + base['fss_t'], '.1f')
    c2 = J(DRIVE['nn2']); m2 = c2['protocols']['hyst_L128']['cycles']['methods']
    assert [s for s in SEEDS if not m2[s]['stationary_test']['passed']] == ['emu_s3']
    assert J(DRIVE['nn1'])['protocols']['hyst_L128']['cycles']['truth_test']['passed'] is False
    bound = c2['protocols']['hyst_L128']['cycles']['truth_test']['tolerances']['delta_phase']
    put('rep.phase.bound', bound, '.2f')
    if level >= 2:
        from verify import extracts as X
        idx = X.Index(2)
        if 'driven_protocols/contract2' not in idx.rng:
            raise Missing('extracts of driven_protocols/contract2')
        ph = X.replay_run(idx, 'driven_protocols/contract2')['hyst_L128']['methods']['emu_s3']['test']['ci']['phase_change_m'][1]
        put('rep.nn2.s3.phase', ph, '.4f')
        assert ph > bound
    H = {c: J(f'matched_comparison/contract{c}')['equilibrium']['summary'] for c in (0, 1, 2)}
    unit = [H[c][f'emu_s{s}']['E_m2_L128']['point'] for c in H for s in (1, 2, 3)]
    cmean = [sum((H[c][f'emu_s{s}']['E_m2_L128']['point'] for c in H)) / 3 for s in (1, 2, 3)]
    assert abs(min(cmean) - 0.029) < 0.0005 and abs(max(cmean) - 0.035) < 0.0006
    put('h2h.full.unit.min', min(unit), '.3f')
    put('h2h.full.unit.max', max(unit), '.3f')
    put('h2h.full.cmean.min', min(cmean), '.3f')
    put('h2h.full.cmean.max', max(cmean), '.3f')
    (emu_all, lea_all) = ([], [])
    for (c, path) in GRAD.items():
        g = J(path)['geometries']
        S = g['gentle']['primary']['summary']
        e = [S[s]['E_a']['point'] for s in SEEDS]
        src = f'{path}/score.json geometries.gentle.primary.summary'
        put(f'grad.c{c}.emu.min', min(e), '.3f')
        put(f'grad.c{c}.emu.max', max(e), '.3f')
        put(f'grad.c{c}.lea', S['lea_fair']['E_a']['point'], '.3f')
        assert max(e) < S['lea_fair']['E_a']['point'] / 8
        pv = g['gentle']['primary']['paired_vs_classical']['lea_fair']
        assert all((pv[s]['ci95'][0] > 0 for s in SEEDS))
        put(f'grad.c{c}.d', pv['emu']['delta'], '+.3f')
        put(f'grad.c{c}.d.lo', pv['emu']['ci95'][0], '.3f')
        put(f'grad.c{c}.d.hi', pv['emu']['ci95'][1], '.3f')
        emu_all += e
        lea_all.append(S['lea_fair']['E_a']['point'])
    put(f'grad.emu.min', min(emu_all), '.3f')
    put(f'grad.emu.max', max(emu_all), '.3f')
    put(f'grad.lea.min', min(lea_all), '.3f')
    put(f'grad.lea.max', max(lea_all), '.3f')
    assert len(emu_all) == 9
    g0 = J(GRAD[0])['geometries']
    src = f'{GRAD[0]}/score.json geometries'
    rob = {'smooth': g0['gentle']['primary']['paired_vs_classical']['lea_xi']['emu'], 'exact': g0['gentle']['primary']['deltas_vs_ref']['oracle_lea_rms']['E_a'], 'steep': g0['steep']['primary']['paired_vs_classical']['lea_fair']['emu'], 'clamp': g0['clamp_nearTc']['primary']['paired_vs_classical']['lea_fair']['emu']}
    assert J(GRAD[0])['ref'] == 'emu'
    for (k, x) in rob.items():
        assert x['ci95'][0] > 0
        put(f'grad.rob.{k}', x['delta'], '+.3f')
        put(f'grad.rob.{k}.lo', x['ci95'][0], '.3f')
        put(f'grad.rob.{k}.hi', x['ci95'][1], '.3f')
    for (k, t) in (('smooth', 0.048), ('exact', 0.059), ('steep', 0.076), ('clamp', 0.088)):
        assert abs(rob[k]['delta'] - t) < 0.0005
    from verify.studies import xi as driven_xi
    D = driven_xi.values()
    d = json.loads((ROOT / driven_xi.SC).read_text())
    BIGP = driven_xi.BIG
    r128 = [abs(d['P'][str(P)]['models'][m]['r']['point']) for P in BIGP for m in driven_xi.EMU]
    r256 = [abs(d['P'][str(P)]['models']['emu_s1_L256']['r']['point']) for P in BIGP]
    put('scan.l128.absmin', min(r128), '.2f')
    put('scan.l128.absmax', max(r128), '.2f')
    put('scan.l256.absmin', min(r256), '.2f')
    put('scan.l256.absmax', max(r256), '.2f')
    assert abs(100 * min(r128) - D['xi.emu.absr.big.min']['v']) < 1e-09 and abs(100 * max(r256) - D['xi.emu256.absr.max']['v']) < 1e-09
    put('scan.fold', D['xi.Pmax']['v'] // 200, 'd')
    assert D['xi.Pmax']['v'] == 6400
    for P in driven_xi.PS:
        p = d['P'][str(P)]
        assert p['truth']['128']['stationarity']['passed'] is (P >= 400)
        assert p['truth']['256']['stationarity']['passed'] is True
        ok = [p['models'][m]['stationarity']['passed'] for m in driven_xi.EMU]
        assert ok == ([False, False, False] if P == 100 else [True, False, True] if P == 200 else [True, True, True])
        if P in BIGP:
            assert p['models']['emu_s1_L256']['stationarity']['passed'] is False
            assert 0 < D[f'xi.p{P}.l256.n24']['v'] < D[f'xi.p{P}.l256.nphase']['v']
    from verify.studies import family
    F = family.values()
    for L in (32, 64):
        x = F[f'family.amor.L{L}.med']['v']
        assert x > 0 and F[f'family.amor.L{L}.pos']['v'] > F[f'family.amor.L{L}.neg']['v']
        put(f'fam.oram.L{L}.med', -x, 'x1')
        assert V[f'scope.fam.oram.L{L}.med']['v'] + x == 0
    return V
