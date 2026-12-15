"""N14b spatial_groups (chain-group intervals for the spatial decomposition of the emulator's driven error): numbers for
docs/134 (and later the manuscript, section sec:drive-spatial and supplementary sec:spatial).

Reads only (sha256 pinned below; integrity checks in spatial_lock.py):
  studies/spatial_groups/SGR/sgr.json     sgr_post.analyse on OUT (group intervals, seed pooling, real-data null)
  studies/spatial_groups/OUT/score.json   driven metrics (dxi score; r, window <m^2>, stationarity)
and, for the comparison of two independent references of the same protocol, studies/failed_spatial/OUT/score.json.
The SGR post-processing ran on the A5000 pool host (where the LOCK's absolute paths resolve) and was returned with sha256.
Design (PLAN.md): L = 128, 1320 chains in G = 40 disjoint chain groups (33 chains each, initial strata balanced),
T(t) = 2.27 + 0.25 sin(2 pi t / P), P = 200, 400, 1600 (window = second half); one reference per (P, L).
Models: AR4-RF5 retrained controls of the contract-matched study (seeds 1-6, family 'emu') and the AR4-RF5 nets of the
period scan / N14 (seeds 1-3, family 'emuifive'), all contract 0.
Quantities (N14's, wsp.spec_quants unchanged): I(R), I_L = L^2 <m^2>, S(k) shells (k = 2 pi j / L), shell increments and
delta_frac(R) = (I_model(R) - I_ref(R)) / I_ref,L. Unit interval: log ratio +- t_nu se, delta method per run over the
40 groups, Welch-Satterthwaite nu; family: wsp.pooled_iv (mean +- t_{n-1} sqrt(sd^2/n + se_ref^2)).
first_resolved = smallest R whose label is deficit or excess. Real-data null: the reference's 40 groups split 20 / 20,
50 random splits, false-positive rate of the I(R) labels.
"""
import json
import math
import statistics

from spatial_lock import ROOT, sha, rd, pinned, check_return, check_lock

SG = 'studies/spatial_groups'
# independent verification 2026-12-09: real-data null re-measured with 2000 random 20/20 splits (both studies)
VLOG = 'studies/verification/e7_n14b_20261209/v4_null_width.log'
F = f'{SG}/SGR/sgr.json'
PINS = {
    F: '1c00ebbae473349c2e9ee55f0434a658f9ddb7db3bd83d674c9081c6744d5c3d',
    f'{SG}/OUT/score.json': 'b40036e6c1f8940ad96d3a6a80c8f69612e9b419c5105a5cb191de1ea7734524',
    f'{SG}/OUT/LOCK.json': '776856dc22a39a5b97a9dd816305852d364a3f921d1d16d5b663b964c9142a5b',
    f'{SG}/PLAN.md': '8b6ae4ba26ffdcfbc95d030a35eddb588ae155bdb5b5f48361a9958b24dcd251',
    f'{SG}/sgr_post.py': 'ce27bf10037cc69827854ceedba58848ca1f3208961fc8132de9286552a7c3f1',
    'studies/failed_spatial/OUT/score.json': '1fc39a1a57ee4b2f01f4802720e2a4d4432953a82ec6c9afb67a5653d9214eab',
    'studies/failed_spatial/SPAT/fsp_compare.json': '9b4161ee8372f270bde414a37e9a0e6a02624784bc950a5f3e22aab7371714a4',
    VLOG: 'b09701422b24d33aed6f2e59cb877cf7af368a76a491d3e7ada795bec91ff5d1',
}
PS = ('200', '400', '1600')
FAM = {'emu': 'emu', 'emuifive': 'i5'}
RL = (4, 8, 12, 16, 24, 32, 64)


def values():
    pinned(PINS)
    sgr_files = check_return(f'{SG}/SGR')
    assert sgr_files['sgr.json'] == PINS[F]
    ncode, npred, ntruth, lsha = check_lock(f'{SG}/OUT')
    d = rd(F)
    m = d['meta']
    assert m['integrity']['lock_sha256'] == lsha and m['integrity']['truth_manifest_sha256'] == sha(ROOT / SG / 'OUT/truth/TRUTH_MANIFEST.json')
    assert m['wsp_sha256'] == sha(ROOT / 'studies/why_spatial/wsp.py') and m['G'] == 40 and m['L'] == 128 and tuple(m['R_list']) == RL
    assert d['identity_ok'] and set(d['P']) == set(PS)
    S = rd(f'{SG}/OUT/score.json')
    S7 = rd('studies/failed_spatial/OUT/score.json')
    V = {}

    def put(k, v, fmt, src):
        assert f'n14b.{k}' not in V, k
        V[f'n14b.{k}'] = dict(v=v, fmt=fmt, src=f'{F} {src}')

    put('lock.ncode', ncode, 'd', 'LOCK.json code+config entries whose content (pool prefix mapped to the NAS root) has the locked sha256')
    put('lock.npred', npred, 'd', 'LOCK.json predictions (= OUT/RETURN_MANIFEST hashes)')
    put('identity', d['identity_maxrel'], 'x1', 'identity_maxrel (group mean vs full spectrum, / I_L)')
    put('G', m['G'], 'd', 'meta.G (chain groups per run)'); put('gsize', 1320 // m['G'], 'd', 'chains per group')
    U = {P: d['P'][P]['units'] for P in PS}
    assert all(len(U[P]) == 9 for P in PS)
    put('nunits', 9, 'd', 'model units per period (6 + 3 seeds)')
    put('nunits.all', sum(len(U[P]) for P in PS), 'd', 'model units over the three periods')

    # reference stationarity (score.json truth L = 128): P = 200 is a finite-window response, 400 and 1600 periodic-stationary
    rst = {P: d['P'][P]['reference']['stationary'] for P in PS}
    assert rst == {'200': False, '400': True, '1600': True}
    assert all(S['P'][P]['truth']['128']['stationarity']['passed'] == rst[P] for P in PS)
    assert all(S['P'][P]['truth'][Lx]['stationarity']['passed'] for P in PS for Lx in ('64', '256'))   # text: L = 64, 256 references stationary
    put('ref.nst', sum(rst.values()), 'd', 'periods whose L = 128 reference is periodic-stationary (400 and 1600)')
    # model stationarity
    assert [u['role'] for u in U['200'].values() if not u['stationary']] == ['emu_s101'] and all(u['stationary'] for P in ('400', '1600') for u in U[P].values())
    # P = 200 is borderline between runs: the E7 reference of the same protocol passes, and there the non-stationary seed
    # of the same six nets is seed 6 (here seed 1)
    assert S7['P']['200']['truth']['128']['stationarity']['passed'] is True
    assert [i for i in range(1, 7) if not S7['P']['200']['models'][f'emu_s10{i}_L128']['stationarity']['passed']] == [6]

    # family (seed-pooled) results, window
    for P in PS:
        for fam, f in FAM.items():
            Fm = d['P'][P]['families'][fam]
            w = Fm['spectral']['window']; b = f'{f}.p{P}'
            put(f'{b}.n', len(Fm['seeds']), 'd', f'P.{P}.families.{fam}.seeds')
            for R in RL:
                put(f'{b}.r{R}', w[f'I_R{R}']['mean'], '+.3f', f'P.{P}.families.{fam}.spectral.window.I_R{R}.mean (seed-pooled log ratio)')
            for q, k in (('I_R4', 'r4'), ('I_R8', 'r8'), ('I_R12', 'r12'), ('I_all', 'il')):
                put(f'{b}.{k}.lo', w[q]['lo'], '+.3f', f'same {q}, lo'); put(f'{b}.{k}.hi', w[q]['hi'], '+.3f', f'same {q}, hi')
            put(f'{b}.il', w['I_all']['mean'], '+.3f', f'P.{P}.families.{fam}.spectral.window.I_all.mean')
            put(f'{b}.ilpct', -100 * math.expm1(w['I_all']['mean']), '.1f', 'total deficit 100 x (1 - exp(I_all log ratio)), %')
            fr = Fm['first_R']['window']['first_resolved']
            if fr is not None:
                put(f'{b}.fr', fr, 'd', f'P.{P}.families.{fam}.first_R.window.first_resolved')
    lab = lambda P, fam, q: d['P'][P]['families'][fam]['spectral']['window'][q]['label']
    # text: at the two stationary periods both families are consistent at R <= 8 and in deficit from R = 12 (emu) / 16 (i5) on
    for P in ('400', '1600'):
        assert lab(P, 'emu', 'I_R4') == lab(P, 'emu', 'I_R8') == 'consistent' and d['P'][P]['families']['emu']['first_R']['window']['first_resolved'] == 12
        assert all(lab(P, 'emu', f'I_R{R}') == 'deficit' for R in (12, 16, 24, 32, 64))
        mr = [d['P'][P]['families']['emu']['spectral']['window'][f'I_R{R}']['mean'] for R in RL]
        assert all(x > y for x, y in zip(mr, mr[1:]))   # text: the deficit grows with R up to R = 64
        assert all(lab(P, 'emuifive', f'I_R{R}') == 'consistent' for R in (4, 8)) and d['P'][P]['families']['emuifive']['first_R']['window']['first_resolved'] == 16
    assert lab('1600', 'emu', 'I_all') == lab('1600', 'emuifive', 'I_all') == lab('400', 'emu', 'I_all') == 'deficit'
    assert all(d['P']['200']['families'][f]['first_R']['window']['first_resolved'] is None for f in FAM)
    sr = [abs(d['P'][P]['families'][f]['spectral']['window'][q]['mean']) for P in ('400', '1600') for f in FAM for q in ('I_R4', 'I_R8')]
    put('short.absmax', max(sr), '.3f', '|seed-pooled log ratio| at R = 4 and 8, both families, P = 400 and 1600, max')

    # per seed: every unit resolves a difference at R <= 8, with seed-dependent sign at R = 4
    fr_u = [u['first_R']['window']['first_resolved'] for P in PS for u in U[P].values()]
    assert all(x is not None and x <= 8 for x in fr_u)
    put('seed.fr.le8', len(fr_u), 'd', 'units whose own (group Welch) first_resolved <= 8 (all units, three periods)')
    put('seed.fr.r4', sum(1 for x in fr_u if x == 4), 'd', 'same, first_resolved = 4')
    for P in ('400', '1600'):
        labs = [u['spectral']['I_R4']['window']['label'] for u in U[P].values()]
        put(f'p{P}.r4.nexc', labs.count('excess'), 'd', f'P {P}: units with I_R4 excess'); put(f'p{P}.r4.ndef', labs.count('deficit'), 'd', 'same: deficit')
        assert labs.count('excess') >= 2 and labs.count('deficit') >= 4
    # share of the total I_L deficit within R <= 24 (per unit with resolved I_L deficit; point estimates)
    for P in ('400', '1600'):
        sh = []
        for u in U[P].values():
            il = u['spectral']['I_all']['window']
            if il['label'] == 'deficit':
                sh.append(u['delta_frac']['window']['24']['frac'] / math.expm1(il['log_ratio']))
        put(f'p{P}.s24.n', len(sh), 'd', f'P {P}: units with resolved I_L deficit')
        put(f'p{P}.s24.min', 100 * min(sh), '.0f', '100 x delta_frac(24) / (exp(I_all log ratio) - 1), min'); put(f'p{P}.s24.max', 100 * max(sh), '.0f', 'same, max')
        if P == '1600':
            assert max(sh) < 0.25
        else:
            assert 0.35 < min(sh) and max(sh) < 0.6

    # interval width against the N14 half-split interval (median over the 9 units, per R) and the real-data null
    for P in PS:
        med = [statistics.median([u['spectral'][f'I_R{R}']['window']['width_ratio'] for u in U[P].values() if u['spectral'][f'I_R{R}']['window'].get('width_ratio') is not None]) for R in RL]
        put(f'p{P}.wr.min', min(med), '.2f', f'P {P}: median over units of group / half-split interval width, min over R')
        put(f'p{P}.wr.max', max(med), '.2f', 'same, max over R')
        nh = d['P'][P]['reference']['null_halves']
        assert nh['n_splits'] == 50 and nh['groups_per_half'] == 20
        put(f'p{P}.null.fp.max', max(nh['I_R_false_positive_rate'].values()), '.2f', f'P {P}: real-data null, max over R of the I(R) label false-positive rate (nominal 0.05)')
        put(f'p{P}.null.band', nh['band_familywise_rate'], '.2f', 'same: simultaneous band family-wise rate'); put(f'p{P}.null.bin', nh['pointwise_bin_rate'], '.3f', 'same: pointwise bin rate')
    for P in PS:
        wu = [u['spectral'][f'I_R{R}']['window']['width_ratio'] for u in U[P].values() for R in RL]
        assert None not in wu and len(wu) == 63
        put(f'p{P}.wru.min', min(wu), '.2f', f'P {P}: unit width ratio (group / half-split), min over units and R')
        put(f'p{P}.wru.max', max(wu), '.2f', 'same, max'); put(f'p{P}.wru.ngt1', sum(x > 1 for x in wu), 'd', 'same: number > 1')
        put(f'p{P}.wru.n', len(wu), 'd', 'same: number of unit-R entries')
    put('gdf', m['G'] - 1, 'd', 'degrees of freedom per run of the group variance (G - 1); the half-split has 1')
    put('null.mcse', math.sqrt(0.05 * 0.95 / 50), '.2f', 'binomial MC standard error of a rate 0.05 from 50 splits (splits overlap: lower bound)')
    v2k = {'fp': [], 'bin': []}
    for line in (ROOT / VLOG).read_text().splitlines():
        if 'null (N=2000)' in line:
            body = line.split('I(R) FP')[1]
            v2k['fp'] += [float(t.split(':')[1]) for t in body.split('I_L')[0].split()]
            v2k['bin'].append(float(body.split('bin-pointwise')[1]))
    assert len(v2k['fp']) == 42 and len(v2k['bin']) == 6
    put('null2k.fp.min', min(v2k['fp']), '.2f', f'{VLOG}: I(R) false-positive rate, 2000 splits, both studies, min over P and R')
    put('null2k.fp.max', max(v2k['fp']), '.2f', 'same, max')
    put('null2k.bin.min', min(v2k['bin']), '.2f', 'same: pointwise bin rate, min'); put('null2k.bin.max', max(v2k['bin']), '.2f', 'same, max')
    fp = [x for P in PS for x in d['P'][P]['reference']['null_halves']['I_R_false_positive_rate'].values()]
    put('null.fp.min', min(fp), '.2f', 'real-data null I(R) false-positive rate, min over P and R'); put('null.fp.max', max(fp), '.2f', 'same, max')
    put('null.nsplit', 50, 'd', 'random 20/20 splits of the reference groups')

    # S(k) shells, family emu, window: j = 1 (wavelength L) deficit at 400 and 1600, j = 3..8 excess at every stationary P
    for P in ('400', '1600'):
        sk = d['P'][P]['families']['emu']['sk']['window']
        assert sk['1']['label'] == 'deficit' and all(sk[j]['label'] == 'excess' for j in ('3', '4', '6', '8'))
        put(f'p{P}.sk1', sk['1']['mean'], '+.3f', f'P {P}: families.emu.sk.window[j = 1].mean (log ratio)')
        put(f'p{P}.sk1.lo', sk['1']['lo'], '+.3f', 'same, lo'); put(f'p{P}.sk1.hi', sk['1']['hi'], '+.3f', 'same, hi')
        mid = [sk[j]['mean'] for j in ('3', '4', '6', '8')]
        put(f'p{P}.sk2', sk['2']['mean'], '+.3f', f'P {P}: families.emu.sk.window[j = 2].mean')
        if P == '1600':
            assert sk['2']['label'] == 'excess' and sk['2']['mean'] == max(v['mean'] for v in sk.values())   # j = 2: largest excess
        put(f'p{P}.skmid.min', min(mid), '+.3f', 'same, j = 3, 4, 6, 8: min'); put(f'p{P}.skmid.max', max(mid), '+.3f', 'same, max')

    # heating - cooling of the I_L log ratio (per unit, welch_loglin)
    for P in PS:
        h = [u['heat_minus_cool']['I_all'] for u in U[P].values()]
        put(f'p{P}.hc.min', min(x['log_ratio'] for x in h), '+.3f', f'P {P}: units heat_minus_cool.I_all.log_ratio, min')
        put(f'p{P}.hc.max', max(x['log_ratio'] for x in h), '+.3f', 'same, max')
        put(f'p{P}.hc.nres', sum(1 for x in h if x['label'] in ('deficit', 'excess')), 'd', 'same: interval excludes 0')
    assert all(u['heat_minus_cool']['I_all']['log_ratio'] < 0 for P in ('200', '400') for u in U[P].values())
    assert all(u['heat_minus_cool']['I_all']['log_ratio'] > 0 for u in U['1600'].values())

    # two independent references of the same protocol: this study vs E7 failed_spatial (the same six AR4-RF5 nets)
    L7, L14 = (json.loads(rd(p)['note']) for p in ('studies/failed_spatial/OUT/LOCK.json', f'{SG}/OUT/LOCK.json'))   # note is a JSON string
    assert all(L7['net_sha256'][f'emu_s10{i}'] == L14['net_sha256'][f'emu_s10{i}'] for i in range(1, 7))
    for P in PS:
        a, b = S['P'][P]['truth']['128']['m2w'], S7['P'][P]['truth']['128']['m2w']
        z = (b['point'] - a['point']) / math.hypot(a['sd'], b['sd'])
        put(f'xref.p{P}.m2w', a['point'], '.4f', f'score.json P.{P}.truth.128.m2w.point (this reference, window <m^2>)')
        put(f'xref.p{P}.m2w.e7', b['point'], '.4f', f'failed_spatial score.json P.{P}.truth.128.m2w.point')
        put(f'xref.p{P}.dpct', 100 * (b['point'] / a['point'] - 1), '+.1f', 'E7 / N14b reference window <m^2> - 1, %')
        put(f'xref.p{P}.z', z, '+.1f', 'difference / sqrt(sd_a^2 + sd_b^2) (chain-bootstrap SDs)')
    for P in PS:
        a, b = S['P'][P]['truth']['128']['A'], S7['P'][P]['truth']['128']['A']
        put(f'xref.p{P}.apct', 100 * (b['point'] / a['point'] - 1), '+.1f', 'E7 / N14b reference loop area A - 1, % (r is relative to A)')
        put(f'xref.p{P}.az', (b['point'] - a['point']) / math.hypot(a['sd'], b['sd']), '+.1f', 'same, z (chain-bootstrap SDs)')
    # the same six nets against the two references, seed-pooled window log ratios (E7 from fsp_compare.json)
    E7 = [r for r in rd('studies/failed_spatial/SPAT/fsp_compare.json')['rows'] if r['family'] == 'AR4-RF5' and r['P'] == 1600][0]['I']['window']
    Fm = d['P']['1600']['families']['emu']
    dd = [E7[f'I_R{R}']['log_ratio'] - Fm['spectral']['window'][f'I_R{R}']['mean'] for R in RL] + [E7['I_all']['log_ratio'] - Fm['spectral']['window']['I_all']['mean']]
    assert all(x < 0 for x in dd) and all(abs(x) < abs(y) for x, y in zip(dd, dd[1:]))   # same sign at every R, growing with R
    put('xref.p1600.d4', dd[0], '+.4f', 'E7 minus N14b seed-pooled log ratio, same six nets, P 1600, R = 4')
    put('xref.p1600.dil', dd[-1], '+.3f', 'same, I_L')
    pct = [-100 * math.expm1(Fm['spectral']['window']['I_all']['mean']), -100 * math.expm1(E7['I_all']['log_ratio'])]
    put('both.p1600.ilpct.min', min(pct), '.1f', 'total deficit of the six nets at P 1600, the two references: min'); put('both.p1600.ilpct.max', max(pct), '.1f', 'same, max')
    frs = [Fm['first_R']['window']['first_resolved'], E7['first_R']['first_resolved']]
    assert sorted(frs) == [8, 12]
    put('both.p1600.fr.min', min(frs), 'd', 'first resolved R of the six nets at P 1600, the two references: min'); put('both.p1600.fr.max', max(frs), 'd', 'same, max')
    assert abs(V['n14b.xref.p1600.z']['v']) > 3 and all(abs(V[f'n14b.xref.p{P}.z']['v']) < 2 for P in ('200', '400'))
    rE = [S['P'][P]['models'][f'emu_s10{i}_L128']['r']['point'] for P in ('1600',) for i in range(1, 7)]
    r7 = [S7['P'][P]['models'][f'emu_s10{i}_L128']['r']['point'] for P in ('1600',) for i in range(1, 7)]
    put('xref.p1600.r.min', min(rE), '+.3f', 'score.json P.1600 emu_s101-106 r, min'); put('xref.p1600.r.max', max(rE), '+.3f', 'same, max')
    put('xref.p1600.r7.min', min(r7), '+.3f', 'failed_spatial score.json same nets, r, min'); put('xref.p1600.r7.max', max(r7), '+.3f', 'same, max')
    return V
