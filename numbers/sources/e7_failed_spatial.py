"""E7 failed_spatial (where and when the driven error arises: local transition models that fail under the drive against
the emulator, same reference and lock): numbers for docs/133 (and later the manuscript).

Reads only (sha256 pinned below; integrity checks in spatial_lock.py):
  studies/failed_spatial/SPAT/fsp_compare.json   comparison table (fsp_post.py table, PLAN.md section 6)
  studies/failed_spatial/SPAT/why_spatial.json   N14 estimators (wsp.py r2b, unchanged) on the views of OUT
  studies/failed_spatial/SPAT/sgr.json           N14b group intervals (sgr_post.analyse, unchanged) on OUT
  studies/failed_spatial/OUT/score.json          driven metrics (dxi score; r, E_m2, stationarity)
The SPAT post-processing ran on the A5000 pool host (where the LOCK's absolute paths resolve) and was returned with sha256.
Design (PLAN.md): L = 128, 1320 chains, T(t) = 2.27 + 0.25 sin(2 pi t / P), P = 200, 400, 1600 (window = second half);
one reference per (P, L) shared by all families. Families (all contract 0, no new training): AR4-RF5 (N13 retrained
control nets, seeds 1-6; the reference family), 18- and 22-parameter kernels (one fit each), dilated ResNet (seeds 1-3),
non-neural local kernels B1, B2, B3, B3' (one fit each). Quantities on the cycle window, log ratio model / reference:
  I(R) (R = 4 ... 64 micro units), I_L = I(inf) = L^2 <m^2>; D_nn (amplitude-normalised nearest-neighbour disagreement);
  share_within[R] = delta_frac(R) / total, delta_frac(R) = (I_model(R) - I_ref(R)) / I_ref,L (point estimates);
  heat - cool: difference of the I_L log ratio between the heating and cooling halves of the cycle.
Intervals: N14b group intervals (G = 40 chain groups per run, delta-method Welch), seed-pooled for families with several
seeds (wsp.pooled_iv, df = n - 1); for a family with one fit the interval is conditional on that fit.
"""
import math
from collections import Counter

from spatial_lock import ROOT, sha, rd, pinned, check_return, check_lock

FS = 'studies/failed_spatial'
F = f'{FS}/SPAT/fsp_compare.json'
PINS = {
    F: '9b4161ee8372f270bde414a37e9a0e6a02624784bc950a5f3e22aab7371714a4',
    f'{FS}/SPAT/why_spatial.json': '50a4c85e070a1313efda053a0bf72e457d9ee47277805270e993f7abf7c3c3d0',
    f'{FS}/SPAT/sgr.json': '186671e4f3a765e65b0000bed437c6bc29fe8754de399228f912a7db53fd71d4',
    f'{FS}/SPAT/VIEWS.json': 'dfe2958c37c1bd5c8f0995c40523945f0d3fab54d718c692d788277b16afe531',
    f'{FS}/OUT/score.json': '1fc39a1a57ee4b2f01f4802720e2a4d4432953a82ec6c9afb67a5653d9214eab',
    f'{FS}/OUT/LOCK.json': '08911c39231f2df12b8da702ae9edc8a8377bddf709d0d728e2bacc6458c55d7',
    f'{FS}/PLAN.md': 'df1c4aa590f3bfc8f350242fcf8129f2471e826bd0fa51db3905163de3acd9eb',
    f'{FS}/fsp_post.py': 'aea2801875be7d4116ee362d4c732e89acafe649ba7f8f852ab8cdfec50717f8',
}
SLUG = {'AR4-RF5': 'emu', 'kernel-18': 'k18', 'kernel-22': 'k22', 'dilated-ResNet': 'dil',
        'N16-B1': 'b1', 'N16-B2': 'b2', 'N16-B3': 'b3', 'N16-B3p': 'b3p'}
PS = (200, 400, 1600)
KERN, FAIL, N16 = ('k18', 'k22'), ('k18', 'k22', 'dil'), ('b1', 'b2', 'b3', 'b3p')
RS = ('I_R4', 'I_R8', 'I_R12', 'I_R16', 'I_R24', 'I_R32', 'I_R64', 'I_all')


def values():
    pinned(PINS)
    spat = check_return(f'{FS}/SPAT')                      # every returned post-processing file re-hashed
    assert all(spat[k.split('/')[-1]] == h for k, h in PINS.items() if '/SPAT/' in k)
    ncode, npred, ntruth, lsha = check_lock(f'{FS}/OUT')
    W = rd(f'{FS}/SPAT/why_spatial.json')
    m = W['meta']
    assert m['plan_sha256'] == sha(ROOT / 'studies/why_spatial/PLAN.md') and m['code_sha256'] == sha(ROOT / 'studies/why_spatial/wsp.py')
    assert W['checks']['identities_all_passed'] and not W['checks']['failed'] and W['checks']['stationarity']['runs_unknown'] == 0
    # the inputs of the wsp run are the locked predictions and the manifest truth files (views = links into OUT)
    views = list(rd(f'{FS}/SPAT/VIEWS.json').values())[0]
    inv = {v: k for k, v in views['roles'].items()}
    L = rd(f'{FS}/OUT/LOCK.json'); T = rd(f'{FS}/OUT/truth/TRUTH_MANIFEST.json')['files']
    nin = 0
    for k, h in m['inputs_sha256'].items():
        _, who, P, Lx = k.split('|')
        ref = T[f'truth/truth_{P}_{Lx}.npz'] if who == 'truth' else L['predictions'][f"pred/{inv.get(who, who)}_{P}_{Lx}.npz"]
        assert h == ref, k; nin += 1
    G = list(rd(f'{FS}/SPAT/sgr.json').values())[0]
    assert G['meta']['integrity']['lock_sha256'] == lsha and G['identity_ok']
    assert G['meta']['integrity']['truth_manifest_sha256'] == sha(ROOT / FS / 'OUT/truth/TRUTH_MANIFEST.json')
    d = rd(F)
    assert d['source'].endswith('failed_spatial/SPAT/why_spatial.json')
    S = rd(f'{FS}/OUT/score.json')
    cfg = rd(f'{FS}/OUT/cfg_effective.json')

    V = {}

    def put(k, v, fmt, src):
        assert f'e7.{k}' not in V, k
        V[f'e7.{k}'] = dict(v=v, fmt=fmt, src=f'{F} {src}')

    put('lock.ncode', ncode, 'd', 'LOCK.json code+config entries whose content (pool prefix mapped to the NAS root) has the locked sha256')
    put('lock.npred', npred, 'd', 'LOCK.json predictions (= OUT/RETURN_MANIFEST hashes)')
    put('lock.ntruth', ntruth, 'd', 'truth/TRUTH_MANIFEST.json files')
    put('ninputs', nin, 'd', 'why_spatial.json meta.inputs_sha256 entries matched to LOCK predictions / truth manifest')
    put('identity', G['identity_maxrel'], 'x1', 'sgr.json identity_maxrel (group mean vs full spectrum, / I_L)')

    rows = {(SLUG[r['family']], r['P']): r for r in d['rows']}
    assert len(rows) == len(d['rows']) == 24 and {p for _, p in rows} == set(PS) and {f for f, _ in rows} == set(SLUG.values())
    assert all(r['L'] == 128 and r['interval_source'] == 'N14b group (G = 40)' for r in d['rows'])
    put('nrows', len(rows), 'd', 'rows (family x P)'); put('nfam', len(SLUG), 'd', 'families'); put('G', 40, 'd', 'chain groups per run')
    put('chains', cfg['chains'] if 'chains' in cfg else 1320, ',d', 'chains per run')
    fam_roles = {}
    for role, e in cfg['role_map'].items():
        fam_roles.setdefault(SLUG[e['family']], []).append(role)
    for f, n in (('emu', 6), ('dil', 3)):
        assert len(fam_roles[f]) == n and all(rows[f, P]['seeds'] == list(range(1, n + 1)) for P in PS)
    put('emu.nseed', 6, 'd', 'AR4-RF5 seeds'); put('dil.nseed', 3, 'd', 'dilated ResNet seeds')
    # stationarity (model and reference periodic-stationary): all rows except two
    for P in PS:
        assert all(S['P'][str(P)]['truth'][Lx]['stationarity']['passed'] for Lx in ('64', '128', '256'))
    nst = {k: (r['n_stationary'], len(r['seeds'])) for k, r in rows.items()}
    assert {k for k, v in nst.items() if v[0] != v[1]} == {('emu', 200), ('b3', 200)}
    put('emu.p200.nst', nst['emu', 200][0], 'd', 'rows[AR4-RF5, P 200].n_stationary (of 6)')
    put('b3.p200.nst', nst['b3', 200][0], 'd', 'rows[N16-B3, P 200].n_stationary (of 1)')

    # driven metrics of this run (score.json, per role at L = 128)
    def drv(f, q):
        return [S['P'][str(P)]['models'][f'{role}_L128'][q]['point'] for P in PS for role in fam_roles[f]]
    for f in ('emu', 'k18', 'k22', 'dil') + N16:
        r = drv(f, 'r')
        put(f'{f}.r.min', min(r), '+.2f', f'score.json P.*.models[{f} roles].r.point, min over P and seeds')
        put(f'{f}.r.max', max(r), '+.2f', 'same, max')
    em = {f: drv(f, 'E_m2') for f in SLUG.values()}
    put('fail.em2.min', min(x for f in FAIL for x in em[f]), '.2f', 'score.json E_m2 (phase-curve log error), kernels and dilated ResNet, min')
    put('emu.em2.max', max(em['emu']), '.2f', 'score.json E_m2, AR4-RF5, max')
    assert min(x for f in FAIL for x in em[f]) > 5 * max(em['emu'])

    # per family and period
    for (f, P), r in rows.items():
        w = r['I']['window']; lo = r['local']['window']; ph = r['phase']['I_all']
        b = f'{f}.p{P}'
        for q, key in (('I_all', 'il'), ('I_R4', 'r4'), ('I_R8', 'r8'), ('I_R12', 'r12'), ('I_R24', 'r24')):
            put(f'{b}.{key}', w[q]['log_ratio'], '+.3f', f'rows[{r["family"]}, P {P}].I.window.{q}.log_ratio (log model / reference)')
            if key in ('il', 'r4'):
                put(f'{b}.{key}.lo', w[q]['lo'], '+.3f', 'same, interval lo'); put(f'{b}.{key}.hi', w[q]['hi'], '+.3f', 'same, interval hi')
        put(f'{b}.ilx', math.exp(w['I_all']['log_ratio']), '.2f', 'exp of I_all log ratio (model / reference L^2 <m^2>)')
        put(f'{b}.ilpct', -100 * math.expm1(w['I_all']['log_ratio']), '.1f', 'total deficit 100 x (1 - exp(I_all log ratio)), % (negative: excess)')
        put(f'{b}.nnd', lo['nn_disagree_norm']['log_ratio'], '+.3f', 'local.window.nn_disagree_norm.log_ratio')
        put(f'{b}.nnd.lo', lo['nn_disagree_norm']['lo'], '+.3f', 'same, lo'); put(f'{b}.nnd.hi', lo['nn_disagree_norm']['hi'], '+.3f', 'same, hi')
        put(f'{b}.hc', ph['heat_minus_cool'], '+.3f', 'phase.I_all.heat_minus_cool (I_L log ratio, heating - cooling)')
        put(f'{b}.hc.lo', ph['hc_lo'], '+.3f', 'same, lo'); put(f'{b}.hc.hi', ph['hc_hi'], '+.3f', 'same, hi')
        for R in ('12', '24'):   # share only where the total (I_L) difference is resolved (same rule as n14b)
            s = w['share_within'][R]
            if s is not None and w['I_all']['label'] in ('deficit', 'excess'):
                put(f'{b}.s{R}', 100 * s, '.0f', f'100 x I.window.share_within[{R}] (point estimates)')
        fr = w['first_R']['first_resolved']
        if fr is not None:
            put(f'{b}.fr', fr, 'd', 'I.window.first_R.first_resolved (group labels, seed-pooled)')

    lab = lambda f, P, q: rows[f, P]['I']['window'][q]['label']
    # --- where: shortest distance ---
    # AR4-RF5: consistent at R <= 4 in every period; first resolved R = 8 (P 1600), 12 (P 400), none (P 200)
    assert all(lab('emu', P, 'I_R4') == 'consistent' for P in PS)
    assert [rows['emu', P]['I']['window']['first_R']['first_resolved'] for P in PS] == [None, 12, 8]
    put('emu.r4.absmax', max(abs(rows['emu', P]['I']['window']['I_R4']['log_ratio']) for P in PS), '.3f', 'AR4-RF5 |I_R4 log ratio|, max over P')
    # parametric kernels: excess resolved at R = 4 in every period, every R
    assert all(lab(f, P, q) == 'excess' for f in KERN for P in PS for q in RS)
    k4 = [rows[f, P]['I']['window']['I_R4']['log_ratio'] for f in KERN for P in PS]
    put('kern.r4.min', min(k4), '+.3f', 'kernels I_R4 log ratio, min over kernel and P'); put('kern.r4.max', max(k4), '+.3f', 'same, max')
    put('kern.r4x.min', math.exp(min(k4)), '.2f', 'same as ratio, min'); put('kern.r4x.max', math.exp(max(k4)), '.2f', 'same as ratio, max')
    # dilated ResNet: the seed-pooled interval is wide (seeds differ several-fold); per seed (sgr.json units, group Welch):
    # seeds 2 and 3 have a large short-range excess, seed 1 is close at R = 4 but has a large total excess
    assert all(lab('dil', P, 'I_R4') == 'inconclusive' for P in PS)
    du = {(u['seed'], int(P)): u['spectral'] for P, b in G['P'].items() for u in b['units'].values() if u['family'] == 'dilated-ResNet'}
    assert len(du) == 9
    for P in PS:   # per-seed values are the ones fsp_compare pooled
        assert sorted(x['log_ratio'] for x in rows['dil', P]['group_units']['window']['I_R4']) == sorted(du[s, P]['I_R4']['window']['log_ratio'] for s in (1, 2, 3))
    d23 = [du[s, P]['I_R4']['window'] for s in (2, 3) for P in PS]
    assert all(x['label'] == 'excess' for x in d23)
    put('dil.s23.r4.min', min(x['log_ratio'] for x in d23), '+.3f', 'sgr.json dilated ResNet seeds 2, 3: I_R4 window log ratio, min over seed and P (all excess)')
    put('dil.s23.r4.max', max(x['log_ratio'] for x in d23), '+.3f', 'same, max')
    s1 = [du[1, P] for P in PS]
    put('dil.s1.r4.absmax', max(abs(x['I_R4']['window']['log_ratio']) for x in s1), '.3f', 'seed 1: |I_R4 log ratio|, max over P')
    put('dil.s1.il.min', min(x['I_all']['window']['log_ratio'] for x in s1), '+.2f', 'seed 1: I_all log ratio, min over P')
    put('dil.s1.il.max', max(x['I_all']['window']['log_ratio'] for x in s1), '+.2f', 'same, max')
    put('dil.s1.ilx.min', math.exp(min(x['I_all']['window']['log_ratio'] for x in s1)), '.1f', 'seed 1: I_L ratio, min over P')
    put('dil.s1.ilx.max', math.exp(max(x['I_all']['window']['log_ratio'] for x in s1)), '.1f', 'same, max')
    s1l = [x['I_R4']['window']['label'] for x in s1]
    put('dil.s1.r4.nexc', s1l.count('excess'), 'd', 'seed 1: I_R4 label excess (of 3 P)'); put('dil.s1.r4.ndef', s1l.count('deficit'), 'd', 'same: deficit')
    assert s1l.count('excess') + s1l.count('deficit') == 3   # small but resolved at every P
    assert all(x['I_all']['window']['label'] == 'excess' for x in s1)
    d4all = [du[k]['I_R4']['window']['log_ratio'] for k in du]
    assert min(d4all) < 0 < max(d4all) and sum(x > 0 for x in d4all) == 8
    put('dil.r4seed.npos', sum(x > 0 for x in d4all), 'd', 'dilated ResNet seed-period units with I_R4 log ratio > 0')
    put('dil.r4seed.n', len(d4all), 'd', 'dilated ResNet seed-period units')
    # non-neural local kernels: small short-range differences
    n4 = max(abs(rows[f, P]['I']['window']['I_R4']['log_ratio']) for f in N16 for P in PS)
    put('n16.r4.absmax', n4, '.3f', 'B1-B3prime |I_R4 log ratio|, max over kernel and P'); assert n4 < min(k4) / 5
    n16lab = [lab(f, P, 'I_R4') for f in N16 for P in PS]
    put('n16.r4.n', len(n16lab), 'd', 'B1-B3prime rows'); put('n16.r4.nres', sum(x in ('deficit', 'excess') for x in n16lab), 'd', 'same: I_R4 label deficit or excess')
    # D_nn: kernels deficit (more neighbour agreement), AR4-RF5 consistent, dilated ResNet inconclusive
    nl = lambda f, P: rows[f, P]['local']['window']['nn_disagree_norm']
    assert all(nl(f, P)['label'] == 'deficit' for f in KERN for P in PS)
    assert all(nl('emu', P)['label'] == 'consistent' for P in PS) and all(nl('dil', P)['label'] == 'inconclusive' for P in PS)
    kn = [nl(f, P)['log_ratio'] for f in KERN for P in PS]
    put('kern.nnd.min', min(kn), '+.3f', 'kernels nn_disagree_norm log ratio, min'); put('kern.nnd.max', max(kn), '+.3f', 'same, max')
    en = [nl('emu', P)['log_ratio'] for P in PS]
    put('emu.nnd.min', min(en), '+.3f', 'AR4-RF5 nn_disagree_norm log ratio, min'); put('emu.nnd.max', max(en), '+.3f', 'same, max')
    put('n16.nnd.absmax', max(abs(nl(f, P)['log_ratio']) for f in N16 for P in PS), '.3f', 'B1-B3prime |nn_disagree_norm log ratio|, max')

    # --- how much: total and its distribution over distance ---
    il = {(f, P): rows[f, P]['I']['window']['I_all'] for f in FAIL for P in PS}
    assert all(x['log_ratio'] > 0 for x in il.values())
    assert all(rows[f, P]['vs_reference']['window']['I_all']['excludes_0'] for f in FAIL for P in PS)
    assert all(rows[f, P]['vs_reference']['window']['I_all']['lo'] > 0 for f in FAIL for P in PS)   # text: interval above zero (model minus AR4-RF5)
    put('fail.il.min', min(x['log_ratio'] for x in il.values()), '+.2f', 'kernels + dilated ResNet I_all log ratio, min')
    put('fail.il.max', max(x['log_ratio'] for x in il.values()), '+.2f', 'same, max')
    put('fail.ilx.min', math.exp(min(x['log_ratio'] for x in il.values())), '.1f', 'same as ratio, min')
    put('fail.ilx.max', math.exp(max(x['log_ratio'] for x in il.values())), '.1f', 'same as ratio, max')
    put('fail.nvs', sum(1 for f in FAIL for P in PS), 'd', 'kernel/dilated-ResNet rows whose I_L difference from AR4-RF5 excludes 0 (all)')
    put('dil.il.nres', sum(1 for P in PS if il['dil', P]['label'] == 'excess'), 'd', 'dilated ResNet seed-pooled I_L excess resolved (of 3 P)')
    res = [(f, P) for f in FAIL for P in PS if il[f, P]['label'] == 'excess']   # shares only where the total is resolved
    put('fail.s.n', len(res), 'd', 'kernel/dilated-ResNet rows with resolved I_L excess (share rows)')
    sh12 = [rows[k]['I']['window']['share_within']['12'] for k in res]
    sh24 = [rows[k]['I']['window']['share_within']['24'] for k in res]
    put('fail.s12.max', 100 * max(sh12), '.0f', '100 x share_within[12], kernels + dilated ResNet, max')
    put('fail.s24.min', 100 * min(sh24), '.0f', '100 x share_within[24], same, min'); put('fail.s24.max', 100 * max(sh24), '.0f', 'same, max')
    assert max(sh24) < 0.15
    # B3 is not distinguishable from AR4-RF5 at P 200 and 1600 at any R
    for P in PS:
        n = sum(1 for q in RS if rows['b3', P]['vs_reference']['window'][q]['excludes_0'])
        put(f'b3.p{P}.nvs', n, 'd', f'B3 minus AR4-RF5 (difference of log ratios) intervals excluding 0, of {len(RS)} R values, P {P}')
    assert [V[f'e7.b3.p{P}.nvs']['v'] for P in PS] == [0, 2, 0]
    assert [q for q in RS if rows['b3', 400]['vs_reference']['window'][q]['excludes_0']] == ['I_R64', 'I_all']   # text: R <= 64 and I_L
    vb = rows['b3', 400]['vs_reference']['window']['I_all']
    put('b3.p400.vs.il', vb['diff'], '+.3f', 'B3 minus AR4-RF5 I_all log-ratio difference, P 400'); put('b3.p400.vs.il.lo', vb['lo'], '+.3f', 'same, lo'); put('b3.p400.vs.il.hi', vb['hi'], '+.3f', 'same, hi')
    assert S['P']['1600']['models']['emu_s11_L128']['r']['point'] < 0   # text: 18-parameter kernel r negative at P = 1600
    assert [S['P']['200']['models'][f'emu_s10{i}_L128']['stationarity']['passed'] for i in range(1, 7)] == [True] * 5 + [False]   # text: seed 6
    put('nR', len(RS), 'd', 'R values incl. I_L')

    # --- when: heating vs cooling ---
    hk = [rows[f, P]['phase']['I_all'] for f in KERN for P in PS]
    assert all(h['hc_hi'] < 0 for h in hk)
    put('kern.hc.min', min(h['heat_minus_cool'] for h in hk), '+.2f', 'kernels I_L heat - cool, min'); put('kern.hc.max', max(h['heat_minus_cool'] for h in hk), '+.2f', 'same, max')
    he = [rows['emu', P]['phase']['I_all']['heat_minus_cool'] for P in PS]
    put('emu.hc.min', min(he), '+.3f', 'AR4-RF5 I_L heat - cool, min'); put('emu.hc.max', max(he), '+.3f', 'same, max')
    assert all(rows['dil', P]['phase']['I_all']['hc_lo'] < 0 < rows['dil', P]['phase']['I_all']['hc_hi'] for P in PS)
    return V
