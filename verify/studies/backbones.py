import json
from pathlib import Path
from verify.common import results_root
ROOT = results_root()
M = 'learned_backbones'
(DEC, S5, S9) = (f'{M}/decision.json', f'{M}/matched/score_i5.json', f'{M}/protocols/score_i9.json')
FAM = ('dilres', 'mpnn')
PROTOS = ['kz_lin_r400_L128', 'kz_lin_r1000_L128', 'kz_lin_r2500_L128', 'kz_lin_r6000_L128', 'pow3_L128', 'pulse_L128', 'hyst_L128', 'hystslow_L128', 'slowramp_L64', 'smallpulse_L64']

def values():
    dec = json.loads((ROOT / DEC).read_text())
    s5 = json.loads((ROOT / S5).read_text())
    s9 = json.loads((ROOT / S9).read_text())
    assert dec['_status'] == 'final' and dec['_validity'] == {'i5_s0': [], 'i9': []}
    assert dec['_holm_family']['tests'] == ['I5_dilres', 'I5_mpnn', 'I9_dilres', 'I9_mpnn']
    assert s5['frozen_point_reproduction']['passed'] and s5['frozen_point_reproduction']['max_abs_diff'] == 0
    assert s9['frozen_point_reproduction']['passed'] and s9['frozen_point_reproduction']['max_abs_diff'] == 0
    V = {}

    def put(k, v, fmt):
        assert f'backbones.{k}' not in V
        V[f'backbones.{k}'] = dict(v=v, fmt=fmt)
    put('gate.matched', s5['frozen_point_reproduction']['n'], 'd')
    put('gate.protocols', s9['frozen_point_reproduction']['n'], 'd')
    want = {'I5_dilres': 'emulator better', 'I5_mpnn': 'emulator better', 'I9_dilres': 'no reliable ordering', 'I9_mpnn': 'no reliable ordering'}
    for (t, verdict) in want.items():
        d = dec[f'{t}_vs_emu']
        assert d['verdict'] == verdict
        (task, fam) = t.split('_')
        k = f"{'matched' if t.startswith('I5_') else 'protocols'}.{fam}"
        src = f'{DEC} {t}_vs_emu'
        put(f'{k}.nemu', d['n_emu_better'], 'd')
        put(f'{k}.nbase', d['n_baseline_better'], 'd')
        nd = 3 if t.startswith('I5_') else 2
        for (i, u) in enumerate(d['units'], 1):
            assert u['method'] == f'{fam}_s{i}'
            if u['delta'] is None:
                assert t == 'I9_dilres' and i == 1 and u['status'].startswith('not available')
                continue
            put(f'{k}.s{i}', u['delta'], f'.{nd}f')
            put(f'{k}.s{i}.lo', u['ci95'][0], f'.{nd}f')
            put(f'{k}.s{i}.hi', u['ci95'][1], f'.{nd}f')
    for fam in FAM:
        assert all((u['ci95'][0] > 0 for u in dec[f'I5_{fam}_vs_emu']['units']))
    u9 = dec['I9_mpnn_vs_emu']['units']
    assert u9[0]['ci95'][0] < 0 < u9[0]['ci95'][1] and u9[1]['ci95'][0] > 0 and (u9[2]['ci95'][0] < 0 < u9[2]['ci95'][1])
    assert dec['I9_mpnn_vs_emu']['n_baseline_better'] == 1 and u9[0]['delta'] < 0
    assert all((u['delta'] > 0 for u in dec['I9_dilres_vs_emu']['units'][1:]))
    for fam in FAM:
        g = dec[f'I5_{fam}_vs_gpfss']
        assert g['verdict'] == 'tie or worse' and g['closure_2x'] and (not g['insufficient_support'])
        assert all((u['delta_gpfss_minus_F'] < 0 and u['ci95'][1] < 0 for u in g['units']))
        r = [u['ratio_F_over_gpfss'] for u in g['units']]
        put(f'gp.{fam}.ratio.min', min(r), '.0f')
        put(f'gp.{fam}.ratio.max', max(r), '.0f')
    P = s9['primaries']
    fo = dec['I9_frozen_official']['primary_result']
    assert abs(fo['point'] - P['frozen']['primary']['point']) < 1e-12
    put('fss.emu', fo['point'], '.2f')
    put('fss.emu.lo', fo['ci95'][0], '.2f')
    put('fss.emu.hi', fo['ci95'][1], '.2f')
    m = P['mpnn_vs_fss_t']
    assert dec['I9_mpnn_vs_fss_t']['verdict'] == 'win' and dec['I9_mpnn_vs_fss_t']['n_better'] == 3
    put('fss.mpnn', m['primary']['point'], '.2f')
    put('fss.mpnn.lo', m['primary']['ci95'][0], '.2f')
    put('fss.mpnn.hi', m['primary']['ci95'][1], '.2f')
    ds = [u['delta'] for u in m['distribution']['units']]
    assert all((u['ci95'][1] < 0 for u in m['distribution']['units']))
    put('fss.mpnn.min', min(ds), '.2f')
    put('fss.mpnn.max', max(ds), '.2f')
    dd = P['dilres_vs_fss_t']['distribution']['units']
    assert dec['I9_dilres_vs_fss_t']['n_better'] == 0 and dd[0]['delta'] is None
    assert all((u['delta'] > 0 and u['ci95'][0] > 0 for u in dd[1:]))
    put('fss.dilres.min', min((u['delta'] for u in dd[1:])), '.2f')
    put('fss.dilres.max', max((u['delta'] for u in dd[1:])), '.2f')
    (eq, qs) = (s5['equilibrium']['summary'], s5['quench']['summary'])
    for fam in ('emu',) + FAM:
        ms = [f'{fam}_s{i}' for i in (1, 2, 3)]
        for col in ('E_m2_L64', 'E_U4_L64', 'E_m2_L128', 'E_U4_L128'):
            x = [eq[mm][col]['point'] for mm in ms]
            put(f'h2h.{fam}.{col}.min', min(x), '.3f')
            put(f'h2h.{fam}.{col}.max', max(x), '.3f')
        for col in ('Eq_L64', 'Eq_L128'):
            x = [qs[mm][col]['point'] for mm in ms]
            put(f'h2h.{fam}.{col}.min', min(x), '.3f')
            put(f'h2h.{fam}.{col}.max', max(x), '.3f')
        assert all((eq[mm]['n_cells_L128']['point'] == 18 for mm in ms))
        put(f'h2h.{fam}.fail', sum((eq[mm]['n_fail_L64']['point'] + eq[mm]['n_fail_L128']['point'] for mm in ms)), 'd')
    put('h2h.gp.E_m2_L128', eq['gpfss']['E_m2_L128']['point'], '.3f')
    e = lambda f, c: [eq[f'{f}_s{i}'][c]['point'] for i in (1, 2, 3)]
    rat = [b / a for (a, b) in zip(e('emu', 'E_m2_L128'), e('mpnn', 'E_m2_L128'))]
    put('h2h.mpnn.ratio.min', min(rat), '.1f')
    put('h2h.mpnn.ratio.max', max(rat), '.1f')
    assert max(e('mpnn', 'E_m2_L128')) * 5 < min(e('dilres', 'E_m2_L128'))
    assert sorted(s9['protocols']) == sorted(PROTOS)
    (emu_lower, mpnn_lower) = ([], [])
    for p in PROTOS:
        S = s9['protocols'][p]['summary']
        for fam in FAM:
            x = [S[f'{fam}_s{i}']['E_m2']['point'] for i in (1, 2, 3)]
            put(f'p.{p}.{fam}.min', min(x), '.3f')
            put(f'p.{p}.{fam}.max', max(x), '.3f')
        mean = lambda ms: sum((S[mm]['E_m2']['point'] for mm in ms)) / len(ms)
        (e, mp) = (mean(['emu', 'emu_s2', 'emu_s3']), mean([f'mpnn_s{i}' for i in (1, 2, 3)]))
        assert e < mean([f'dilres_s{i}' for i in (1, 2, 3)])
        assert all((e < S[k]['E_m2']['point'] for k in S if not k.startswith(('emu', 'mpnn', 'dilres'))))
        (emu_lower if e < mp else mpnn_lower).append(p)
    put('p.n', len(PROTOS), 'd')
    put('p.emulower', len(emu_lower), 'w')
    put('p.mpnnlower', len(mpnn_lower), 'w')
    assert mpnn_lower == ['kz_lin_r1000_L128', 'kz_lin_r2500_L128', 'pow3_L128']
    robust = [p for p in PROTOS if all((s9['protocols'][p]['summary'][e]['E_m2']['point'] < s9['protocols'][p]['summary'][f'mpnn_s{i}']['E_m2']['point'] for (i, e) in zip((1, 2, 3), ('emu', 'emu_s2', 'emu_s3'))))]
    assert robust == ['hyst_L128', 'hystslow_L128', 'slowramp_L64']
    for (p, tag) in (('hyst_L128', 'p200'), ('hystslow_L128', 'p400')):
        Mt = s9['protocols'][p]['cycles']['methods']
        for (fam, ms) in (('emu', ['emu', 'emu_s2', 'emu_s3']), ('mpnn', [f'mpnn_s{i}' for i in (1, 2, 3)]), ('dilres', [f'dilres_s{i}' for i in (1, 2, 3)])):
            for (i, mm) in enumerate(ms, 1):
                v = Mt[mm].get('rel_A_m')
                if v is None or v != v:
                    assert (fam, tag, i) == ('dilres', 'p200', 1)
                    continue
                put(f'r.{tag}.{fam}.s{i}', v, '+.3f' if fam != 'dilres' else '+.1f')
            x = [Mt[mm]['rel_A_m'] for mm in ms if Mt[mm].get('rel_A_m') is not None and Mt[mm]['rel_A_m'] == Mt[mm]['rel_A_m']]
            put(f'r.{tag}.{fam}.min', min(x), '+.3f' if fam != 'dilres' else '+.1f')
            put(f'r.{tag}.{fam}.max', max(x), '+.3f' if fam != 'dilres' else '+.1f')
            if tag == 'p200' and fam != 'dilres':
                put(f'r.p200.{fam}.absmin', 100 * min((abs(v) for v in x)), '.0f')
                put(f'r.p200.{fam}.absmax', 100 * max((abs(v) for v in x)), '.0f')
    S = s9['protocols']['hyst_L128']['summary']
    hy = [S[f'mpnn_s{i}']['E_m2']['point'] / S[e]['E_m2']['point'] for (i, e) in zip((1, 2, 3), ('emu', 'emu_s2', 'emu_s3'))]
    put('p.hyst.ratio.min', min(hy), '.1f')
    put('p.hyst.ratio.max', max(hy), '.1f')
    sel = {}
    for fam in FAM:
        for i in (1, 2, 3):
            d = json.loads((ROOT / f'{M}/matched/pred/{fam}_s{i}_selection.json').read_text())
            assert d['chosen']['noise'] == 0.0
            sel[f'{fam}_s{i}'] = d
    for i in (1, 2, 3):
        sel[f'emu_s{i}'] = json.loads((ROOT / f'matched_comparison/contract0/pred/emu_s{i}_selection.json').read_text())
    for fam in ('emu',) + FAM:
        x = [sel[f'{fam}_s{i}']['chosen']['val_nll'] for i in (1, 2, 3)]
        put(f'nll.{fam}.min', min(x), '.4f')
        put(f'nll.{fam}.max', max(x), '.4f')
    allnll = [s['chosen']['val_nll'] for s in sel.values()]
    names = sorted(sel)

    def ranks(v):
        o = sorted(range(len(v)), key=lambda j: v[j])
        r = [0] * len(v)
        for (k, j) in enumerate(o):
            r[j] = k
        return r
    rn = ranks([sel[n]['chosen']['val_nll'] for n in names])
    re_ = ranks([eq[n]['E_m2_L128']['point'] for n in names])
    nn = len(names)
    rho = 1 - 6 * sum(((a - b) ** 2 for (a, b) in zip(rn, re_))) / (nn * (nn * nn - 1))
    put('nll.spearman', rho, '.2f')
    put('nll.range', max(allnll) - min(allnll), 'x1')
    nr = [sel[f'{f}_s{i}']['per_noise']['0.02']['score'] / sel[f'{f}_s{i}']['per_noise']['0']['score'] for f in FAM for i in (1, 2, 3)]
    put('noise.ratio.min', min(nr), '.1f')
    put('noise.ratio.max', max(nr), '.1f')
    return V
if __name__ == '__main__':
    for (k, e) in values().items():
        print(k, e['v'])
