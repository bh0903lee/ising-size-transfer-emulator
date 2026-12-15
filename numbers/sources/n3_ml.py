"""N3 learned baselines (dilated ResNet 'dilres', GNS-style MPNN 'mpnn') under the head-to-head contract:
numbers for 07_confirmatory.tex (tab:h2h, tab:protocol, sec:i5 and sec:extensions text), the introduction,
discussion, conclusion and doc 113.

Reads only studies/ml_baselines/MAIN_OUT/{decision.json, s0/score_i5.json, i9/score_i9.json, s0/pred/*_selection.json}
and studies/headtohead/MAIN_OUT/s0/pred/emu_s*_selection.json (all frozen-pipeline outputs, final status).
Signs: I5 delta = E_m2,L128(baseline) - E_m2,L128(emulator); I9 delta = |r_baseline| - |r_emulator| (hysteresis
loop area, period 200, L=128); positive favours the emulator. Versus fss_t: |r_unit| - |r_fss_t| (negative favours
the unit). Contract 0 only, model seeds 1-3, baseline seed s paired with emulator seed s.
"""
import json
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
M = 'studies/ml_baselines/MAIN_OUT'
DEC, S5, S9 = f'{M}/decision.json', f'{M}/s0/score_i5.json', f'{M}/i9/score_i9.json'
FAM = ('dilres', 'mpnn')
PROTOS = ['kz_lin_r400_L128', 'kz_lin_r1000_L128', 'kz_lin_r2500_L128', 'kz_lin_r6000_L128', 'pow3_L128',
          'pulse_L128', 'hyst_L128', 'hystslow_L128', 'slowramp_L64', 'smallpulse_L64']


def values():
    dec = json.loads((ROOT / DEC).read_text())
    s5 = json.loads((ROOT / S5).read_text())
    s9 = json.loads((ROOT / S9).read_text())
    assert dec['_status'] == 'final' and dec['_validity'] == {'i5_s0': [], 'i9': []}
    assert dec['_holm_family']['tests'] == ['I5_dilres', 'I5_mpnn', 'I9_dilres', 'I9_mpnn']
    assert s5['frozen_point_reproduction']['passed'] and s5['frozen_point_reproduction']['max_abs_diff'] == 0
    assert s9['frozen_point_reproduction']['passed'] and s9['frozen_point_reproduction']['max_abs_diff'] == 0
    V = {}

    def put(k, v, fmt, src):
        assert f'n3.{k}' not in V, k
        V[f'n3.{k}'] = dict(v=v, fmt=fmt, src=src)

    put('gate.i5', s5['frozen_point_reproduction']['n'], 'd', f'{S5} frozen_point_reproduction.n')
    put('gate.i9', s9['frozen_point_reproduction']['n'], 'd', f'{S9} frozen_point_reproduction.n')

    # ---- primary tests vs the emulator (Holm family of four)
    want = {'I5_dilres': 'emulator better', 'I5_mpnn': 'emulator better',
            'I9_dilres': 'no reliable ordering', 'I9_mpnn': 'no reliable ordering'}
    for t, verdict in want.items():
        d = dec[f'{t}_vs_emu']
        assert d['verdict'] == verdict, (t, d['verdict'])
        task, fam = t.split('_')
        k = f'{task.lower()}.{fam}'
        src = f'{DEC} {t}_vs_emu'
        put(f'{k}.nemu', d['n_emu_better'], 'd', src + ' n_emu_better')
        put(f'{k}.nbase', d['n_baseline_better'], 'd', src + ' n_baseline_better')
        nd = 3 if task == 'I5' else 2
        for i, u in enumerate(d['units'], 1):
            assert u['method'] == f'{fam}_s{i}'
            if u['delta'] is None:
                assert t == 'I9_dilres' and i == 1 and u['status'].startswith('not available')
                continue
            put(f'{k}.s{i}', u['delta'], f'.{nd}f', src + f' units[{i - 1}].delta')
            put(f'{k}.s{i}.lo', u['ci95'][0], f'.{nd}f', src + f' units[{i - 1}].ci95[0]')
            put(f'{k}.s{i}.hi', u['ci95'][1], f'.{nd}f', src + f' units[{i - 1}].ci95[1]')
    for fam in FAM:  # I5: every unit's interval excludes zero on the emulator side
        assert all(u['ci95'][0] > 0 for u in dec[f'I5_{fam}_vs_emu']['units'])
    u9 = dec['I9_mpnn_vs_emu']['units']
    assert u9[0]['ci95'][0] < 0 < u9[0]['ci95'][1] and u9[1]['ci95'][0] > 0 and u9[2]['ci95'][0] < 0 < u9[2]['ci95'][1]
    assert dec['I9_mpnn_vs_emu']['n_baseline_better'] == 1 and u9[0]['delta'] < 0  # 'baseline better' = point < 0 (s1)
    assert all(u['delta'] > 0 for u in dec['I9_dilres_vs_emu']['units'][1:])
    # range of the I9 MPNN paired contrasts over the model seeds (manuscript sec:drive-backbones; added 2026-12-05, existing keys unchanged)
    _d9 = [u['delta'] for u in u9]
    for i, u in enumerate(u9, 1):   # signed three-decimal form for tab:units (same sign convention as the other columns)
        put(f'i9.mpnn.s{i}.sg', u['delta'], '+.3f', f'{DEC} I9_mpnn_vs_emu units[{i - 1}].delta (signed, tab:units)')
    put('i9.mpnn.min', min(_d9), '.2f', f'{DEC} I9_mpnn_vs_emu units[*].delta (min over model seeds)')
    put('i9.mpnn.max', max(_d9), '.2f', f'{DEC} I9_mpnn_vs_emu units[*].delta (max over model seeds)')
    # counts for the discussion (NN contract 0, same convention as g1.h.mpnn.*.d.*: delta > 0 = MPNN farther from the reference)
    put('i9.mpnn.d.n', len(u9), 'd', f'{DEC} I9_mpnn_vs_emu units (count)')
    put('i9.mpnn.d.pos', sum(u['delta'] > 0 for u in u9), 'd', f'{DEC} I9_mpnn_vs_emu units with delta > 0')
    put('i9.mpnn.d.pos.res', sum(u['ci95'][0] > 0 for u in u9), 'd', f'{DEC} I9_mpnn_vs_emu units with ci95 entirely above zero')

    # ---- secondary: vs GP-FSS (I5) and vs time-resolved FSS (I9)
    for fam in FAM:
        g = dec[f'I5_{fam}_vs_gpfss']
        assert g['verdict'] == 'tie or worse' and g['closure_2x'] and not g['insufficient_support']
        assert all(u['delta_gpfss_minus_F'] < 0 and u['ci95'][1] < 0 for u in g['units'])
        r = [u['ratio_F_over_gpfss'] for u in g['units']]
        put(f'gp.{fam}.ratio.min', min(r), '.0f', f'{DEC} I5_{fam}_vs_gpfss units ratio_F_over_gpfss (min)')
        put(f'gp.{fam}.ratio.max', max(r), '.0f', f'{DEC} I5_{fam}_vs_gpfss units ratio_F_over_gpfss (max)')
    P = s9['primaries']
    fo = dec['I9_frozen_official']['primary_result']
    assert abs(fo['point'] - P['frozen']['primary']['point']) < 1e-12
    put('fss.emu', fo['point'], '.2f', f'{DEC} I9_frozen_official.primary_result.point (official I9 result, emulator vs fss_t)')
    put('fss.emu.lo', fo['ci95'][0], '.2f', f'{DEC} I9_frozen_official.primary_result.ci95[0]')
    put('fss.emu.hi', fo['ci95'][1], '.2f', f'{DEC} I9_frozen_official.primary_result.ci95[1]')
    m = P['mpnn_vs_fss_t']
    assert dec['I9_mpnn_vs_fss_t']['verdict'] == 'win' and dec['I9_mpnn_vs_fss_t']['n_better'] == 3
    put('fss.mpnn', m['primary']['point'], '.2f', f'{S9} primaries.mpnn_vs_fss_t.primary.point')
    put('fss.mpnn.lo', m['primary']['ci95'][0], '.2f', f'{S9} primaries.mpnn_vs_fss_t.primary.ci95[0]')
    put('fss.mpnn.hi', m['primary']['ci95'][1], '.2f', f'{S9} primaries.mpnn_vs_fss_t.primary.ci95[1]')
    ds = [u['delta'] for u in m['distribution']['units']]
    assert all(u['ci95'][1] < 0 for u in m['distribution']['units'])
    put('fss.mpnn.min', min(ds), '.2f', f'{S9} primaries.mpnn_vs_fss_t.distribution.units delta (min)')
    put('fss.mpnn.max', max(ds), '.2f', f'{S9} primaries.mpnn_vs_fss_t.distribution.units delta (max)')
    dd = P['dilres_vs_fss_t']['distribution']['units']
    assert dec['I9_dilres_vs_fss_t']['n_better'] == 0 and dd[0]['delta'] is None
    assert all(u['delta'] > 0 and u['ci95'][0] > 0 for u in dd[1:])
    put('fss.dilres.min', min(u['delta'] for u in dd[1:]), '.2f', f'{S9} primaries.dilres_vs_fss_t units 2-3 delta (min)')
    put('fss.dilres.max', max(u['delta'] for u in dd[1:]), '.2f', f'{S9} primaries.dilres_vs_fss_t units 2-3 delta (max)')

    # ---- absolute errors for tab:h2h (contract 0; range over model seeds)
    eq, qs = s5['equilibrium']['summary'], s5['quench']['summary']
    for fam in ('emu',) + FAM:
        ms = [f'{fam}_s{i}' for i in (1, 2, 3)]
        for col in ('E_m2_L64', 'E_U4_L64', 'E_m2_L128', 'E_U4_L128'):
            x = [eq[mm][col]['point'] for mm in ms]
            put(f'h2h.{fam}.{col}.min', min(x), '.3f', f'{S5} equilibrium.summary.{fam}_s*.{col} (min)')
            put(f'h2h.{fam}.{col}.max', max(x), '.3f', f'{S5} equilibrium.summary.{fam}_s*.{col} (max)')
        for col in ('Eq_L64', 'Eq_L128'):
            x = [qs[mm][col]['point'] for mm in ms]
            put(f'h2h.{fam}.{col}.min', min(x), '.3f', f'{S5} quench.summary.{fam}_s*.{col} (min)')
            put(f'h2h.{fam}.{col}.max', max(x), '.3f', f'{S5} quench.summary.{fam}_s*.{col} (max)')
        assert all(eq[mm]['n_cells_L128']['point'] == 18 for mm in ms)
        put(f'h2h.{fam}.fail', sum(eq[mm]['n_fail_L64']['point'] + eq[mm]['n_fail_L128']['point'] for mm in ms), 'd',
            f'{S5} equilibrium.summary.{fam}_s*.n_fail_L64 + n_fail_L128 (sum)')
    put('h2h.gp.E_m2_L128', eq['gpfss']['E_m2_L128']['point'], '.3f', f'{S5} equilibrium.summary.gpfss.E_m2_L128 (contract 0, own 10 points)')
    # mpnn is worse than the emulator but an order of magnitude better than dilres at L=128
    e = lambda f, c: [eq[f'{f}_s{i}'][c]['point'] for i in (1, 2, 3)]
    rat = [b / a for a, b in zip(e('emu', 'E_m2_L128'), e('mpnn', 'E_m2_L128'))]
    put('h2h.mpnn.ratio.min', min(rat), '.1f', f'{S5} E_m2_L128 mpnn_s/emu_s (same seed, min)')
    put('h2h.mpnn.ratio.max', max(rat), '.1f', f'{S5} E_m2_L128 mpnn_s/emu_s (same seed, max)')
    assert max(e('mpnn', 'E_m2_L128')) * 5 < min(e('dilres', 'E_m2_L128'))

    # ---- tab:protocol columns (E_m2 per protocol, range over model seeds)
    assert sorted(s9['protocols']) == sorted(PROTOS)
    emu_lower, mpnn_lower = [], []
    for p in PROTOS:
        S = s9['protocols'][p]['summary']
        for fam in FAM:
            x = [S[f'{fam}_s{i}']['E_m2']['point'] for i in (1, 2, 3)]
            put(f'p.{p}.{fam}.min', min(x), '.3f', f'{S9} protocols.{p}.summary.{fam}_s*.E_m2 (min)')
            put(f'p.{p}.{fam}.max', max(x), '.3f', f'{S9} protocols.{p}.summary.{fam}_s*.E_m2 (max)')
        mean = lambda ms: sum(S[mm]['E_m2']['point'] for mm in ms) / len(ms)
        e, mp = mean(['emu', 'emu_s2', 'emu_s3']), mean([f'mpnn_s{i}' for i in (1, 2, 3)])
        assert e < mean([f'dilres_s{i}' for i in (1, 2, 3)])
        assert all(e < S[k]['E_m2']['point'] for k in S if not k.startswith(('emu', 'mpnn', 'dilres')))
        (emu_lower if e < mp else mpnn_lower).append(p)
    put('p.n', len(PROTOS), 'd', f'{S9} protocols')
    put('p.emulower', len(emu_lower), 'w', f'{S9} protocols where the emulator seed-mean E_m2 < MPNN seed-mean')
    put('p.mpnnlower', len(mpnn_lower), 'w', f'{S9} protocols where the MPNN seed-mean E_m2 < emulator seed-mean')
    # prose names them: the 1000- and 2500-sweep linear ramps and the cubic ramp; both periodic drives favour the emulator
    assert mpnn_lower == ['kz_lin_r1000_L128', 'kz_lin_r2500_L128', 'pow3_L128'], mpnn_lower
    # protocols where the emulator's E_m2 is below the MPNN's in every same-seed pair (robust wins)
    robust = [p for p in PROTOS if all(s9['protocols'][p]['summary'][e]['E_m2']['point'] < s9['protocols'][p]['summary'][f'mpnn_s{i}']['E_m2']['point']
                                       for i, e in zip((1, 2, 3), ('emu', 'emu_s2', 'emu_s3')))]
    assert robust == ['hyst_L128', 'hystslow_L128', 'slowramp_L64'], robust  # prose: both periodic drives and the slow-ramp control
    # loop-area relative error r per seed (period 200 = hyst, period 400 = hystslow)
    for p, tag in (('hyst_L128', 'p200'), ('hystslow_L128', 'p400')):
        Mt = s9['protocols'][p]['cycles']['methods']
        for fam, ms in (('emu', ['emu', 'emu_s2', 'emu_s3']), ('mpnn', [f'mpnn_s{i}' for i in (1, 2, 3)]), ('dilres', [f'dilres_s{i}' for i in (1, 2, 3)])):
            for i, mm in enumerate(ms, 1):
                v = Mt[mm].get('rel_A_m')
                if v is None or v != v:
                    assert (fam, tag, i) == ('dilres', 'p200', 1)
                    continue
                put(f'r.{tag}.{fam}.s{i}', v, '+.3f' if fam != 'dilres' else '+.1f', f'{S9} protocols.{p}.cycles.methods.{mm}.rel_A_m')
            x = [Mt[mm]['rel_A_m'] for mm in ms if Mt[mm].get('rel_A_m') is not None and Mt[mm]['rel_A_m'] == Mt[mm]['rel_A_m']]
            put(f'r.{tag}.{fam}.min', min(x), '+.3f' if fam != 'dilres' else '+.1f', f'{S9} protocols.{p}.cycles.methods.{fam}*.rel_A_m (min)')
            put(f'r.{tag}.{fam}.max', max(x), '+.3f' if fam != 'dilres' else '+.1f', f'{S9} protocols.{p}.cycles.methods.{fam}*.rel_A_m (max)')
            if tag == 'p200' and fam != 'dilres':
                put(f'r.p200.{fam}.absmin', 100 * min(abs(v) for v in x), '.0f', f'{S9} hyst |rel_A_m| (min, percent)')
                put(f'r.p200.{fam}.absmax', 100 * max(abs(v) for v in x), '.0f', f'{S9} hyst |rel_A_m| (max, percent)')
    S = s9['protocols']['hyst_L128']['summary']
    hy = [S[f'mpnn_s{i}']['E_m2']['point'] / S[e]['E_m2']['point'] for i, e in zip((1, 2, 3), ('emu', 'emu_s2', 'emu_s3'))]
    put('p.hyst.ratio.min', min(hy), '.1f', f'{S9} protocols.hyst_L128 E_m2 mpnn_s/emu_s (same seed, min)')
    put('p.hyst.ratio.max', max(hy), '.1f', f'{S9} protocols.hyst_L128 E_m2 mpnn_s/emu_s (same seed, max)')

    # ---- fit diagnostics of the selected checkpoints (not used in any decision)
    sel = {}
    for fam in FAM:
        for i in (1, 2, 3):
            d = json.loads((ROOT / f'{M}/s0/pred/{fam}_s{i}_selection.json').read_text())
            assert d['chosen']['noise'] == 0.0
            sel[f'{fam}_s{i}'] = d
    for i in (1, 2, 3):
        sel[f'emu_s{i}'] = json.loads((ROOT / f'studies/headtohead/MAIN_OUT/s0/pred/emu_s{i}_selection.json').read_text())
    for fam in ('emu',) + FAM:
        x = [sel[f'{fam}_s{i}']['chosen']['val_nll'] for i in (1, 2, 3)]
        put(f'nll.{fam}.min', min(x), '.4f', f'{M}/s0/pred/{fam}_s*_selection.json chosen.val_nll (min)')
        put(f'nll.{fam}.max', max(x), '.4f', f'{M}/s0/pred/{fam}_s*_selection.json chosen.val_nll (max)')
    allnll = [s['chosen']['val_nll'] for s in sel.values()]
    # rank agreement of validation NLL with L=128 equilibrium E_m2 over the nine selected checkpoints
    names = sorted(sel)
    def ranks(v):
        o = sorted(range(len(v)), key=lambda j: v[j]); r = [0] * len(v)
        for k, j in enumerate(o):
            r[j] = k
        return r
    rn = ranks([sel[n]['chosen']['val_nll'] for n in names]); re_ = ranks([eq[n]['E_m2_L128']['point'] for n in names])
    nn = len(names); rho = 1 - 6 * sum((a - b) ** 2 for a, b in zip(rn, re_)) / (nn * (nn * nn - 1))
    put('nll.spearman', rho, '.2f', 'Spearman(val_nll, E_m2_L128) over the nine selected checkpoints (no ties)')
    put('nll.range', max(allnll) - min(allnll), 'x1', 'val_nll range over the nine selected checkpoints')
    nr = [sel[f'{f}_s{i}']['per_noise']['0.02']['score'] / sel[f'{f}_s{i}']['per_noise']['0']['score'] for f in FAM for i in (1, 2, 3)]
    put('noise.ratio.min', min(nr), '.1f', f'{M}/s0/pred/*_selection.json per_noise rollout_val 0.02/0 (min)')
    put('noise.ratio.max', max(nr), '.1f', f'{M}/s0/pred/*_selection.json per_noise rollout_val 0.02/0 (max)')
    return V


if __name__ == '__main__':
    for k, e in values().items():
        print(k, e['v'])
