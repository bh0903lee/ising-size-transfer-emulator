import json
import numpy as np
from verify.common import results_root
from verify.extracts import window_mean_m2
ROOT = results_root()
EQ = ROOT / 'potts/equilibrium'
PR = ROOT / 'potts/periodic'
SEQ = 'potts/equilibrium/score.json'
SPR = 'potts/periodic/score.json'

def values(level=1):
    V = {}

    def put(k, v, fmt):
        V[k] = dict(v=float(v) if not isinstance(v, int) else v, fmt=fmt)
    e = json.loads((EQ / 'score.json').read_text())
    pairs = {1: e['deltas_vs_ref']['gpfss'], 2: e['pair_contrasts']['gpfss__vs__emu_s2'], 3: e['pair_contrasts']['gpfss__vs__emu_s3']}
    for (s, d) in pairs.items():
        for L in (64, 128):
            x = d[f'E_m2_L{L}']
            put(f'potts.e.d{L}.s{s}', x['delta'], '+.3f')
            put(f'potts.e.d{L}.s{s}.lo', x['ci95'][0], '.3f')
            put(f'potts.e.d{L}.s{s}.hi', x['ci95'][1], '.3f')
        put(f'potts.e.dU128.s{s}', d['E_U4_L128']['delta'], '+.3f')
    put('potts.e.dU.maxabs', max((abs(d[f'E_U4_L{L}']['delta']) for d in pairs.values() for L in (64, 128))), '.3f')
    for (m, tag) in (('emu_s1', 's1'), ('emu_s2', 's2'), ('emu_s3', 's3'), ('gpfss', 'gp')):
        sm = e['summary'][m]
        for L in (64, 128):
            put(f'potts.e.cells{L}.{tag}', int(sm[f'n_cells_L{L}']['point']), 'd')
        put(f'potts.e.Em2.{tag}', sm['E_m2_L128']['point'], '.3f')
        put(f'potts.e.Em2_64.{tag}', sm['E_m2_L64']['point'], '.3f')
        put(f'potts.e.EU4.{tag}', sm['E_U4_L128']['point'], '.3f')
    put('potts.e.floor128', e['noise_floor']['emu_s1']['L128']['E_m2']['rollout'], '.3f')
    for L in (64, 128):
        p = e['per_T'][f'L{L}']
        t = np.array(p['truth']['m2'])
        st = np.array(p['truth_status'])
        gp = np.array(p['gpfss']['m2'], float)
        common = np.array(p['promised']['gpfss'], bool) & np.isfinite(gp)
        keep = common & (st == 'stationary')
        rel = lambda x: np.abs(x / t - 1)
        put(f'potts.e.ncommon{L}', int(common.sum()), 'd')
        put(f'potts.e.nstat{L}', int(keep.sum()), 'w')
        for s in (1, 2, 3):
            em = np.array(p[f'emu_s{s}']['m2'], float)
            put(f'potts.e.dstat{L}.s{s}', rel(gp)[keep].mean() - rel(em)[keep].mean(), '+.3f')
        if L == 128:
            T = np.array(p['T'])[common]
            put('potts.e.gpTlo', T.min(), '.3f')
            put('potts.e.gpThi', T.max(), '.3f')
    q = json.loads((PR / 'score.json').read_text())['protocols']['hyst_L128']
    prim = json.loads((PR / 'score.json').read_text())['primary_result']
    names = {'emu': 'emu1', 'emu_s2': 'emu2', 'emu_s3': 'emu3', 'fss_t': 'fss', 'relax': 'relax'}
    for (m, tag) in names.items():
        c = q['cycles']['methods'][m]
        big = tag in ('fss', 'relax')
        put(f'potts.p.r.{tag}', c['rel_A_m'], '+.2f' if big else '+.3f')
        put(f'potts.p.r.{tag}.lo', c['rel_A_m_ci95'][0], '.2f' if big else '.3f')
        put(f'potts.p.r.{tag}.hi', c['rel_A_m_ci95'][1], '.2f' if big else '.3f')
        put(f'potts.p.Em2.{tag}', q['summary'][m]['E_m2']['point'], '.2f' if big else '.3f')
        if big:
            put(f'potts.p.fold.{tag}', 1 + c['rel_A_m'], '.0f')
    put('potts.p.floor', q['noise_floor']['E_m2']['rollout'], '.3f')
    for u in prim['distribution_over_units']['units']:
        tag = names[u['method']]
        put(f'potts.p.c.{tag}', u['delta'], '+.2f')
        put(f'potts.p.c.{tag}.lo', u['ci95'][0], '.2f')
        put(f'potts.p.c.{tag}.hi', u['ci95'][1], '.2f')
    dd = [u['delta'] for u in prim['distribution_over_units']['units']]
    put('potts.p.c.spread', max(dd) - min(dd), '.2f')
    proto = q['protocol']
    Tc = proto['T_mid']
    put('potts.p.amp', proto['amp'] / Tc, '.2f')
    W = np.arange(proto['window_start'], proto['n_periods'])
    put('potts.p.Aref.e3', 1000.0 * float(np.mean(np.array(q['cycles']['truth_A_m'])[W])), '.1f')

    if level >= 2:
        run, key = 'potts/periodic', 'hyst_L128'
        wt = window_mean_m2(run, key, 'truth')
        put('potts.p.wm2.truth', wt, '.4f')
        for (m, tag) in (('emu', 'emu1'), ('emu_s2', 'emu2'), ('emu_s3', 'emu3')):
            put(f'potts.p.wm2.{tag}', window_mean_m2(run, key, m), '.4f')
        for (m, tag) in (('fss_t', 'fss'), ('relax', 'relax')):
            put(f'potts.p.wm2.{tag}', window_mean_m2(run, key, m), '.3f')
    emu = ('emu1', 'emu2', 'emu3')
    for (base, fmt, scale) in (('potts.p.Em2', '.3f', 1), ('potts.p.wm2', '.4f', 1)):
        if f'{base}.emu1' not in V:
            continue
        xs = [V[f'{base}.{t}']['v'] for t in emu]
        put(f'{base}.emu.min', min(xs), fmt)
        put(f'{base}.emu.max', max(xs), fmt)
    under = [-100 * V[f'potts.p.r.{t}']['v'] for t in emu]
    put('potts.p.underpct.min', min(under), '.0f')
    put('potts.p.underpct.max', max(under), '.0f')
    if level >= 2:
        w24 = window_mean_m2(run, key, 'small_L24')
        put('potts.p.wm2.L24', w24, '.3f')
        put('potts.p.supp', w24 / wt, '.0f')
        put('potts.p.ratio', wt / w24, '.3f')
    return V
