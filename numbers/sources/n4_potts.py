"""N4 (2D three-state Potts) numbers for the manuscript (07_confirmatory.tex Potts paragraph, tab:potts) and doc 109.

Reads only the locked scoring outputs and the locked pred/truth arrays:
  studies/potts/MAIN_OUT_eq/score.json     summary, deltas_vs_ref (gpfss vs emu_s1), pair_contrasts (vs emu_s2/s3),
                                                per_T (truth_status, promised, m2), noise_floor
  studies/potts/MAIN_OUT_proto/score.json  protocols.hyst_L128.{summary, noise_floor, cycles.methods, cycles.truth_A_m},
                                                primary_result
  studies/potts/MAIN_OUT_proto/{truth,pred}/*_hyst_L128.npz, pred/small_hyst_L24.npz   window-mean m^2 only
Post-hoc stationary-cell restriction (audit/recent_results_20261106 R01/R04): common promised cells whose frozen
truth_status is 'stationary'; contrast = mean|m2_gp/m2_ref - 1| - mean|m2_emu/m2_ref - 1| (same E_m2 as the scorer).
Key prefix n4.e = equilibrium, n4.p = periodic driving; seeds 1..3 = emu_s1..s3 (protocol: emu, emu_s2, emu_s3).
"""
import json
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
EQ = ROOT / 'studies/potts/MAIN_OUT_eq'
PR = ROOT / 'studies/potts/MAIN_OUT_proto'
SEQ = 'studies/potts/MAIN_OUT_eq/score.json'
SPR = 'studies/potts/MAIN_OUT_proto/score.json'


def values():
    """Potts dataset 1 (contract 0): keys n4.*."""
    V = dataset_values(EQ, PR, SEQ, SPR, 'n4')
    # restricted to the stationary common grid points every positive contrast shrinks (asserted for all three datasets in
    # potts_c12.py, which also carries the statements about the three Potts datasets together)
    g = lambda k: V[k]['v']
    assert all(g(f'n4.e.dstat{L}.s{s}') < g(f'n4.e.d{L}.s{s}') for L in (64, 128) for s in (1, 2, 3) if g(f'n4.e.d{L}.s{s}') > 0)
    return V


def dataset_values(EQ, PR, SEQ, SPR, pre):
    """Keys <pre>.e.* / <pre>.p.* of one Potts dataset (same definitions for every dataset; potts_c12.py calls this for
    datasets 2 and 3 with the potts_c12 output directories)."""
    V = {}

    def put(k, v, fmt, src):
        assert k.startswith('n4.')
        k = pre + k[2:]
        V[k] = dict(v=float(v) if not isinstance(v, int) else v, fmt=fmt, src=src)

    # ---------------- equilibrium ----------------
    e = json.loads((EQ / 'score.json').read_text())
    pairs = {1: e['deltas_vs_ref']['gpfss'], 2: e['pair_contrasts']['gpfss__vs__emu_s2'],
             3: e['pair_contrasts']['gpfss__vs__emu_s3']}
    for s, d in pairs.items():
        for L in (64, 128):
            x = d[f'E_m2_L{L}']; src = f'{SEQ} delta GP-FSS minus emu_s{s}, E_m2_L{L}'
            put(f'n4.e.d{L}.s{s}', x['delta'], '+.3f', src)
            put(f'n4.e.d{L}.s{s}.lo', x['ci95'][0], '.3f', src)
            put(f'n4.e.d{L}.s{s}.hi', x['ci95'][1], '.3f', src)
        put(f'n4.e.dU128.s{s}', d['E_U4_L128']['delta'], '+.3f', f'{SEQ} E_U4_L128')
    put('n4.e.dU.maxabs', max(abs(d[f'E_U4_L{L}']['delta']) for d in pairs.values() for L in (64, 128)), '.3f',
        f'{SEQ} max |delta E_U4| over seeds and sizes')
    for m, tag in (('emu_s1', 's1'), ('emu_s2', 's2'), ('emu_s3', 's3'), ('gpfss', 'gp')):
        sm = e['summary'][m]
        for L in (64, 128):
            put(f'n4.e.cells{L}.{tag}', int(sm[f'n_cells_L{L}']['point']), 'd', f'{SEQ} summary.{m}.n_cells_L{L}')
        put(f'n4.e.Em2.{tag}', sm['E_m2_L128']['point'], '.3f', f'{SEQ} summary.{m}.E_m2_L128')
        put(f'n4.e.Em2_64.{tag}', sm['E_m2_L64']['point'], '.3f', f'{SEQ} summary.{m}.E_m2_L64')
        put(f'n4.e.EU4.{tag}', sm['E_U4_L128']['point'], '.3f', f'{SEQ} summary.{m}.E_U4_L128')
        put(f'n4.e.EU4_64.{tag}', sm['E_U4_L64']['point'], '.4f', f'{SEQ} summary.{m}.E_U4_L64 (tab:h2h)')
    put('n4.e.floor128', e['noise_floor']['emu_s1']['L128']['E_m2']['rollout'], '.3f', f'{SEQ} noise_floor.emu_s1.L128.E_m2.rollout')
    for L in (64, 128):
        p = e['per_T'][f'L{L}']; t = np.array(p['truth']['m2']); st = np.array(p['truth_status'])
        gp = np.array(p['gpfss']['m2'], float); common = np.array(p['promised']['gpfss'], bool) & np.isfinite(gp)
        keep = common & (st == 'stationary'); rel = lambda x: np.abs(x / t - 1)
        put(f'n4.e.ncommon{L}', int(common.sum()), 'd', f'{SEQ} per_T.L{L} promised gpfss')
        put(f'n4.e.nstat{L}', int(keep.sum()), 'w', f'{SEQ} per_T.L{L} promised gpfss and truth_status stationary')
        for s in (1, 2, 3):
            em = np.array(p[f'emu_s{s}']['m2'], float)
            put(f'n4.e.dstat{L}.s{s}', rel(gp)[keep].mean() - rel(em)[keep].mean(), '+.3f',
                f'{SEQ} per_T.L{L}: post-hoc stationary common cells, GP-FSS minus emu_s{s} E_m2')
        if L == 128:
            T = np.array(p['T'])[common]
            put('n4.e.gpTlo', T.min(), '.3f', f'{SEQ} per_T.L128 T of common cells (min)')
            put('n4.e.gpThi', T.max(), '.3f', f'{SEQ} per_T.L128 T of common cells (max)')

    # ---------------- periodic driving ----------------
    q = json.loads((PR / 'score.json').read_text())['protocols']['hyst_L128']
    prim = json.loads((PR / 'score.json').read_text())['primary_result']
    names = {'emu': 'emu1', 'emu_s2': 'emu2', 'emu_s3': 'emu3', 'fss_t': 'fss', 'relax': 'relax'}
    for m, tag in names.items():
        c = q['cycles']['methods'][m]; src = f'{SPR} cycles.methods.{m}.rel_A_m(_ci95)'
        big = tag in ('fss', 'relax')
        put(f'n4.p.r.{tag}', c['rel_A_m'], '+.2f' if big else '+.3f', src)
        put(f'n4.p.r.{tag}.lo', c['rel_A_m_ci95'][0], '.2f' if big else '.3f', src)
        put(f'n4.p.r.{tag}.hi', c['rel_A_m_ci95'][1], '.2f' if big else '.3f', src)
        put(f'n4.p.Em2.{tag}', q['summary'][m]['E_m2']['point'], '.2f' if big else '.3f', f'{SPR} summary.{m}.E_m2')
        if big:
            put(f'n4.p.fold.{tag}', 1 + c['rel_A_m'], '.0f', f'{src} (predicted / reference area = 1 + r)')
    put('n4.p.floor', q['noise_floor']['E_m2']['rollout'], '.3f', f'{SPR} noise_floor.E_m2.rollout')
    for u in prim['distribution_over_units']['units']:
        tag = names[u['method']]; src = f'{SPR} primary_result.distribution_over_units ({u["method"]})'
        put(f'n4.p.c.{tag}', u['delta'], '+.2f', src)
        put(f'n4.p.c.{tag}.lo', u['ci95'][0], '.2f', src)
        put(f'n4.p.c.{tag}.hi', u['ci95'][1], '.2f', src)
    dd = [u['delta'] for u in prim['distribution_over_units']['units']]
    put('n4.p.c.spread', max(dd) - min(dd), '.2f', f'{SPR} primary_result units (max - min)')
    proto = q['protocol']; Tc = proto['T_mid']
    put('n4.p.amp', proto['amp'] / Tc, '.2f', f'{SPR} protocol.amp / T_mid')
    # S3b Potts drive written with its actual coefficients (2026-12-21, full_review JUDGE_SCI R01-e): centre = exact Potts Tc
    assert abs(proto['T_mid'] - 1 / np.log(1 + np.sqrt(3))) < 1e-4
    put('n4.p.tmid', proto['T_mid'], '.3f', f'{SPR} protocol.T_mid')
    put('n4.p.ampabs', proto['amp'], '.4f', f'{SPR} protocol.amp')
    W = np.arange(proto['window_start'], proto['n_periods'])
    put('n4.p.Aref.e3', 1e3 * float(np.mean(np.array(q['cycles']['truth_A_m'])[W])), '.1f',
        f'{SPR} cycles.truth_A_m mean over cycles {W[0]}-{W[-1]}, x1e3')

    def wm2(f, key='m'):
        with np.load(f) as z:
            t = z['t'].astype(float); cyc = ((t - 1) // proto['period']).astype(int); inw = np.isin(cyc, W)
            m2 = (z['m'].astype(np.float64) ** 2).mean(1) if key == 'm' else z['m2'].astype(np.float64)
            return float(m2[inw].mean())
    srcw = f'window-mean m^2 over cycles {W[0]}-{W[-1]} from locked npz'
    wt = wm2(PR / 'truth/truth_hyst_L128.npz'); put('n4.p.wm2.truth', wt, '.4f', f'{srcw} truth_hyst_L128')
    for m, tag in (('emu', 'emu1'), ('emu_s2', 'emu2'), ('emu_s3', 'emu3')):
        put(f'n4.p.wm2.{tag}', wm2(PR / f'pred/{m}_hyst_L128.npz'), '.4f', f'{srcw} pred/{m}')
    for m, tag in (('fss_t', 'fss'), ('relax', 'relax')):
        put(f'n4.p.wm2.{tag}', wm2(PR / f'pred/{m}_hyst_L128.npz', 'm2'), '.3f', f'{srcw} pred/{m}')
    emu = ('emu1', 'emu2', 'emu3')
    for base, fmt, scale in (('n4.p.Em2', '.3f', 1), ('n4.p.wm2', '.4f', 1)):
        xs = [V[f'{pre}{base[2:]}.{t}']['v'] for t in emu]
        put(f'{base}.emu.min', min(xs), fmt, f'min over emulator seeds of {base}.*'); put(f'{base}.emu.max', max(xs), fmt, f'max over emulator seeds of {base}.*')
    under = [-100 * V[f'{pre}.p.r.{t}']['v'] for t in emu]
    put('n4.p.underpct.min', min(under), '.0f', 'min over emulator seeds of -100 r'); put('n4.p.underpct.max', max(under), '.0f', 'max over emulator seeds of -100 r')
    for L in (8, 16):
        put(f'n4.p.wm2.L{L}', wm2(PR / f'pred/small_hyst_L{L}.npz'), '.3f', f'{srcw} pred/small_hyst_L{L}')
    w24 = wm2(PR / 'pred/small_hyst_L24.npz'); put('n4.p.wm2.L24', w24, '.3f', f'{srcw} pred/small_hyst_L24')
    put('n4.p.supp', w24 / wt, '.0f', f'{srcw}: L24 / L128 truth')
    put('n4.p.ratio', wt / w24, '.3f', f'{srcw}: L128 truth / L24')
    return V
