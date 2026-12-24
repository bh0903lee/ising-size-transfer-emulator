"""Main-text numbers that were typed by hand before the external review of 2026-11-26 (B11), now routed through records.

Reads only stored result files (nothing is written). Every value that the text used to type is asserted against its
previously typed form (TYPED below), so the routing changes no number; a changed record stops the build.

  mt.tp.*    studies/protocol/MAIN_OUT/score.json            ten temperature protocols (main tab:protocol, section 3.1)
  mt.drv.*   same + studies/verification/h2h_inh_proto/round7/r7_primary.json   period-200 window means (section 3.1)
  mt.tdgl.*  studies/protocol_baseline2/MAIN_OUT/score.json  TDGL loop-area error (post hoc)
  mt.j2.*    studies/protocol_j2/I9_OUT_s0/score.json        J2 = 0.5, contract 0 baselines (section 3.2)
  mt.dz.*    studies/dynamics_z/results_main.json (D_I5H1)   effective dynamic exponents of the primary-contract emulator
  mt.hh.*    studies/headtohead/MAIN_OUT/aggregate/aggregate.json   head-to-head comparison (section 4, figure 4)
  mt.cost.*  paper/cost/compute_comparison_r2.json               emulator / microscopic cost ratio (limitations)
"""
import json
import math
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
PROT = [('r400', 'kz_lin_r400_L128'), ('r1000', 'kz_lin_r1000_L128'), ('r2500', 'kz_lin_r2500_L128'),
        ('r6000', 'kz_lin_r6000_L128'), ('pow3', 'pow3_L128'), ('pulse', 'pulse_L128'), ('hyst', 'hyst_L128'),
        ('hystslow', 'hystslow_L128'), ('slowramp', 'slowramp_L64'), ('smallpulse', 'smallpulse_L64')]
EMU = ('emu', 'emu_s2', 'emu_s3')
# tab:protocol as typed before the routing: floor, emulator min-max, 18-par (m3), 22-par (m3c4), relax, fss_t
# (None: the cell already used a \nv key of audit_fixes.py)
TYPED = {
    'r400': ('0.042', '0.097', '0.147', '0.318', None, '1.741', '1.714'),
    'r1000': ('0.041', '0.071', '0.123', '0.556', '0.359', None, '1.508'),
    'r2500': ('0.036', '0.077', '0.089', '0.717', '0.404', '0.998', '1.194'),
    'r6000': ('0.034', '0.054', '0.076', '0.796', '0.454', '0.676', '0.844'),
    'pow3': ('0.041', '0.083', '0.091', '0.538', '0.207', '1.027', '0.891'),
    'pulse': ('0.033', '0.067', '0.102', '1.454', None, '1.448', '1.373'),
    'hyst': ('0.039', '0.052', '0.095', '3.121', '2.858', None, '1.700'),
    'hystslow': ('0.040', '0.075', '0.080', '3.213', '2.727', '2.385', '1.863'),
    'slowramp': ('0.043', '0.044', '0.045', '1.192', '0.361', '0.198', '0.502'),
    'smallpulse': ('0.043', '0.037', '0.049', '0.772', '0.195', '0.180', '0.440'),
}
TYPED_R = {'hyst': ('-0.083', '-0.030', '+2.80', '+8.38', '+23.57', '+12.60'),
           'hystslow': ('-0.115', '-0.100', '+0.96', '+5.61', '+15.88', '+10.35')}


def J(p):
    return json.loads((ROOT / p).read_text())


def values():
    V = {}

    def put(k, v, fmt, src, typed=None):
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt, src=src)
        if typed is not None:
            assert format(v, fmt) == typed, (k, format(v, fmt), typed)

    # ------------------------------------------------------------------ ten temperature protocols (tab:protocol)
    SRC = 'studies/protocol/MAIN_OUT/score.json'
    s = J(SRC)['protocols']; assert len(s) == 10
    E = lambda p, m: s[p]['summary'][m]['E_m2']['point']
    for k, p in PROT:
        t = TYPED[k]
        put(f'mt.tp.{k}.floor', s[p]['noise_floor']['E_m2']['rollout'], '.3f', f'{SRC} protocols.{p}.noise_floor.E_m2.rollout', t[0])
        e = [E(p, m) for m in EMU]
        put(f'mt.tp.{k}.emu.min', min(e), '.3f', f'{SRC} protocols.{p}.summary.emu*.E_m2.point, min over three seeds', t[1])
        put(f'mt.tp.{k}.emu.max', max(e), '.3f', 'same, max', t[2])
        for m, i in (('m3', 3), ('m3c4', 4), ('relax', 5), ('fss_t', 6)):
            put(f'mt.tp.{k}.{m.replace("_", "")}', E(p, m), '.3f', f'{SRC} protocols.{p}.summary.{m}.E_m2.point', t[i])
        # text: on every protocol the emulator is below every classical extrapolation and parametric kernel
        assert max(e) < min(E(p, m) for m in ('m3', 'm3c4', 'relax', 'fss_t'))
    L128 = [p for k, p in PROT if p.endswith('L128')]; L64 = [p for k, p in PROT if p.endswith('L64')]
    put('mt.tp.l128.emu.min', min(E(p, m) for p in L128 for m in EMU), '.2f', f'{SRC}: min emulator E_m2 over the L = 128 protocols')
    put('mt.tp.l128.emu.max', max(E(p, m) for p in L128 for m in EMU), '.2f', 'same, max')
    put('mt.tp.l128.floor.min', min(s[p]['noise_floor']['E_m2']['rollout'] for p in L128), '.3f', f'{SRC}: min rollout noise floor, L = 128 protocols')
    put('mt.tp.l128.floor.max', max(s[p]['noise_floor']['E_m2']['rollout'] for p in L128), '.3f', 'same, max')
    assert all(max(E(p, m) for m in EMU) < 1.2 * s[p]['noise_floor']['E_m2']['rollout'] for p in L64)   # text: at the noise floor
    for k, p in (('hyst', 'hyst_L128'), ('hystslow', 'hystslow_L128')):
        c = s[p]['cycles']['methods']; t = TYPED_R[k]
        r = [c[m]['rel_A_m'] for m in EMU]
        put(f'mt.tp.r.{k}.emu.min', min(r), '+.3f', f'{SRC} protocols.{p}.cycles.methods.emu*.rel_A_m, min', t[0])
        put(f'mt.tp.r.{k}.emu.max', max(r), '+.3f', 'same, max', t[1])
        for m, i in (('m3', 2), ('m3c4', 3), ('relax', 4), ('fss_t', 5)):
            put(f'mt.tp.r.{k}.{m.replace("_", "")}', c[m]['rel_A_m'], '+.2f', f'{SRC} protocols.{p}.cycles.methods.{m}.rel_A_m', t[i])
    c = s['hyst_L128']['cycles']['methods']
    for m, typed in (('fss_t', '+12.6'), ('relax', '+23.6'), ('m3', '+2.8'), ('m3c4', '+8.4')):
        put(f'mt.drv.r.{m.replace("_", "")}', c[m]['rel_A_m'], '+.1f', f'{SRC} protocols.hyst_L128.cycles.methods.{m}.rel_A_m (one decimal, prose)', typed)

    # ------------------------------------------------------------------ period-200 window means (section 3.1)
    R7 = 'studies/verification/h2h_inh_proto/round7/r7_primary.json'
    h = J(R7)['hyst']
    put('mt.drv.wm2.ref', h['truth_mean_m2_window'], '.3f', f'{R7} hyst.truth_mean_m2_window (cycles 8-23)', '0.024')
    put('mt.drv.wm2.l24', h['small_L24']['mean_m2'], '.2f', f'{R7} hyst.small_L24.mean_m2', '0.37')
    put('mt.drv.chi.l24', 24**2 * h['small_L24']['mean_m2'], '.0f', f'24^2 x {R7} hyst.small_L24.mean_m2', '212')
    put('mt.drv.chi.ref', 128**2 * h['truth_mean_m2_window'], '.0f', f'128^2 x {R7} hyst.truth_mean_m2_window', '395')
    put('mt.drv.supp', h['small_L24']['mean_m2'] / h['truth_mean_m2_window'], '.0f', f'{R7}: ratio of the two window means', '15')
    put('mt.drv.eqscal', (128 / 24) ** -0.25, '.2f', 'leading equilibrium scaling (128/24)^(-1/4) (2 beta/nu = 1/4)', '0.66')
    cv = s['hyst_L128']['curves']; t = np.array(cv['t']); w = (t > 8 * 200) & (t <= 24 * 200)
    assert abs(np.mean(np.array(cv['truth_m2'])[w]) - h['truth_mean_m2_window']) < 1e-8   # same window as the r7 record
    wm = [float(np.mean(np.array(cv[f'{m}_m2'])[w])) for m in EMU]
    put('mt.drv.wm2.emu.min', min(wm), '.3f', f'{SRC} protocols.hyst_L128.curves emu*_m2: mean over cycles 8-23, min', '0.023')
    put('mt.drv.wm2.emu.max', max(wm), '.3f', 'same, max', '0.025')
    # ------------------------------------------------------------------ TDGL (post hoc)
    SRB = 'studies/protocol_baseline2/MAIN_OUT/score.json'
    put('mt.tdgl.r', J(SRB)['protocols']['hyst_L128']['cycles']['methods']['tdgl']['rel_A_m'], '+.2f',
        f'{SRB} protocols.hyst_L128.cycles.methods.tdgl.rel_A_m', '-0.64')

    # ------------------------------------------------------------------ J2 = 0.5, contract 0 (section 3.2)
    SJ = 'studies/protocol_j2/I9_OUT_s0/score.json'
    cj = J(SJ)['protocols']['hyst_L128']['cycles']['methods']
    for m, typed in (('fss_t', '+12.8'), ('relax', '+21.3'), ('m3', '+4.2'), ('m3c4', '+7.5')):
        put(f'mt.j2.r.{m.replace("_", "")}', cj[m]['rel_A_m'], '+.1f', f'{SJ} protocols.hyst_L128.cycles.methods.{m}.rel_A_m', typed)

    # ------------------------------------------------------------------ effective dynamic exponents (section 3.1)
    SZ = 'studies/dynamics_z/results_main.json'
    d = J(SZ)['D_I5H1']
    put('mt.dz.int', d['E1']['dz_mean']['point'], '+.3f', f'{SZ} D_I5H1.E1.dz_mean.point (Delta z_int, seed mean)', '-0.007')
    put('mt.dz.q', d['E2']['L128_16-256']['dz_mean']['point'], '+.3f', f'{SZ} D_I5H1.E2.L128_16-256.dz_mean.point (Delta z_q)', '+0.027')
    pct = [100 * (math.exp(d[f'logr_L{L}']['B_i5']['point']) - 1) for L in (32, 64)]
    put('mt.dz.tau.min', min(pct), '.0f', f'{SZ} D_I5H1.logr_L32/L64.B_i5: seed-mean tau_int(m^2) excess at Tc in percent, min over L = 32, 64', '12')
    put('mt.dz.tau.max', max(pct), '.0f', 'same, max', '15')

    # ------------------------------------------------------------------ head-to-head (section 4, figure 4)
    SH = 'studies/headtohead/MAIN_OUT/aggregate/aggregate.json'
    a = J(SH); D = a['replication_contrast']['distribution']   # stored as emulator minus GP-FSS; Delta_HH = -delta
    put('mt.hh.m2.L128.mean', -D['E_m2_L128']['mean'], '+.3f', f'{SH} replication_contrast.distribution.E_m2_L128.mean (sign flipped)', '+0.014')
    put('mt.hh.m2.L128.sd', D['E_m2_L128']['sd'], '.3f', 'same, sd over the nine units', '0.048')
    put('mt.hh.m2.L128.min', -D['E_m2_L128']['max'], '+.3f', 'same, min of Delta_HH', '-0.069')
    put('mt.hh.m2.L128.max', -D['E_m2_L128']['min'], '+.3f', 'same, max of Delta_HH', '+0.085')
    put('mt.hh.m2.L64.mean', -D['E_m2_L64']['mean'], '+.4f', f'{SH} ... E_m2_L64.mean (sign flipped)', '+0.0001')
    put('mt.hh.m2.L64.sd', D['E_m2_L64']['sd'], '.3f', 'same, sd over the nine units', '0.021')
    put('mt.hh.U4.L64.mean', -D['E_U4_L64']['mean'], '+.3f', f'{SH} ... E_U4_L64.mean (sign flipped)', '+0.002')
    put('mt.hh.U4.L128.mean', -D['E_U4_L128']['mean'], '+.3f', f'{SH} ... E_U4_L128.mean (sign flipped)', '+0.008')
    nc64 = [u['n_common'] for u in D['E_m2_L64']['units']]; nc128 = {u['n_common'] for u in D['E_m2_L128']['units']}
    assert (min(nc64), max(nc64)) == (18, 21) and nc128 == {10}   # typed: 18--21 points at L = 64, 10 at L = 128
    gp = a['equilibrium']['gpfss']['E_m2_L128']['per_contract']
    for i, typed in enumerate(('0.008', '0.066', '0.091')):
        put(f'mt.hh.gp.c{i}', gp[i], '.3f', f'{SH} equilibrium.gpfss.E_m2_L128.per_contract[{i}]', typed)
    eq = a['equilibrium']
    put('mt.hh.k18.L128', eq['m3']['E_m2_L128']['mean'], '.1f', f'{SH} equilibrium.m3.E_m2_L128.mean (18-parameter kernel)', '11.1')
    put('mt.hh.k22.L128', eq['m3c4']['E_m2_L128']['mean'], '.1f', f'{SH} equilibrium.m3c4.E_m2_L128.mean (22-parameter kernel)', '4.0')
    q = a['quench']
    put('mt.hh.q.ds', q['m4']['Eq_L128']['mean'], '.3f', f'{SH} quench.m4.Eq_L128.mean (dynamic scaling)', '0.059')
    eqe = [q[m]['Eq_L128']['mean'] for m in ('emu_s1', 'emu_s2', 'emu_s3')]
    put('mt.hh.q.emu.min', min(eqe), '.3f', f'{SH} quench.emu_s*.Eq_L128.mean, min', '0.085')
    put('mt.hh.q.emu.max', max(eqe), '.3f', 'same, max', '0.128')
    kq = [q[m]['Eq_L128']['mean'] for m in ('m3', 'm3c4')]
    put('mt.hh.q.kern.min', min(kq), '.2f', f'{SH} quench.m3*.Eq_L128.mean, min', '0.43')
    put('mt.hh.q.kern.max', max(kq), '.2f', 'same, max', '0.50')
    st = a['stationarity_per_contract']
    assert all(c['n_cells']['emu_s1']['n_cells_L128'] == 18 and c['n_cells']['gpfss']['n_cells_L128'] == 10 for c in st)   # typed: 18 against 10

    # ------------------------------------------------------------------ section 3.3 bound typed in prose: '|r| stays below 0.14'
    import claim_scope, driven_xi, followups_1123
    dv = driven_xi.values(); fv = followups_1123.values(); cv = claim_scope.values()
    rr = [abs(dv[f'dxi.p{P}.emu.r.{e}']['v']) for P in (100, 200, 400, 800, 1600, 3200, 6400) for e in ('min', 'max')]
    assert max(rr + [fv['n9.absr.max']['v'], cv['cs.scan.l256.absmax']['v']]) < 0.14
    # ------------------------------------------------------------------ TDGL fitted parameters (supplementary sec:baselines)
    SF = 'studies/protocol_baseline2/MAIN_OUT/fit/fit.json'
    f = J(SF); th = f['theta']; kin = f['kinetic']
    assert kin['chosen'] == 'constant' and th['g1'] == 0.0   # text: constant mobility, one kinetic parameter
    for k, fmt in (('a0', '.2f'), ('a1', '+.2f'), ('b', '.2f'), ('K', '.2f'), ('gamma0', '.4f')):
        put(f'sx.tdgl.{k}', th[k], fmt, f'{SF} theta.{k}')
    put('sx.tdgl.h', kin['h'], '.4f', f'{SF} kinetic.h (Langevin step after the convergence check)')
    # ------------------------------------------------------------------ cost ratio (limitations)
    SC = 'paper/cost/compute_comparison_r2.json'
    b = J(SC)['ratio_ranges_by_condition']['C4r5']['by_cell']
    cells = [v for k, v in b.items() if k.endswith(('_B192', '_B960'))]
    assert 'L256_B960' not in b   # the unmeasured configuration is excluded
    put('mt.cost.min', min(cells), '.1f', f'{SC} ratio_ranges_by_condition.C4r5.by_cell (batch 192/960), min', '26.6')
    put('mt.cost.max', max(cells), '.1f', 'same, max', '33.8')
    return V
