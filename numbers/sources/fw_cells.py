"""Finite-window values of the left-column cells of figure fig:backbones (F21) whose model seed or kernel fit has no
steady-state comparison (2026-12-15, author decision: open symbols in place of the printed n/N counts). CPU only, read
only: no simulation, no rollout, nothing is written. Every input is pinned by sha256.

Values (11): r at P = 400 (5), r at P = 200 (3), phase-curve error E at P = 200 (3).
Loop-area error r (panel (b), P = 400, cycles 5-15 = the scorer's pilot_window):
  r = mean_W A_model / mean_W A_ref - 1, with the per-cycle loop areas A_m (model) and truth_A_m (reference) that the
  scorer (studies/protocol/proto.py, cycles_report) stores for EVERY method, and W = pilot_window. This is the point
  estimate rel_A_m that the scorer writes for steady-state methods only (pt = am / at0 - 1 on the window means), and the
  definition of the finite-window r of the right column (driven_xi score: r = A / A_ref - 1 on the window means).
Loop-area error r at P = 200 (panel (a), cycles 8-23; added 2026-12-16 when row (a) became a full row): NN dataset 1
  dilated ResNet seed 1 (ml_baselines i9), NN dataset 3 emulator seed 3 (protocol REP_OUT_s2) and MPNN seed 1
  (backbone_nn_c12 OUT_nc2): the same r_window on the stored per-cycle areas.
Phase-curve error E (panel (c), P = 200, cycles 8-23):
  NN dataset 3 (emulator seed 3, MPNN seed 1): the finite_window values stored in backbone_nn_c12/OUT_nc2/i9/nc_post.json;
  NN dataset 1 (dilated ResNet seed 1): nn0_phase.compute() (same definition; its steady-state units are validated there
  against frozen G1 values to 1e-12).
Validation (asserted). Reused scorer code and independent code are kept apart:
  (i) regression, same formula as the scorer: r_window reproduces the stored rel_A_m of every steady-state method in
      every score file used here (both periodic drives) to <= 1e-9;
  (ii) right-column emulator seed 1 (2026-12-16, after the Audit figure audit, finding Important 1): the score role of
      family C4r5_s1 is resolved through role_map of prior_work/OUT_dxi_A/cfg_effective.json (role emu_s7; the role
      emu_s1 is the weighted CNN G-wbce), the reference is asserted periodic-stationary and the model not (the one
      finite-window unit there); its loop areas A and A_ref are recomputed from the stored m arrays of THAT role and its
      reference with area_indep (below) and must equal the stored A.point to rtol 1e-5, and r = A / A_ref - 1 must equal
      the stored r.point to 1e-5 x max(1, |r|);
  (iii) every finite-window r of this module (P = 200 and P = 400, 8 values) is recomputed from the stored m arrays of
      the model and of the reference with area_indep and must equal the value from the stored per-cycle areas to
      1e-5 x max(1, |r|) (float32 arrays); the recomputed reference area must equal the stored truth_A_m window mean to
      rtol 1e-5 (same reference file);
  (iv) phase-curve error: nn0_phase.e_phase (scorer helper proto.phase_curves, shared) reproduces the stored nc_post
      values of BOTH finite-window units of NN dataset 3 and of all its steady-state units to <= 1e-9.
  area_indep is written here without proto.cycle_areas: records grouped by cycle c = (t - 1) // P (the scorer's cycle
  convention), closed trapezoid sum |sum_i (T_{i+1} - T_i)(y_i + y_{i+1}) / 2| per cycle of the chain-mean m^2 (float64),
  mean over the window.
Keys: fw.<t>.r400.<f>.s<j> / fw.<t>.r400.<f>, fw.<t>.r200.<f>.s<j> (signed r; kernels: one fit), fw.<t>.eph.<f>.s<j> (E);
  t = nn1 (NN dataset 2), nn2 (NN dataset 3), j0-j2 (J2 = 0.5 datasets 1-3), nn0 (NN dataset 1); fw.resid.* residuals.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
N = ROOT / 'studies'
PIN = {   # sha256 of every input (2026-12-15)
    N / 'protocol/REP_OUT_s1/score.json': '328a0ce02153353e74d6bd86f86e4ad306c60531b9d5bf07b918e8a670b2ef9a',
    N / 'protocol/REP_OUT_s2/score.json': '847605ff98a5ba4236a84cee7519233cbb972b4c59b284947ee81e714761ff09',
    N / 'backbone_nn_c12/OUT_nc1/i9/score_i9.json': '2df0d98de4f85a6126cd2597cb0d7a9c837673f1e795ef0aa462a54592c7ec7c',
    N / 'backbone_nn_c12/OUT_nc2/i9/score_i9.json': 'be58c72bd64ba59d66d54e886dbf49a3c7a991ffe16adc499c46f42736de3b21',
    N / 'backbone_nn_c12/OUT_nc2/i9/nc_post.json': '1ede197807f503bbc2235d9dbe64b2d0c2ce79462fab3c06b557b9b10782860d',
    N / 'backbone_j2_potts/OUT_j2_s0/i9/score_i9.json': 'c4324c09790714bf4cda34d77dc06917555601aceeb00bd8bb7f017efff76304',
    N / 'backbone_j2_potts/OUT_j2_s1/i9/score_i9.json': '0e0739e95355388ece4008f01a8d68f0ca7329e7f966603e5bcf8d4962020161',
    N / 'backbone_j2_potts/OUT_j2_s2/i9/score_i9.json': '7e7aafd7d09eba35f361829243234964de8c36c3cd1a593671aaa8bab3f20b64',
    N / 'prior_work/OUT_dxi_A/score.json': '58916a729c324b79f73b55db7619722919a8ac2ab6137ae5799ccda7b5e9049d',
    N / 'protocol/REP_OUT_s2/truth/truth_hyst_L128.npz': 'cb725dca079f3a92bdda8538f58cc17f420d768ed866ea760daf38df66ff7da5',
    N / 'protocol/REP_OUT_s2/pred/emu_hyst_L128.npz': 'ddbc0dca6509791d25f5a9d0c723371b1c1f6208316f4cf21efb1958034f714b',
    N / 'protocol/REP_OUT_s2/pred/emu_s2_hyst_L128.npz': 'e6eca5e32cfddd105ff4a89473e5758a6adc81bcda51be3da72e6653fd1ac9b2',
    N / 'protocol/REP_OUT_s2/pred/emu_s3_hyst_L128.npz': 'f597404a574c8c2e4a8ec61f2ad287c092628c76c6bc3f557d6eb2864202dd28',
    N / 'backbone_nn_c12/OUT_nc2/i9/pred/n2mpnn_s1_hyst_L128.npz': '7430742979ce8bae6edbf2ff22074c65d3fd847d4902f4799996b08bd6ea1626',
    N / 'backbone_nn_c12/OUT_nc2/i9/pred/n2mpnn_s2_hyst_L128.npz': 'a07a87fa97eaf25d8faf38f6973b03c4ee30aa6b3d782ad047210f46dd029849',
    N / 'backbone_nn_c12/OUT_nc2/i9/pred/n2mpnn_s3_hyst_L128.npz': '61b9d7c214cea931b5473909d989baaaec5fc1bd12eb0ed0e53f1231fd26c5e0',
    # 2026-12-16: period-200 finite-window loop-area errors (row (a))
    N / 'ml_baselines/MAIN_OUT/i9/score_i9.json': 'c1b0e8cd8697710e9ac88e1e7f7e6d49be26a0b4a9f422d6d1b2dacaa91ada83',
    N / 'protocol/MAIN_OUT/truth/truth_hyst_L128.npz': '8b318ce595aced842fb2233e2fbd8f3d8fdb8458cad9dcb75cc39ba9039b689b',
    N / 'ml_baselines/MAIN_OUT/i9/pred/dilres_s1_hyst_L128.npz': 'eae84ccda472693491c9dc4d8c9f765cd0d8b5d94481ff7db7abc10d1c16afa6',
    # 2026-12-16 (Audit figure audit, Important 1 and Minor 7): role map of the right column, its arrays, and the arrays of
    # the period-400 finite-window cells
    N / 'prior_work/OUT_dxi_A/cfg_effective.json': 'a9a688297481cb3e4269dc9c32255f05efdd6e0499ee761c884800c944cf81b5',
    N / 'prior_work/OUT_dxi_A/truth/truth_P200_L128.npz': '471198250636c2728895b15f442949a9e2cd9e923091e07b242c28cfa0c55ea7',
    N / 'prior_work/OUT_dxi_A/pred/emu_s7_P200_L128.npz': '412dad8cc7290f25c2848284cd161333de9a115062f7db039f401e129357acfe',
    N / 'protocol/REP_OUT_s1/truth/truth_hystslow_L128.npz': '30cf3734cf9ff180fa647e08170fe9c9e9f6b2ed183c00d40157940ac8b39342',
    N / 'protocol/REP_OUT_s1/pred/emu_hystslow_L128.npz': '0c46f5ff8018522a3c67007044838a6f0005ad58488ff1413002ef748dae65d7',
    N / 'protocol/REP_OUT_s2/truth/truth_hystslow_L128.npz': '7505776ad8d19b3c16e35111e5330c9f12824f6b311455242abcc759653150b1',
    N / 'backbone_nn_c12/OUT_nc2/i9/pred/n2mpnn_s2_hystslow_L128.npz': '52603da1dce36fd492fb52414dbd5d8258bcb0adcfc4b4daa3522a150b7ff6f0',
    N / 'protocol_j2/I9_OUT_s0/truth/truth_hystslow_L128.npz': 'e3fab3cee8ff9bedec5bc98ebaa9c707b128ea9da025d07ba981bd806b268335',
    N / 'protocol_j2/I9_OUT_s1/truth/truth_hystslow_L128.npz': 'f6d3661734fa2b0924351b0ea412c6e98c75e193cc53838ac9bf2e21968dcc7a',
    N / 'protocol_j2/I9_OUT_s2/truth/truth_hystslow_L128.npz': '4380a16d4e9c80f813c10c9aeacb9365d250fa2c592bc00d2d081248f1f0673b',
    N / 'protocol_j2/I9_OUT_s0/pred/m3c4_hystslow_L128.npz': '2f362f6b2be6376f20738508ea47d6be4db7bd20c5e7c8db94b5decb1120c924',
    N / 'protocol_j2/I9_OUT_s1/pred/m3c4_hystslow_L128.npz': '42cc21133c67e303e958a3b1f5507826437332ef87c5fd80a8f6a5d48ac92779',
    N / 'protocol_j2/I9_OUT_s2/pred/m3c4_hystslow_L128.npz': '5d47ef2c7f398064cbca0b8923909de3eb69962605b037c736decd64f7db5a89',
}
TOL = 1e-9
EMU = {1: 'emu', 2: 'emu_s2', 3: 'emu_s3'}
_C = {}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def r_window(cyc, u):
    """r of method u on the scorer's window: mean_W A_m / mean_W truth_A_m - 1 (proto.py point estimate)."""
    W = cyc['pilot_window']
    return float(np.mean(np.array(cyc['methods'][u]['A_m'])[W]) / np.mean(np.array(cyc['truth_A_m'])[W]) - 1)


def area_indep(t, T, y, P, W):
    """Window-mean loop area written without proto.cycle_areas: records grouped by cycle c = (t - 1) // P (the scorer's
    cycle convention), closed trapezoid sum |sum_i (T_{i+1} - T_i)(y_i + y_{i+1}) / 2| per cycle, mean over the cycles W."""
    t = np.asarray(t); T = np.asarray(T, np.float64); y = np.asarray(y, np.float64); c = (t - 1) // P; a = []
    for k in W:
        s = c == k; x = np.append(T[s], T[s][0]); v = np.append(y[s], y[s][0])
        assert s.sum() >= 8, (k, int(s.sum()))
        a.append(abs(float(np.sum(np.diff(x) * (v[:-1] + v[1:]) / 2))))
    return float(np.mean(a))


def chain_m2(f):
    d = np.load(f)
    return d['t'], d['T'], (d['m'].astype(np.float64) ** 2).mean(1)


def arr_check(t_, T_, y_, tr, P, W, at_stored, v):
    """(iii): reference area against the stored window mean (rtol 1e-5), model r against v (1e-5 x max(1, |v|))."""
    assert np.array_equal(tr[0], t_) and np.allclose(tr[1], T_)
    At = area_indep(*tr, P, W)
    assert np.isclose(At, at_stored, rtol=1e-5, atol=0), ('other reference loop', At, at_stored)
    va = area_indep(t_, T_, y_, P, W) / At - 1
    d = abs(va - v) / max(1.0, abs(v))
    assert d <= 1e-5, (v, va)
    return d


def compute():
    if _C:
        return _C
    for p, h in PIN.items():
        assert sha(p) == h, f'{p} changed (pinned sha256 {h[:12]}...)'
    js = lambda p: json.loads((N / p).read_text())
    res_ss = 0.0; n_ss = 0
    R = {}
    # ---- loop-area error at P = 400 (hystslow_L128), cycles 5-15
    # P = 400: t, score file, family, model seed (0: one fit), unit, reference array, model array
    cells = [('nn1', 'protocol/REP_OUT_s1/score.json', 'emu', 1, EMU[1], 'protocol/REP_OUT_s1/truth/truth_hystslow_L128.npz',
              'protocol/REP_OUT_s1/pred/emu_hystslow_L128.npz'),
             ('nn2', 'backbone_nn_c12/OUT_nc2/i9/score_i9.json', 'mpnn', 2, 'n2mpnn_s2', 'protocol/REP_OUT_s2/truth/truth_hystslow_L128.npz',
              'backbone_nn_c12/OUT_nc2/i9/pred/n2mpnn_s2_hystslow_L128.npz')] + \
            [(f'j{k}', f'backbone_j2_potts/OUT_j2_s{k}/i9/score_i9.json', 'm3c4', 0, 'm3c4', f'protocol_j2/I9_OUT_s{k}/truth/truth_hystslow_L128.npz',
              f'protocol_j2/I9_OUT_s{k}/pred/m3c4_hystslow_L128.npz') for k in (0, 1, 2)]
    # period 200 (hyst_L128, cycles 8-23): t, score file, family, model seed, unit, reference output dir, array file
    cells200 = [('nn0', 'ml_baselines/MAIN_OUT/i9/score_i9.json', 'dilres', 1, 'dilres_s1', 'protocol/MAIN_OUT',
                 'ml_baselines/MAIN_OUT/i9/pred/dilres_s1_hyst_L128.npz'),
                ('nn2', 'protocol/REP_OUT_s2/score.json', 'emu', 3, EMU[3], 'protocol/REP_OUT_s2', 'protocol/REP_OUT_s2/pred/emu_s3_hyst_L128.npz'),
                ('nn2', 'backbone_nn_c12/OUT_nc2/i9/score_i9.json', 'mpnn', 1, 'n2mpnn_s1', 'protocol/REP_OUT_s2',
                 'backbone_nn_c12/OUT_nc2/i9/pred/n2mpnn_s1_hyst_L128.npz')]
    files = sorted({c[1] for c in cells} | {c[1] for c in cells200} | {'protocol/REP_OUT_s2/score.json', 'backbone_nn_c12/OUT_nc1/i9/score_i9.json'})
    for f in files:   # (i) the function reproduces every stored steady-state rel_A_m (both periodic drives)
        for pk in ('hyst_L128', 'hystslow_L128'):
            cyc = js(f)['protocols'][pk]['cycles']
            if not cyc.get('truth_test', {}).get('passed'):
                continue
            for u, m in cyc['methods'].items():
                if 'rel_A_m' in m:
                    d = abs(r_window(cyc, u) - m['rel_A_m']); res_ss = max(res_ss, d); n_ss += 1
                    assert d <= TOL, (f, pk, u, d)
    assert n_ss >= 50, n_ss
    res_arr = 0.0
    for t, f, fam, j, u, ref, arr in cells:
        cyc = js(f)['protocols']['hystslow_L128']['cycles']
        W = cyc['pilot_window']; assert cyc['truth_test']['passed'] and W == list(range(5, 16))
        mu = cyc['methods'][u]
        assert not mu['stationary_test']['passed'] and 'rel_A_m' not in mu, (t, u)   # finite-window unit
        v = r_window(cyc, u)
        res_arr = max(res_arr, arr_check(*chain_m2(N / arr), chain_m2(N / ref), 400, W, np.mean(np.array(cyc['truth_A_m'])[W]), v))   # (iii)
        R[f'{t}.r400.{fam}' + (f'.s{j}' if j else '')] = (v, f'{f} hystslow_L128 {u}: mean A_m / mean truth_A_m - 1 over pilot_window 5-15')
    # ---- loop-area error at P = 200 (hyst_L128), cycles 8-23 (row (a), 2026-12-16)
    import nn0_phase
    proto, _ = nn0_phase._libs()
    for t, f, fam, j, u, ref, arr in cells200:
        cyc = js(f)['protocols']['hyst_L128']['cycles']
        W = cyc['pilot_window']; assert cyc['truth_test']['passed'] and W == list(range(8, 24))
        mu = cyc['methods'][u]
        assert not mu['stationary_test']['passed'] and 'rel_A_m' not in mu, (t, u)   # finite-window unit
        v = r_window(cyc, u)
        p = nn0_phase._hyst(N / ref); assert p['period'] == 200 and list(range(p['window_start'], p['n_periods'])) == W
        res_arr = max(res_arr, arr_check(*chain_m2(N / arr), chain_m2(N / ref / 'truth' / 'truth_hyst_L128.npz'), 200, W,
                                         np.mean(np.array(cyc['truth_A_m'])[W]), v))   # (iii)
        R[f'{t}.r200.{fam}.s{j}'] = (v, f'{f} hyst_L128 {u}: mean A_m / mean truth_A_m - 1 over pilot_window 8-23')
    # (ii) right column, emulator seed 1 (C4r5_s1): resolve its score role through the role map (Audit figure audit,
    # Important 1: role emu_s1 is the weighted CNN G-wbce, not the emulator), then recompute from its own arrays
    D = N / 'prior_work/OUT_dxi_A'
    cfg = json.loads((D / 'cfg_effective.json').read_text())
    slot = [k for k, v_ in cfg['role_map'].items() if v_ == 'C4r5_s1']; assert slot == ['emu_s7'], slot
    slot = slot[0]; assert cfg['role_map'][slot] == 'C4r5_s1'
    q = js('prior_work/OUT_dxi_A/score.json')['P']['200']
    m = q['models'][f'{slot}_L128']
    assert q['truth']['128']['stationarity']['passed'] and not m['stationarity']['passed']   # the one finite-window unit there
    pr = next(x for x in cfg['periods'] if x['P'] == 200); Wd = list(range(pr['window_start'], pr['n']))
    tr = chain_m2(D / 'truth' / 'truth_P200_L128.npz'); tm = chain_m2(D / 'pred' / f'{slot}_P200_L128.npz')
    assert np.array_equal(tr[0], tm[0]) and np.allclose(tr[1], tm[1])
    Ar, Am = area_indep(*tr, 200, Wd), area_indep(*tm, 200, Wd)
    assert np.isclose(Ar, q['truth']['128']['A']['point'], rtol=1e-5, atol=0), (Ar, q['truth']['128']['A']['point'])
    assert np.isclose(Am, m['A']['point'], rtol=1e-5, atol=0), (Am, m['A']['point'])
    res_dxi = abs(Am / Ar - 1 - m['r']['point']) / max(1.0, abs(m['r']['point']))
    assert res_dxi <= 1e-5, res_dxi
    # ---- phase-curve error at P = 200 (hyst_L128), cycles 8-23
    ref = N / 'protocol' / 'REP_OUT_s2'
    pm = js('backbone_nn_c12/OUT_nc2/i9/nc_post.json')['phase']['protocols']['hyst_L128']['methods']
    units = {EMU[j]: ref / 'pred' / f'{EMU[j]}_hyst_L128.npz' for j in (1, 2, 3)}
    units.update({f'n2mpnn_s{j}': N / 'backbone_nn_c12/OUT_nc2/i9/pred' / f'n2mpnn_s{j}_hyst_L128.npz' for j in (1, 2, 3)})
    ev, p, W = nn0_phase.e_phase(proto, ref, np.load(ref / 'truth' / 'truth_hyst_L128.npz')['m'], units)
    assert p['period'] == 200 and W == list(range(8, 24))
    res_fw = res_ph = 0.0
    for u, v in ev.items():
        d = abs(v - pm[u]['E_m2_phase'])
        if pm[u]['class'] == 'finite_window':
            res_fw = max(res_fw, d)
        else:
            res_ph = max(res_ph, d)
        assert d <= TOL, (u, d)
    assert [u for u in ev if pm[u]['class'] == 'finite_window'] == ['emu_s3', 'n2mpnn_s1']
    R['nn2.eph.emu.s3'] = (pm['emu_s3']['E_m2_phase'], 'backbone_nn_c12/OUT_nc2/i9/nc_post.json phase hyst_L128 emu_s3 (finite_window)')
    R['nn2.eph.mpnn.s1'] = (pm['n2mpnn_s1']['E_m2_phase'], 'same, n2mpnn_s1 (finite_window)')
    C0 = nn0_phase.compute()
    assert C0['st']['dilres', 1] is False
    R['nn0.eph.dilres.s1'] = (C0['E']['dilres', 1], 'nn0_phase.compute(): E of dilres_s1 (class finite_window; not exported by nn0_phase.values)')
    _C.update(R=R, res=dict(r_ss=res_ss, r_dxi=res_dxi, e_fw=res_fw, e_ss=res_ph, fw_arr=res_arr), n_ss=n_ss)
    return _C


def values():
    C = compute(); V = {}
    for k, (v, src) in C['R'].items():
        V[f'fw.{k}'] = dict(v=float(v), fmt='+.3f' if ('.r400.' in k or '.r200.' in k) else '.3f', src='finite-window comparison (fw_cells.py): ' + src)
    for k, v in C['res'].items():
        V[f'fw.resid.{k}'] = dict(v=float(v), fmt='.1e', src='fw_cells.py validation: largest residual (asserted <= ' + (
            '1e-5 x max(1, |r|), recomputed from float32 m arrays with area_indep)' if k in ('fw_arr', 'r_dxi') else '1e-9)'))
    V['fw.resid.n_ss'] = dict(v=int(C['n_ss']), fmt='d', src='fw_cells.py: steady-state rel_A_m values reproduced')
    return V


if __name__ == '__main__':
    for k, e in values().items():
        print(k, e['v'])
