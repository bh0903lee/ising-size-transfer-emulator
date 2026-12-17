"""Phase-curve error E_m2_phase at period 200 on NN dataset 1 (internal: NN data set 0 / contract 0), L = 128, cycles 8-23,
for the emulator, the MPNN, the dilated ResNet and the 18- and 22-parameter kernels (post hoc, 2026-12-15, after the Audit
audit of figure 1, audit/fig1_mpnn_20261215, finding 1).

Why: the scorers of this dataset (protocol/MAIN_OUT/score.json, ml_baselines/MAIN_OUT/i9/score_i9.json) report the loop
area r and the all-record-times error E_m2, not the phase-curve error, so bb.nn0.eph.* was 'not computed'. The other
datasets have it from the G1 post-processing (backbone_j2_potts/phase_metrics.py: J2 = 0.5, Potts, and through nc12 the
NN datasets 2 and 3). This module applies the SAME definition to the stored arrays of NN dataset 1 (CPU, read only; no
simulation, no rollout, nothing is written):
  m2(t)      chain mean of m^2 at every record time (m ** 2 in the stored dtype, then the chain mean, as phase_metrics.py)
  c(phi)     proto.phase_curves(t, m2, p, W) over the window W = cycles window_start .. n_periods - 1 = 8-23 of 'hyst'
  E          mean over phases of |log c_model(phi) - log c_ref(phi)|
  class      steady_state if the reference passed the periodic test on the window AND the unit did (score_i9.json
             cycles report; the scorer of the loop areas of this dataset), else finite_window (not used)
  floor      mean E between two stratified halves of the reference chains (h2hlib.score.strat_halves, N_SPLIT splits)
             x sqrt((1/B_model + 1/B_ref) / (4/B_ref)) = x 1/sqrt(2) (B_model = B_ref, asserted); same estimator as
             phase_metrics.py, but its own random stream (phase_metrics.py draws the splits after the bootstrap)
The code path is validated here: the same function reproduces frozen G1 values (J2 = 0.5 dataset 1, NN dataset 3) to
1e-12. Input arrays and the score file are pinned by sha256. No bootstrap interval is computed (not needed for the
figures, which use the point values; the other datasets' intervals are not used there either).
Keys: ph0.<f>.s<j> (E; f in emu mpnn dilres; units with class steady_state only), ph0.<f>.s<j>.st (1 steady, 0 not),
      ph0.<f>.v (kernels m3, m3c4: one fit), ph0.floor, ph0.nsplit.
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
NX = ROOT / 'studies'
MAIN = NX / 'protocol' / 'MAIN_OUT'
I9 = NX / 'ml_baselines' / 'MAIN_OUT' / 'i9'
SEED = 20261215
N_SPLIT = 100
PIN = {   # sha256 of every input (2026-12-15)
    MAIN / 'cfg_effective.json': 'd50211497064717e750161be3af2dbcb8384ec79d00a30bdca504f92b8218f47',
    MAIN / 'truth' / 'truth_hyst_L128.npz': '8b318ce595aced842fb2233e2fbd8f3d8fdb8458cad9dcb75cc39ba9039b689b',
    MAIN / 'pred' / 'emu_hyst_L128.npz': '77e87ea62058e202c3edc6a5d8b9e0af7976cd1c787ae5f89cd8a6e6c564e070',
    MAIN / 'pred' / 'emu_s2_hyst_L128.npz': '749ef4bee788c04211f993aaba2ae733a36dda845d7b1913fe43e8f5a6226ff7',
    MAIN / 'pred' / 'emu_s3_hyst_L128.npz': 'e4729fed895340725154c93ae45c7f98a7b216f3df235031fdaea539c0039086',
    MAIN / 'pred' / 'm3_hyst_L128.npz': 'da9f6a8a2f74d473842e46e4a28991281f978c8c98a6ee5a6af320eab2f48172',
    MAIN / 'pred' / 'm3c4_hyst_L128.npz': '410c2bbc6448ddfe69704a42409320776b5a3cc10835321383a158ef8400b131',
    I9 / 'pred' / 'mpnn_s1_hyst_L128.npz': '8629f6f15d164a45b982512aa988949467dd8a28c8bf3087ff27536a49436c04',
    I9 / 'pred' / 'mpnn_s2_hyst_L128.npz': '39f87b0376cfee383030947f479f4b2385ea3da50c9629be3fee9195e8f1de6a',
    I9 / 'pred' / 'mpnn_s3_hyst_L128.npz': '7543bf14795e406c1505b1e0e562399a7bfb9fe721255814551cf3dbc53e343e',
    I9 / 'pred' / 'dilres_s1_hyst_L128.npz': 'eae84ccda472693491c9dc4d8c9f765cd0d8b5d94481ff7db7abc10d1c16afa6',
    I9 / 'pred' / 'dilres_s2_hyst_L128.npz': '0b6b3eedee7bb03fd0b1752aae3df9fde925800f57a5ccd5f7e324fea9a12548',
    I9 / 'pred' / 'dilres_s3_hyst_L128.npz': '676c0cf1b704121d762909bd600e0c1b738c24fe6a727e52588bd485065cbd9a',
    I9 / 'score_i9.json': 'c1b0e8cd8697710e9ac88e1e7f7e6d49be26a0b4a9f422d6d1b2dacaa91ada83',
}
UNITS = {('emu', 1): MAIN / 'pred' / 'emu_hyst_L128.npz', ('emu', 2): MAIN / 'pred' / 'emu_s2_hyst_L128.npz',
         ('emu', 3): MAIN / 'pred' / 'emu_s3_hyst_L128.npz', ('m3', 0): MAIN / 'pred' / 'm3_hyst_L128.npz',
         ('m3c4', 0): MAIN / 'pred' / 'm3c4_hyst_L128.npz'}
UNITS.update({(f, j): I9 / 'pred' / f'{f}_s{j}_hyst_L128.npz' for f in ('mpnn', 'dilres') for j in (1, 2, 3)})
SCORE_NAME = {('emu', 1): 'emu', ('emu', 2): 'emu_s2', ('emu', 3): 'emu_s3', ('m3', 0): 'm3', ('m3c4', 0): 'm3c4'}
SCORE_NAME.update({(f, j): f'{f}_s{j}' for f in ('mpnn', 'dilres') for j in (1, 2, 3)})
_CACHE = {}


def _libs():
    os.environ.setdefault('H2H_DEVICE', 'cpu')
    for p in (NX / 'protocol', NX / 'headtohead'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import proto  # noqa: E402  (frozen scorer helper phase_curves, read only)
    from h2hlib.score import strat_halves  # noqa: E402
    return proto, strat_halves


def _hyst(out):
    return next(q for q in json.loads((out / 'cfg_effective.json').read_text())['protocols'] if q['name'] == 'hyst')


def e_phase(proto, ref_out, ref_m, files):
    """E_m2_phase of each array file against the reference of ref_out (the definition of phase_metrics.py)."""
    p = _hyst(ref_out); W = list(range(p['window_start'], p['n_periods']))
    tr = np.load(ref_out / 'truth' / 'truth_hyst_L128.npz')['t']
    cr = np.asarray(proto.phase_curves(tr, (ref_m ** 2).mean(1), p, W), float)
    out = {}
    for n, f in files.items():
        d = np.load(f); assert np.array_equal(d['t'], tr), f
        cm = np.asarray(proto.phase_curves(tr, (d['m'] ** 2).mean(1), p, W), float)
        out[n] = float(np.mean(np.abs(np.log(cm) - np.log(cr))))
    return out, p, W


def compute():
    if _CACHE:
        return _CACHE
    for f, h in PIN.items():
        assert hashlib.sha256(f.read_bytes()).hexdigest() == h, f'{f} changed (pinned sha256 {h[:12]}...)'
    proto, strat_halves = _libs()
    # 1. the code path reproduces frozen G1 phase-curve errors (J2 = 0.5 dataset 1; NN dataset 3 through nc12)
    for ref, pfile, path, units in (
            (NX / 'protocol_j2' / 'I9_OUT_s0', NX / 'backbone_j2_potts' / 'OUT_j2_s0' / 'i9' / 'phase_metrics_v2.json', ('result',),
             {'emu': NX / 'protocol_j2' / 'I9_OUT_s0' / 'pred' / 'emu_hyst_L128.npz',
              'j0mpnn_s1': NX / 'backbone_j2_potts' / 'OUT_j2_s0' / 'i9' / 'pred' / 'j0mpnn_s1_hyst_L128.npz'}),
            (NX / 'protocol' / 'REP_OUT_s2', NX / 'backbone_nn_c12' / 'OUT_nc2' / 'i9' / 'nc_post.json', ('phase',),
             {'emu': NX / 'protocol' / 'REP_OUT_s2' / 'pred' / 'emu_hyst_L128.npz',
              'n2mpnn_s2': NX / 'backbone_nn_c12' / 'OUT_nc2' / 'i9' / 'pred' / 'n2mpnn_s2_hyst_L128.npz'})):
        pm = json.loads(pfile.read_text())
        for k in path:
            pm = pm[k]
        pm = pm['protocols']['hyst_L128']['methods']
        rm = np.load(ref / 'truth' / 'truth_hyst_L128.npz')['m']
        ev, _, _ = e_phase(proto, ref, rm, units)
        for n, v in ev.items():
            assert abs(v - pm[n]['E_m2_phase']) < 1e-12, (pfile, n, v, pm[n]['E_m2_phase'])
    # 2. NN dataset 1: same protocol (P = 200, cycles 8-23, 50 phases), same reference as the loop-area scores
    tr = np.load(MAIN / 'truth' / 'truth_hyst_L128.npz'); rm = tr['m']; B = rm.shape[1]
    ev, p, W = e_phase(proto, MAIN, rm, UNITS)
    assert p['period'] == 200 and W == list(range(8, 24))
    s9 = json.loads((I9 / 'score_i9.json').read_text())['protocols']['hyst_L128']['cycles']
    assert s9['truth_test']['passed'] is True
    A0 = np.mean(np.array(s9['truth_A_m'])[W])
    t, T = tr['t'], tr['T']
    assert np.isclose(proto.cycle_areas(t, T, (rm.astype(np.float64) ** 2).mean(1), p)[W].mean(), A0, rtol=1e-5), 'score_i9 used another reference'
    st = {u: bool(s9['methods'][SCORE_NAME[u]]['stationary_test']['passed']) for u in UNITS}
    assert [u for u, s in st.items() if not s] == [('dilres', 1)], st       # the loop-area scorer's verdicts
    for u, f in UNITS.items():
        if u[0] in ('emu', 'mpnn', 'dilres'):
            assert np.load(f)['m'].shape[1] == B, f                           # B_model = B_ref (floor factor 1/sqrt 2)
    rs = np.random.RandomState(SEED); half = []
    cyc_ref = lambda x: np.asarray(proto.phase_curves(t, (x ** 2).mean(1), p, W), float)
    for _ in range(N_SPLIT):
        a, b = strat_halves(rs, B)
        half.append(float(np.mean(np.abs(np.log(cyc_ref(rm[:, a])) - np.log(cyc_ref(rm[:, b]))))))
    floor = float(np.mean(half)) * math.sqrt((1 / B + 1 / B) / (4 / B))
    _CACHE.update(E=ev, st=st, floor=floor, n_ref=int(B))
    return _CACHE


def values():
    C = compute(); V = {}
    src = ('studies/protocol/MAIN_OUT/truth + pred, ml_baselines/MAIN_OUT/i9/pred (sha256-pinned): phase-curve error '
           'E_m2_phase, P = 200, L = 128, cycles 8-23 (definition of backbone_j2_potts/phase_metrics.py; post hoc 2026-12-15)')
    for (f, j), v in C['E'].items():
        if f in ('m3', 'm3c4'):
            assert C['st'][f, j]
            V[f'ph0.{f}.v'] = dict(v=v, fmt='.3f', src=src + f', {f}')
            continue
        V[f'ph0.{f}.s{j}.st'] = dict(v=int(C['st'][f, j]), fmt='d', src=f'score_i9.json hyst_L128 stationary_test of {SCORE_NAME[f, j]} (1 steady state)')
        if C['st'][f, j]:
            V[f'ph0.{f}.s{j}'] = dict(v=v, fmt='.3f', src=src + f', {f} model seed {j}')
    V['ph0.floor'] = dict(v=C['floor'], fmt='.3f', src=f'same reference: {N_SPLIT} stratified half-splits (seed {SEED}), mean E x 1/sqrt(2)')
    V['ph0.nsplit'] = dict(v=N_SPLIT, fmt='d', src='number of half-splits of ph0.floor')
    # every steady-state learned unit lies above the floor; emulator below the MPNN of the same model seed (figure 1(d))
    assert all(C['E'][u] > C['floor'] for u in C['E'] if C['st'][u])
    assert all(C['E']['emu', j] < C['E']['mpnn', j] for j in (1, 2, 3))
    return V


if __name__ == '__main__':
    for k, e in values().items():
        print(k, format(e['v'], e['fmt']))
