"""Noise floor of the loop-area error |r| at period 200, L = 128, for the datasets of main-text fig. 1(c) (fig:F11):
NN datasets 1 and 3 (protocol/MAIN_OUT, protocol/REP_OUT_s2), J2 = 0.5 datasets 1-3 (protocol_j2/I9_OUT_s0-2) and the
Potts datasets 1-3 (potts/MAIN_OUT_proto, potts_c12/OUT_p{1,2}_proto). NN dataset 2 (REP_OUT_s1) has no scored unit and no floor here.

Reads only frozen reference arrays (nothing is written): <out>/truth/truth_hyst_L128.npz and <out>/cfg_effective.json.
Definition (supplementary section S-sec:noise, the half-split estimate of the period scan, driven_xi/dxi.py noise_half and
floor_of): mean over N_SPLIT stratified halves a, b of the reference chains (h2hlib.score.strat_halves, the three
initial-state groups split evenly) of |A_a / A_b - 1|, A = window-mean loop area of the chain-mean m^2 over cycles 8-23
(proto.cycle_areas, the scorer's own helper), times sqrt[(1/n_p + 1/n_r) / (4/n_r)] for a method with n_p chains:
1/sqrt(2) for the rolled-out methods (n_p = n_r in every dataset, asserted by the figure script) and 1/2 for the
point predictions (time-resolved FSS, relaxation model, crossover closure; n_p = infinity).
The g1.*.floor.h keys are the floors of the phase-curve error E_m2_phase, not of |r|.
Keys: dfr.<ds>.hs (half-split |r|), dfr.<ds>.floor (rolled-out methods), dfr.<ds>.floor.pt (point predictions),
dfr.min / dfr.max (over all eight datasets and both kinds), dfr.roll.min / dfr.roll.max (rolled-out methods).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
NX = ROOT / 'studies'
DS = {'nn0': 'protocol/MAIN_OUT', 'nn2': 'protocol/REP_OUT_s2', 'j0': 'protocol_j2/I9_OUT_s0', 'j1': 'protocol_j2/I9_OUT_s1',
      'j2': 'protocol_j2/I9_OUT_s2', 'potts': 'potts/MAIN_OUT_proto', 'potts1': 'potts_c12/OUT_p1_proto', 'potts2': 'potts_c12/OUT_p2_proto'}
N_SPLIT = 200
SEED = 20261215
_CACHE = {}


def _libs():
    os.environ.setdefault('H2H_DEVICE', 'cpu')
    for p in (NX / 'protocol', NX / 'headtohead'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import proto  # noqa: E402  (frozen scorer helpers, read only)
    from h2hlib.score import strat_halves  # noqa: E402
    return proto, strat_halves


def floors():
    """{ds: dict(hs, n_ref, floor, floor_pt, window)} -- shared by this source and fig11_driven_protocol.py."""
    if _CACHE:
        return _CACHE
    proto, strat_halves = _libs()
    for ds, rel in DS.items():
        out = NX / rel
        p = next(q for q in json.loads((out / 'cfg_effective.json').read_text())['protocols'] if q['name'] == 'hyst')
        W = list(range(p['window_start'], p['n_periods'])); assert p['period'] == 200 and W == list(range(8, 24)), (ds, W)
        d = np.load(out / 'truth' / 'truth_hyst_L128.npz'); t, T = d['t'], d['T']
        x = d['m'].astype(np.float64) ** 2; n = x.shape[1]; assert n % 3 == 0, (ds, n)
        rs = np.random.RandomState(SEED); v = []
        for _ in range(N_SPLIT):
            a, b = strat_halves(rs, n)
            Aa = proto.cycle_areas(t, T, x[:, a].mean(1), p)[W].mean(); Ab = proto.cycle_areas(t, T, x[:, b].mean(1), p)[W].mean()
            v.append(abs(Aa / Ab - 1))
        hs = float(np.mean(v))
        _CACHE[ds] = dict(hs=hs, n_ref=int(n), floor=hs * math.sqrt((1 / n + 1 / n) / (4 / n)), floor_pt=hs * math.sqrt((1 / n) / (4 / n)),
                          window=[W[0], W[-1]], n_split=N_SPLIT)
    return _CACHE


def values():
    V = {}

    def put(k, v, fmt, src):
        V[f'dfr.{k}'] = dict(v=float(v), fmt=fmt, src=src)
    F = floors()
    for ds, f in F.items():
        src = f'studies/{DS[ds]}/truth/truth_hyst_L128.npz: {N_SPLIT} stratified half-splits of {f["n_ref"]} reference chains, cycles 8-23'
        put(f'{ds}.hs', f['hs'], '.3f', src + ', mean |A_a/A_b - 1|')
        put(f'{ds}.floor', f['floor'], '.3f', src + ', x 1/sqrt(2) (rolled-out methods, n_p = n_r)')
        put(f'{ds}.floor.pt', f['floor_pt'], '.3f', src + ', x 1/2 (point predictions)')
    allf = [f[k] for f in F.values() for k in ('floor', 'floor_pt')]
    put('min', min(allf), '.3f', 'min of dfr.<ds>.floor and dfr.<ds>.floor.pt'); put('max', max(allf), '.3f', 'max of the same')
    put('roll.min', min(f['floor'] for f in F.values()), '.3f', 'min of dfr.<ds>.floor')
    put('roll.max', max(f['floor'] for f in F.values()), '.3f', 'max of dfr.<ds>.floor')
    put('nsplit', N_SPLIT, '.0f', 'number of stratified random half-splits per reference (N_SPLIT)')
    assert 0.005 < min(allf) and max(allf) < 0.03
    return V
