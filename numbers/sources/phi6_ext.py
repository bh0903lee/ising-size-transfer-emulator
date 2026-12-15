"""phi^6 extension of the TDGL model (supplement sec:extensions, phi^6 paragraph): numbers formerly typed by hand.

Reads only stored result files (sha256-pinned):
  studies/protocol_baseline3_preproduction_r6/runs/s0/compare24/comparison.json   L = 24 comparison with the emulator
  studies/protocol_baseline3_preproduction_r3/runs/s0/fit/fit.json                 small-system fit (L = 8, 16)
Every key is asserted against the previously typed text, so routing changes no number. Added 2026-12-05.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
CMP = 'studies/protocol_baseline3_preproduction_r6/runs/s0/compare24/comparison.json'
FIT = 'studies/protocol_baseline3_preproduction_r3/runs/s0/fit/fit.json'
PINS = {CMP: 'c9e48bdabd6a92b1a7a4a37b398ffd42236eb8f4a1e9a95abf56214cecc67b6c',
        FIT: '7078b960108418ef9b663731062fcae80952115641fb4e631560858ce2976ddb'}


def values():
    for f, h in PINS.items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f'{f} changed'
    c = json.loads((ROOT / CMP).read_text())['protocols']
    fit = json.loads((ROOT / FIT).read_text())['final']['gates']['by_observable']
    assert len(c) == 10
    V = {}

    def put(k, v, fmt, src):
        assert f'phi6.{k}' not in V, k
        V[f'phi6.{k}'] = dict(v=float(v), fmt=fmt, src=src)

    pe = [p['summary']['phi6']['E_m2']['point'] for p in c.values()]
    ee = [p['summary'][m]['E_m2']['point'] for p in c.values() for m in ('emu_s1', 'emu_s2', 'emu_s3')]
    put('l24.E.min', min(pe), '.2f', f'{CMP} protocols.*.summary.phi6.E_m2.point, L = 24, ten protocols (min)')
    put('l24.E.max', max(pe), '.2f', 'same (max)')
    put('l24.emu.E.min', min(ee), '.2f', f'{CMP} protocols.*.summary.emu_s1-3.E_m2.point, L = 24 (min)')
    put('l24.emu.E.max', max(ee), '.2f', 'same (max)')
    # 'too ordered on every protocol': every protocol error of the phi6 model exceeds every emulator error
    assert min(pe) > max(ee)
    fold = []
    for p in ('hyst', 'hystslow'):
        cy = c[p]['cycles']; w = cy['pilot_window']
        fold.append(np.mean(np.array(cy['truth_A_m'])[w]) / np.mean(np.array(cy['methods']['phi6']['A_m'])[w]))
        assert c[p]['paired_area_emu_minus_phi6'] is not None
    put('l24.area.fold.min', min(fold), '.0f', f'{CMP} protocols.hyst/hystslow.cycles: reference / phi6 mean loop area A_m over the window (min)')
    put('l24.area.fold.max', max(fold), '.0f', 'same (max)')
    rms = [v['rms'] for v in fit.values()]
    put('fit.rms.min', min(rms), '.1f', f'{FIT} final.gates.by_observable.*.rms (standardized fit residuals, min over observables)')
    put('fit.rms.max', max(rms), '.1f', 'same (max)')
    typed = {'l24.E.min': '0.21', 'l24.E.max': '1.89', 'l24.emu.E.min': '0.02', 'l24.emu.E.max': '0.12',
             'l24.area.fold.min': '10', 'l24.area.fold.max': '21', 'fit.rms.min': '2.4', 'fit.rms.max': '7.3'}
    for k, t in typed.items():
        assert format(V[f'phi6.{k}']['v'], V[f'phi6.{k}']['fmt']) == t, (k, V[f'phi6.{k}']['v'], t)
    return V
