"""Evaluation: uncalibrated large-L emulator rollouts, prediction files. Scoring lives in fam/score.py.

Estimator (identical for emulator and truth, as in the output-structure pilot): per chain, time averages of m^2 and m^4 over nrec
records spaced one emulator step = TAU sweeps, after `burn` steps; m = lattice mean (the coarse 2 x 2 block mean has
the same lattice mean as the microscopic spins). Chain j has start type j % 3 (cold+, cold-, hot); chains per
temperature are a multiple of 3. The emulator's hot start draws each block code from Binomial(4, 1/2), i.e. the block
mean of 4 independent uniform spins (same as the microscopic hot start). Per-chain first- and
second-half averages are stored for the stationarity diagnostics.

Prediction file format (shared with the matched comparison; schema 'p3_family_pred_v2'): one JSON per (method, unit,
target) with
  {schema, method, target, system: {name, split, kind, Jx, Jy, J2},  # system metadata is for scoring only
   information, unit: {seed, rep} or {}, fingerprint: {stage: hash}, blocks: [block ids used],
   checkpoint: {path, sha256, info_sha256} or null,
   records: [{L, T, status, m2, m4, U4, logm2, chains} | {L, T, status: 'abstain', reason}], per_chain: npz or null}
The npz (per_chain = file name in the same directory) holds m2_L{L}, m4_L{L}, m2h1_L{L}, m2h2_L{L}, m4h1_L{L}, m4h2_L{L} [nT, chains] and T_L{L}.
"""
import time
from pathlib import Path

import numpy as np
import torch

from .data import binder
from .util import DEV, assert_finite_T, atomic_savez, dump_json, make_gen

SCHEMA = 'p3_family_pred_v2'


@torch.no_grad()
def emu_moments(model, z, L, T, chains, burn, nrec, bid):
    """Rollout of the conditional emulator on the coarse lattice l = L / 2 with a fixed system code z.
    bid: block id tuple (systems.block_id(target, 'roll', L, '<method>_<unit>')) naming the random stream."""
    T = assert_finite_T(T, f'rollout {bid}')
    if chains % 3 or nrec % 2 or nrec < 2:
        raise ValueError('chains must be a multiple of 3 and nrec even')
    g = make_gen(*bid)
    t0 = time.time()
    Ts = torch.as_tensor(np.repeat(T, chains), dtype=torch.float32, device=DEV)
    B, l = len(Ts), L // 2
    c = model.cond(Ts, z.to(DEV))
    hot = (torch.rand(B, l, l, 4, device=DEV, generator=g) < .5).sum(-1)  # Binomial(4, 1/2) block codes
    y = (hot.float() - 2) / 2
    k = torch.arange(B, device=DEV) % 3
    y[k == 0] = 1.
    y[k == 1] = -1.
    acc = {key: torch.zeros(B, dtype=torch.float64, device=DEV) for key in ('m2_h1', 'm2_h2', 'm4_h1', 'm4_h2')}
    for i in range(burn + nrec):
        y = model.emu.step(y[:, None], c, g)
        if i >= burn:
            m2 = y.mean((1, 2)).double() ** 2
            h = 'h1' if i - burn < nrec // 2 else 'h2'
            acc['m2_' + h] += m2
            acc['m4_' + h] += m2 * m2
    sh = (len(T), chains)
    out = {key: (v / (nrec // 2)).view(sh).cpu().numpy() for key, v in acc.items()}
    out['m2'] = .5 * (out['m2_h1'] + out['m2_h2'])
    out['m4'] = .5 * (out['m4_h1'] + out['m4_h2'])
    out['half'] = (out['m2_h1'] - out['m2_h2']).mean(1)
    out.update(T=T, L=L, chains=chains, seconds=time.time() - t0)
    return out


def records_from_moments(per_L):
    """per_L: dict L -> moment dict (m2, m4 [nT, chains], T). Returns prediction records."""
    rec = []
    for L in sorted(per_L):
        d = per_L[L]
        u = binder(d['m2'], d['m4'])
        for k, T in enumerate(d['T']):
            m2, m4 = float(d['m2'][k].mean()), float(d['m4'][k].mean())
            rec.append(dict(L=int(L), T=float(T), status='ok', m2=m2, m4=m4, U4=float(u[k]), logm2=float(np.log(m2)),
                            chains=int(d['m2'].shape[1])))
    return rec


def write_prediction(path_stem, method, target_sys, records, information, per_L=None, extra=None):
    """Write <stem>.npz (per-chain arrays, when per_L is given) and then <stem>.json, both atomically; the json is
    written last, so its presence implies a complete npz."""
    npz = None
    if per_L is not None:
        npz = str(path_stem) + '.npz'
        arrs = {}
        for L, d in per_L.items():
            for key, name in (('m2', 'm2'), ('m4', 'm4'), ('m2_h1', 'm2h1'), ('m2_h2', 'm2h2'), ('m4_h1', 'm4h1'),
                              ('m4_h2', 'm4h2')):
                arrs[f'{name}_L{L}'] = d[key]
            arrs[f'T_L{L}'] = np.asarray(d['T'])
        atomic_savez(npz, **arrs)
    obj = dict(schema=SCHEMA, method=method, target=target_sys.name, system=target_sys.as_dict(),
               information=information, records=records, per_chain=None if npz is None else Path(npz).name,
               **(extra or {}))  # per_chain: file name relative to the json's directory
    check_prediction(obj)
    dump_json(obj, str(path_stem) + '.json')
    return obj


def check_prediction(obj):
    """Validate a prediction object against the schema (used by writers, tests and consumers)."""
    assert obj['schema'] == SCHEMA, obj.get('schema')
    for k in ('method', 'target', 'records', 'information'):
        assert k in obj, k
    seen = set()
    for r in obj['records']:
        assert {'L', 'T', 'status'} <= set(r)
        assert np.isfinite(r['T']) and r['T'] > 0
        key = (r['L'], round(r['T'], 9))
        assert key not in seen, f'duplicate record {key}'
        seen.add(key)
        if r['status'] == 'ok':
            assert {'m2', 'm4', 'U4'} <= set(r)
            assert 0 < r['m2'] <= 1 and r['m2'] ** 2 - 1e-9 <= r['m4'] <= r['m2'] + 1e-9
            assert abs(r['U4'] - (1 - r['m4'] / (3 * r['m2'] ** 2))) < 1e-6
        else:
            assert r['status'] == 'abstain'
    return True
