"""Calibration of the A02 periodic-stationarity test on EXACTLY stationary nulls built from real pilot chains (round-3
N1). For each pilot (hyst L32, hyst L48 of smoke_r3b): every chain's window cycles are randomly permuted (exactly
periodic-stationary in distribution, real per-chain variance kept), chains are resampled with replacement to
k x the pilot chain count, and the full periodic_test is applied. Reports the pass rate per check and overall, for
several chain multipliers and delta_phase values -> the chain count the prespecified tolerances require.
Usage: python calib_periodic.py SMOKE_DIR OUT_PREFIX     (CPU; reads only SMOKE_DIR, writes OUT_PREFIX.json/.md)"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proto  # noqa: E402


def null_sample(d, p, w, mult, rng):
    t = d['t']; cyc = proto.cycle_of(t, p); B = d['m'].shape[1] * mult; j = rng.integers(0, d['m'].shape[1], B)
    m, ec = d['m'][:, j].copy(), d['ec'][:, j].copy()
    for b in range(B):
        perm = rng.permutation(w); mm, ee = m[:, b].copy(), ec[:, b].copy()
        for cw, cp in zip(w, perm):
            m[cyc == cw, b] = mm[cyc == cp]; ec[cyc == cw, b] = ee[cyc == cp]
    return m, ec


def main(smoke, prefix, mults=(1, 4, 10, 30), reps=8, deltas=(.10, .15, .20)):
    smoke = Path(smoke); cfg = json.loads((smoke / 'cfg_effective.json').read_text()); pc = dict(proto.PERIODIC, **cfg.get('periodic', {}))
    pc['nb'] = 100; rng = np.random.default_rng(20261022); out = dict(tolerances=pc, results={})
    for key in ('hyst_L32', 'hyst_L48'):
        name = key.rsplit('_', 1)[0]; p = [x for x in cfg['protocols'] if x['name'] == name][0]
        d = dict(np.load(smoke / 'truth' / f'pilot_{key}.npz')); w = list(range(2, p['n_periods']))
        for mult in mults:
            rows = []
            for r in range(reps):
                m, ec = null_sample(d, p, w, mult, rng)
                res = {}
                for dp in deltas:
                    tt = proto.periodic_test(d['t'], d['T'], m, ec, p, w, dict(pc, delta_phase=dp), rs=np.random.RandomState(r))
                    res[dp] = tt
                rows.append(res)
            entry = dict(chains=int(d['m'].shape[1] * mult))
            for dp in deltas:
                entry[f'delta_phase_{dp}'] = dict(pass_rate=float(np.mean([x[dp]['passed'] for x in rows])),
                                                  check_pass_rates={k: float(np.mean([x[dp]['checks'][k] for x in rows])) for k in rows[0][dp]['checks']})
            out['results'][f'{key}_x{mult}'] = entry; print(key, mult, json.dumps(entry), flush=True)
    Path(prefix + '.json').write_text(json.dumps(out, indent=1))
    lines = ['# A02 calibration on exactly stationary nulls from real pilot chains (round-3 N1)', '',
             f"window = cycles 2..n-1, reps = {reps} per cell; tolerances {json.dumps({k: pc[k] for k in ('delta_cycle', 'delta_window', 'area_floor', 'min_cycles')})}", '',
             '| pilot × chains | ' + ' | '.join(f'pass (δ_phase {dp})' for dp in deltas) + ' | binding checks at δ_phase 0.10 (pass rate < 1) |', '|' + '---|' * (len(deltas) + 2)]
    for k, e in out['results'].items():
        b = {c: v for c, v in e['delta_phase_0.1']['check_pass_rates'].items() if v < 1}
        lines.append(f"| {k} ({e['chains']}) | " + ' | '.join(f"{e[f'delta_phase_{dp}']['pass_rate']:.2f}" for dp in deltas) + f' | {b} |')
    Path(prefix + '.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
