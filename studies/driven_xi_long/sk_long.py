"""N9 PLAN.md section 5: long-wavelength structure factor of the driven runs (post hoc, read-only, CPU).

For every (study, P, L in {128, 256}, emulator unit) the per-chain axial/diagonal modes S10, S11, S20, S30, S40 of the
coarse field are phase-averaged over the evaluation window (proto.phase_curves, as in dxi.py). All of them have a
microscopic wavelength L/|n| > 24, the largest training size. Statistic per mode:
  E_S = mean_phase |log S_pred(phase) - log S_ref(phase)|
with a paired chain bootstrap (prediction and reference chains resampled independently, stratified on chain % 3 as
in dxi.py) and a noise floor = mean E_S between two stratified halves of the reference chains (100 splits).
Also reported: the window-mean ratio sum_phase S_pred / sum_phase S_ref - 1.

Run:  python -B sk_long.py [--studies N8 N9]   (writes SK_OUT/sk_long.json and SK_OUT/sk_long.md; reads only OUT dirs)
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / 'driven_xi'
sys.path.insert(0, str(CODE))
import dxi  # noqa: E402  (frozen N8 code, imported only)
from dxi import phase_curves, proto_of, window, strat_halves, strat_resample  # noqa: E402

STUDIES = {'N8': CODE / 'OUT', 'N9': HERE / 'OUT'}
MODES = {'S10': 1.0, 'S11': 2 ** 0.5, 'S20': 2.0, 'S30': 3.0, 'S40': 4.0}   # |n| of each mode (coarse lattice)
TRAIN_L = 24
NBOOT, NHALF = 400, 100


def rs_of(*key):
    return np.random.RandomState(zlib.crc32(json.dumps(['sk_long'] + [str(k) for k in key]).encode()) % 2 ** 32)


def curves(d, p, modes):
    W = window(p)
    return {k: phase_curves(d['t'], d[k].astype(np.float64), p, W) for k in modes}   # [n_phase, B]


def es(a, b):
    """a, b: [n_phase, n] phase curves of chain means -> E_S per column."""
    with np.errstate(all='ignore'):
        return np.nanmean(np.abs(np.log(a) - np.log(b)), axis=0)


def weights(rs, B, n):
    return np.stack([np.bincount(strat_resample(rs, B), minlength=B) for _ in range(n)]) / B


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


def study(name, out):
    if not (out / 'DONE').exists():
        raise SystemExit(f'{name}: {out}/DONE missing (run not finished)')
    v = dxi.lock.verify(out / 'LOCK.json', out); tm = dxi.lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tm['ok']:
        raise SystemExit(f'{name}: lock or truth manifest check failed')
    cfg = json.loads((out / 'cfg_effective.json').read_text())
    rows = []
    for r in cfg['periods']:
        P = r['P']; p = proto_of(cfg, P)
        for L in (cfg['target_L'], cfg['big_L']):
            modes = [k for k, n in MODES.items() if L / n > TRAIN_L]
            ft = out / 'truth' / f'truth_P{P}_L{L}.npz'
            if not ft.exists():
                continue
            T = curves(np.load(ft), p, modes); Bt = next(iter(T.values())).shape[1]
            wt = weights(rs_of(name, 'truth', P, L), Bt, NBOOT)
            hs = rs_of(name, 'halves', P, L); wa, wb = np.zeros((NHALF, Bt)), np.zeros((NHALF, Bt))
            for i in range(NHALF):
                a, b = strat_halves(hs, Bt); wa[i, a] = 1 / len(a); wb[i, b] = 1 / len(b)
            half = {k: float(np.mean(es(T[k] @ wa.T, T[k] @ wb.T))) for k in modes}   # half-split E_S, variance ~ 4/B_ref
            for f in sorted((out / 'pred').glob(f'emu_s*_P{P}_L{L}.npz')):
                unit = f.name.split('_P')[0]
                E = curves(np.load(f), p, modes); Be = next(iter(E.values())).shape[1]
                we = weights(rs_of(name, unit, P, L), Be, NBOOT)
                for k in modes:
                    pt_t, pt_e = T[k].mean(1, keepdims=True), E[k].mean(1, keepdims=True)
                    point = float(es(pt_e, pt_t)[0]); boot = es(E[k] @ we.T, T[k] @ wt.T)
                    fl = half[k] * np.sqrt((1 / Be + 1 / Bt) / (4 / Bt))   # dxi.floor_of scaling to the compared chain counts
                    eci = dxi.ci(point, boot, 'pc')
                    ratio = float(pt_e.sum() / pt_t.sum() - 1)
                    bratio = (E[k] @ we.T).sum(0) / (T[k] @ wt.T).sum(0) - 1
                    rows.append(dict(study=name, P=P, L=L, unit=unit, mode=k, wavelength=L / MODES[k], B_pred=Be, B_ref=Bt,
                                     E_S=point, E_S_ci95=eci['ci95'] or [float('nan'), float('nan')], floor=float(fl), multiple=point / fl if fl > 0 else None,
                                     ratio=ratio, ratio_ci95=ci(bratio)))
            print(f'{name} P={P} L={L}: {len([x for x in rows if x["P"] == P and x["L"] == L])} rows', flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--studies', nargs='+', default=['N8', 'N9'])
    a = ap.parse_args(argv)
    rows = [x for s in a.studies for x in study(s, STUDIES[s])]
    od = HERE / 'SK_OUT'; od.mkdir(exist_ok=True)
    (od / 'sk_long.json').write_text(json.dumps(dict(plan='studies/driven_xi_long/PLAN.md r1 section 5', nboot=NBOOT, nhalf=NHALF,
                                                     dxi_sha256=dxi.lock.sha256(CODE / 'dxi.py'), rows=rows), indent=1))
    lines = ['| study | P | L | unit | mode | wavelength | E_S [95%] | floor | multiple | ratio-1 [95%] |', '|' + '---|' * 10]
    for x in rows:
        lines.append(f"| {x['study']} | {x['P']} | {x['L']} | {x['unit']} | {x['mode']} | {x['wavelength']:.0f} | {x['E_S']:.3f} "
                     f"[{x['E_S_ci95'][0]:.3f}, {x['E_S_ci95'][1]:.3f}] | {x['floor']:.3f} | {x['multiple'] if x['multiple'] is None else round(x['multiple'], 1)} | {x['ratio']:+.3f} "
                     f"[{x['ratio_ci95'][0]:+.3f}, {x['ratio_ci95'][1]:+.3f}] |")
    (od / 'sk_long.md').write_text('\n'.join(lines) + '\n')
    print('wrote', od / 'sk_long.json', len(rows), 'rows')


if __name__ == '__main__':
    main()
