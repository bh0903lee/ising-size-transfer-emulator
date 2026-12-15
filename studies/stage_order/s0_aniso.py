"""S0 (stage_order): direction diagnostics of the existing N13 driven runs from the saved chain-mean 2D structure factor.

Read-only: studies/drive_structure/OUT/{truth,pred}/*.npz (Sk [nrec, l, l//2+1] = chain-mean |phi_k|^2, rfft over the last
axis; SkA = the same over the fixed stratified half A, chains with (b // 3) % 2 == 0).
For every unit and period: window-mean (over record phases of the scoring window, dxi.window) of
  x-modes S(a, 0) and y-modes S(0, a), a = 1..4 (smallest wave numbers), and the diagonal pair S(1, 1) vs S(-1, 1);
anisotropy index  aniso_a = log[S(a,0) / S(0,a)]  (0 for an isotropic ensemble) and the same in the two chain halves A, B
(their difference is a sampling-noise scale). Descriptive only, no verdicts. Output: s0_aniso.json and s0_aniso.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
sys.path.insert(0, str(NEXT / 'driven_xi'))
import dxi  # noqa: E402  frozen
from proto import phase_curves  # noqa: E402  frozen

OUT = NEXT / 'drive_structure' / 'OUT'
PS, L, AS = (200, 400, 1600), 128, (1, 2, 3, 4)
UNITS = [('truth', None)] + [(f'AR4-RF5-retrain_s{s}', 'A') for s in range(1, 7)] + [(f'AR1-RF5_s{s}', 'AR1') for s in range(1, 7)]


CFG = json.loads((OUT / 'cfg_effective.json').read_text())


def wmean(t, x, P):
    p = dxi.proto_of(CFG, P)
    return float(phase_curves(t, x[:, None].astype(np.float64), p, dxi.window(p)).mean())


def halves(d):
    B = d['m'].shape[1]
    nA = int((np.arange(B) // 3 % 2 == 0).sum())
    Sk, SkA = d['Sk'].astype(np.float64), d['SkA'].astype(np.float64)
    return {'all': Sk, 'A': SkA, 'B': (B * Sk - nA * SkA) / (B - nA)}


def unit(path, p):
    d = np.load(path)
    t, res = d['t'], {}
    for h, S in halves(d).items():
        r = {}
        for a in AS:
            sx, sy = wmean(t, S[:, a, 0], p), wmean(t, S[:, 0, a], p)
            r[f'a{a}'] = dict(Sx=sx, Sy=sy, aniso=float(np.log(sx / sy)))
        dg, ad = wmean(t, S[:, 1, 1], p), wmean(t, S[:, -1, 1], p)
        r['diag'] = dict(S11=dg, S_11=ad, aniso=float(np.log(dg / ad)))
        res[h] = r
    return res


def main():
    out = {}
    for p in PS:
        o = {}
        for name, arm in UNITS:
            f = OUT / ('truth' if name == 'truth' else 'pred') / (f'truth_P{p}_L{L}.npz' if name == 'truth' else f'{name}_P{p}_L{L}.npz')
            if f.exists():
                o[name] = dict(arm=arm, **unit(f, p))
        out[str(p)] = o
    (HERE / 's0_aniso.json').write_text(json.dumps(out, indent=1))
    lines = ['# S0: direction diagnostic of the existing structure drive runs (output of s0_aniso.py, descriptive)', '',
             'aniso_a = log[S(a,0)/S(0,a)], window mean, all chains (brackets: halves A, B). diag = log[S(1,1)/S(-1,1)]. Zero if isotropic.', '']
    for p in PS:
        lines += [f'## P = {p}', '', '| unit | a=1 | a=2 | a=3 | a=4 | diag | m(a1..4)/ref Sx | m/ref Sy |', '|---|---|---|---|---|---|---|---|']
        ref = out[str(p)].get('truth')
        for name, u in out[str(p)].items():
            cell = lambda k: f"{u['all'][k]['aniso']:+.3f} ({u['A'][k]['aniso']:+.3f}, {u['B'][k]['aniso']:+.3f})"
            rx = ' '.join(f"{u['all'][f'a{a}']['Sx'] / ref['all'][f'a{a}']['Sx']:.2f}" for a in AS) if ref else ''
            ry = ' '.join(f"{u['all'][f'a{a}']['Sy'] / ref['all'][f'a{a}']['Sy']:.2f}" for a in AS) if ref else ''
            lines.append(f"| {name} | " + ' | '.join(cell(f'a{a}') for a in AS) + f" | {cell('diag')} | {rx} | {ry} |")
        lines.append('')
    (HERE / 's0_aniso.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
