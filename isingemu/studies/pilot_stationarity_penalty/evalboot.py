"""Equilibrium metrics with the same formulas as the output-structure pilot's boot.py (D = RMS over 9 T of |U4 diff| and
log<m2> ratio), chain bootstrap (emulator and truth both resampled). Truth = that pilot's curve_truth_L*.npz."""
import os
import numpy as np
import s2d

_TR = {}


def truth(L):
    """Truth curve of size L from the data root (loaded on first use)."""
    if L not in _TR:
        _TR[L] = np.load(os.path.join(s2d.P2DIR, f'curve_truth_L{L}.npz'))
    return _TR[L]


def stat(m2, m4): a, b = m2.mean(1), m4.mean(1); return 1 - b / (3 * a * a), a


def D(e, t): (ue, me), (ut, mt) = e, t; return np.sqrt(((ue - ut) ** 2).mean()), np.sqrt((np.log(me / mt) ** 2).mean())


def d_boot(prefix, nb=2000, seed=20261014):
    """prefix: path without _L{L}.npz. Returns dict with D32_U4 (+ci), D32_logm2 (+ci), D16_U4 (+ci), m2 ratio at L32 per T."""
    rs = np.random.RandomState(seed); out = {}
    for L in (16, 32):
        e = np.load(f'{prefix}_L{L}.npz'); t = truth(L); C = t['m2'].shape[1]
        pt = D(stat(e['m2'], e['m4']), stat(t['m2'], t['m4'])); bs = []
        for _ in range(nb):
            i, j = rs.randint(0, C, C), rs.randint(0, C, C)
            bs.append(D(stat(e['m2'][:, i], e['m4'][:, i]), stat(t['m2'][:, j], t['m4'][:, j])))
        out[f'D{L}_U4'] = float(pt[0]); out[f'D{L}_logm2'] = float(pt[1])
        if nb:
            bs = np.array(bs); out[f'D{L}_U4_ci'] = np.percentile(bs[:, 0], [2.5, 97.5]).tolist(); out[f'D{L}_logm2_ci'] = np.percentile(bs[:, 1], [2.5, 97.5]).tolist()
        if L == 32:
            out['m2_ratio_L32'] = (e['m2'].mean(1) / t['m2'].mean(1)).tolist()
            out['max_rel_half_drift_L32'] = float(np.abs(e['half'] / e['m2'].mean(1)).max())
    return out
