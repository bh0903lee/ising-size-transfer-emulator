"""Model-zoo analyses: Spearman correlation (non-finite entries ranked worst) and its model bootstrap."""
import numpy as np
from scipy.stats import rankdata


def worst(x):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), x, np.inf)


def spearman(a, b):
    (ra, rb) = (rankdata(worst(a)), rankdata(worst(b)))
    if len(ra) < 3 or ra.std() == 0 or rb.std() == 0:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def rank_boot(S, Eb, idx, rng, keys):
    B = Eb.shape[0]
    out = {k: np.full(B, np.nan) for k in keys}
    idx = np.asarray(idx)
    if len(idx) < 3:
        return out
    for b in range(B):
        ix = idx[rng.integers(0, len(idx), len(idx))]
        for k in keys:
            out[k][b] = spearman(S[k][ix], Eb[b, ix])
    return out


def ci(v, level):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return [float('nan'), float('nan')]
    return [float(np.quantile(v, (1 - level) / 2)), float(np.quantile(v, 1 - (1 - level) / 2))]
