"""GP-FSS through shared/fss/fss.py, imported and called unchanged.

fss.py's interface and assumptions (read from its source, 2026-10-14):
  * input: ONE file named tsm_<TARGET>.npz with T_fine (>=4 increasing temperatures) and, per size L <= 24 and grid tag in
    {fine, wide}: <tag>_L<L>_m2c, _m4c ([temperature, >= 12 independent chains] per-chain time averages), _rhat_m2, _ess_m2
    ([temperature]). Cells with rhat >= 1.1 or ESS < 100 or |T / median(T_fine) - 1| > relative_window (.08) are
    dropped. >= 3 sizes required. No array may carry L > 24 or the words truth/tlarge.
  * model: U4 = F(x) + q G(x), log m2 = -2 (beta/nu) log(L/Lref) + H(x) + q J(x), x = (T - Tc)/Twidth (L/Lref)^(1/nu),
    q = (L/Lref)^-omega; polynomial and GP candidates; hyper-parameters chosen on held-out small chains (70/30 split,
    stratified by the 3 initialisation thirds when chains % 3 == 0); all-small refit. Tc is bounded by the T_fine end points.
  * output: predictions of U4 and log<m2> for requested (L, T) pairs, or 'abstain' outside the observed scaled-coordinate
    support. It does NOT model <|m|>, so connected susceptibility cannot be predicted by GP-FSS (scorer marks it n/a).
  * fss.run refuses output paths inside claude_* directories (protection of the original experiments). We therefore let
    it write into a fresh temporary directory outside the project and copy the JSON to our prediction directory
    (exclusive create). Nothing else about the call is changed.
What GP-FSS sees here: only the equilibrium per-chain moments computed from the contract's small-system coarse
trajectories (the same frames the emulator trains on), and the list of requested (L, T). No truth.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

P3 = Path(__file__).resolve().parents[3]


def import_fss():
    d = str(P3 / 'shared/fss')
    if d not in sys.path:
        sys.path.insert(0, d)
    import fss
    return fss


def write_tsm(path, cells, T_fine, T_wide=None):
    """cells: {(tag, L): dict(T=[nT], m2c=[nT, chains], m4c=[nT, chains], rhat_m2=[nT], ess_m2=[nT])}; tag fine|wide.
    Writes the fss.py input schema. path must be named tsm_<TARGET>.npz."""
    path = Path(path)
    if not path.name.startswith('tsm_') or path.suffix != '.npz':
        raise ValueError('GP-FSS input must be named tsm_<TARGET>.npz')
    A = dict(T_fine=np.asarray(T_fine, float))
    if T_wide is not None:
        A['T_wide'] = np.asarray(T_wide, float)
    for (tag, L), c in cells.items():
        if L > 24:
            raise ValueError('GP-FSS calibration is small-system only (L <= 24)')
        grid = A['T_fine'] if tag == 'fine' else A['T_wide']
        if not np.allclose(grid, c['T']):
            raise ValueError(f'{tag}_L{L} temperatures differ from T_{tag}')
        p = f'{tag}_L{L}_'
        A[p + 'm2c'] = np.asarray(c['m2c'], float); A[p + 'm4c'] = np.asarray(c['m4c'], float)
        A[p + 'rhat_m2'] = np.asarray(c['rhat_m2'], float); A[p + 'ess_m2'] = np.asarray(c['ess_m2'], float)
    np.savez(path, **A)
    return path


def run_gpfss(tsm_path, sizes, temperatures, out_json, method='all', seed=20261007, max_size=256,
              relative_window=.08, fixed_exponents=False):
    """Call fss.run unchanged on paired (sizes[i], temperatures[i]); copy its JSON to out_json (refuses overwrite)."""
    fss = import_fss(); out_json = Path(out_json)
    if out_json.exists():
        raise FileExistsError(out_json)
    with tempfile.TemporaryDirectory(prefix='h2h_gpfss_') as td:
        tmp = Path(td) / 'fit.json'
        fss.run(str(tsm_path), str(tmp), list(map(int, sizes)), list(map(float, temperatures)),
                fss.default_candidates(method), seed, fixed_exponents, max_size, relative_window)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, 'rb') as src, open(out_json, 'xb') as dst:
            shutil.copyfileobj(src, dst)
    return json.loads(out_json.read_text())


def table(result):
    """{(L, T rounded 7): dict(U4, m2, sd...)} for status 'ok' predictions of the selected model; abstentions omitted."""
    out = {}
    for p in result.get('predictions', []):
        if p.get('status') == 'ok':
            out[(int(round(p['L'])), round(float(p['T']), 7))] = dict(U4=p['U4'], m2=float(np.exp(p['logm2'])),
                                                                       logm2=p['logm2'], sd=p.get('conditional_sd'))
    return out


def lookup(tab, L, Ts, key):
    """Array over Ts of tab[(L, T)][key], NaN where GP-FSS abstained."""
    return np.array([tab.get((int(L), round(float(T), 7)), {}).get(key, np.nan) for T in Ts], float)


def prefilter(cells, T_fine, relative_window=.08, rhat_max=1.1, ess_min=100):
    """Mirror fss.load_small's per-cell gate (rhat < 1.1, ESS >= 100, |T/median(T_fine) - 1| <= window) and drop any
    group that would keep < 3 temperatures, because fss.load_small rejects the WHOLE input if one group does.
    Returns (kept cells, list of dropped group names with their pass counts). Dropping is logged by every caller."""
    centre = float(np.median(T_fine)); kept, dropped = {}, []
    for (tag, L), c in cells.items():
        T = np.asarray(c['T'], float)
        ok = (np.asarray(c['rhat_m2']) < rhat_max) & (np.asarray(c['ess_m2']) >= ess_min) & (np.abs(T / centre - 1) <= relative_window)
        if ok.sum() < 3:
            dropped.append(dict(group=f'{tag}_L{L}', n_pass=int(ok.sum()), n=len(T)))
        else:
            kept[(tag, L)] = c
    return kept, dropped


def scan_pairs(sizes, T_lo, T_hi, n):
    """Paired (L, T) request lists of a uniform scan grid (rounded to 1e-6) for every size."""
    grid = np.round(np.linspace(T_lo, T_hi, n), 6)
    return [L for L in sizes for _ in grid], [float(T) for _ in sizes for T in grid], grid


def ok_temperatures(tab, L):
    """Sorted temperatures at which GP-FSS returned an 'ok' prediction for size L (its scaled-coordinate support)."""
    return np.array(sorted(T for (LL, T) in tab if LL == int(L)), float)


def pick_inside(T_ok, n):
    """n (approximately) evenly spaced temperatures chosen AMONG the ok scan points (so predictions exist exactly)."""
    T_ok = np.asarray(T_ok, float)
    if len(T_ok) <= n:
        return T_ok.tolist()
    idx = np.unique(np.round(np.linspace(0, len(T_ok) - 1, n)).astype(int))
    return T_ok[idx].tolist()


OUTSIDE = 'outside size ceiling or observed scaled-coordinate support'


def status_table(result):
    """{(L, T rounded 7): 'ok' | 'outside_support' | 'failed'} for the selected model (Audit A06): abstention because the
    point lies outside the prespecified size ceiling / scaled-coordinate support is NOT a failure; any other abstention
    (non-physical or infeasible moments, fit failure) inside that support is a numerical failure."""
    out = {}
    for p in result.get('predictions', []):
        k = (int(round(p['L'])), round(float(p['T']), 7))
        out[k] = 'ok' if p.get('status') == 'ok' else 'outside_support' if p.get('reason') == OUTSIDE else 'failed'
    return out
