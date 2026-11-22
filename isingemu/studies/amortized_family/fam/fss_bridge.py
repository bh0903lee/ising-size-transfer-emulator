"""Per-target small-only GP-FSS baseline (lib/fsslib/fss.py, loaded unchanged) in the family prediction format.

1. build_tsm(): small micro runs (L = 8, 16, 24; role 'fsssmall', independent streams) at T_fine = Tref_small * (1 +
   offsets) -> tsm_<target>.npz with the schema fss.load_small() reads (fine_L{L}_m2c/m4c/rhat_m2/ess_m2 + T_fine;
   per-T summaries from lib/legacy_core/sim.py summarize(), loaded unchanged) and tsm_<target>.json (Tref).
2. run_fss(): fss.run() exactly as written, with fss.safe_output() replaced by a guard that allows outputs only below
   the run's output directory and still refuses overwrites. Nothing else in fss is changed.
3. fss_records(): U4 and log m2 -> records with m2 = exp(logm2), m4 = 3 (1 - U4) m2^2 (the implied fourth moment),
   abstentions passed through with status 'abstain'.
"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

from .data import micro_moments, order_by_start_type
from .util import TAU, atomic_savez, dump_json

import isingemu

FSS_PATH = isingemu.path('lib/fsslib/fss.py')
MAIN_SIM_PATH = isingemu.path('lib/legacy_core/sim.py')
OUT_ROOT = None  # set by run.out_dir(): the run's output directory


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fss_module():
    if 'family_fss' not in sys.modules:
        mod = _load('family_fss', FSS_PATH)

        def safe_output_family(path):
            path = Path(path).resolve()
            if OUT_ROOT is None or Path(OUT_ROOT).resolve() not in path.parents:
                raise ValueError(f'family bridge writes only below the run output directory {OUT_ROOT}')
            if path.exists():
                raise FileExistsError(f'refusing to overwrite {path}')
            return path
        mod.safe_output = safe_output_family
    return sys.modules['family_fss']


def main_summarize():
    if 'family_main_sim' not in sys.modules:
        _load('family_main_sim', MAIN_SIM_PATH)
    return sys.modules['family_main_sim'].summarize


FINE_OFFSETS = np.linspace(-.035, .035, 15)


def build_tsm(sysm, Tref, outdir, sizes=(8, 16, 24), chains=24, burn=2000, nrec=2000, offsets=FINE_OFFSETS,
              manifest=None, tref_info=None, before_save=None, arm='fine'):
    """Small micro summaries for one target in fss.load_small's schema.
    arm: 'fine' (default budget) or 'matched' (budget matched to the amortised context; block tag = arm).
    nrec / burn may be dicts {L: value}. Chains are reordered so start types form contiguous thirds (cold+, cold-,
    hot), the layout fss.split_chains stratifies on.
    before_save: callable run after the simulations and before the files are written (manifest hook).
    Returns (path, seconds, budget, block_ids)."""
    summarize = main_summarize()
    T = Tref * (1 + np.asarray(offsets))
    arrs = dict(T_fine=T.astype(np.float64))
    secs, bud, ids = 0., dict(chain_sweeps=0, site_updates=0), []
    for L in sizes:
        nr = nrec[L] if isinstance(nrec, dict) else nrec
        bu = burn[L] if isinstance(burn, dict) else burn
        mm = micro_moments(sysm, 'fsssmall', L, T, chains, bu, nr, tag=arm, series=True, manifest=manifest)
        secs += mm['seconds']
        ids.append(list(mm['id']))
        for k in bud:
            bud[k] += mm['budget'][k]
        per = [summarize(order_by_start_type(mm['m'][:, k, :], axis=1)) for k in range(len(T))]
        for key in per[0]:
            arrs[f'fine_L{L}_{key}'] = np.stack([np.asarray(p[key]) for p in per])
    if before_save is not None:
        before_save()
    Path(outdir).mkdir(parents=True, exist_ok=True)
    path = Path(outdir) / f'tsm_{sysm.name}.npz'
    dump_json(dict(target=sysm.name, Tref=float(Tref), Tref_source='family tref_small (U4 crossing L8/L16, small only)',
                   T_fine=T.tolist(), sizes=list(sizes), chains=chains, burn=burn, nrec=nrec, sim_seconds=secs,
                   tref_info=tref_info, arm=arm, budget=bud, blocks=ids,
                   chain_layout='contiguous start-type thirds (cold+, cold-, hot)'), Path(outdir) / f'tsm_{sysm.name}.json')
    atomic_savez(path, **arrs)  # written last: its presence implies a complete json
    return path, secs, bud, ids


def tsm_from_series(name, T, series, outdir, Tref, ids, meta=None):
    """tsm_<name>.npz / .json from already simulated magnetisation series {L: [nrec, nT, chains]} (no new simulation).
    Used by the gp_fss_tcscan arm on the Tref scan data (stage 1, all sizes on one T grid)."""
    summarize = main_summarize()
    arrs = dict(T_fine=np.asarray(T, np.float64))
    for L, m in series.items():
        per = [summarize(order_by_start_type(m[:, k, :], axis=1)) for k in range(len(T))]
        for key in per[0]:
            arrs[f'fine_L{L}_{key}'] = np.stack([np.asarray(p[key]) for p in per])
    Path(outdir).mkdir(parents=True, exist_ok=True)
    dump_json(dict(target=name, Tref=float(Tref), T_fine=list(map(float, T)), sizes=sorted(series), arm='tcscan',
                   budget=dict(chain_sweeps=0, site_updates=0), blocks=[ids[L] for L in sorted(ids)],
                   source='Tref scan stage 1 (role tcscan): no additional target-specific simulation', **(meta or {})),
              Path(outdir) / f'tsm_{name}.json')
    atomic_savez(Path(outdir) / f'tsm_{name}.npz', **arrs)
    return Path(outdir) / f'tsm_{name}.npz'


def matched_nrec(ctx_site_updates, sizes, chains, n_T, burn):
    """nrec per size so that the micro budget of a GP-FSS arm equals the amortised context budget (site updates),
    split equally across sizes; burn counts toward the budget. Returns {L: nrec} (even, >= 2) or None if the
    budget cannot even pay the burn-in."""
    per = ctx_site_updates / len(sizes)
    out = {}
    for L in sizes:
        sweeps = per / (chains * n_T * L * L)
        nr = int((sweeps - burn) / TAU) // 2 * 2  # one record per TAU sweeps; even
        if nr < 2:
            return None
        out[L] = nr
    return out


def run_fss(tsm_path, out_json, sizes, temperatures, method='all', max_size=128):
    """Cross sizes x temperatures and call fss.run (selection on small validation chains, all-small refit)."""
    fss = fss_module()
    pairs = [(L, T) for L in sizes for T in temperatures]
    return fss.run(tsm_path, out_json, [p[0] for p in pairs], [p[1] for p in pairs], fss.default_candidates(method),
                   max_size=max_size)


def fss_records(result):
    rec = []
    for p in result['predictions']:
        if p['status'] != 'ok':
            rec.append(dict(L=int(p['L']), T=float(p['T']), status='abstain', reason=p.get('reason')))
            continue
        m2 = math.exp(p['logm2'])
        m4 = 3 * (1 - p['U4']) * m2 * m2
        rec.append(dict(L=int(p['L']), T=float(p['T']), status='ok', m2=m2, m4=m4, U4=float(p['U4']),
                        logm2=float(p['logm2'])))
    return rec
