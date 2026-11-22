"""Descriptive pooled analysis of the primary and held-out zoos (pre-registered as descriptive only; no gate, no verdict).

Runs at the end of analysis_NN if cfg['pooled'] is set, and can be re-run by hand later with job_pooled(cfg, <out>/data,
'NN') (reads no truth, only the two results files). It never waits for the primary zoo: if the primary zoo's
results_NN.json is absent, pooled_NN.json records the status 'A3_RESULTS_ABSENT'. Keys a3 / a3b = primary / held-out zoo.

Units: the gate set of each study (finite E128, S1, S2), taken from the two results files as they are. Checks: both
studies used the same truth files (sha256 of tlarge_NN_L64/L128); S1 data identity is reported (same streams by design).
Statistics: Spearman(S1, E128) and Spearman(S2, E128) on the pooled set, rho(S2) - rho(S1), model bootstrap stratified by
study (no truth/prediction chain resampling: the primary zoo's chain draws are not stored, so these CIs are narrower than the gate
CIs), top-1 regret of S1 and S2 on the pooled set, and the within-study values for reference. Dose ladder: the primary zoo's base
checkpoint m101 and the primary zoo interventions next to the held-out zoo dose ladder, per direction and dose, E128
relative to the primary zoo's m101."""
import json
import numpy as np
from .common import load_json, save_json, sha256, p3path
from .analysis import spearman, ci

KEYS = ('S1', 'S2')


def _units(res, study):
    rows = []
    for mid in res.get('gate_set', []):
        r = res['models'][mid]
        rows.append(dict(study=study, model=mid, S1=r['S1'], S2=r['S2'], E128=r['E128']))
    return rows


def pooled_stats(units, B, rng, level=0.95):
    """units: list of dicts (study, model, S1, S2, E128) with finite values. Returns the pooled description."""
    S = {k: np.array([u[k] for u in units], float) for k in KEYS + ('E128',)}
    study = np.array([u['study'] for u in units])
    res = dict(n=len(units), n_by_study={s: int((study == s).sum()) for s in sorted(set(study))})
    res['spearman'] = {k: spearman(S[k], S['E128']) for k in KEYS}
    res['rho_S2_minus_S1'] = res['spearman']['S2'] - res['spearman']['S1']
    draws = {k: np.full(B, np.nan) for k in KEYS}
    strata = [np.flatnonzero(study == s) for s in sorted(set(study))]
    if len(units) >= 3:
        for b in range(B):
            ix = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in strata if len(g)])
            for k in KEYS:
                draws[k][b] = spearman(S[k][ix], S['E128'][ix])
    res['spearman_ci_model_boot'] = {k: ci(draws[k], level) for k in KEYS}
    res['rho_S2_minus_S1_ci_model_boot'] = ci(draws['S2'] - draws['S1'], level)
    best = float(np.min(S['E128'])) if len(units) else float('nan')
    res['regret_top1'] = {}
    for k in KEYS:
        if not len(units):
            res['regret_top1'][k] = None; continue
        i = int(np.argmin(S[k])); res['regret_top1'][k] = dict(selected=f"{units[i]['study']}:{units[i]['model']}", E128=float(S['E128'][i]),
                                                               ratio=float(S['E128'][i] / best) if best > 0 else float('nan'))
    res['within_study'] = {s: {k: spearman(S[k][study == s], S['E128'][study == s]) for k in KEYS} for s in sorted(set(study))}
    return res


def dose_rows(a3, a3b):
    """The primary zoo base + interventions and the held-out zoo dose ladder, per direction and dose (descriptive)."""
    base = a3['models'].get('m101', {}).get('E128')
    rows = []
    for mid, r in a3.get('A3_3', {}).get('rows', {}).items():
        rows.append(dict(study='A3', model=mid, direction=r['direction'], dose=r['level'], E128=a3['models'][mid]['E128'],
                         S1=a3['models'][mid]['S1'], S2=a3['models'][mid]['S2']))
    for mid, r in a3b.get('dose_ladder', {}).get('rows', {}).items():
        rows.append(dict(study='A3b', model=mid, direction=r['direction'], dose=r['dose'], E128=r['E128'], S1=r['S1'], S2=r['S2']))
    for r in rows:
        e = r['E128']
        r['E128_over_A3_m101'] = float(e / base) if base and e is not None and np.isfinite(e) and base > 0 else None
    rows.sort(key=lambda r: (r['direction'], float(r['dose'])))
    return dict(A3_m101=dict(E128=base, S1=a3['models'].get('m101', {}).get('S1'), S2=a3['models'].get('m101', {}).get('S2')), rows=rows)


def run_pooled(cfg, root, t='NN'):
    pc = cfg['pooled']; f3 = p3path(pc['a3_results'].format(target=t)); fb = root / f'results_{t}.json'
    out = dict(target=t, descriptive_only=True, a3_results=str(f3), a3b_results=str(fb))
    if not fb.exists():
        out['status'] = 'A3B_RESULTS_ABSENT'
    elif not f3.exists():
        out['status'] = 'A3_RESULTS_ABSENT'
        out['note'] = 'the primary zoo had not finished at analysis time; re-run by hand later (job pooled_NN).'
    else:
        a3, a3b = load_json(f3), load_json(fb)
        out.update(a3_results_sha256=sha256(f3), a3_config=a3.get('config'), a3_gate_status=a3.get('gate_status'),
                   a3b_gate_status=a3b.get('gate_status'))
        common = sorted(set(a3.get('truth_files', {})) & set(a3b.get('truth_files', {})))
        same_truth = bool(common) and all(a3['truth_files'][k] == a3b['truth_files'][k] for k in common)
        out['truth_files_compared'] = common; out['same_truth'] = same_truth
        fs3 = p3path(pc['a3_s1data']); fsb = root / 'data' / 's1data.json'
        out['s1data_identical'] = (load_json(fs3)['sha256'] == load_json(fsb)['sha256']) if fs3.exists() and fsb.exists() else None
        if not same_truth:
            out['status'] = 'TRUTH_MISMATCH'
        else:
            units = _units(a3, 'A3') + _units(a3b, 'A3b')
            units = [u for u in units if all(u[k] is not None and np.isfinite(u[k]) for k in KEYS + ('E128',))]
            rng = np.random.default_rng(np.random.SeedSequence([cfg['root_seed'], 7, 7]))
            out['status'] = 'COMPUTED'
            out['pooled'] = pooled_stats(units, int(pc.get('bootstrap', 2000)), rng, cfg['gates']['ci'])
            out['units'] = units
            out['dose_ladder'] = dose_rows(a3, a3b)
    save_json(root / f'pooled_{t}.json', out)
    return out


def job_pooled(cfg, out, t):
    """Manual re-run (job name pooled_<t>): out is the data directory, as for every job."""
    from .analysis import combine
    from . import models as Mo
    root = out.parent
    res = run_pooled(cfg, root, t)
    if (root / f'results_{t}.json').exists():
        combine(cfg, root, [m['id'] for m in Mo.models(cfg)])
    return res
