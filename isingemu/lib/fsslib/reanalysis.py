"""Read-only, matched-cell reanalysis of the archived calibration ("main"), relaxation-mode ("dyn") and
Tc-precision ("tc") result JSON.

Inputs: <root>/<study>/results.json below the data root (--root, default the data root) and the study configuration
isingemu/reference/<study>/configs/main.json (tc.json for diag_tc_precision), with <study> = diag_calibration,
diag_relaxation_modes, diag_tc_precision.

The studies' own analysis modules are not imported: their entry points write output files.
All statistics are descriptive. Seeds share target truth and calibration data;
no independent-sample p values or confidence intervals are claimed here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import isingemu

BRANCH_DIRS = {'main': 'diag_calibration', 'dyn': 'diag_relaxation_modes', 'tc': 'diag_tc_precision'}


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def mean(values):
    return statistics.mean(values) if values else None


def strict_json(value):
    """Refuse nonfinite output rather than emitting nonstandard JSON."""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def sanitize(value, issues, path='$'):
    """Preserve raw source separately; map legacy NaN/Inf to explicit missing."""
    if isinstance(value, float) and not math.isfinite(value):
        issues.append(path)
        return None
    if isinstance(value, dict):
        return {k: sanitize(v, issues, f'{path}.{k}') for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize(v, issues, f'{path}[{i}]') for i, v in enumerate(value)]
    return value


def sims_for(cfg, branch):
    seeds = cfg['train_seeds'] if branch == 'main' else cfg['seeds_old'] + cfg['seeds_new']
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate planned seeds')
    return [f'emu{s}' for s in seeds]


def xs_for(cfg, size):
    xs = cfg['x_eval_large'] if size >= cfg['large_from'] else cfg['x_eval']
    if any(not finite(x) for x in xs) or len(set(xs)) != len(xs):
        raise ValueError('Invalid planned temperature grid')
    return list(xs)


def row_index(rows, branch):
    key = 'method' if branch == 'main' else 'variant'
    indexed = {}
    for row in rows:
        ident = (row['sim'], row['target'], row['L'], row[key])
        if ident in indexed:
            raise ValueError(f'Duplicate result row: {ident}')
        indexed[ident] = row
    return indexed


def cell_map(row, cfg, branch):
    if row is None:
        return {}
    xs = xs_for(cfg, row['L']); cells = row['cells']
    if branch == 'main' and (len(cells) != len(xs) or row.get('n_cells', len(cells)) != len(xs)):
        raise ValueError('Main positional cell count does not match configured grid')
    out = {}
    for i, cell in enumerate(cells):
        if branch == 'main':
            x, temp = xs[i], None  # main cells carry no x: indexed by position in the shared grid
        else:
            if cell is None or not finite(cell.get('x')) or not finite(cell.get('T')):
                continue
            x, temp = cell['x'], cell['T']
            if x not in xs:
                raise ValueError(f'Unplanned temperature coordinate {x}')
        if x in out:
            raise ValueError(f'Duplicate cell coordinate {x}')
        valid = (cell is not None and cell.get('resolved') is True
                 and finite(cell.get('dU')) and finite(cell.get('dm')))
        # main stores |dU|, |dm| per cell (legacy_core/analysis.py cell_metrics); tc stores signed
        # emulator-minus-truth dU and m2_emu/m2_truth-1. Signed values are only exposed when the source has them.
        signed = valid and branch != 'main'
        out[x] = dict(T=temp, valid=valid, E_U=abs(cell['dU']) if valid else None,
                      E_m=abs(cell['dm']) if valid else None,
                      S_U=cell['dU'] if signed else None, S_m=cell['dm'] if signed else None)
    return out


def errors(cells, xs):
    return {key: mean([cells[x][key] for x in xs]) for key in ('E_U', 'E_m')}


def matched_comparison(rows, cfg, branch, emu_method, baseline_sim, baseline_method, size, targets, sims=None):
    """Use one common cell intersection across every planned seed and baseline.

    Requiring all seed rows for a target avoids silently changing seed weights.
    A partial cell intersection is descriptive and always labelled PARTIAL.
    Target macro averages count each baseline target once, not once per seed.
    """
    sims = sims_for(cfg, branch) if sims is None else sims
    at = row_index(rows, branch); xs = xs_for(cfg, size)
    units, per_target, missing_targets = [], [], []
    for target in targets:
        baseline = cell_map(at.get((baseline_sim, target, size, baseline_method)), cfg, branch)
        emulators = {s: cell_map(at.get((s, target, size, emu_method)), cfg, branch) for s in sims}
        common = [x for x in xs if x in baseline and baseline[x]['valid'] and
                  all(x in emulators[s] and emulators[s][x]['valid'] and
                      emulators[s][x]['T'] == baseline[x]['T'] for s in sims)] if sims else []
        if not common:
            missing_targets.append(target)
        b = errors(baseline, common)
        local = []
        for sim in sims:
            e = errors(emulators[sim], common)
            rec = dict(sim=sim, target=target, L=size, common_x=common,
                       n_expected_cells=len(xs), n_matched_cells=len(common),
                       missing_x=[x for x in xs if x not in common],
                       missing_row=not bool(emulators[sim]), baseline_missing_row=not bool(baseline),
                       complete=len(common) == len(xs) and bool(xs), emulator=e, baseline=b,
                       delta={k: e[k] - b[k] if common else None for k in e})
            units.append(rec); local.append(rec)
        per_target.append(dict(target=target, common_x=common, n_seeds=len(sims),
                               emulator={k: mean([u['emulator'][k] for u in local]) if common else None for k in b},
                               baseline=b))
    available = [t for t in per_target if t['common_x']]
    n_complete = sum(u['complete'] for u in units)
    macro = {group: {k: mean([t[group][k] for t in available]) for k in ('E_U', 'E_m')}
             for group in ('emulator', 'baseline')}
    return dict(status='COMPLETE' if units and n_complete == len(units) else 'PARTIAL',
                emu_method=emu_method, baseline_sim=baseline_sim, baseline_method=baseline_method, L=size,
                planned_targets=list(targets), n_expected_units=len(units), n_complete_units=n_complete,
                n_matched_units=sum(bool(u['n_matched_cells']) for u in units),
                n_expected_targets=len(targets), n_matched_targets=len(available), missing_targets=missing_targets,
                n_baseline_target_estimates=len(available), per_unit=units, per_target=per_target, macro=macro,
                uncertainty='Descriptive only: baseline/truth reused across seeds; no independent seed-pair inference.')


def member_specs(branch, method):
    """Four-way shared set: emulator, classical surrogate, FSS estimate, truth replica (noise floor)."""
    if branch == 'main':
        return dict(emulator=('EMU', method), classical=('classical', method),
                    FSS_est=('none', 'FSS_est'), truth_replica=('truth', 'truth_replica'))
    return dict(emulator=('EMU', method), classical=('classical', method),
                FSS_est=('fss', f'fss_{method}_est'), truth_replica=('truth_replica', 'replica'))


def seed_spread(values):
    vals = [v for v in values if v is not None]
    if len(vals) != len(values) or not vals:
        return None
    return dict(min=min(vals), max=max(vals), sd=statistics.stdev(vals) if len(vals) > 1 else None, n=len(vals))


def shared_comparison(rows, cfg, branch, method, size, targets, sims=None):
    """Every method on exactly one cell set per target.

    A cell enters only when every planned seed's emulator row, the classical row, the FSS_est
    row and the truth-replica row are all valid there and (tc) carry the identical physical T.
    Target macro means count each target once; the emulator value per target is the seed mean.
    """
    sims = sims_for(cfg, branch) if sims is None else sims
    at = row_index(rows, branch); xs = xs_for(cfg, size); specs = member_specs(branch, method)
    per_target = []
    for target in targets:
        maps = {}
        for name, (sim, meth) in specs.items():
            if sim == 'EMU':
                for s in sims:
                    maps[(name, s)] = cell_map(at.get((s, target, size, meth)), cfg, branch)
            else:
                maps[(name, None)] = cell_map(at.get((sim, target, size, meth)), cfg, branch)
        common, excluded = [], []
        for x in xs:
            bad = sorted({name if s is None else f'{name}:{s}' for (name, s), m in maps.items()
                          if x not in m or not m[x]['valid']})
            temps = {m[x]['T'] for m in maps.values() if x in m}
            if not sims:
                bad.append('emulator:no_planned_seeds')
            if not bad and len(temps) != 1:
                bad.append('temperature_mismatch')
            (excluded.append(dict(x=x, invalid_or_missing=bad)) if bad else common.append(x))
        temps = [next(iter({m[x]['T'] for m in maps.values()})) for x in common]
        seed_err = {s: errors(maps[('emulator', s)], common) if common else dict(E_U=None, E_m=None) for s in sims}
        rec = dict(target=target, common_x=common, common_T=temps, excluded_cells=excluded,
                   n_expected_cells=len(xs), n_common_cells=len(common), complete=len(common) == len(xs) and bool(xs),
                   emulator_per_seed=seed_err,
                   emulator_seed_spread={k: seed_spread([seed_err[s][k] for s in sims]) if common else None for k in ('E_U', 'E_m')})
        rec['methods'] = {name: (dict(E_U=mean([seed_err[s]['E_U'] for s in sims]), E_m=mean([seed_err[s]['E_m'] for s in sims]))
                                 if name == 'emulator' else errors(maps[(name, None)], common)) if common else dict(E_U=None, E_m=None)
                          for name in specs}
        per_target.append(rec)
    available = [t for t in per_target if t['common_x']]
    macro = {name: {k: mean([t['methods'][name][k] for t in available]) for k in ('E_U', 'E_m')} for name in specs}
    return dict(status='COMPLETE' if per_target and all(t['complete'] for t in per_target) else 'PARTIAL',
                method=method, L=size, members={k: list(v) for k, v in specs.items()}, planned_targets=list(targets),
                planned_seeds=list(sims), n_expected_targets=len(targets), n_matched_targets=len(available),
                missing_targets=[t['target'] for t in per_target if not t['common_x']],
                shared_cells={t['target']: t['common_x'] for t in per_target}, per_target=per_target, macro=macro,
                metric_definition='E_U = mean |U4_pred - U4_truth|; E_m = mean |m2_pred/m2_truth - 1|, over the shared cells.',
                uncertainty='Descriptive only: truth, classical and FSS values are shared across seeds.')


def dyn_sensitivity(result, cfg):
    """Alternative D2 applies tau/trend tolerances to every planned unit.

    Also reports per-unit D1, per-mode |e|, and both trend aggregations:
    the recorded rule (per-unit signed trend, mean across units, then abs) and abs-first mean.
    """
    at = {}
    for r in result['rows']:
        key = (r['sim'], r['target'], r['L'], r['cls'])
        if key in at:
            raise ValueError(f'Duplicate dynamic cell {key}')
        at[key] = r
    tol = cfg['tolerance']; units = []
    for seed in cfg['seeds']:
        for target in cfg['targets']:
            sim = f'emu{seed}'; grouped = {}; logs = []
            missing = []; missing_d1 = []
            for k in range(4):
                vals = []
                for size in cfg['primary_sizes']:
                    r = at.get((sim, target, size, f'm{k}'))
                    if r is None or r.get('ok') is not True or not finite(r.get('e_scalar_k0')):
                        missing.append([size, f'm{k}'])
                    else:
                        vals.append(r['e_scalar_k0'])
                    if k:  # D1 uses m1..m3, as dyn.py unit_err(u, 'logS', ['m1','m2','m3'], prim)
                        if r is None or not finite(r.get('logS')):
                            missing_d1.append([size, f'm{k}'])
                        else:
                            logs.append(abs(r['logS']))
                grouped[k] = vals
            complete = not missing
            trend = mean(grouped[3]) - mean(grouped[0]) if complete else None
            absolute = mean([abs(v) for vals in grouped.values() for v in vals]) if complete else None
            d1 = mean(logs) if not missing_d1 else None
            pass_tau = bool(complete and absolute <= tol['logtau'])
            pass_trend = bool(complete and abs(trend) <= tol['trend'])
            units.append(dict(sim=sim, target=target, complete=complete, missing_cells=missing,
                              mean_abs_log_tau=absolute, signed_trend_m3_minus_m0=trend,
                              per_mode_mean_abs={f'm{k}': mean([abs(v) for v in grouped[k]]) if complete else None for k in range(4)},
                              k0_mean_abs=mean([abs(v) for v in grouped[0]]) if complete else None,
                              nonzero_mean_abs=mean([abs(v) for k in (1, 2, 3) for v in grouped[k]]) if complete else None,
                              D1_mean_abs_logS=d1, D1_missing_cells=missing_d1,
                              passed_D1=bool(d1 is not None and d1 <= tol['logS']) if 'logS' in tol else None,
                              passed_logtau=pass_tau, passed_trend=pass_trend, passed=pass_tau and pass_trend))
    available = [u for u in units if u['complete']]
    if result.get('missing'):
        verdict = 'INCOMPLETE'
    elif len(available) != len(units) or not units:
        verdict = 'UNDECIDED_UNRESOLVED_UNITS'
    elif all(u['passed'] for u in units):
        verdict = 'SCALAR_CLOCK_SUFFICIENT'
    elif result.get('decisions', {}).get('D3_mode_adapter', {}).get('passed') is True:
        verdict = 'MODE_ADAPTER_HELPS'
    else:
        verdict = 'KINETICS_NOT_TRANSFERRED'
    trends = [u['signed_trend_m3_minus_m0'] for u in available]
    signed_mean = mean(trends)
    d1s = [u['D1_mean_abs_logS'] for u in units if u['D1_mean_abs_logS'] is not None]
    return dict(recorded_verdict=result.get('verdict'), recorded_decisions=result.get('decisions'),
                recorded_missing=result.get('missing', []), alternative_verdict=verdict,
                alternative_rule='Every planned unit must satisfy both absolute log-tau and absolute signed m3-minus-m0 trend tolerances; D3 is unchanged.',
                n_expected_units=len(units), n_available_units=len(available),
                n_failed_units=sum(not u['passed'] for u in available), per_unit=units,
                n_units_passing=dict(logtau=sum(u['passed_logtau'] for u in units), trend=sum(u['passed_trend'] for u in units),
                                     both=sum(u['passed'] for u in units),
                                     D1=sum(bool(u['passed_D1']) for u in units) if 'logS' in tol else None),
                pooled=dict(mean_abs_log_tau=mean([u['mean_abs_log_tau'] for u in available]),
                            D1_mean_abs_logS=mean(d1s) if len(d1s) == len(units) else None,
                            signed_trend_mean=signed_mean,
                            trend_signed_mean_then_abs=abs(signed_mean) if signed_mean is not None else None,
                            trend_abs_first_mean=mean([abs(t) for t in trends]),
                            per_mode_mean_abs={f'm{k}': mean([u['per_mode_mean_abs'][f'm{k}'] for u in available]) for k in range(4)}),
                pooled_signed_trend=signed_mean)


def replica_key(branch):
    return ('truth', 'truth_replica') if branch == 'main' else ('truth_replica', 'replica')


def signed_at(row, cells, xs, branch):
    """Signed emulator-minus-truth: dU and m2_pred/m2_truth-1.

    main cells hold only absolute errors, so main exposes the Tref signed values stored on the row.
    """
    if branch != 'main':
        ok = all(x in cells and cells[x]['valid'] for x in xs)
        return dict(source='cells', dU_mean=mean([cells[x]['S_U'] for x in xs]) if ok else None,
                    dm_mean=mean([cells[x]['S_m'] for x in xs]) if ok else None,
                    dU_Tref=cells[0.]['S_U'] if 0. in cells and cells[0.]['valid'] else None,
                    dm_Tref=cells[0.]['S_m'] if 0. in cells and cells[0.]['valid'] else None)
    valid0 = 0. in cells and cells[0.]['valid']
    ratio = row.get('m2_ratio_Tref') if row else None
    return dict(source='main row Tref fields (cells store absolute errors only)', dU_mean=None, dm_mean=None,
                dU_Tref=row['dU_Tref'] if valid0 and finite(row.get('dU_Tref')) else None,
                dm_Tref=ratio - 1 if valid0 and finite(ratio) else None)


def size_growth(rows, cfg, branch, method, noise_k=3.):
    """Descriptive error growth, common x and identical seed/target at all sizes.

    A ratio is `noise_limited` when its denominator error is below noise_k times the truth-replica
    error on the same cells and size; such ratios, and ratios whose floor is unavailable, are excluded
    from the summary medians.
    """
    at = row_index(rows, branch); sizes = sorted(cfg['eval_sizes']); wanted = [-.01, 0., .01]
    rk = replica_key(branch); units = []; missing = []
    floors = {}
    for target in cfg['targets']:
        for L in sizes:
            rep = cell_map(at.get((rk[0], target, L, rk[1])), cfg, branch)
            def floor(xs):
                ok = all(x in rep and rep[x]['valid'] for x in xs)
                return errors(rep, xs) if ok else dict(E_U=None, E_m=None)
            floors[(target, L)] = dict(common=floor(wanted), tref=floor([0.]))

    def ratios(data, fl, target):
        out = []
        for a, b in zip(sizes, sizes[1:]):
            rec = dict(sizes=[a, b])
            for k in ('E_U', 'E_m'):
                den, f = data[a][k], fl(target, a)[k]
                rec[k + '_ratio'] = data[b][k] / den if den > 0 else None
                rec[k + '_denominator'] = den; rec[k + '_denominator_floor'] = f
                rec[k + '_noise_limited'] = None if f is None else bool(den < noise_k * f)
            out.append(rec)
        return out
    for sim in sims_for(cfg, branch):
        for target in cfg['targets']:
            rws = {L: at.get((sim, target, L, method)) for L in sizes}
            maps = {L: cell_map(rws[L], cfg, branch) for L in sizes}
            if not sizes or any(x not in maps[L] or not maps[L][x]['valid'] for L in sizes for x in wanted):
                missing.append([sim, target]); continue
            values = {L: errors(maps[L], wanted) for L in sizes}
            tref = {L: errors(maps[L], [0.]) for L in sizes}
            units.append(dict(sim=sim, target=target, by_size=values, tref_by_size=tref,
                              floor_by_size={L: floors[(target, L)]['common'] for L in sizes},
                              tref_floor_by_size={L: floors[(target, L)]['tref'] for L in sizes},
                              signed_by_size={L: signed_at(rws[L], maps[L], wanted, branch) for L in sizes},
                              ratios=ratios(values, lambda t, L: floors[(t, L)]['common'], target),
                              tref_ratios=ratios(tref, lambda t, L: floors[(t, L)]['tref'], target)))

    def summary(field):
        out = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            rec = dict(sizes=[a, b])
            for k in ('E_U', 'E_m'):
                rs = [u[field][i] for u in units]
                use = [r[k + '_ratio'] for r in rs if r[k + '_noise_limited'] is False and r[k + '_ratio'] is not None]
                rec[k] = dict(median_ratio=statistics.median(use) if use else None, n_used=len(use),
                              n_noise_limited=sum(r[k + '_noise_limited'] is True for r in rs),
                              n_floor_unavailable=sum(r[k + '_noise_limited'] is None for r in rs))
            out.append(rec)
        return out
    n_expected = len(sims_for(cfg, branch)) * len(cfg['targets'])
    return dict(status='COMPLETE' if units and len(units) == n_expected else 'PARTIAL', method=method, common_x=wanted,
                noise_k=noise_k, n_expected_units=n_expected, n_complete_units=len(units), missing_units=missing, per_unit=units,
                summary=dict(common=summary('ratios'), tref=summary('tref_ratios')),
                interpretation='Absolute-error growth, not an exponent estimate or causal effect. Tref is x=0 at each size; physical T need not be identical. '
                               'Ratios with denominator < noise_k x truth-replica error are noise_limited and excluded from summary medians; read signed_by_size instead.')


class Snapshot:
    def __init__(self, root):
        self.root = root; self.raw = {}; self.issues = {}

    def read(self, relative, path=None):
        path = self.root / relative if path is None else Path(path)
        if not path.is_file():
            return None
        raw = path.read_bytes(); self.raw[relative] = raw
        issues = []; value = sanitize(json.loads(raw), issues)
        if issues:
            self.issues[relative] = issues
        return value

    def capture(self, relative):
        path = self.root / relative
        if path.is_file() and relative not in self.raw:
            self.raw[relative] = path.read_bytes()


def branch_summary(snapshot, branch, noise_k=3.):
    folder = BRANCH_DIRS[branch]
    name = 'tc.json' if folder == 'diag_tc_precision' else 'main.json'
    cfg = snapshot.read(f'{folder}/configs/{name}', isingemu.path(f'reference/{folder}/configs/{name}'))
    if cfg is None:
        return dict(status='MISSING_CONFIG')
    result = snapshot.read(f'{folder}/results.json')
    if result is None:
        seeds = (cfg['seeds_old'] + cfg['seeds_new'] if branch == 'tc'
                 else cfg['train_seeds'] if branch == 'main' else cfg['seeds'])
        n_units = len(seeds) * len(cfg['targets'])
        return dict(status='INCOMPLETE', reason='MISSING_RESULTS', planned_seeds=seeds, n_expected_units=n_units,
                    n_expected_unit_sizes=n_units * len(cfg.get('eval_sizes', cfg.get('sizes', []))), n_available_units=0,
                    note='No recorded final analysis exists. No success or reconstructed verdict inferred from partial jobs.')
    if branch == 'dyn':
        return dyn_sensitivity(result, cfg)
    comparisons = []
    methods = ['cal_RG'] if branch == 'main' else ['v1', 'v2']
    for method in methods:
        for size in cfg['eval_sizes']:
            comparisons.append(matched_comparison(result['rows'], cfg, branch, method, 'classical', method, size, cfg['classical_targets']))
            comparisons.append(matched_comparison(result['rows'], cfg, branch, method, 'none' if branch == 'main' else 'fss',
                                                  'FSS_est' if branch == 'main' else f'fss_{method}_est', size, list(cfg['targets'])))
    # four-way shared set (emulator, classical, FSS_est, truth replica) on the classical targets
    shared = [shared_comparison(result['rows'], cfg, branch, method, size, cfg['classical_targets'])
              for method in methods for size in cfg['eval_sizes']]
    strata = []
    if branch == 'tc':
        for seed_group in ('old', 'new'):
            sims = [f'emu{s}' for s in cfg[f'seeds_{seed_group}']]
            for target_group in ('old', 'new'):
                targets = [t for t in cfg['targets'] if (t in cfg['new_targets']) == (target_group == 'new')]
                for method in methods:
                    for baseline, bm, ts in [('classical', method, [t for t in targets if t in cfg['classical_targets']]), ('fss', f'fss_{method}_est', targets)]:
                        if sims and ts:
                            strata.append(dict(seed_group=seed_group, target_group=target_group,
                                               comparison=matched_comparison(result['rows'], cfg, branch, method, baseline, bm, cfg['decision_size'], ts, sims)))
    missing = result.get('missing_files', result.get('missing', []))
    complete = not missing and result.get('complete', True) and result.get('verdict') != 'INCOMPLETE'
    if not complete:
        status, reason = 'INCOMPLETE', 'RECORDED_RESULT_INCOMPLETE'
    elif all(c['status'] == 'COMPLETE' for c in comparisons + shared):
        status, reason = 'COMPLETE', None
    else:
        status, reason = 'PARTIAL', 'UNMATCHED_CELLS'
    return dict(status=status, reason=reason,
                recorded_verdict=result.get('verdict'), recorded_decisions=result.get('decisions'), recorded_missing=missing,
                comparisons=comparisons, shared_comparisons=shared, strata=strata,
                growth=[size_growth(result['rows'], cfg, branch, method, noise_k) for method in methods],
                temperature_identity=('Main source cells index the shared target truth array; coordinates inferred from configured x grid after exact length validation.' if branch == 'main' else 'Both x and physical T must match exactly; no rounding/tolerance join.'),
                oracle_disclosure='FSS_est and standard calibration use source-model priors; exact target-Tc oracle branches are excluded from these baseline comparisons.')


def run(root, output, noise_k=3.):
    """Read input bytes once, compute in memory, then create an exclusive output."""
    started = time.perf_counter(); root = Path(root).resolve(); output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing existing output: {output}')
    resolved_output = output.resolve()
    for branch in ('main', 'dyn', 'tc'):
        protected = (root / BRANCH_DIRS[branch]).resolve()
        if resolved_output == protected or protected in resolved_output.parents:
            raise ValueError('Output must be outside existing experiment directories')
    snapshot = Snapshot(root)
    if not (finite(noise_k) and noise_k > 0):
        raise ValueError('noise_k must be positive and finite')
    result = {branch: branch_summary(snapshot, branch, noise_k) for branch in ('main', 'dyn', 'tc')}
    code = Path(__file__).read_bytes()
    result['limitations'] = ['No new simulation, convergence test or causal attribution.',
                            'No confidence interval from repeated classical values. Per-unit and target-macro summaries are descriptive.',
                            'Source nonfinite entries become null, are listed in provenance, and cannot contribute valid cells.',
                            'Missing tc results remain missing; this tool never executes legacy analysis or resumes jobs.']
    result['runtime_seconds'] = time.perf_counter() - started
    provenance = dict(created_utc=datetime.now(timezone.utc).isoformat(), root=str(root), interpreter=sys.executable,
                      inputs={name: dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)) for name, raw in snapshot.raw.items()},
                      nonfinite_source_paths=snapshot.issues, implementation_sha256=hashlib.sha256(code).hexdigest(),
                      input_consistency='Each file read once. This is not an atomic snapshot across concurrent upstream writers.')
    result_text, provenance_text = strict_json(result), strict_json(provenance)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'source_snapshot').mkdir()
    for name, raw in snapshot.raw.items():
        dest = output / 'source_snapshot' / name; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(raw)
    (output / 'source_snapshot' / 'reanalysis.py').write_bytes(code)
    (output / 'results.json').write_text(result_text)
    (output / 'provenance.json').write_text(provenance_text)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=None, help='data root (default: the configured data root)')
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing paths are refused')
    parser.add_argument('--noise-k', type=float, default=3., help='Ratio is noise_limited if its denominator < k x truth-replica error')
    args = parser.parse_args(argv)
    try:
        result = run(args.root or isingemu.data_root(), args.output, args.noise_k)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f'reanalysis: {exc}\n')
    print(strict_json({b: result[b].get('status', result[b].get('alternative_verdict')) for b in ('main', 'dyn', 'tc')}), end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
