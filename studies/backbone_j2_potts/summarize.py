"""G1 summary (read-only, CPU): one table over the J2 and Potts tasks from the score files (PLAN.md section 8).

  python -B summarize.py [--j2 OUT_j2_s0 OUT_j2_s1 OUT_j2_s2] [--potts OUT_potts] [--write DIR]

Per unit (task, family alias, model seed), on the primary periodic protocol of the external run and on every other
periodic protocol that was rolled out (two DIFFERENT log-error estimands, never merged; Audit r2-A G1-M03):
  r            = A_unit / A_ref - 1 (window-mean loop area; proto.cycles_report 'rel_A_m') with its 95 % interval
  stationary   = the unit's periodic-stationarity test on the window (not available -> transient comparison only)
  E_m2_full_record = the score's proto.errors 'E_m2': mean over ALL record times of |log m2_unit - log m2_ref| (point, SE)
  E_m2_phase   = phase-curve log error on the fixed evaluation window (phase_metrics.py; point, 95 % interval, noise
                 floor) with its window and class (steady_state / finite_window); absent until phase_metrics.py has run
  D_emu        = |r_unit| - |r_paired emulator unit| on the same reference resamples (primary protocol; point, 95 % interval)
  the paired emulator unit's own r, and per family the statistic against the classical baseline (fss_t) with its
  distribution over the seeds.
No pass / fail rule is applied here: values, intervals and counts only. Missing or unverifiable score files are listed.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _get(d, *ks):
    for k in ks:
        d = (d or {}).get(k) if isinstance(d, dict) else None
    return d


def rows(task, sc, units, emu_of, primary_key, pm=None):
    out = []; pm = pm or {}
    for key, e in sc['protocols'].items():
        cyc = e.get('cycles')
        if not cyc:
            continue
        for u, (alias, seed) in units.items():
            m = _get(cyc, 'methods', u) or {}; em = emu_of(seed); me = _get(cyc, 'methods', em) or {}
            ph = _get(pm, 'protocols', key, 'methods', u) or {}
            r = dict(task=task, protocol=key, unit=u, family=alias, seed=seed, r=m.get('rel_A_m'), r_ci95=m.get('rel_A_m_ci95'),
                     stationary=_get(m, 'stationary_test', 'passed'), status=m.get('status'), E_m2_full_record=_get(e, 'summary', u, 'E_m2'),
                     E_m2_phase=ph.get('E_m2_phase'), E_m2_phase_ci95=ph.get('E_m2_phase_ci95'), E_m2_phase_floor=ph.get('noise_floor'),
                     window_cycles=_get(pm, 'protocols', key, 'window_cycles'), **{'class': ph.get('class')},
                     emulator_unit=em, r_emulator=me.get('rel_A_m'), r_emulator_ci95=me.get('rel_A_m_ci95'),
                     stationary_emulator=_get(me, 'stationary_test', 'passed'), E_m2_full_record_emulator=_get(e, 'summary', em, 'E_m2'),
                     E_m2_phase_emulator=(_get(pm, 'protocols', key, 'methods', em) or {}).get('E_m2_phase'),
                     truth_window_ok=_get(cyc, 'truth_test', 'passed'), comparison=cyc.get('comparison'),
                     r_fss_t=_get(cyc, 'methods', 'fss_t', 'rel_A_m'), primary_protocol=key == primary_key)
            if key == primary_key:
                p = _get(sc, 'primaries', f'{u}_vs_{em}', 'primary') or {}
                r.update(D_emu=p.get('point'), D_emu_ci95=p.get('ci95'), D_emu_sd=p.get('sd'), D_emu_status=p.get('status'))
            out.append(r)
    return out


def counts(tasks, n_planned):
    """PLAN.md section 8 summary per family over all tasks, fixed denominator (units planned per family; failed and
    unavailable units count as not available): (a) stationary units, (b) |r| range, (c) D_emu signs and intervals that
    exclude 0, (d) units with |r_unit| < |r_fss_t|; E_m2_phase ranges split by class. Primary protocol (P = 200, L = 128)
    of each task only. Descriptive counts: nominal intervals over several units are not a family-wise test (Audit r2-A 5)."""
    out = {}
    for fam, n in n_planned.items():
        rr = [r for t in tasks for r in t['rows'] if r['primary_protocol'] and r['family'].endswith(fam)]
        av = [r for r in rr if r['r'] is not None]
        d = [r for r in rr if r.get('D_emu') is not None]
        out[fam] = dict(n_planned=n, n_rows=len(rr), stationary=sum(1 for r in rr if r['stationary']),
                        abs_r_range=[min(abs(r['r']) for r in av), max(abs(r['r']) for r in av)] if av else None,
                        D_emu_negative=sum(1 for r in d if r['D_emu'] < 0), D_emu_positive=sum(1 for r in d if r['D_emu'] > 0),
                        D_emu_ci_excludes_0=sum(1 for r in d if r.get('D_emu_ci95') and (r['D_emu_ci95'][0] > 0 or r['D_emu_ci95'][1] < 0)),
                        closer_than_fss_t=sum(1 for r in av if r['r_fss_t'] is not None and abs(r['r']) < abs(r['r_fss_t'])),
                        training_failed=sum(1 for t in tasks for u in t.get('training_failed') or [] if u.rsplit('_s', 1)[0].endswith(fam)),
                        n_steady_state=sum(1 for r in rr if r.get('class') == 'steady_state'),
                        E_m2_phase_range_steady_state=(lambda v: [min(v), max(v)] if v else None)([r['E_m2_phase'] for r in rr if r.get('class') == 'steady_state' and r.get('E_m2_phase') is not None]),
                        E_m2_phase_range_finite_window=(lambda v: [min(v), max(v)] if v else None)([r['E_m2_phase'] for r in rr if r.get('class') == 'finite_window' and r.get('E_m2_phase') is not None]),
                        not_available=n - len(av))
    return out


def load_j2(out):
    out = Path(out); cfg = json.loads((out / 'cfg_effective.json').read_text()); sp = out / 'i9' / 'score_i9.json'; k = cfg['i9_contract_seed']
    subs = sorted((out / 'subsets').glob('*/i9/score_i9.json')) if (out / 'subsets').exists() else []
    if not sp.exists() and not subs:
        return None, f'{sp}: missing'
    if sp.exists():       # normal path (Audit r2-A G1-M01: this branch did not read the file)
        sc = json.loads(sp.read_text())
    else:                 # failed units: per-family subset scores (PLAN.md 7.2); merged for the table
        parts = [json.loads(q.read_text()) for q in subs]; sc = dict(parts[0]); sc['protocols'] = {}; sc['primaries'] = {}
        for prt in parts:
            for key, e in prt['protocols'].items():
                if key not in sc['protocols']:
                    sc['protocols'][key] = json.loads(json.dumps(e))
                else:
                    sc['protocols'][key]['summary'].update(e['summary'])
                    if e.get('cycles'):
                        sc['protocols'][key]['cycles']['methods'].update(e['cycles']['methods'])
            sc['primaries'].update(prt['primaries'])
    failed = sorted(q.name.split('_TRAINING_FAILED')[0] for q in (out / f's{k}' / 'pred').glob('*_TRAINING_FAILED.json'))
    pm = {'protocols': {}}
    for q in [out / 'i9' / 'phase_metrics.json'] + (sorted((out / 'subsets').glob('*/i9/phase_metrics.json')) if (out / 'subsets').exists() else []):
        if q.exists():
            for key, e in json.loads(q.read_text())['protocols'].items():
                pm['protocols'].setdefault(key, dict(e, methods={}))['methods'].update(e['methods'])
    units = {f'{f}_s{j}': (f, int(j)) for f in sorted(cfg['families']) for j in cfg['model_seeds']}
    pr = (sc.get('frozen_official') or {}).get('primary_result') or {}; spec = pr.get('spec') or {}
    pk = f"{spec.get('protocol', 'hyst')}_L{spec.get('L', 128)}"
    fam = {f: _get(sc, 'primaries', f'{f}_vs_fss_t') for f in sorted(cfg['families'])}
    return dict(task=f'J2 contract {k}', training_failed=failed, rows=rows(f'j2s{k}', sc, units, lambda j: 'emu' if j == 1 else f'emu_s{j}', pk, pm), family_vs_fss_t=fam,
                gate=sc.get('frozen_point_reproduction'), notes=sc.get('notes'), external_state=sc.get('external_state_at_our_lock'),
                our_lock=sc.get('our_lock'), score_file=str(sp)), None


def load_potts(out):
    out = Path(out); cfg = json.loads((out / 'cfg_effective.json').read_text()); sp = out / 'score.json'
    if not sp.exists():
        return None, f'{sp}: missing'
    sc = json.loads(sp.read_text()); units = {f'{a}_s{j}': (a, int(j)) for a in sorted(cfg['families']) for j in cfg['model_seeds']}
    spec = _get(sc, 'frozen_official', 'primary_result', 'spec') or {}; pk = f"{spec.get('protocol', 'hyst')}_L{spec.get('L', 128)}"
    fam = {a: _get(sc, 'primaries', f'{a}_vs_fss_t') for a in sorted(cfg['families'])}
    return dict(task='Potts', training_failed=sc.get('training_failed') or [], rows=rows('potts', sc, units, lambda j: cfg['reference']['emu_of_seed'][str(j)], pk,
                                                                                json.loads((out / 'phase_metrics.json').read_text()) if (out / 'phase_metrics.json').exists() else None), family_vs_fss_t=fam,
                gate=sc.get('frozen_point_reproduction'), notes=sc.get('notes'), external_state=sc.get('external_state_at_our_lock'),
                our_lock=sc.get('our_lock'), score_file=str(sp)), None


def fmt(x, n=3):
    return '-' if x is None else (f'{x:+.{n}f}' if isinstance(x, (int, float)) else str(x))


def ci(c):
    return '-' if not c else f'[{c[0]:+.3f}, {c[1]:+.3f}]'


def markdown(tasks, missing):
    L = ['# G1 summary: N3 backbones on the J2 and Potts tasks', '',
         'r = loop-area relative deviation on the evaluation window; D_emu = |r_unit| - |r_emulator| (negative: the backbone is closer to the reference).',
         'E_m2_full_record = mean over all record times of |log m2 - log m2_ref| (the score); E_m2_phase = phase-curve log error on the window (phase_metrics.py).',
         'Class: steady_state = reference and unit periodic-stationary on the window; otherwise finite_window (finite-time-window diagnostic).',
         'Intervals are nominal 95 % chain-bootstrap intervals conditional on the fitted checkpoints; counts over P / L / units are descriptive, not tests.',
         'Values and intervals only (PLAN.md section 8).', '']
    for t in tasks:
        L += [f"## {t['task']}", '', f"- reproduction of the external point values: {t['gate']}", f"- reference state at our lock: {_get(t, 'external_state', 'lock_relation')}",
              f"- notes: {t['notes']}", '',
              '| protocol | window | unit | class | r | 95 % interval | E_m2_full_record | E_m2_phase [95 %] (floor) | emulator unit | r (emulator) | D_emu | 95 % interval |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for r in t['rows']:
            w = r.get('window_cycles'); ws = f"{w[0]}-{w[-1]}" if w else '-'
            L.append(f"| {r['protocol']} | {ws} | {r['unit']} | {r.get('class') or '-'} | {fmt(r['r'])} | {ci(r['r_ci95'])} | {fmt(_get(r, 'E_m2_full_record', 'point'))} | "
                     f"{fmt(r.get('E_m2_phase'))} {ci(r.get('E_m2_phase_ci95'))} ({fmt(r.get('E_m2_phase_floor'))}) | "
                     f"{r['emulator_unit']} | {fmt(r['r_emulator'])} | {fmt(r.get('D_emu'))} | {ci(r.get('D_emu_ci95'))} |")
        L.append('')
        for f, p in t['family_vs_fss_t'].items():
            h = _get(p, 'primary') or {}; d = _get(p, 'distribution') or {}
            L.append(f"- {f} against fss_t (seed-1 unit): {fmt(h.get('point'))} {ci(h.get('ci95'))}; units available {d.get('n_available')}/{d.get('n_units')}, "
                     f"range [{fmt(d.get('min'))}, {fmt(d.get('max'))}]")
        L.append('')
    if missing:
        L += ['## Missing', ''] + [f'- {m}' for m in missing]
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--j2', nargs='*', default=[str(HERE / f'OUT_j2_s{k}') for k in (0, 1, 2)]); ap.add_argument('--potts', nargs='*', default=[str(HERE / 'OUT_potts')])
    ap.add_argument('--write'); ap.add_argument('--n-planned', type=json.loads, default={'dilres': 12, 'mpnn': 12},
                                                help='units planned per family (default: 3 J2 contracts x 3 seeds + Potts 3 seeds)')
    a = ap.parse_args(argv); tasks, missing = [], []
    for fn, outs in ((load_j2, a.j2), (load_potts, a.potts)):
        for o in outs:
            if not (Path(o) / 'cfg_effective.json').exists():
                missing.append(f'{o}: no output yet'); continue
            t, why = fn(o)
            (tasks.append(t) if t else missing.append(why))
    cnt = counts(tasks, a.n_planned)
    md = markdown(tasks, missing) + '\n## Counts (PLAN.md 8; primary protocol; fixed denominators)\n\n' + '\n'.join(f'- {f}: {json.dumps(v)}' for f, v in cnt.items()) + '\n'
    if a.write:
        d = Path(a.write); d.mkdir(parents=True, exist_ok=True)
        (d / 'SUMMARY.json').write_text(json.dumps(dict(tasks=tasks, counts=cnt, missing=missing), indent=1)); (d / 'SUMMARY.md').write_text(md)
    print(md); return 0


if __name__ == '__main__':
    sys.exit(main())
