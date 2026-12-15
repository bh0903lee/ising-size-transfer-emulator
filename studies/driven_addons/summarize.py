#!/usr/bin/env python
"""summarize.py - one overview of every out/<experiment>/<OUT>/eligibility.json written by eligibility.py
(read-only; writes out/SUMMARY.json and out/SUMMARY.md)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    rows = []; S = {}
    for f in sorted((HERE / 'out').glob('*/*/eligibility.json')):
        r = json.loads(f.read_text()); key = f"{r['experiment']} {r['source']['out']}"; c = r['status_change_counts']
        lab = {}   # family -> class -> label -> count (both metrics, every period, every L, every baseline)
        hidden = {}
        for P, o in r['P'].items():
            for x in o['paired']:
                for met in ('dE_m2', 'd_abs_r'):
                    d = lab.setdefault(x['family'], {}).setdefault(x['class'], {}); d[x[met]['label']] = d.get(x[met]['label'], 0) + 1
                if x['class'] == 'finite_window':
                    h = hidden.setdefault(f"P{P} L{x['L']}", {}); k = '+'.join(x['failed_sides']); h[k] = h.get(k, 0) + 1
        units = [dict(P=P, run=u['run'], failed_sides=u['failed_sides']) for P, o in r['P'].items() for u in o['models'].values() if not u['eligible']]
        rec = r.get('recheck') or []
        S[key] = dict(analysis_class=r['analysis_class'], stationarity_source=r['stationarity_source'], reference_failures=r['reference_failures'], counts=c,
                      ineligible_model_units=units, paired_labels_by_family_and_class=lab, ineligible_paired_rows_by_P_L_and_failed_sides=hidden,
                      recheck=dict(n=len(rec), not_identical=[x for x in rec if not x['identical']]))
        rows.append((key, r, S[key]))
    (HERE / 'out' / 'SUMMARY.json').write_text(json.dumps(S, indent=1))
    o = ['# Eligibility overview (studies/driven_addons/eligibility.py)', '',
         'eligible = reference and model periodic-stationary on the scoring window (paired: and the baseline curve). Numbers are unchanged; only their class is added.', '',
         '| output | class | reference failures | model units not eligible / all | of these shown as periodic-stationary in the existing Table B | paired rows not eligible / all | of these with a passing model (unmarked in existing tables) | recheck: runs / differing |',
         '|---|---|---|---|---|---|---|---|']
    for key, r, s in rows:
        c = s['counts']
        o.append(f"| {key} | {s['analysis_class']} | {'; '.join('P%s L%s' % (x['P'], x['L']) for x in s['reference_failures']) or 'none'} | {len(s['ineligible_model_units'])} / {c['n_model_units']} | "
                 f"{c['model_units'] if s['analysis_class'] != 'finite_window_by_design' else 'n/a (by design)'} | {c['paired'] if s['analysis_class'] != 'finite_window_by_design' else 'n/a'} / {c['n_paired']} | "
                 f"{c['paired_hidden_reference_or_baseline_only']} | {s['recheck']['n']} / {len(s['recheck']['not_identical'])} |")
    o += ['', '## Paired labels (both metrics, every period, size and baseline) by model family and class', '', '| output | family | class | labels |', '|---|---|---|---|']
    for key, r, s in rows:
        for fam, d in s['paired_labels_by_family_and_class'].items():
            for cl, l in sorted(d.items()):
                o.append(f"| {key} | {fam} | {cl} | {'; '.join(f'{k}: {v}' for k, v in sorted(l.items()))} |")
    o += ['', '## Not-eligible paired rows by period, size and failing side(s)', '', '| output | P, L | failing side(s): rows |', '|---|---|---|']
    for key, r, s in rows:
        for k, d in s['ineligible_paired_rows_by_P_L_and_failed_sides'].items():
            o.append(f"| {key} | {k} | {'; '.join(f'{a}: {b}' for a, b in sorted(d.items()))} |")
    o += ['', '## Model units that are not eligible', '', '| output | P | run | failing side(s) |', '|---|---|---|---|']
    for key, r, s in rows:
        for u in s['ineligible_model_units']:
            o.append(f"| {key} | {u['P']} | {u['run']} | {', '.join(u['failed_sides'])} |")
    (HERE / 'out' / 'SUMMARY.md').write_text('\n'.join(o) + '\n'); print('\n'.join(o))


if __name__ == '__main__':
    main()
