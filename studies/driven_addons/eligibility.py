#!/usr/bin/env python
"""eligibility.py - read-only post-processor of dxi outputs (Audit followups r1, finding F08).

The frozen scorer studies/driven_xi/dxi.py returns r / E and paired 'baseline better / worse' labels for every unit
whether or not the runs are periodic-stationary on the scoring window; its Table B flags the MODEL window only and
Table C (paired contrasts) carries no flag at all.  This tool changes no number.  It reads OUT/score.json (and, with
--recheck, the recorded npz files through dxi's own unchanged functions) and adds

  unit (P, model, L)          eligible = reference (truth of the same P, L) stationary AND model stationary
  unit (P, baseline, L)       eligible = reference stationary AND baseline curve stationary (dxi 'stationarity_m')
  paired (P, L, baseline, model)  eligible = reference AND model AND baseline curve stationary
  class                       'steady_state' if eligible, else 'finite_window' (the number is a finite-time-window
                              diagnostic); failed_sides names every side that fails, the reference first
  seed summaries              min..max over seeds, separately for (a) eligible seeds, (b) finite-window seeds, and the
                              raw all-seed range that dxi printed
  paired label counts         separately for (a) steady_state and (b) finite_window rows

An output directory declared finite-window BY DESIGN (N15 E8, the L scan: OUT_Lscan_*) is not filtered: every unit is
kept, class = 'finite_window_by_design', the stationarity of both sides is still shown.

Stationarity source: the flags recorded in score.json (truth[L].stationarity, models[..].stationarity,
baselines[L][n].stationarity_m, small[L].stationarity).  --recheck recomputes the periodic test for BOTH the reference
and every model (and the small-system runs) from the recorded npz with dxi.stationarity / dxi.proto_of / dxi.window
(imported, unchanged; CPU) and reports any disagreement with the recorded flags; the recomputed flags are then used.

Usage
  python -B eligibility.py --out <OUT dir> [--name N8] [--recheck] [--by-design-finite-window]
  python -B eligibility.py --all [--recheck]        every scored OUT of N8, N9, N12, N15 (unscored ones are skipped)
Writes studies/driven_addons/out/<experiment>/<OUT name>/eligibility.json and eligibility.md only.
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
CODE = NEXT / 'driven_xi'
BASE = ('fss_t', 'sa', 'two', 'cross')
KS = ('r', 'E_m2', 'E_xi', 'xi_ratio', 'm2_ratio')
REGISTRY = {   # experiment -> OUT directories (relative to studies)
    'N8': ['driven_xi/OUT'],
    'N9': ['driven_xi_long/OUT'],
    'N12': [f'driven_short_long/OUT_c{k}' for k in (0, 1, 2)],
    'N15': [f'drive_sensitivity/OUT_{t}' for t in ('amp015', 'amp035', 'mid225', 'mid229', 'Lscan_16_24', 'Lscan_32_64')],
}
BY_DESIGN = ('drive_sensitivity/OUT_Lscan_',)   # N15 E8: finite-window analysis by design (PLAN.md of N15)
STEADY, FINITE, DESIGN = 'steady_state', 'finite_window', 'finite_window_by_design'


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _st(s):
    """(passed, failed checks, reason) of a dxi stationarity record."""
    if s is None:
        return None, [], 'not recorded'
    return bool(s['passed']), sorted(k for k, v in (s.get('checks') or {}).items() if not v), s.get('reason')


def _pick(e, keys=KS):
    """Raw numbers of a unit, copied unchanged."""
    return {k: copy.deepcopy(e[k]) for k in keys if k in e}


def _range(units, k):
    v = [u['raw'][k]['point'] for u in units if (u['raw'].get(k) or {}).get('point') is not None]
    return [min(v), max(v)] if v else None


def seed_summary(units):
    """units: model unit records of one family and one L."""
    g = lambda sel: dict(n=len(sel), runs=[u['run'] for u in sel], range={k: _range(sel, k) for k in KS} if sel else None)
    return dict(raw_all_seeds=g(units), steady_state=g([u for u in units if u['eligible']]), finite_window=g([u for u in units if not u['eligible']]))


def derive(score, by_design=False, stat=None):
    """score: the dict of a dxi score.json. stat: optional recomputed flags {'truth'|'model'|'small': {(P, key): record}}
    replacing the recorded ones. Returns the eligibility dict; the input is not modified and every raw number is copied
    unchanged."""
    stat = stat or {}
    res = dict(analysis_class=DESIGN if by_design else 'steady_state_comparison', P={}, status_changes=[], reference_failures=[])
    for P, r in score['P'].items():
        o = dict(reference={}, models={}, seed_summary={}, baselines={}, small={}, paired=[], paired_summary={})
        ref = {}
        for L, t in r['truth'].items():
            ok, bad, why = _st(stat.get('truth', {}).get((P, L), t.get('stationarity')))
            ref[L] = ok; o['reference'][L] = dict(stationary=ok, failed_checks=bad, reason=why)
            if not ok:
                res['reference_failures'].append(dict(P=P, L=int(L), failed_checks=bad, reason=why))
        for L, s in r.get('small', {}).items():
            ok, bad, why = _st(stat.get('small', {}).get((P, L), s.get('stationarity')))
            o['small'][L] = dict(stationary=ok, failed_checks=bad)
        mod = {}
        for name, e in r['models'].items():
            L = str(e['L']); ok, bad, why = _st(stat.get('model', {}).get((P, name), e.get('stationarity')))
            sides = ([] if ref.get(L) else ['reference']) + ([] if ok else ['model']); el = not sides
            u = dict(run=name, L=e['L'], family=e['family'], reference_stationary=ref.get(L), model_stationary=ok, model_failed_checks=bad,
                     reference_failed_checks=o['reference'].get(L, {}).get('failed_checks'), eligible=el, stationary_both=el, failed_sides=sides,
                     **{'class': DESIGN if by_design else (STEADY if el else FINITE)},
                     existing_table_B_window='periodic-stationary' if ok else 'finite-time window response', raw=_pick(e))
            # status change: the existing table marks the row periodic-stationary (model side only) but the unit is not eligible
            u['status_change'] = bool(not by_design and ok and not el)
            mod[name] = u; o['models'][name] = u
            if u['status_change']:
                res['status_changes'].append(dict(kind='model unit', P=P, run=name, L=e['L'], failed_sides=sides,
                                                  existing='Table B window = periodic-stationary', now=FINITE))
        for fam in sorted({u['family'] for u in mod.values()}):
            o['seed_summary'][fam] = {}
            for L in sorted({u['L'] for u in mod.values() if u['family'] == fam}):
                us = [u for u in mod.values() if u['family'] == fam and u['L'] == L]; s = seed_summary(us)
                s['changed_vs_raw'] = bool(not by_design and s['steady_state']['n'] != s['raw_all_seeds']['n'])
                o['seed_summary'][fam][str(L)] = s
                if s['changed_vs_raw']:
                    res['status_changes'].append(dict(kind='seed range', P=P, family=fam, L=L, existing=f"range over {s['raw_all_seeds']['n']} seeds",
                                                      now=f"{s['steady_state']['n']} eligible, {s['finite_window']['n']} finite-window",
                                                      finite_window_runs=s['finite_window']['runs']))
        cnt = {STEADY: {}, FINITE: {}}
        for L, bl in r.get('baselines', {}).items():
            o['baselines'][L] = {}
            for n in BASE:
                if n not in bl:
                    continue
                b = bl[n]; bok = bool(b.get('stationarity_m')); sides = ([] if ref.get(L) else ['reference']) + ([] if bok else ['baseline'])
                o['baselines'][L][n] = dict(reference_stationary=ref.get(L), baseline_stationary_m=bok, eligible=not sides, failed_sides=sides,
                                            small_inputs_not_stationary=[int(k) for k, v in o['small'].items() if not v['stationary']],
                                            **{'class': DESIGN if by_design else (STEADY if not sides else FINITE)}, raw=_pick(b, ('r', 'E_m2', 'm2_ratio')))
                for m, c in (b.get('paired') or {}).items():
                    u = mod.get(m); mok = bool(u and u['model_stationary'])
                    ps = ([] if ref.get(L) else ['reference']) + ([] if mok else ['model']) + ([] if bok else ['baseline']); el = not ps
                    row = dict(P=P, L=int(L), baseline=n, model=m, family=u['family'] if u else None, reference_stationary=ref.get(L), model_stationary=mok,
                               baseline_stationary_m=bok, eligible=el, failed_sides=ps, **{'class': DESIGN if by_design else (STEADY if el else FINITE)},
                               dE_m2=copy.deepcopy(c['dE_m2']), d_abs_r=copy.deepcopy(c['d_abs_r']))
                    row['status_change'] = bool(not by_design and not el)
                    row['hidden_in_existing_tables'] = bool(not by_design and not el and mok)   # model row says periodic-stationary; nothing marks the pair
                    o['paired'].append(row)
                    if not by_design:
                        for met in ('dE_m2', 'd_abs_r'):
                            d = cnt[STEADY if el else FINITE].setdefault(n, {}).setdefault(row['family'] or '?', {}).setdefault(str(L), {}).setdefault(met, {})
                            d[c[met]['label']] = d.get(c[met]['label'], 0) + 1
                        if not el:
                            res['status_changes'].append(dict(kind='paired comparison', P=P, L=int(L), baseline=n, model=m, failed_sides=ps,
                                                              existing=f"Table C labels dE_m2 '{c['dE_m2']['label']}', d|r| '{c['d_abs_r']['label']}' without a window flag",
                                                              now=FINITE, hidden=row['hidden_in_existing_tables']))
        o['paired_summary'] = cnt if not by_design else {DESIGN: 'labels kept per row; not split (finite-window analysis by design)'}
        res['P'][P] = o
    sc = res['status_changes']
    res['status_change_counts'] = dict(model_units=sum(x['kind'] == 'model unit' for x in sc), seed_ranges=sum(x['kind'] == 'seed range' for x in sc),
                                       paired=sum(x['kind'] == 'paired comparison' for x in sc),
                                       paired_hidden_reference_or_baseline_only=sum(x['kind'] == 'paired comparison' and x['hidden'] for x in sc),
                                       n_model_units=sum(len(o['models']) for o in res['P'].values()), n_paired=sum(len(o['paired']) for o in res['P'].values()))
    return res


# ------------------------------------------------------------------------------------------------ recheck with dxi's own functions

def import_dxi():
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    import dxi  # noqa: E402  (frozen scorer, imported unchanged)
    return dxi


def stationarity_from_arrays(dxi, d, p, cfg, key):
    """dxi.stationarity on recorded arrays d (t, T, m, ec) - the same call as in dxi.model_block / score_P; only the
    attributes that function reads are supplied."""
    import types
    R = types.SimpleNamespace(t=d['t'], T=d['T'], m_raw=d['m'], ec_raw=d['ec'], p=p, W=dxi.window(p))
    return dxi.stationarity(R, cfg, key)


def recheck(out, score, log=print):
    """Recompute the periodic test for the reference, every model and the small runs from OUT's npz files. Returns
    (stat, report): stat in the format of derive(), report = list of dicts with recorded vs recomputed flags."""
    import numpy as np
    dxi = import_dxi(); out = Path(out); cfg = json.loads((out / 'cfg_effective.json').read_text())
    stat = dict(truth={}, model={}, small={}); rep = []

    def one(kind, P, key, f, k, rec):
        t0 = time.time()
        with np.load(out / f) as z:
            d = {x: z[x] for x in ('t', 'T', 'm', 'ec')}
        s = stationarity_from_arrays(dxi, d, dxi.proto_of(cfg, int(P)), cfg, k); stat[kind][(P, key)] = s
        same = rec is not None and bool(rec['passed']) == s['passed'] and {a: bool(b) for a, b in (rec.get('checks') or {}).items()} == s['checks']
        rep.append(dict(kind=kind, P=P, key=key, file=f, recorded=None if rec is None else bool(rec['passed']), recomputed=s['passed'], identical=bool(same)))
        log(f"  recheck {kind:5s} P{P} {key}: recorded {rep[-1]['recorded']} recomputed {s['passed']} identical {same} ({time.time() - t0:.0f} s)")
    for P, r in score['P'].items():
        for L, t in r['truth'].items():
            one('truth', P, L, f'truth/truth_P{P}_L{L}.npz', ('truth', int(P), int(L)), t.get('stationarity'))
        for name, e in r['models'].items():
            role = name.rsplit('_L', 1)[0]
            one('model', P, name, f"pred/{role}_P{P}_L{e['L']}.npz", (role, int(P), int(e['L'])), e.get('stationarity'))
        for L, s in r.get('small', {}).items():
            one('small', P, L, f'pred/small_P{P}_L{L}.npz', ('small', int(P), int(L)), s.get('stationarity'))
    return stat, rep


# ------------------------------------------------------------------------------------------------ tables

def _n(x, d=3):
    return '—' if x is None else f'{x:.{d}g}'


def _c(c, d=3):
    if not c or c.get('point') is None:
        return '—'
    return f"{c['point']:+.{d}g}" + (f" [{c['ci95'][0]:+.{d}g}, {c['ci95'][1]:+.{d}g}]" if c.get('ci95') else '')


def _tab(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows] + ['']


def _rg(s, k):
    return '—' if not s['range'] or not s['range'][k] else f"{_n(s['range'][k][0])}..{_n(s['range'][k][1])}"


def render(res):
    bd = res['analysis_class'] == DESIGN; yes = lambda b: 'yes' if b else 'NO'
    o = [f"# Eligibility of steady-state comparisons: {res['source']['out']}", '',
         f"Post-processing of {res['source']['score']} (sha256 {res['source']['score_sha256'][:16]}; scorer {str(res['source'].get('scorer_sha256'))[:16]}). No number is changed; "
         'eligible = periodic-stationary on the scoring window on BOTH sides (reference truth of the same P and L, and the model; for paired contrasts also the baseline curve). '
         f"Rows that are not eligible are finite-time-window diagnostics, not steady-state comparisons. Stationarity flags: {res['stationarity_source']}.", '']
    if bd:
        o += ['**This output directory is a finite-window analysis by design (N15 E8, L scan): nothing is excluded and nothing is promoted to a steady-state comparison; '
              'the stationarity of both sides is shown for information.**', '']
    c = res['status_change_counts']
    o += ['## Summary', '',
          f"- reference (truth) runs failing the periodic test: {len(res['reference_failures'])}" + (': ' + '; '.join(f"P{x['P']} L{x['L']} ({', '.join(x['failed_checks']) or x['reason']})" for x in res['reference_failures']) if res['reference_failures'] else ''),
          f"- model units: {c['n_model_units']}; shown as periodic-stationary in the existing Table B but not eligible (reference fails): {c['model_units']}",
          f"- seed ranges that mix eligible and finite-window seeds: {c['seed_ranges']}",
          f"- paired baseline comparisons: {c['n_paired']}; not eligible: {c['paired']} (of these, model side passes so nothing in the existing tables marks them: {c['paired_hidden_reference_or_baseline_only']})", '']
    o += ['## Table E1: reference and small-system runs', '']
    o += _tab(['P', 'run', 'stationary', 'failed checks'],
              [[P, f'truth L{L}', yes(v['stationary']), ', '.join(v['failed_checks']) or (v['reason'] or '') if not v['stationary'] else ''] for P, r in res['P'].items() for L, v in r['reference'].items()]
              + [[P, f'small L{L} (baseline input)', yes(v['stationary']), ', '.join(v['failed_checks'])] for P, r in res['P'].items() for L, v in r['small'].items()])
    o += ['## Table E2: learned-model units (raw numbers unchanged)', '']
    o += _tab(['P', 'run', 'reference stationary', 'model stationary', 'eligible', 'class', 'failed side(s)', 'r', 'E_m2', 'existing Table B window', 'status differs'],
              [[P, u['run'], yes(u['reference_stationary']), yes(u['model_stationary']), yes(u['eligible']), u['class'], ', '.join(u['failed_sides']) or '—',
                _c(u['raw'].get('r')), _c(u['raw'].get('E_m2')), u['existing_table_B_window'], 'YES' if u['status_change'] else '—']
               for P, r in res['P'].items() for u in r['models'].values()])
    o += ['## Table E3: seed summaries (min..max over seeds)', '',
          '(a) eligible steady-state seeds, (b) finite-window seeds, and the all-seed range of the existing table.', '']
    rows = []
    for P, r in res['P'].items():
        for fam, d in r['seed_summary'].items():
            for L, s in d.items():
                for lab, g in (('existing: all seeds', s['raw_all_seeds']), ('(a) steady state' if not bd else '(a) steady state [not applicable: by design]', s['steady_state']), ('(b) finite window', s['finite_window'])):
                    rows.append([P, fam, L, lab, g['n'], ', '.join(g['runs']) or '—', _rg(g, 'r') if g['n'] else '—', _rg(g, 'E_m2') if g['n'] else '—', _rg(g, 'm2_ratio') if g['n'] else '—'])
    o += _tab(['P', 'family', 'L', 'group', 'n seeds', 'runs', 'r', 'E_m2', '<m²> ratio'], rows)
    for title, sel in (('## Table E4a: paired baseline comparisons, eligible steady state', lambda x: x['eligible'] and not bd),
                       ('## Table E4b: paired baseline comparisons, finite-window diagnostics' + (' (by design)' if bd else ''), lambda x: bd or not x['eligible'])):
        rows = [[x['P'], x['L'], x['baseline'], x['model'], yes(x['reference_stationary']), yes(x['model_stationary']), yes(x['baseline_stationary_m']),
                 ', '.join(x['failed_sides']) or '—', _c(x['dE_m2']), x['dE_m2']['label'], _c(x['d_abs_r']), x['d_abs_r']['label']]
                for r in res['P'].values() for x in r['paired'] if sel(x)]
        o += [title, '']
        o += _tab(['P', 'L', 'baseline', 'model', 'reference stationary', 'model stationary', 'baseline curve stationary', 'failed side(s)', 'dE_m2', 'label', 'd|r|', 'label'], rows) if rows else ['none', '']
    if not bd:
        o += ['## Table E5: paired label counts by class', '']
        rows = []
        for P, r in res['P'].items():
            for cl in (STEADY, FINITE):
                for n, a in r['paired_summary'].get(cl, {}).items():
                    for fam, b in a.items():
                        for L, m in b.items():
                            for met, lab in m.items():
                                rows.append([P, cl, n, fam, L, met, '; '.join(f'{k}: {v}' for k, v in sorted(lab.items()))])
        o += _tab(['P', 'class', 'baseline', 'model family', 'L', 'metric', 'labels (count over seeds)'], rows) if rows else ['none', '']
    if res.get('recheck'):
        bad = [x for x in res['recheck'] if not x['identical']]
        o += ['## Recheck with dxi.stationarity on the recorded arrays', '',
              f"{len(res['recheck'])} runs recomputed (reference, models, small); recorded flag reproduced identically (passed and every check): {len(res['recheck']) - len(bad)}; different: {len(bad)}"
              + ('' if not bad else ': ' + '; '.join(f"{x['kind']} P{x['P']} {x['key']} recorded {x['recorded']} recomputed {x['recomputed']}" for x in bad)), '']
    return '\n'.join(o) + '\n'


# ------------------------------------------------------------------------------------------------ driver

def experiment_of(out):
    r = os.path.relpath(Path(out).resolve(), NEXT)
    for e, ds in REGISTRY.items():
        if r in ds:
            return e, r
    return 'other', r


def process(out, name=None, do_recheck=False, by_design=None, dest=None, log=print):
    out = Path(out).resolve(); exp, r = experiment_of(out); exp = name or exp
    if not (out / 'score.json').exists():
        log(f'skip {r}: no score.json yet'); return None
    score = json.loads((out / 'score.json').read_text())
    bd = any(r.startswith(x) for x in BY_DESIGN) if by_design is None else by_design
    stat = rep = None
    if do_recheck:
        stat, rep = recheck(out, score, log)
    res = derive(score, bd, stat)
    res = dict(tool='studies/driven_addons/eligibility.py', tool_sha256=sha256(HERE / 'eligibility.py'), created_utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()),
               experiment=exp, source=dict(out=r, score=r + '/score.json', score_sha256=sha256(out / 'score.json'), scorer_sha256=(score.get('binding') or {}).get('scorer_sha256'),
                                           lock_sha256=(score.get('binding') or {}).get('lock_sha256')),
               stationarity_source='recomputed with dxi.stationarity from the recorded npz (and compared with score.json)' if do_recheck else 'as recorded in score.json',
               rule='eligible = reference stationary AND model stationary (paired: AND baseline curve stationary_m); small-system inputs listed, not part of the rule',
               recheck=rep, **res)
    d = Path(dest or HERE / 'out') / exp / out.name; d.mkdir(parents=True, exist_ok=True)
    (d / 'eligibility.json').write_text(json.dumps(res, indent=1)); (d / 'eligibility.md').write_text(render(res))
    c = res['status_change_counts']
    log(f"{r}: class {res['analysis_class']}; reference failures {len(res['reference_failures'])}; model units changed {c['model_units']}/{c['n_model_units']}; "
        f"seed ranges changed {c['seed_ranges']}; paired not eligible {c['paired']}/{c['n_paired']} (hidden {c['paired_hidden_reference_or_baseline_only']}) -> {d}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out'); ap.add_argument('--all', action='store_true'); ap.add_argument('--name'); ap.add_argument('--recheck', action='store_true')
    ap.add_argument('--by-design-finite-window', action='store_true', default=None); ap.add_argument('--dest')
    a = ap.parse_args(argv)
    if a.all:
        for e, ds in REGISTRY.items():
            for d in ds:
                process(NEXT / d, None, a.recheck, None, a.dest)
        return 0
    if not a.out:
        ap.error('--out or --all')
    return 0 if process(a.out, a.name, a.recheck, a.by_design_finite_window, a.dest) is not None else 3


if __name__ == '__main__':
    sys.exit(main() or 0)
