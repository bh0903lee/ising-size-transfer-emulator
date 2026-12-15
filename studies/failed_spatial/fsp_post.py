"""E7 post-processing (PLAN.md sections 5-7). CPU only; reads finished dxi OUT directories; writes only under
studies/failed_spatial (or the given --views / --dest).

  python -B fsp_post.py view    --out OUT [--tag NAME]
  python -B fsp_post.py spatial --outs OUT [OTHER_OUT ...] [--dest SPAT] [--jobs 4]
  python -B fsp_post.py table   [--dest SPAT] [--ref emu]
  python -B fsp_post.py plot    [--dest SPAT]

view     wsp.py (N14, imported unchanged) identifies a model family by a letters-only file prefix, while dxi names
         every role emu_s<k>. A view is a directory of symbolic links to the OUT's truth/ and pred/ files with each role
         renamed '<view>_s<seed>' (cfg role_map; an N16-style role_map {role: family} is accepted, seed 1, digits spelt
         out), plus cfg_effective.json and a copy of score.json whose model keys are renamed likewise (numbers
         untouched, seed_range dropped). Nothing is written into the source OUT.
spatial  builds the missing views under VIEWS/ and runs wsp.main(['run', ...]) on them -> SPAT/why_spatial.json.
table    comparison of the families per (study, P): where (distance) and when (phase) the error against the reference
         arises, next to the reference family (the AR4-RF5 emulator) of the SAME study -> SPAT/fsp_compare.{json,md}.
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
DIGITS = dict(zip('0123456789', ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')))
LOCALQ = ('nn_disagree_norm', 'R_conn_half', 'R_B1')


def _wsp():
    if str(NEXT / 'why_spatial') not in sys.path:
        sys.path.insert(0, str(NEXT / 'why_spatial'))
    import wsp
    return wsp


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def letters(s):
    """Letters-only spelling of a family name for wsp's file-name rule: digits spelt out, other characters dropped."""
    return ''.join(DIGITS.get(c, c) for c in s if c.isalnum())


def role_table(cfg):
    """{role: (family display name, view name, model seed)} from a cfg role_map (E7 form or N16 form)."""
    out = {}
    for r, e in cfg['role_map'].items():
        out[r] = (e['family'], e['view'], int(e['seed'])) if isinstance(e, dict) else (e, letters(e), 1)
    if len({(v, s) for _, v, s in out.values()}) != len(out) or not all(v.isalpha() for _, v, _ in out.values()):
        raise RuntimeError('role_map does not give unique letters-only (view, seed) names')
    return out


def build_view(out, view):
    out, view = Path(out).resolve(), Path(view)
    cfg = json.loads((out / 'cfg_effective.json').read_text()); sc = json.loads((out / 'score.json').read_text()); rt = role_table(cfg)
    if view.exists() and any(view.iterdir()):
        raise RuntimeError(f'{view} exists and is not empty')
    (view / 'pred').mkdir(parents=True); (view / 'truth').mkdir(); ren = {r: f'{v}_s{s}' for r, (_, v, s) in rt.items()}; n = 0
    for f in sorted((out / 'truth').glob('*.npz')):
        os.symlink(f, view / 'truth' / f.name)
    for f in sorted((out / 'pred').glob('*.npz')):
        role = f.name.split('_P')[0]
        os.symlink(f, view / 'pred' / (f.name.replace(role, ren[role], 1) if role in ren else f.name)); n += role in ren
    for b in sc['P'].values():
        b['models'] = {(ren[k.rsplit('_L', 1)[0]] + '_L' + k.rsplit('_L', 1)[1]): v for k, v in b['models'].items()}; b.pop('seed_range', None)
    shutil.copyfile(out / 'cfg_effective.json', view / 'cfg_effective.json'); (view / 'score.json').write_text(json.dumps(sc, indent=1))
    (view / 'VIEW_MAP.json').write_text(json.dumps(dict(source=str(out), roles=ren, families={v: fam for fam, v, _ in rt.values()},
                                                        reference_family=cfg.get('reference_family'),
                                                        note='symbolic links to the source files; score.json: model keys renamed, seed_range dropped, numbers untouched'), indent=1))
    print(f'view {view}: {n} model files'); return view


def view_tag(out):
    out = Path(out).resolve()
    return f'{out.parent.name}__{out.name}'


def stage_spatial(outs, dest, views=None, jobs=1, nboot=400):
    wsp = _wsp(); views = Path(views) if views else HERE / 'VIEWS'; V = []
    for o in outs:   # before any truth file is read (audit MINOR 4)
        if (Path(o) / 'LOCK.json').exists() or (Path(o) / 'truth').exists():
            _sgr_post().verify_lock(Path(o).resolve())
    for o in outs:
        v = views / view_tag(o)
        if not v.exists():
            build_view(o, v)
        V.append(v)
    wsp.main(['run', '--out-dirs'] + [str(v) for v in V] + ['--dest', str(dest), '--jobs', str(jobs), '--nboot', str(nboot)])
    (Path(dest) / 'VIEWS.json').write_text(json.dumps({str(v): json.loads((v / 'VIEW_MAP.json').read_text()) for v in V}, indent=1))
    SPm = _sgr_post(); G = {}   # N14b group estimator on every OUT that carries the group record (SkG)
    for o, v in zip(outs, V):
        try:
            r = SPm.analyse(Path(o).resolve(), max(nboot, 200))
        except RuntimeError as e:
            if 'no group record' in str(e):
                print(f'{o}: no group record, group intervals not available', flush=True); continue
            raise
        if not r['identity_ok']:
            raise RuntimeError(f"{o}: group record identity check failed: {r['identity_maxrel']}")
        G[str(v)] = r
    (Path(dest) / 'sgr.json').write_text(json.dumps(G, indent=1, default=_f))
    return V


def _sgr_post():
    import importlib.util
    if 'fsp_sgr_post' not in sys.modules:
        sp = importlib.util.spec_from_file_location('fsp_sgr_post', NEXT / 'spatial_groups' / 'sgr_post.py'); m = importlib.util.module_from_spec(sp)
        sys.modules['fsp_sgr_post'] = m; sp.loader.exec_module(m)
    return sys.modules['fsp_sgr_post']


def apply_groups(row, units, pooled, wsp):
    """Replace the spectral intervals of a table row by the N14b group intervals (sgr_post): I(R) and I_L (seed-pooled
    by wsp.pooled_iv when the family has >= 2 seeds, else the unit's delta-method Welch interval), first_R from those
    labels, heating - cooling of I_L, I(R <= 8), I(R <= 24) (welch_loglin; pooled likewise). Point values are the same
    as wsp's (linear quantities). Keeps per unit the log ratios and model-side se for the reference-family difference."""
    row['interval_source'] = 'N14b group (G = %d)' % units[0]['G_model']; row['group_units'] = {}
    for a in wsp.MAIN_AGGS:
        for q in [f'I_R{R}' for R in wsp.R_LIST] + ['I_all']:
            e = row['I'][a][q]; us = [u['spectral'][q][a] for u in units]
            if len(units) > 1:
                p = pooled['spectral'][a][q]; e.update(log_ratio=p.get('mean'), lo=p.get('lo'), hi=p.get('hi'), label=p.get('label'), sd=p.get('sd'), interval='group, seed-pooled')
            else:
                e.update(log_ratio=us[0]['log_ratio'], lo=us[0]['lo'], hi=us[0]['hi'], label=us[0]['label'], interval='group Welch')
            row['group_units'].setdefault(a, {})[q] = [dict(log_ratio=x['log_ratio'], se_model=math.sqrt(max(x['se'] ** 2 - x['se_ref'] ** 2, 0.)) if x.get('se') is not None else None,
                                                            df_model=u['G_model'] - 1, df_welch=x['df'])   # Audit r2-B E7-m01: model-only df after the reference cancels
                                                       for u, x in zip(units, us)]
        fr, fz = wsp.first_R({R: row['I'][a][f'I_R{R}']['label'] for R in wsp.R_LIST}); row['I'][a]['first_R'].update(first_nonconsistent=fr, first_resolved=fz, source='group labels')
    for q in ('I_all', 'I_R8', 'I_R24'):
        hc = [u['heat_minus_cool'][q] for u in units]; ph = row['phase'][q]
        x = np.array([np.nan if v['log_ratio'] is None else v['log_ratio'] for v in hc]); ok = np.isfinite(x)
        if ok.sum() > 1:
            r = wsp.pooled_iv(x[ok], float(np.nanmedian([v['se_ref'] for v in hc if v.get('se_ref') is not None])), units[0]['G_ref'] - 1); ph.update(heat_minus_cool=float(x[ok].mean()), hc_lo=r['lo'], hc_hi=r['hi'])
        elif ok.sum() == 1:
            ph.update(heat_minus_cool=float(x[ok][0]), hc_lo=hc[0]['lo'], hc_hi=hc[0]['hi'])


def vs_reference_groups(r, ref, wsp):
    """Family minus reference family (same study, P, L: the shared reference cancels exactly): difference of the seed
    means of the unit log ratios; variance per side = seed variance / n (n >= 2) or the unit's model-side group variance
    (one seed); Welch df (one-seed side: its group df). Interval diff +- t se."""
    from scipy import stats
    out = {}
    for a in wsp.MAIN_AGGS:
        e = {}
        for q in [f'I_R{x}' for x in wsp.R_LIST] + ['I_all']:
            sides = []
            for U in (r['group_units'][a][q], ref['group_units'][a][q]):
                x = np.array([np.nan if u['log_ratio'] is None else u['log_ratio'] for u in U]); ok = np.isfinite(x)
                if not ok.any():
                    sides = None; break
                if ok.sum() > 1:
                    sides.append((x[ok].mean(), x[ok].var(ddof=1) / ok.sum(), ok.sum() - 1))
                else:
                    u = [u for u in U if u['log_ratio'] is not None][0]; sides.append((u['log_ratio'], (u['se_model'] or 0.) ** 2, u['df_model'] or 1))
            if not sides:
                continue
            d = sides[0][0] - sides[1][0]; v = sides[0][1] + sides[1][1]; se = math.sqrt(v)
            df = v ** 2 / sum(s[1] ** 2 / max(s[2], 1) for s in sides) if v > 0 else float('inf'); h = float(stats.t.ppf(0.975, df)) * se
            e[q] = dict(diff=d, se=se, df=df, lo=d - h, hi=d + h, excludes_0=bool(d - h > 0 or d + h < 0))
        out[a] = e
    return out


# ------------------------------------------------------------------------------------------------ comparison table

def _mean(xs):
    x = np.array([np.nan if v is None else v for v in xs], float); ok = np.isfinite(x)
    return (float(x[ok].mean()), float(x[ok].std(ddof=1)) if ok.sum() > 1 else None, int(ok.sum())) if ok.any() else (None, None, 0)


def family_block(cs, runs, wsp, sp):
    """cs: wsp comparisons of the seeds of one (study, P, L, family); sp: its wsp seed_spread entry."""
    R = [r for r in wsp.R_LIST]; o = dict(seeds=sorted(c['seed'] for c in cs), n_stationary=sum(c['stationary_both'] is True for c in cs), I={}, local={}, phase={})
    for a in wsp.MAIN_AGGS:
        row = {}
        # Audit r2-B E7-M01: ONE linear decomposition (I_M - I_R) / I_R,L, the arithmetic seed mean on ONE common set of
        # seeds for every R, the total and the increments; per seed the total is expm1(log I_L ratio) (same reference).
        lin = {c['seed']: [c['spectral'][f'I_R{r}']['aggs'][a].get('delta_frac_of_IL') for r in R]
               + [None if c['spectral']['I_all']['aggs'][a]['log_ratio'] is None else math.expm1(c['spectral']['I_all']['aggs'][a]['log_ratio'])] for c in cs}
        V = [c for c in cs if all(v is not None and np.isfinite(v) for v in lin[c['seed']])]
        dmean = lambda i: float(np.mean([lin[c['seed']][i] for c in V])) if V else None
        row['decomposition_seeds'] = sorted(c['seed'] for c in V); row['decomposition_missing_seeds'] = sorted(c['seed'] for c in cs if c not in V)
        for q in [f'I_R{r}' for r in R] + ['I_all']:
            es = [c['spectral'][q]['aggs'][a] for c in cs]; m, sd, n = _mean([e['log_ratio'] for e in es])
            e = dict(log_ratio=m, sd=sd, n=n, delta_frac_of_IL=dmean(len(R) if q == 'I_all' else R.index(int(q[3:]))))
            var_model = np.nanmean([max((x['se'] or np.nan) ** 2 - (x['se_ref'] or 0.) ** 2, 0.) if x.get('se') is not None else np.nan for x in es]) if any(x.get('se') is not None for x in es) else np.nan
            e['se_model'] = _f(math.sqrt(max((sd or 0.) ** 2, var_model if np.isfinite(var_model) else 0.) / max(n, 1)))   # model-side sampling + seed spread (the reference noise is shared within a study)
            if len(cs) > 1:
                p = ((sp or {}).get('q', {}).get(q, {}) or {}).get(a) or {}; p = p.get('pooled') or {}
                e.update(lo=p.get('lo'), hi=p.get('hi'), label=p.get('label'), interval='seed-pooled (wsp.seed_spread)')
            else:
                e.update(lo=es[0].get('lo'), hi=es[0].get('hi'), label=es[0].get('label'), interval=es[0].get('interval'))
            row[q] = e
        tot = row['I_all']['delta_frac_of_IL']
        row['increments'] = {str(r): (float(np.mean([c['increments'][a][str(r)]['diff_frac_of_IL'] for c in V])) if V else None) for r in R}
        row['beyond_64'] = None if tot is None or row['I_R64']['delta_frac_of_IL'] is None else tot - row['I_R64']['delta_frac_of_IL']
        unstable = tot is None or abs(tot) < 1e-3   # total near 0: the share is undefined / unstable; the absolute increments are reported
        row['share_within'] = {str(r): (None if unstable or row[f'I_R{r}']['delta_frac_of_IL'] is None else row[f'I_R{r}']['delta_frac_of_IL'] / tot) for r in (12, 24)}
        fr, fz = wsp.first_R({r: row[f'I_R{r}']['label'] for r in R})
        row['first_R'] = dict(first_nonconsistent=fr, first_resolved=fz, per_seed=[c['first_R'][a]['first_nonconsistent'] for c in cs])
        inc = {r: v for r, v in row['increments'].items() if v is not None}
        row['largest_increment_shell'] = max(inc, key=lambda r: abs(inc[r])) if inc else None
        o['I'][a] = row
        o['local'][a] = {}
        for q in LOCALQ:
            es = [(c['spectral'][q]['aggs'][a] if q in c['spectral'] else dict(log_ratio=c['perchain'][q][a]['point'], lo=c['perchain'][q][a]['lo'], hi=c['perchain'][q][a]['hi'], label=c['perchain'][q][a]['label'])) for c in cs]
            m, sd, n = _mean([e['log_ratio'] for e in es]); e = dict(log_ratio=m, sd=sd, n=n)
            if len(cs) > 1:
                p = (((sp or {}).get('q', {}).get(q, {}) or {}).get(a) or {}).get('pooled') or {}; e.update(lo=p.get('lo'), hi=p.get('hi'), label=p.get('label'))
            else:
                e.update(lo=es[0].get('lo'), hi=es[0].get('hi'), label=es[0].get('label'))
            o['local'][a][q] = e
    for q in ('I_all', 'I_R8', 'I_R24'):   # phase: heating - cooling, and the 20-bin profile (seed mean) at the mean record phase
        h, c_ = o['I']['heat'][q], o['I']['cool'][q]
        d = None if h['log_ratio'] is None or c_['log_ratio'] is None else h['log_ratio'] - c_['log_ratio']
        se = None if d is None else math.hypot(h['se_model'] or 0., c_['se_model'] or 0.)
        B = np.array([[np.nan if v is None else v for v in c['bins'][q]['log_ratio']] for c in cs], float); prof = np.nanmean(B, 0)
        ph = [runs[f"{cs[0]['study']}|{cs[0]['role']}|P{cs[0]['P']}|L{cs[0]['L']}"]['phase_mean'][b] for b in wsp.BIN_AGGS]; k = int(np.nanargmax(np.abs(prof))) if np.isfinite(prof).any() else None
        o['phase'][q] = dict(heat_minus_cool=d, heat_minus_cool_se_model=se, profile=[_f(x) for x in prof], phase=ph,
                             peak_bin=k, peak_phase=None if k is None else ph[k], peak_log_ratio=None if k is None else _f(prof[k]),
                             n_flagged=[c['bins'][q]['n_flagged'] for c in cs], expected_null_max=cs[0]['bins'][q]['expected_null_max'])
    return o


def stage_table(dest, ref_view=None):
    wsp = _wsp(); dest = Path(dest); res = json.loads((dest / 'why_spatial.json').read_text()); VM = json.loads((dest / 'VIEWS.json').read_text())
    fam_name = {}; ref_of = {}
    for v, m in VM.items():
        key = next(k for k, s in res['meta']['studies'].items() if Path(s['out']).resolve() == Path(v).resolve())
        fam_name[key] = m['families']; rf = m.get('reference_family'); ref_of[key] = ref_view or next((vw for vw, f in m['families'].items() if f == rf), None)
    G = {}
    for c in res['comparisons']:
        if c['spectral']:
            G.setdefault((c['study'], c['P'], c['L'], c['family']), []).append(c)
    SP = {(e['study'], e['P'], e['L'], e['family']): e for e in res['seed_spread']}
    out = dict(source=str(dest / 'why_spatial.json'), R_list=list(wsp.R_LIST), mark_R=res['meta']['mark_R'], studies={k: s['label'] for k, s in res['meta']['studies'].items()}, rows=[],
               note='log ratios model / reference (same study, P, L); delta_frac_of_IL = (I_model(R) - I_ref(R)) / I_ref,L; share_within[R] = delta_frac(R) / total; '
                    'vs_reference = family minus the reference family of the same study (the shared reference noise cancels). Rows with interval_source = N14b group: '
                    'I(R), I_L, first_R, heating - cooling and vs_reference use the group intervals (spatial_groups/sgr_post); otherwise the N14 r2b half-split ones (+-2 se_model for vs_reference). '
                    'A family with ONE net (kernel-18, kernel-22, N16 families) carries no training variability: its intervals and its side of vs_reference are conditional on that net.')
    GR = json.loads((dest / 'sgr.json').read_text()) if (dest / 'sgr.json').exists() else {}
    vkey = {k: next((v for v in VM if Path(v).resolve() == Path(s_['out']).resolve()), None) for k, s_ in res['meta']['studies'].items()}
    for (st, P, L, fam), cs in sorted(G.items()):
        b = family_block(sorted(cs, key=lambda c: c['seed'] or 0), res['runs'], wsp, SP.get((st, P, L, fam)))
        row = dict(study=st, label=res['meta']['studies'][st]['label'], P=P, L=L, view=fam, family=fam_name.get(st, {}).get(fam, fam), is_reference=fam == ref_of.get(st), **b)
        g = GR.get(vkey.get(st) or '', {}).get('P', {}).get(str(P))
        if g is not None and L == GR[vkey[st]].get('meta', {}).get('L', L):
            us = sorted([u for u in g['units'].values() if u['family'] == row['family']], key=lambda u: u['seed'])
            if us:
                apply_groups(row, us, g['families'].get(row['family']), wsp)
        out['rows'].append(row)
    for r in out['rows']:   # family minus the reference family, same study / P / L
        ref = next((x for x in out['rows'] if x['is_reference'] and (x['study'], x['P'], x['L']) == (r['study'], r['P'], r['L'])), None)
        if ref is None or r['is_reference']:
            continue
        if 'group_units' in r and 'group_units' in ref:
            r['vs_reference'] = vs_reference_groups(r, ref, wsp); continue
        r['vs_reference'] = {}
        for a in wsp.MAIN_AGGS:
            e = {}
            for q in [f'I_R{x}' for x in wsp.R_LIST] + ['I_all']:
                x, y = r['I'][a][q], ref['I'][a][q]
                if x['log_ratio'] is None or y['log_ratio'] is None:
                    continue
                d = x['log_ratio'] - y['log_ratio']; se = math.hypot(x['se_model'] or 0., y['se_model'] or 0.)
                e[q] = dict(diff=d, se=se, lo=d - 2 * se, hi=d + 2 * se, excludes_0=bool(abs(d) > 2 * se))
            r['vs_reference'][a] = e
    (dest / 'fsp_compare.json').write_text(json.dumps(out, indent=1, default=_f)); md = report(out); (dest / 'fsp_compare.md').write_text(md); print(md)
    return out


def _c(e, d=3):
    if not e or e.get('log_ratio') is None:
        return '-'
    s = f"{e['log_ratio']:+.{d}f}"
    if e.get('lo') is not None and e.get('hi') is not None:
        s += f" [{e['lo']:+.{d}f}, {e['hi']:+.{d}f}]"
    return s + {'deficit': ' D', 'excess': ' E', 'inconclusive': ' ?', 'consistent': ''}.get(e.get('label'), '')


def report(out):
    R = out['R_list']; n = lambda x, d=3: '-' if x is None else f'{x:+.{d}f}'
    o = ['# E7: where and when the driven error arises (N14 estimators; log ratio model / reference, window aggregate)', '',
         'Intervals: N14b group intervals (seed-pooled for families with several seeds, the unit Welch interval for one net, which is conditional on that net); '
         'without a group record the N14 r2b half-split ones. D = deficit, E = excess, ? = inconclusive. '
         'n_st = seeds whose run and reference both pass the periodic stationarity test. R in micro lattice units; R = 12 is the axial half-width of the '
         'L = 24 training torus (the disk first touches a periodic boundary); its largest minimum-image radial separation is 12 sqrt2 = 16.97; R = 24 is the '
         'training side length. "first R not consistent" includes lack of power; "first R resolved" is the first deficit / excess.', '']
    for key in sorted({(r['study'], r['P'], r['L']) for r in out['rows']}):
        rows = [r for r in out['rows'] if (r['study'], r['P'], r['L']) == key]; rows.sort(key=lambda r: (not r['is_reference'], r['family']))
        o += [f'## {rows[0]["label"]} ({key[0]}), P = {key[1]}, L = {key[2]}', '', f"Interval source: {rows[0].get('interval_source', 'N14 r2b half-split')}", '', '### Cumulative correlation I(R)', '',
              '| model | seeds (n_st) | ' + ' | '.join(f'R <= {x}' for x in R) + ' | all (I_L) | first R not consistent | first R resolved |', '|---|---|' + '---|' * (len(R) + 3)]
        for r in rows:
            w = r['I']['window']
            o.append(f"| {r['family']}{' (reference)' if r['is_reference'] else ''} | {len(r['seeds'])} ({r['n_stationary']}) | " + ' | '.join(_c(w[f'I_R{x}']) for x in R)
                     + f" | {_c(w['I_all'])} | {w['first_R']['first_nonconsistent']} | {w['first_R']['first_resolved']} |")
        o += ['', '### Where the error accumulates: shell increments of (I_model - I_ref) / I_ref,L', '',
              '| model | ' + ' | '.join(f'({a}, {b}]' for a, b in zip([0] + R[:-1], R)) + ' | > 64 | total | share within R <= 12 | share within R <= 24 | largest shell (upper R) |', '|---|' + '---|' * (len(R) + 5)]
        for r in rows:
            w = r['I']['window']
            o.append(f"| {r['family']}" + (f" (seeds {w['decomposition_seeds']}; missing {w['decomposition_missing_seeds']})" if w.get('decomposition_missing_seeds') else '') + " | " + ' | '.join(n(w['increments'][str(x)]) for x in R) + f" | {n(w['beyond_64'])} | {n(w['I_all']['delta_frac_of_IL'])} | {n(w['share_within']['12'], 2)} | {n(w['share_within']['24'], 2)} | {w['largest_increment_shell']} |")
        o += ['', '### Local diagnostics and phase', '',
              '| model | nn_disagree_norm | R_conn_half | R_B1 | I_L heating - cooling (interval) | I(R <= 8) heating - cooling | peak phase of the I_L error (log ratio) | flagged bins I_L (null mean at most) |', '|---|---|---|---|---|---|---|---|']
        for r in rows:
            l, p = r['local']['window'], r['phase']; hc = lambda q: '-' if p[q]['heat_minus_cool'] is None else (f"{p[q]['heat_minus_cool']:+.3f} [{p[q]['hc_lo']:+.3f}, {p[q]['hc_hi']:+.3f}]" if p[q].get('hc_lo') is not None else f"{p[q]['heat_minus_cool']:+.3f} (+-{2 * p[q]['heat_minus_cool_se_model']:.3f})")
            pk = p['I_all']; o.append(f"| {r['family']} | {_c(l['nn_disagree_norm'])} | {_c(l['R_conn_half'])} | {_c(l['R_B1'])} | {hc('I_all')} | {hc('I_R8')} | "
                                      + ('-' if pk['peak_phase'] is None else f"{pk['peak_phase']:.2f} ({pk['peak_log_ratio']:+.3f})") + f" | {pk['n_flagged']} (<= {pk['expected_null_max']}) |")
        if any('vs_reference' in r for r in rows):
            o += ['', '### Family minus reference family (difference of log ratios, 95% half-width; * = excludes 0)', '', '| model | ' + ' | '.join(f'R <= {x}' for x in R) + ' | all |', '|---|' + '---|' * (len(R) + 1)]
            for r in rows:
                if 'vs_reference' in r:
                    v = r['vs_reference']['window']; c = lambda q: '-' if q not in v else f"{v[q]['diff']:+.3f} (+-{(v[q]['hi'] - v[q]['lo']) / 2:.3f}){'*' if v[q]['excludes_0'] else ''}"
                    o.append(f"| {r['family']} | " + ' | '.join(c(f'I_R{x}') for x in R) + f" | {c('I_all')} |")
        o.append('')
    return '\n'.join(o) + '\n'


# ------------------------------------------------------------------------------------------------ figure

PALETTE = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948')
MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X', '*')


def stage_plot(dest):
    """Small multiples, one column per (study, P). Top: I_model(R) / I_ref(R) against R (seed mean, bars = interval of
    the table), dotted R = 12 (axial half-width of the L = 24 training torus) and dashed R = 24 (training side length). Bottom: log ratio of I_L against the drive phase (20 bins, seed mean).
    Families keep one colour and marker across panels (fixed order: reference first, then by name); at most 8."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest = Path(dest); out = json.loads((dest / 'fsp_compare.json').read_text()); R = out['R_list']
    fams = sorted({(not r['is_reference'], r['family']) for r in out['rows']}); fams = [f for _, f in fams]
    if len(fams) > len(PALETTE):
        raise RuntimeError(f'{len(fams)} families: more than the {len(PALETTE)} categorical slots; plot a subset of the studies')
    col = dict(zip(fams, PALETTE)); mk = dict(zip(fams, MARKERS)); keys = sorted({(r['study'], r['P'], r['L']) for r in out['rows']})
    INK, MUTED, GRID = '#0b0b0b', '#52514e', '#d9d8d2'
    fig, ax = plt.subplots(2, len(keys), figsize=(max(3.6 * len(keys), 4.6), 6.4), squeeze=False, facecolor='#fcfcfb')
    for j, key in enumerate(keys):
        rows = [r for r in out['rows'] if (r['study'], r['P'], r['L']) == key]; a0, a1 = ax[0, j], ax[1, j]
        for i, r in enumerate(sorted(rows, key=lambda r: fams.index(r['family']))):
            w = r['I']['window']; f = r['family']; nan = lambda v: np.nan if v is None else v
            x = np.array(R, float) * (1 + 0.025 * (i - (len(rows) - 1) / 2)); m = np.array([nan(w[f'I_R{q}']['log_ratio']) for q in R])
            lo = np.array([nan(w[f'I_R{q}'].get('lo')) for q in R]); hi = np.array([nan(w[f'I_R{q}'].get('hi')) for q in R])
            a0.errorbar(x, np.exp(m), yerr=[np.exp(m) - np.exp(lo), np.exp(hi) - np.exp(m)], color=col[f], marker=mk[f], ms=5, lw=2, elinewidth=1, label=f)
            p = r['phase']['I_all']; a1.plot(p['phase'], [nan(v) for v in p['profile']], color=col[f], marker=mk[f], ms=3.5, lw=2, label=f)
        a0.axhline(1, color=MUTED, lw=0.8); a0.axvline(12, color=MUTED, lw=0.8, ls=':'); a0.axvline(24, color=MUTED, lw=0.8, ls='--'); a0.set_xscale('log')
        a0.set_xticks(R); a0.set_xticklabels([str(x) for x in R], fontsize=8); a0.minorticks_off(); a0.set_xlabel('R (micro lattice units)', color=INK)
        a0.set_title(f"{rows[0]['label']}  P = {key[1]}", fontsize=10, color=INK); a1.axhline(0, color=MUTED, lw=0.8); a1.axvspan(0.25, 0.75, color=GRID, alpha=0.35, lw=0)
        a1.set_xlabel('drive phase (shaded: cooling)', color=INK); a1.set_xlim(0, 1)
        for a in (a0, a1):
            for s in ('top', 'right'):
                a.spines[s].set_visible(False)
            a.grid(True, axis='y', color=GRID, lw=0.5); a.set_axisbelow(True); a.tick_params(colors=MUTED, labelcolor=INK)
    ax[0, 0].set_ylabel('I_model(R) / I_ref(R)', color=INK); ax[1, 0].set_ylabel('log I_L,model / I_L,ref', color=INK); h, lb = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc='lower center', ncol=min(len(fams), 4), frameon=False, fontsize=8); fig.tight_layout(rect=(0, 0.03 + 0.03 * ((len(fams) - 1) // 4), 1, 1)); fig.savefig(dest / 'fig_e7.pdf'); fig.savefig(dest / 'fig_e7.png', dpi=110); print(dest / 'fig_e7.pdf')


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['view', 'spatial', 'table', 'plot']); ap.add_argument('--out'); ap.add_argument('--outs', nargs='+')
    ap.add_argument('--views'); ap.add_argument('--tag'); ap.add_argument('--dest', default=str(HERE / 'SPAT')); ap.add_argument('--ref')
    ap.add_argument('--jobs', type=int, default=1); ap.add_argument('--nboot', type=int, default=400)
    a = ap.parse_args(argv)
    if a.cmd == 'view':
        build_view(a.out, (Path(a.views) if a.views else HERE / 'VIEWS') / (a.tag or view_tag(a.out)))
    elif a.cmd == 'spatial':
        stage_spatial(a.outs, a.dest, a.views, a.jobs, a.nboot)
    elif a.cmd == 'table':
        stage_table(a.dest, a.ref)
    else:
        stage_plot(a.dest)
    return 0


if __name__ == '__main__':
    sys.exit(main())
