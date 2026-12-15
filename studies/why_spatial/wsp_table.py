"""Markdown tables from SPAT_OUT/why_spatial.json (N14 why_spatial, PLAN.md r2b).

Usage: python wsp_table.py SPAT_OUT/why_spatial.json [--agg window|heat|cool] [--out tables.md]
Cell codes: ratio [interval of the ratio] + label code: (none) consistent, D deficit, E excess, ? inconclusive
(interval contains 0 with log half-width > 0.1); † = periodic stationarity not established (or unknown) for the
model or the reference; every table counts its † cells. Intervals (PLAN r2b): per-chain quantities, mode powers and
I_L = 95% stratified chain bootstrap; spectral quantities = half-split interval, estimate +- 5.42 se_pair under the
checked assumption SD ratio in [1/3, 3] (coverage >= 95% on that range); § = that check failed and the cell uses
+- 12.71 se_pair (t with 1 df; coverage >= 95% for any ratio). R = 12 (‡a: axis-direction maximum
minimum-image distance on the L = 24 training torus, where the disk touches the periodic boundary; the largest
minimum-image distance is 24/sqrt2 = 16.97) and R = 24 (‡b: training size) are marked.
"""
import argparse
import json
import math
from pathlib import Path

R_LIST = (4, 8, 12, 16, 24, 32, 64)
CODE = {'consistent': '', 'deficit': ' D', 'excess': ' E', 'inconclusive': ' ?', None: ''}


def _n(x, d=3):
    return '-' if x is None else f'{x:.{d}g}'


def _rh(R):
    return f'R={R}' + (' ‡a' if R == 12 else ' ‡b' if R == 24 else '')


def _iv(e, dag=''):
    """ratio [lo, hi] code from an entry with log-scale lo/hi (or point/lo/hi for per-chain entries)."""
    if not e:
        return '-'
    lr = e.get('log_ratio', e.get('point'))
    if lr is None:
        return '-'
    s = f'{math.exp(lr):.3f}'
    if e.get('lo') is not None:
        s += f" [{math.exp(e['lo']):.3f}, {math.exp(e['hi']):.3f}]"
    return s + CODE.get(e.get('label'), '') + ('§' if e.get('crit') is not None and e['crit'] > 12 else '') + dag


def _pm(x, se, dag=''):
    return '-' if x is None else f"{x:+.3g}" + (f" ± {se:.2g}" if se is not None else '') + dag


def _conn(e, dag=''):
    """(model - ref) / I_ref,L [conservative interval] code; ~ reference near zero; ± sign change; ratio where defined."""
    if not e or e.get('complete') or e.get('diff_frac_of_IL') is None:
        return '-'
    s = f"{e['diff_frac_of_IL']:+.3g} [{e['frac_lo']:+.3g}, {e['frac_hi']:+.3g}]" + CODE.get(e.get('label'), '')
    s += ' ~' if e.get('ref_near_zero') else (f" (r {e['ratio']:.3g})" if e.get('ratio') is not None else '')
    return s + (' ±' if e.get('sign_change') else '') + dag


def _ci(c, d=3):
    if c is None or c.get('point') is None:
        return '-'
    s = f"{c['point']:.{d}g}"
    if c.get('lo') is not None:
        s += f" [{c['lo']:.{d}g}, {c['hi']:.{d}g}]"
    return s


def _tab(head, rows):
    nd = sum(str(x).endswith('†') or '†' in str(x) for r in rows for x in r[4:])
    t = '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])
    return t + f'\n\n† cells: {nd} of {sum(len(r) - 4 for r in rows)}'


def _label(res, study):
    return res['meta']['studies'].get(study, {}).get('label', study)


def tables(res, agg='window'):
    out = [f"# N14 why_spatial tables (aggregate `{agg}`)", '',
           f"plan sha256 `{(res['meta']['plan_sha256'] or 'n/a')[:16]}`, code sha256 `{res['meta']['code_sha256'][:16]}`, nboot {res['meta']['nboot']}. "
           "Model/reference ratios with intervals (spectral: half-split interval +- 5.42 se_pair, valid for an SD ratio of model and "
           "reference in [1/3, 3], checked per comparison on per-chain proxies; § = check failed, +- 12.71 se_pair (t, 1 df); "
           "I_L, mode powers and per-chain: 95% stratified chain bootstrap). Codes: D deficit, E excess, "
           "? inconclusive, none consistent; † stationarity not established/unknown. ‡a R = 12: axis-direction maximum minimum-image "
           "distance on the L = 24 training torus (the disk touches the periodic boundary; the largest minimum-image distance is "
           "24/sqrt2 = 16.97); ‡b R = 24: training size.", '']
    C = sorted(res['comparisons'], key=lambda c: (c['study'], c['P'], c['L'], c['family'], c['seed'] or 0))
    Cs = [c for c in C if c['spectral']]
    head = lambda c: [_label(res, c['study']), c['P'], c['L'], c['role']]
    dg = lambda c: '†' if c['label_flag'] else ''
    out += ['## 1. I(R) ratio (micro R)', '']
    out.append(_tab(['study', 'P', 'L', 'unit'] + [_rh(R) for R in R_LIST] + ['I_L (bootstrap)'],
                    [head(c) + [_iv(c['spectral'][f'I_R{R}']['aggs'][agg], dg(c)) for R in R_LIST] + [_iv(c['spectral']['I_all']['aggs'][agg], dg(c))] for c in Cs]))
    out += ['', '## 2. Accumulated deficit delta_frac(R) = (I_model(R) - I_ref(R)) / I_ref,L ± half-split spread '
            '(1 df per run: descriptive, not a 68% bar; the interval is ± 5.42 x this, or ± 12.71 x this where the SD-ratio check fails)', '']
    out.append(_tab(['study', 'P', 'L', 'unit'] + [_rh(R) for R in R_LIST],
                    [head(c) + [_pm(c['spectral'][f'I_R{R}']['aggs'][agg].get('delta_frac_of_IL'), c['spectral'][f'I_R{R}']['aggs'][agg].get('delta_frac_se'), dg(c))
                                for R in R_LIST] for c in Cs]))
    out += ['', '## 2b. Connected integral I_conn(R): (I_conn,model - I_conn,ref) / I_ref,L [interval] and code; consistent only when the '
            'half-width is <= 0.1 |I_conn,ref(R)| (not relative to I_L); ~ reference not distinguished from 0 (no ratio, never consistent); '
            '± model and reference have opposite signs; (r = ratio where defined)', '']
    out.append(_tab(['study', 'P', 'L', 'unit'] + [_rh(R) for R in R_LIST],
                    [head(c) + [_conn(c['connected'][f'Ic_R{R}'][agg], dg(c)) for R in R_LIST] for c in Cs if c.get('connected')]))
    out += ['', '## 3. Shell increments: (dI_model - dI_ref) / I_ref,L ± half-split spread (1 df per run; code from the conservative '
            'interval), dI_k = I(R_k) - I(R_{k-1})', '']
    out.append(_tab(['study', 'P', 'L', 'unit'] + [_rh(R) for R in R_LIST],
                    [head(c) + [_pm(c['increments'][agg][str(R)]['diff_frac_of_IL'], c['increments'][agg][str(R)]['se_frac'],
                                    CODE.get(c['increments'][agg][str(R)].get('label'), '') + dg(c)) for R in R_LIST] for c in Cs]))
    out += ['', '## 4. R where the deficit first appears: smallest R with label deficit/excess = conservative interval excludes 0 '
            '(first_resolved); in brackets: smallest R with label != consistent (mostly set by the resolution of one half-split)', '']
    fr = lambda c, a: f"{_n(c['first_R'][a]['first_resolved'])} ({_n(c['first_R'][a]['first_nonconsistent'])})"
    out.append(_tab(['study', 'P', 'L', 'unit', 'window', 'heat', 'cool', 'heat = cool'],
                    [head(c) + [fr(c, 'window') + dg(c), fr(c, 'heat') + dg(c), fr(c, 'cool') + dg(c), str(c['first_R']['heat_cool_agree']) + dg(c)] for c in Cs]))
    out += ['', '## 5a. Per-chain mode powers (model / reference, 95% chain bootstrap): S_n0 at wavelength L/n, S11 at L/sqrt2', '']
    mq = ('S10', 'S11', 'S20', 'S30', 'S40')
    out.append(_tab(['study', 'P', 'L', 'unit'] + [f"{q} (λ = {'L/√2' if q == 'S11' else 'L/' + q[1]})" for q in mq],
                    [head(c) + [_iv(c['perchain'].get(q, {}).get(agg), dg(c)) for q in mq] for c in C]))
    out += ['', '## 5. Per-chain ratios and spectral lengths', '']
    out.append(_tab(['study', 'P', 'L', 'unit', 'L^2<m^2>', 'R_B1', 'nn disagreement', 'nn disagreement (norm.)', 'R_half', 'R_conn_half', 'R_zero'],
                    [head(c) + [_iv(c['perchain'][q][agg], dg(c)) for q in ('I_Lm', 'R_B1', 'nn_disagree', 'nn_disagree_norm')]
                     + [_iv(c['spectral'][q]['aggs'][agg], dg(c)) if c['spectral'] else '-' for q in ('R_half', 'R_conn_half', 'R_zero')] for c in C]))
    out += ['', '## 6. Phase bins: flagged bins / valid bins. Spectral quantities: a bin is flagged when its own half-split interval '
            '(± 5.42 se_pair, or ± 12.71 where the SD-ratio check fails for that bin) excludes 0; under no difference the expected number of flagged bins is at most 0.05 x valid bins '
            'for any correlation between bins, but the count itself has no reference distribution (fully correlated bins: 0 or all). '
            'Per-chain quantities (L^2<m^2>, R_B1): simultaneous bootstrap band over the bins (probability of one or more flagged '
            'bins about 0.05 under no difference); pw = bins whose own 95% interval excludes 0. Single flagged bins are not described.', '']
    qb = ('I_R12', 'I_R24', 'I_R64', 'R_conn_half')
    qp = ('I_Lm', 'R_B1', 'S10')
    bp = lambda c, q: (lambda b: f"{b['n_flagged']}/{b['n_valid']} (pw {b['n_pointwise']})" if b else '-')(c['bins_perchain'].get(q))
    out.append(_tab(['study', 'P', 'L', 'unit'] + list(qb) + [f'{q} (band)' for q in qp],
                    [head(c) + [f"{c['bins'][q]['n_flagged']}/{c['bins'][q]['n_valid']} (exp <= {_n(c['bins'][q]['expected_null_max'], 2)})" + dg(c) for q in qb]
                     + [bp(c, q) + dg(c) for q in qp] for c in Cs]))
    out += ['', '## 7. Seed spread and seed-pooled comparison (log ratio: mean ± sd (n); pooled interval mean ± t_df sqrt(sd^2/n + se_ref^2), '
            'df = min(n - 1, df of se_ref): 1 for spectral quantities (t = 12.71), n - 1 for L^2<m^2>)', '']
    qs = ('I_R12', 'I_R24', 'I_R64', 'I_Lm', 'R_conn_half')
    rows = []
    for e in res['seed_spread']:
        def cell(v):
            if v is None:
                return '-'
            s = f"{_n(v['mean'])} ± {_n(v['sd'])} ({v['n']})"
            if v.get('pooled'):
                p = v['pooled']; s += f" [{_n(p['lo'])}, {_n(p['hi'])}]" + CODE.get(p['label'], '')
            return s + ('†' if e['n_stationary'] < len(e['seeds']) else '')
        rows.append([_label(res, e['study']), e['P'], e['L'], f"{e['family']} ({e['n_stationary']}/{len(e['seeds'])} stationary)"]
                    + [cell(e['q'][q][agg]) for q in qs])
    out.append(_tab(['study', 'P', 'L', 'family'] + list(qs), rows))
    if agg in ('window', 'heat', 'cool'):
        out += ['', '## 8. Size dependence: reference L^2<m^2> [95%], local slope d ln I_L / d ln L, model points',
                '', 'Only a slope consistent with 0 (saturation, self-averaging) is interpreted. † = point or slope endpoint not stationary/unknown.', '']
        rows = []
        for e in res['size_dependence']:
            dag = lambda x: '†' if x.get('flag') else ''
            ref = '; '.join(f"L{r['L']}: {_ci(r['I_L'][agg])}{dag(r)}" for r in e['reference'])
            sl = '; '.join(f"{s['L1']}-{s['L2']}: {_ci(s[agg], 2)}{dag(s)}" for s in e['slopes'])
            mo = '; '.join(f"{m['role']} L{m['L']}: {_ci(m['I_L'][agg])}{dag(m)}" for m in e['models'])
            rows.append([_label(res, e['study']), e['P'], '', '', ref, sl, mo])
        out.append(_tab(['study', 'P', '', '', 'reference', 'slopes', 'models'], rows))
    ch = res['checks']; cal = ch.get('calibration_IL', {})
    out += ['', '## 9. Checks', '', f"identities all passed: {ch['identities_all_passed']}; failed: {ch['failed'] or 'none'}; max: "
            + ', '.join(f'{k} {_n(v)}' for k, v in ch['max'].items()), '',
            f"half-split / bootstrap SE for the window I_L: pooled RMS {_n(cal.get('rms'))} [{_n(cal.get('lo'))}, {_n(cal.get('hi'))}] "
            f"over {cal.get('n', 0)} runs (expected 1; chi-square interval).", '',
            'inference: ' + '; '.join(f'{k}: {v}' for k, v in res['meta'].get('inference', {}).items()), '',
            f"SD-ratio check (bound {res['meta'].get('vr_bound')}, proxies {res['meta'].get('vr_proxies')}): comparisons with at least one "
            f"fallback aggregate: {res['meta'].get('n_fallback_comparisons')} of {len(res['comparisons'])}", '',
            f"stationarity: {ch.get('stationarity')}; skipped unparsable files: {len(res['meta'].get('skipped_unparsable', []))}"]
    return '\n'.join(out) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('json'); ap.add_argument('--agg', default='window'); ap.add_argument('--out')
    a = ap.parse_args(argv); md = tables(json.loads(Path(a.json).read_text()), a.agg)
    if a.out:
        Path(a.out).write_text(md)
    else:
        print(md)


if __name__ == '__main__':
    main()
