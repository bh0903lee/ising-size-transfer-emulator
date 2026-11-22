"""Tables + preregistered decision rules from DIR/S*_T*.json -> DIR/summary.json and printed markdown tables.
python analyze.py [--out DIR]   (DIR: the output directory of run_exact.py)
S44 / S46 = the 4 x 4 / 4 x 6 lattice. Model names are <family>_<neighbourhood>: F = factorised output, C2 / C4 = two- /
four-colour staged output; plus = a site and its four nearest neighbours, full = all coarse sites (families.py)."""
import json, glob, os, sys
import numpy as np
from exact2d import OUT
WIN = [2.2, 2.2691853, 2.4, 2.6]


def load(sysname):
    recs = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, f'S{sysname}_T*.json'))]
    return sorted(recs, key=lambda r: r['T'])


def cls(b):
    if b['m2'] > 0 and b['U4'] > 0: return 'order'
    if b['m2'] < 0 and b['U4'] < 0: return 'disorder'
    return 'mixed'


def table_bias(recs, tau, models, key='m2', rel=True):
    print(f'\n| T | exact <m²> | exact U4 | ' + ' | '.join(f'{m} Δ{"<m²>%" if key=="m2" else key}' for m in models) + ' |')
    print('|---' * (3 + len(models)) + '|')
    for r in recs:
        ex = r['exact']; row = [f"{r['T']:.4g}", f"{ex['m2']:.5f}", f"{ex['U4']:.5f}"]
        for m in models:
            d = r['taus'][str(tau)]['models'].get(m) or r['taus'][str(tau)].get('h2', {}).get(m)
            v = d['bias'][key]; row.append(f"{100 * v / ex[key]:+.3f}" if rel else f"{v:+.2e}")
        print('| ' + ' | '.join(row) + ' |')


def getm(r, tau, m):
    t = r['taus'][str(tau)]; return t['models'].get(m) or t.get('h2', {}).get(m)


def decisions(recs44, recs46):
    res = {}
    for sysname, recs in (('44', recs44), ('46', recs46)):
        if not recs: continue
        R = {}
        for tau in ('1', '2', '4'):
            if tau not in recs[0]['taus']: continue
            rows = []
            for r in recs:
                F = getm(r, tau, 'F_full')
                rows.append(dict(T=r['T'], F_full_class=cls(F['bias']), F_full_bias_m2=F['bias']['m2'], F_full_bias_U4=F['bias']['U4'],
                                 F_full_drift_m2=F['drift']['m2'], F_full_drift_nn=F['drift']['nn'],
                                 drift_vs_bias_sign_mismatch=bool(np.sign(F['drift']['m2']) != np.sign(F['bias']['m2'])),
                                 F_plus_class=cls(getm(r, tau, 'F_plus')['bias'])))
            win = [x for x in rows if any(abs(x['T'] - w) < 1e-6 for w in WIN)]
            R[tau] = dict(rows=rows, n_order_in_window=sum(x['F_full_class'] == 'order' for x in win), n_window=len(win))
        res[sysname] = R
    ok = all(res[s]['2']['n_order_in_window'] >= 3 for s in res)
    res['pilot_consistent_tau2'] = bool(ok) if len(res) == 2 else None
    # interaction rule (preregistered): baseline F_plus; single factors C4_plus (staged output) and F_full (full
    # neighbourhood); both factors: C4_full
    inter = {}
    for sysname, recs in (('44', recs44), ('46', recs46)):
        if not recs: continue
        out = []
        for r in recs:
            if not any(abs(r['T'] - w) < 1e-6 for w in WIN): continue
            row = dict(T=r['T'])
            for key in ('m2', 'U4'):
                base = abs(getm(r, '2', 'F_plus')['bias'][key])
                red = {m: 1 - abs(getm(r, '2', m)['bias'][key]) / base for m in ('C4_plus', 'F_full', 'C4_full', 'C2_full', 'C2_plus')}
                row[key] = dict(reductions=red, excess=red['C4_full'] - red['C4_plus'] - red['F_full'],
                                interaction=bool(red['C4_full'] - red['C4_plus'] - red['F_full'] > 0.2))
            out.append(row)
        inter[sysname] = dict(rows=out, n_interaction_m2=sum(x['m2']['interaction'] for x in out),
                              n_interaction_U4=sum(x['U4']['interaction'] for x in out))
    res['interaction'] = inter
    return res


if __name__ == '__main__':
    r44, r46 = load('44'), load('46')
    for name, recs, models in (('S44', r44, ['F_full', 'F_plus', 'C2_full', 'C2_plus', 'C4_plus', 'F_full_h2', 'C2_full_h2', 'F_plus_h2', 'C4_plus_h2']),
                               ('S46', r46, ['F_full', 'F_plus', 'C2_full', 'C2_plus', 'C4_full', 'C4_plus'])):
        if not recs: continue
        for tau in (1, 2, 4):
            ms = [m for m in models if getm(recs[0], tau, m) is not None]
            print(f'\n### {name} tau={tau}: relative bias of <m²> (%)'); table_bias(recs, tau, ms, 'm2')
            print(f'\n### {name} tau={tau}: bias of U4 (absolute)'); table_bias(recs, tau, ms, 'U4', rel=False)
    d = decisions(r44, r46)
    json.dump(d, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in d.items() if k != 'interaction'} if False else d['pilot_consistent_tau2']))


def dyn_table(recs, sysname, tau='2', models=('F_full', 'F_plus', 'C2_full', 'C2_plus', 'C4_full', 'C4_plus')):
    print(f'\n### {sysname} tau={tau}: dynamics (semigroup TV vs Q_2tau, tau_int of m² / m in frames; exact first)')
    print('| T | Q_τ² vs Q_2τ | exact τint m² | exact τint m | ' + ' | '.join(f'{m} TV / τint m² / τint m' for m in models) + ' |')
    print('|---' * (4 + len(models)) + '|')
    for r in recs:
        t = r['taus'][tau]; a = t.get('acf_exact')
        if a is None: continue
        row = [f"{r['T']:.4g}", f"{t['semigroup_TV_Q']:.2e}", f"{a['tau_int_m2']:.3f}", f"{a['tau_int_m']:.1f}"]
        for m in models:
            d = t['models'][m]; row.append(f"{d['semigroup_TV_vs_Q2tau']:.3f} / {d['acf']['tau_int_m2']:.3f} / {d['acf']['tau_int_m']:.1f}")
        print('| ' + ' | '.join(row) + ' |')


def nll_table(recs, sysname, tau='2', models=('F_full', 'F_plus', 'C2_full', 'C2_plus', 'C4_full', 'C4_plus')):
    print(f'\n### {sysname} tau={tau}: one-step NLL excess over exact Q (nats per coarse site) and stationary TV')
    print('| T | ' + ' | '.join(f'{m} ΔNLL/site / TV' for m in models) + ' |'); print('|---' * (1 + len(models)) + '|')
    for r in recs:
        n = r['coarse'][0] * r['coarse'][1]; t = r['taus'][tau]['models']
        print('| ' + ' | '.join([f"{r['T']:.4g}"] + [f"{t[m]['nll_excess_per_transition'] / n:.4f} / {t[m]['tv_stationary']:.3f}" for m in models]) + ' |')


def drift_table(recs, sysname, tau='2'):
    print(f'\n### {sysname} tau={tau}: F_full one-step drift from pi_c vs stationary bias')
    print('| T | drift <m²> | stationary Δ<m²> | drift NN | stationary ΔNN | class |'); print('|---' * 6 + '|')
    for r in recs:
        d = r['taus'][tau]['models']['F_full']
        print(f"| {r['T']:.4g} | {d['drift']['m2']:+.2e} | {d['bias']['m2']:+.2e} | {d['drift']['nn']:+.2e} | {d['bias']['nn']:+.2e} | {cls(d['bias'])} |")


if __name__ == '__main__':
    for nm, recs in (('S44', r44), ('S46', r46)):
        if not recs: continue
        for tau in ('1', '2', '4'): drift_table(recs, nm, tau)
        dyn_table(recs, nm, '2', ('F_full', 'F_plus', 'C2_full', 'C4_plus') if nm == 'S44' else ('F_full', 'F_plus', 'C2_full', 'C4_full', 'C4_plus'))
        nll_table(recs, nm, '2')
    print(json.dumps({k: (v if k != 'interaction' else {s: {kk: vv for kk, vv in x.items() if kk != 'rows'} for s, x in v.items()}) for k, v in d.items() if k not in ('44', '46')}, indent=1))
    for s in ('44', '46'):
        if s in d:
            for tau in d[s]: print(s, tau, 'order in window', d[s][tau]['n_order_in_window'], '/', d[s][tau]['n_window'])
