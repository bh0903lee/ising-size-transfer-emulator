"""Aggregate a factorial run and run the preregistered analysis (analysis.py) on the finished jobs.

  python summarize.py CONFIG [ROOT]   -> <out>/summary.json and a printed table (ROOT default: <config dir>/<cfg out>)

Only VALID completed jobs are read (run.Store.valid with the current spec hashes). Failed eval jobs enter the table as
failed models. The confirmatory families return 'incomplete' if any required model is missing; nothing is computed on
survivors only. The selection is read from select/selection.json (written before any large-L evaluation could run).
"""
import os, sys, json
import numpy as np

import isingemu
isingemu.use('structure_objective_factorial')
import run, analysis  # noqa: E402


def main():
    cfgp = sys.argv[1]
    cfg = json.load(open(cfgp))
    root = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(cfgp)), cfg['out'])
    store = run.Store(root)
    J = run.jobs(cfg)
    # validity is judged against the code that produced the run (MANIFEST), so editing analysis code does not hide results;
    # a run whose MANIFEST code differs from the current code is reported as such
    man = json.load(open(os.path.join(root, 'MANIFEST.json')))
    chash = man['code_hash']
    cur, _ = run.code_hash()
    if cur != chash:
        print('NOTE: current code differs from the run MANIFEST code (results judged against the MANIFEST code hash)')
    st, _ = run.status(list(J), J, store, chash, False, 1)
    tab, rows = {}, []
    floor0 = None
    floors = {}
    for n, j in J.items():
        if j['kind'] != 'eval':
            continue
        key = (run.sname(j['sp']), j['arm'], j['seed'], j['L'])
        if st[n] == 'failed':
            tab[key] = dict(failed=True, P1=float('nan'), P2=float('nan'))
            continue
        if st[n] != 'done':
            continue
        m = store.marker(n)['metrics']
        tab[key] = dict(P1=m['D_U4'], P2=100 * abs(m['Tc_rel_m2']), floor=m['floor_U4'], nonstationary=m.get('nonstationary_flag', False),
                        D_U4_ci=m['D_U4_ci'], Tc_rel_m2=m['Tc_rel_m2'], stationarity_max_z=m['stationarity_emu'].get('max_abs_z'),
                        symmetry_max_z=m['symmetry_emu'].get('max_abs_z'), ext=m.get('ext'))
        floors.setdefault(j['L'], m['floor_U4'])         # truth-only quantity (equal-sample floor), same for every model
        if j['L'] == cfg['analysis']['stageA_L'] and floor0 is None:
            floor0 = m['floor_U4']
        rows.append(dict(job=n, **{k: v for k, v in tab[key].items() if k != 'ext'}))
    sel = None
    sp = os.path.join(root, 'select', 'selection.json')
    if st.get('select') == 'done' and os.path.exists(sp):
        sel = json.load(open(sp))['chosen']
    series = None
    if sel is not None:
        series = {}
        for s in cfg['seeds']:
            pts = []
            for L in cfg['eval']['sizes'] + cfg.get('stageB', {}).get('sizes', []):
                r = tab.get((sel['struct'], sel['arm'], s, L))
                if r is None and L in cfg.get('stageB', {}).get('sizes', []):
                    mk = store.marker(f'evalsel_s{s}_L{L}') if st.get(f'evalsel_s{s}_L{L}') == 'done' else None
                    if mk is not None and 'metrics' in mk:
                        r = dict(P1=mk['metrics']['D_U4'], floor=mk['metrics']['floor_U4'])
                pts.append((L, None if r is None else r.get('P1'), None if r is None else r.get('floor')))
            series[s] = pts if all(p[1] is not None for p in pts) else None
    acfg = dict(cfg['analysis'])
    acfg['floor0'] = floor0 if floor0 is not None else float('nan')
    res = analysis.analyze(tab, acfg, selected=sel, slope_series=series, floors=floors)
    cells = {}
    for (sn, an, s, L), r in tab.items():
        cells.setdefault((sn, an, L), []).append(r)
    passes = {f'{sn}|{an}|L{L}': analysis.cell_pass(tab, sn, an, cfg['seeds'], L, cfg['analysis']['cell_pass']['U4'],
                                                     cfg['analysis']['cell_pass']['Tc_pp'])
              for (sn, an, L) in cells}
    out = dict(analysis=res, selection=sel, cell_pass=passes, models=rows,
               status_counts={k: sum(v == k for v in st.values()) for k in sorted(set(st.values()))})
    json.dump(out, open(os.path.join(root, 'summary.json'), 'w'), indent=1, default=float)
    print('status', out['status_counts'])
    print('selection', sel)
    for k in ('C1', 'C2', 'C3', 'C4', 'C5'):
        r = res[k]
        print(k, r.get('status'), {kk: r[kk] for kk in ('effect', 'F', 'slope', 'p') if kk in r}, res['holm'].get(k))
    print('holm:', res['holm']['holm_status'], ' complete:', res['complete'])
    if 'selected_slope' in res:
        print('selected cell slope (descriptive):', {kk: res['selected_slope'].get(kk) for kk in ('status', 'slope', 'upper95')})


if __name__ == '__main__':
    main()
