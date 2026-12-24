"""Periodic temperature drive at L = 128 (period 200 sweeps, T = 2.27 +- 0.25): simple result checks of the driven
response at L = 128 (Figure 2 and Table 1 of the paper). Not the paper's figure: one plain matplotlib plot per result, written to checks/out/.

  driven_overview_m2_t.png    chain-mean m^2(t) of the reference and each method (NN dataset 1)
  driven_overview_loop.png    window-averaged loop m^2 against the applied temperature (NN dataset 1, cycles of the
                              scorer's window)
  driven_overview_r.png       |r| (relative loop-area error) per method and unit (NN, J2 = 0.5, Potts datasets), with the
                              range of the estimated |r| noise floor

Reads only released files: results/ (score files) and, if present, docs/extended_data/figure_values/F11_values.json
(numbers of the paper's figure, used only to cross-check the values computed here). Every value that the paper prints
is marked in the printed output with its key in results/paper_numbers.json.
"""
import json
import math

import numpy as np

from _common import NAMES, OUT, PAPER, REPO, load, plt, report

PERIOD = 200
NN1 = 'studies/protocol/MAIN_OUT/score.json'
UNITS = {   # unit label -> score file of its periodic-drive run at L = 128 (protocol 'hyst')
    'NN 1': NN1,
    'NN 2': 'studies/protocol/REP_OUT_s1/score.json',
    'NN 3': 'studies/protocol/REP_OUT_s2/score.json',
    'J2 = 0.5, 1': 'studies/protocol_j2/I9_OUT_s0/score.json',
    'J2 = 0.5, 2': 'studies/protocol_j2/I9_OUT_s1/score.json',
    'J2 = 0.5, 3': 'studies/protocol_j2/I9_OUT_s2/score.json',
    'Potts': 'studies/potts/MAIN_OUT_proto/score.json',
}
TDGL = 'studies/protocol_baseline2/MAIN_OUT/score.json'      # TDGL model, NN dataset 1
CLOSURE = 'studies/closure_baseline/OUT_r3/score.json'       # crossover closure, NN dataset 1
METHODS = ['emu', 'emu_s2', 'emu_s3', 'm3', 'm3c4', 'relax', 'fss_t', 'tdgl', 'closure']
LABEL = dict(NAMES, emu='emulator, seed 1', closure='crossover closure')


def unit_r():
    """|r| of every method and unit. r is the scorer's rel_A_m, written only when the reference is periodically
    stationary over the window; units without it are listed and not drawn."""
    R, skipped = {}, []
    for u, f in UNITS.items():
        c = load(f)['protocols']['hyst_L128']['cycles']
        for m, e in c['methods'].items():
            if e.get('rel_A_m') is None:
                skipped.append((u, m)); continue
            R[u, m] = e['rel_A_m']
    c = load(TDGL)['protocols']['hyst_L128']['cycles']
    if c['methods']['tdgl'].get('rel_A_m') is not None:
        R['NN 1', 'tdgl'] = c['methods']['tdgl']['rel_A_m']
    for row in load(CLOSURE)['rows']:
        if (row['proto'], row['L']) == ('hyst', 128):
            R['NN 1', 'closure'] = row['r']
    return R, skipped


def phase_loop(cv, window):
    """Average of m^2 over the cycles in the window at each phase of the period."""
    t = np.asarray(cv['t'], float)
    cyc = (t // PERIOD).astype(int); ph = t - cyc * PERIOD
    sel = np.isin(cyc, window)
    phases = np.unique(ph[sel])
    T = np.array([np.mean(np.asarray(cv['T_applied'])[sel & (ph == p)]) for p in phases])
    loops = {k[:-3]: np.array([np.mean(np.asarray(v)[sel & (ph == p)]) for p in phases])
             for k, v in cv.items() if k.endswith('_m2')}
    return T, loops


def f11_crosscheck(values):
    f = REPO / 'docs' / 'extended_data' / 'figure_values' / 'F11_values.json'
    if not f.exists():
        print('F11_values.json not present (added with the Extended Data Tables); cross-check skipped')
        return
    leaves = []

    def walk(x):
        if isinstance(x, dict):
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x):
            leaves.append(float(x))
    walk(json.loads(f.read_text()))
    hit = sum(any(abs(abs(v) - abs(w)) <= 1e-9 * max(1, abs(v)) for w in leaves) for v in values)
    print(f'F11_values.json: {hit} of {len(values)} |r| values computed here occur in it')


def main():
    p = plt()
    s = load(NN1)['protocols']['hyst_L128']
    cv, window = s['curves'], s['cycles']['truth_test']['window']

    fig, ax = p.subplots(figsize=(7, 4))
    for k in ('truth', 'emu', 'emu_s2', 'emu_s3', 'fss_t', 'm3', 'relax'):
        ax.plot(cv['t'], cv[k + '_m2'], label=LABEL.get(k, k), lw=2 if k == 'truth' else 1)
    ax.axvspan(min(window) * PERIOD, (max(window) + 1) * PERIOD, alpha=0.1, label='scored cycles')
    ax.set(xlabel='sweep', ylabel='chain-mean m^2', title='period 200, L = 128, NN dataset 1')
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / 'driven_overview_m2_t.png', dpi=110); p.close(fig)

    T, loops = phase_loop(cv, window)
    fig, ax = p.subplots(figsize=(5, 4))
    for k, y in loops.items():
        ax.plot(np.append(T, T[0]), np.append(y, y[0]), label=LABEL.get(k, k), lw=2 if k == 'truth' else 1)
    ax.set(xlabel='applied temperature T', ylabel='window-averaged m^2', title=f'loop, cycles {min(window)}-{max(window)}, NN dataset 1')
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / 'driven_overview_loop.png', dpi=110); p.close(fig)

    R, skipped = unit_r()
    for (u, m), r in sorted(R.items()):
        report(f'r[{m}] {u}', r)
    for u, m in skipped:
        print(f'not drawn (reference not periodically stationary over the window): {u} {m}')
    lo, hi = PAPER['dfr.min']['value'], PAPER['dfr.max']['value']
    print(f'|r| noise floor range (paper keys dfr.min, dfr.max): {PAPER["dfr.min"]["text"]} - {PAPER["dfr.max"]["text"]}')
    units = list(UNITS)
    fig, ax = p.subplots(figsize=(7, 4.5))
    ax.axvspan(lo, hi, alpha=0.2, color='grey', label='noise floor range')
    for j, u in enumerate(units):
        xs = [(abs(R[u, m]), i + (j - 3) * 0.08) for i, m in enumerate(METHODS) if (u, m) in R]
        if xs:
            ax.plot(*zip(*xs), 'o', ms=4, label=u)
    ax.set_yticks(range(len(METHODS))); ax.set_yticklabels([LABEL.get(m, m) for m in METHODS], fontsize=7)
    ax.set(xscale='log', xlabel='|r|', title='loop-area error, period 200, L = 128'); ax.invert_yaxis()
    ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(OUT / 'driven_overview_r.png', dpi=110); p.close(fig)

    f11_crosscheck(list(R.values()))
    print('wrote', ', '.join(str(OUT / n) for n in ('driven_overview_m2_t.png', 'driven_overview_loop.png', 'driven_overview_r.png')))


if __name__ == '__main__':
    main()
