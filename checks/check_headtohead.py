"""Comparison with equilibrium FSS and dynamic scaling (head-to-head comparison: equilibrium and critical quench; NN datasets 1-3).

Prints the mean relative m^2 error E_m2 and the Binder-cumulant error E_U4 at L = 64 and 128 for each method, and the
quench error, marks values printed in the paper, and plots E_m2 at L = 128 per method and dataset.
"""
from _common import OUT, load, plt, report


def main():
    E = {}
    for k in (0, 1, 2):
        s = load(f'studies/headtohead/MAIN_OUT/s{k}/score.json')
        for m, e in s['equilibrium']['summary'].items():
            for q in ('E_m2_L64', 'E_m2_L128', 'E_U4_L128'):
                if q in e and isinstance(e[q], dict) and e[q].get('point') is not None:
                    report(f'NN {k + 1} equilibrium {m} {q}', e[q]['point'])
                    E[k, m, q] = e[q]['point']
        for m, e in s['quench']['summary'].items():
            for q, v in e.items():
                report(f'NN {k + 1} quench {m} {q}', v['point'])
    p = plt()
    fig, ax = p.subplots(figsize=(6, 3.6))
    methods = ['emu_s1', 'emu_s2', 'emu_s3', 'm3', 'm3c4', 'gpfss']
    for k in (0, 1, 2):
        ax.bar([j + 0.27 * (k - 1) for j in range(len(methods))], [E.get((k, m, 'E_m2_L128'), float('nan')) for m in methods], width=0.27, label=f'NN {k + 1}')
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, rotation=30, fontsize=7)
    ax.set(ylabel='E_m2 at L = 128', title='head-to-head comparison, equilibrium'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / 'headtohead.png', dpi=120)
    print('wrote', OUT / 'headtohead.png')


if __name__ == '__main__':
    main()
