"""Period scan (NN dataset 1, periods 100-6400, L = 64, 128, 256).

Prints r (relative loop-area error) and E_m2 of the emulator and MPNN model seeds and of the classical baselines at
L = 128 for every period, marks values printed in the paper, and plots r against the period.
"""
from _common import NAMES, OUT, load, plt, report


def main():
    d = load('studies/driven_xi/OUT/score.json')['P']
    Ps = sorted(d, key=int)
    series = {}
    for P in Ps:
        e = d[P]
        for k, v in e['models'].items():
            if k.endswith('_L128'):
                series.setdefault(k[:-5], {})[int(P)] = v['r']['point']
                report(f'P={P} {k} r', v['r']['point'])
        for b, v in e['baselines'].get('128', {}).items():
            series.setdefault(b, {})[int(P)] = v['r']['point']
            report(f'P={P} baseline {b} L128 r', v['r']['point'])
    p = plt()
    fig, ax = p.subplots(figsize=(6, 4))
    for k, s in sorted(series.items()):
        x = sorted(s)
        ax.plot(x, [s[i] for i in x], marker='o', ms=3, label=NAMES.get(k, k), ls='-' if k.startswith('emu') else '--')
    ax.axhline(0, color='k', lw=0.5)
    ax.set(xscale='log', xlabel='period P (sweeps)', ylabel='r at L = 128', title='period scan, NN dataset 1'); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / 'period_scan.png', dpi=120)
    print('wrote', OUT / 'period_scan.png')


if __name__ == '__main__':
    main()
