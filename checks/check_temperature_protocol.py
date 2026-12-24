"""Temperature-history study (folder `protocol`; periodic drive, L = 128; NN datasets 1-3).

Prints the relative loop-area error r of each method for the period-200 and period-400 drives on the three NN datasets
and the paired contrast |r_emulator| - |r_time-resolved FSS|; marks every value that the paper prints. Plots the
chain-mean m^2(t) of the reference and of each method (dataset 1, period 200) and r per method and dataset.
"""
from _common import NAMES, OUT, load, plt, report

RUNS = {'NN 1': 'studies/protocol/MAIN_OUT/score.json', 'NN 2': 'studies/protocol/REP_OUT_s1/score.json',
        'NN 3': 'studies/protocol/REP_OUT_s2/score.json'}


def main():
    S = {k: load(v) for k, v in RUNS.items()}
    R = {}
    for ds, s in S.items():
        for prot in ('hyst_L128', 'hystslow_L128'):
            c = s['protocols'][prot]['cycles']
            w = c['truth_test']['window']; ta = sum(c['truth_A_m'][i] for i in w)
            for m, e in c['methods'].items():
                # r = window-mean loop area of the method / that of the reference - 1 (cycles 8-23 at period 200); the
                # scorer writes rel_A_m only when the reference is periodically stationary, otherwise the paper reports
                # this finite-window value
                r = sum(e['A_m'][i] for i in w) / ta - 1
                if e.get('rel_A_m') is not None:
                    assert abs(r - e['rel_A_m']) < 1e-9
                R[ds, prot, m] = r
                report(f"{ds} {prot} r[{m}]{'' if e.get('rel_A_m') is not None else ' (finite window)'}", r)
        pr = s['primary_result']
        if 'point' in pr:
            report(f'{ds} |r_FSS| - |r_emu| (fraction; model seed 1), hyst_L128', -pr['point'])
    p = plt()
    fig, ax = p.subplots(1, 2, figsize=(10, 3.6))
    cv = S['NN 1']['protocols']['hyst_L128']['curves']
    t = cv['t']
    for k, lab, kw in (('truth_m2', 'reference', dict(color='k', lw=2)), ('emu_m2', NAMES['emu'], {}), ('fss_t_m2', NAMES['fss_t'], {}),
                       ('m3_m2', NAMES['m3'], {}), ('relax_m2', NAMES['relax'], {})):
        ax[0].plot(t, cv[k], label=lab, **kw)
    ax[0].set(xlabel='sweep', ylabel='chain-mean $m^2$', title='period 200, L = 128, NN dataset 1'); ax[0].legend(fontsize=7)
    methods = ['emu', 'emu_s2', 'emu_s3', 'm3', 'm3c4', 'relax', 'fss_t']
    for i, ds in enumerate(S):
        ax[1].bar([j + 0.27 * (i - 1) for j in range(len(methods))], [abs(R.get((ds, 'hyst_L128', m), float('nan'))) for m in methods], width=0.27, label=ds)
    ax[1].set_xticks(range(len(methods))); ax[1].set_xticklabels(methods, rotation=30, fontsize=7)
    ax[1].set(yscale='log', ylabel='|r|', title='loop-area error, period 200, L = 128'); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / 'temperature_protocol.png', dpi=120)
    print('wrote', OUT / 'temperature_protocol.png')


if __name__ == '__main__':
    main()
