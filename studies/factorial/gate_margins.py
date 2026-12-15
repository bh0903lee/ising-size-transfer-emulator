"""N6: margins relative to the noise floor, and the power of C4 / C5 for an EXACT emulator (CPU only).

  python gate_margins.py OUT.json [nsim]
An exact emulator's chains are drawn from the truth's own per-chain distribution (pilot truth curves L16-L128, 192 chains),
scored against the truth with the production estimator. Seeds are independent draws; analysis = analysis.c4_tost and
analysis.c5_slope (seed-block, df = 2 with 3 seeds). Margins from analysis.margin with the configs/full.json specs:
delta_hist = 1 x floor(L64), delta_slope = floor(L128) / 3 per doubling, delta_ni = 0.5 x floor(L128).
Reports: equal-sample floors, the margins, the power (P(p < 0.05)) of C4 / C5 for the exact emulator with 3 and 5 seeds, and
the size of the effect the margins still allow (e.g. total D growth L16 -> L128 allowed by delta_slope)."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import analysis, evaluate, fcore  # noqa: E402


def main():
    out = sys.argv[1]
    nsim = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    cfg = json.load(open(os.path.join(HERE, 'configs', 'full.json')))
    Ts = cfg['eval']['Ts']
    tr = {16: np.load(os.path.join(fcore.P2DIR, 'curve_truth_L16.npz')), 32: np.load(os.path.join(fcore.P2DIR, 'curve_truth_L32.npz')),
          64: np.load(os.path.join(fcore.P2BDIR, 'curve_truth_L64.npz')), 128: np.load(os.path.join(fcore.P2BDIR, 'curve_truth_L128.npz'))}
    iTc = int(np.argmin(np.abs(np.asarray(Ts) - fcore.TC)))
    rs = np.random.RandomState(7)
    floors = {}
    for L, t in tr.items():
        C = t['m2'].shape[1]
        floors[L] = float(np.mean([evaluate.Dvec(evaluate.st(t, rs.randint(0, C, C)), evaluate.st(t, rs.randint(0, C, C)), iTc)[0]
                                   for _ in range(300)]))
    a = cfg['analysis']
    m = {k: analysis.margin(a[k], floors) for k in ('delta_hist', 'delta_slope', 'delta_ni')}

    def D(L):
        t = tr[L]
        C = t['m2'].shape[1]
        return float(evaluate.Dvec(evaluate.st(t, rs.randint(0, C, C)), evaluate.st(t), iTc)[0])
    res = dict(floors=floors, margins=m, allowed_growth_L16_to_L128=3 * m['delta_slope'])
    for S in (3, 5):
        seeds = list(range(1, S + 1))
        p4, p5 = [], []
        for _ in range(nsim):
            tab = {}
            for rf in (5, 7, 9):
                for hh in (1, 2, 3, 4):
                    for s in seeds:
                        tab[(f'rf{rf}_ar4_h{hh}', 'nllm', s, 64)] = dict(P1=D(64))
            p4.append(analysis.c4_tost(tab, [5, 7, 9], 'nllm', seeds, 64, m['delta_hist'])['p'])
            series = {s: [(L, D(L), floors[L]) for L in (16, 32, 64, 128)] for s in seeds}
            p5.append(analysis.c5_slope(series, seeds, m['delta_slope'])['p'])
        res[f'seeds{S}'] = dict(C4_power=float(np.mean(np.array(p4) < 0.05)), C5_power=float(np.mean(np.array(p5) < 0.05)))
        print(S, res[f'seeds{S}'], flush=True)
    print(json.dumps(res, indent=1))
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
