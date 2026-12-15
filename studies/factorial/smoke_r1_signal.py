"""LEGACY (v1 API; superseded by gate_realnet.py, which runs the v2 estimator under production settings). Kept only so the
v1 output smoke_out/r1_signal/ remains traceable; it does not run against the v2 train.finetune signature.

Smoke check (not a result): does the R1 gradient move a badly wrong emulator in the right direction?

Starts from pilot 2's F3 seed-1 checkpoint (uncalibrated U4 far from truth, doc 80), fine-tunes with objective r1 on small
sizes for a few minutes, and logs the R1 mismatch R and the matched statistics before / during training. A decreasing R and a
U4 moving towards the reference are the only things checked. Reads pilot2/net_F3_s1.pt and pilot2/data_train.pt|data_val.pt
read-only. Writes smoke_out/r1_signal/.

  python smoke_r1_signal.py [iters] [lam]
"""
import os, sys, json, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fcore, train  # noqa: E402
from fmodel import from_p2  # noqa: E402

DEV = os.environ.get('H2H_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
OUT = os.path.join(HERE, 'smoke_out', 'r1_signal')


def main():
    raise SystemExit('legacy v1 script: use gate_realnet.py (v2). See CHANGES_after_review.md M2.')
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    os.makedirs(OUT, exist_ok=True)
    train.setup_determinism()
    temps = [2.2691853, 2.5]
    lags = [4, 16]
    refs = {}
    for L in (8, 16):
        p = os.path.join(OUT, f'ref_L{L}.npz')
        r = np.load(p) if os.path.exists(p) else None
        if r is None:
            fcore.make_refstats(p, L, temps, 256, 2000, 4000, lags)
            r = np.load(p)
        refs[L] = {k: r[k] for k in r.files}
    rc = dict(lam=lam, every=1, sizes=[8, 16], temps=temps, chains=128, K={'8': 32, '16': 64}, W=32, burn={'8': 300, '16': 600},
              lags=lags, stat_scales={'U4': 0.01, 'logm2': 0.02, 'e': 0.005, 'logS1': 0.03, 'logS11': 0.03, 'rho': 0.02},
              stat_weights={}, chunk_sites=1e5)
    cfg = dict(order_min=4, iters_fine=iters, lr_fine=3e-4, r1=rc)
    net = from_p2('F3', torch.load(os.path.join(fcore.P2DIR, 'net_F3_s1.pt'), map_location=DEV), DEV)
    data = torch.load(os.path.join(fcore.P2DIR, 'data_train.pt'))
    val = torch.load(os.path.join(fcore.P2DIR, 'data_val.pt'))
    t0 = time.time()
    info = train.finetune(net, 'r1', 1, data, val, refs, cfg, 'smoke_r1_signal', DEV)
    log = [r for r in info['log'] if 'R' in r]
    names = [str(x) for x in refs[8]['stat_names']]
    iU = names.index('U4')
    summ = dict(iters=iters, lam=lam, seconds=time.time() - t0, r1_s=info['r1_s'], val_nll_after=info['val_nll'],
                R_first5=[r['R'] for r in log[:5]], R_last5=[r['R'] for r in log[-5:]],
                U4_ref={L: np.asarray(refs[L]['stats'])[:, iU].tolist() for L in refs},
                U4_emu_first={L: np.asarray(log[0][f'G_L{L}'])[:, iU].tolist() for L in refs},
                U4_emu_last5mean={L: np.mean([np.asarray(r[f'G_L{L}'])[:, iU] for r in log[-5:]], 0).tolist() for L in refs},
                temps=temps)
    json.dump(dict(summary=summ, log=log), open(os.path.join(OUT, 'r1_signal.json'), 'w'), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == '__main__':
    main()
