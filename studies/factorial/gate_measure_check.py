"""Round 4 follow-up: is the SELECTION statistic (R1Objective.measure: R_unbiased from `windows` consecutive W-frame windows,
no gradient) unbiased near the target on the exact 625-state system? The gradient gate (gate_estimator) showed an R_unbiased
offset of +0.09 R-units for ar1 at mismatch 0.2 with 32-frame windows; the selection statistic averages 40 windows per chain
before the jackknife, so its nonlinear residual should be far smaller. Fixed design: NB blocks x `measure(net, windows)`.

  python gate_measure_check.py OUT.jsonl ar shift windows NB
"""
import os, sys, json, math, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fcore, exact2x2  # noqa: E402
from r1 import R1Objective  # noqa: E402
from gate_estimator import SCALES, LAGS, TEMPS  # noqa: E402

DEV = os.environ.get('H2H_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')


def main():
    out, ar, shift, windows, NB = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    t0 = time.time()
    net = exact2x2.sticky_net(ar, device=DEV)
    S = exact2x2.all_states(DEV, torch.float64)
    obs = fcore.Obs(LAGS)
    names = fcore.stat_names(obs)
    key = lambda n: 'rho' if n.startswith('rho') else n
    sc = torch.tensor([SCALES[key(n)] for n in names], dtype=torch.float64, device=DEV)
    net.double()
    with torch.no_grad():
        G0 = torch.stack([fcore.stats_from_moments(exact2x2.moments(exact2x2.full_kernel(net, T, S), S, obs), obs) for T in TEMPS])
    ref = G0 + shift * sc
    Rex = float((((G0 - ref) / sc) ** 2).mean())
    net.float()
    cfg = dict(lags=list(LAGS), stat_weights={}, stat_scales=SCALES, sizes=[4], temps=TEMPS, chains=384, K={'4': 82}, W=32,
               burn={'4': 400}, mem_gb=1.0)
    refs = {4: dict(fnames=np.array(obs.fnames), temps=np.array(TEMPS), stats=ref.cpu().numpy())}
    Ru, Rp = [], []
    for b in range(NB):
        obj = R1Objective(net, refs, cfg, f'gate4-measure|ar{ar}|{shift}|w{windows}|block{b}', DEV)
        m = obj.measure(net, windows, batches=5)
        Ru.append(m['R_unbiased_L4'])
        Rp.append(m['R_plugin_L4'])
    Ru, Rp = np.array(Ru), np.array(Rp)
    res = dict(ar=ar, shift=shift, windows=windows, blocks=NB, R_exact=Rex, R_unbiased_mean=float(Ru.mean()),
               R_unbiased_se=float(Ru.std(ddof=1) / math.sqrt(NB)), R_unbiased_blocks=Ru.tolist(), R_plugin_mean=float(Rp.mean()),
               z=float((Ru.mean() - Rex) / (Ru.std(ddof=1) / math.sqrt(NB))), seconds=time.time() - t0)
    print(json.dumps(res), flush=True)
    with open(out, 'a') as fh:
        fh.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
