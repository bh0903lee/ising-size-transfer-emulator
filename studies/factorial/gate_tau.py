"""N4: integrated autocorrelation times of the R1 observables, so the credit window K can be set relative to the actual tau
and the exact gate can be run at the PRODUCTION K / tau ratio.

  python gate_tau.py OUT.json SYSTEM L [nsteps]
     SYSTEM  F3 | C4r5 (pilot-2 checkpoints, read-only) | micro (p2.Micro heat-bath, coarse frames) | gate1 | gate4
             (the sticky 2x2 nets of exact2x2 used by gate_estimator.py, ar 1 / 4; L is ignored -> 4)
Per temperature (configs/full.json r1.temps; gate: 2.3, 2.7) and per observable component f (m2, m4, e, S1, S11, c1, c4, c16):
tau_int with the Sokal automatic window (W >= 5 tau), from the chain-averaged autocovariance of a stationary record.
Reported: tau per (T, f), its max over f for each T, and the global max. Units: emulator steps (= 2 sweeps).
"""
import os, sys, json, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fcore, exact2x2  # noqa: E402
from fmodel import from_p2  # noqa: E402

DEV = os.environ.get('H2H_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
LAGS = (1, 4, 16)          # round 4 (A05): odd lag 1 added to the R1 observables


def tau_int(x, maxlag):
    """x: [N, C] -> Sokal tau_int (chain-averaged autocovariance, window c = 5)."""
    x = x - x.mean(0, keepdims=True)
    v = (x * x).mean()
    if v <= 0:
        return float('nan')
    tau = 0.5
    for W in range(1, maxlag):
        tau += (x[W:] * x[:-W]).mean() / v
        if W >= 5 * tau:
            return float(tau)
    return float(tau)   # window not reached -> lower bound


def series(system, L, temps, C, burn, n):
    net = None
    if system.startswith('gate'):
        net = exact2x2.sticky_net(int(system[-1]), device=DEV)       # trained with gradients (outside no_grad)
    with torch.no_grad():
        return _series(system, L, temps, C, burn, n, net)


def _series(system, L, temps, C, burn, n, net):
    obs = fcore.Obs(LAGS)
    T = np.repeat(temps, C)
    g = fcore.gen('tau', system, L, device=DEV)
    if system == 'micro':
        sm = fcore.p2.Micro(L, T, g)
        x = sm.init(len(T))
        frames = []
        for i in range(burn + n):
            for _ in range(fcore.TAU):
                x = sm.step(x)
            if i >= burn:
                frames.append(fcore.coarse(x).cpu())
    else:
        if net is None:
            net = from_p2(system, torch.load(os.path.join(fcore.P2DIR, f'net_{system}_s1.pt'), map_location=DEV), DEV)
        net.eval()
        Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV)
        l = L // 2
        y = (torch.randint(0, 5, (len(T), l, l), device=DEV, generator=g).float() - 2) / 2
        k = torch.arange(len(T), device=DEV) % 3
        y[k == 0] = 1.
        y[k == 1] = -1.
        ys = y[:, None].repeat(1, net.hist, 1, 1)
        frames = []
        for i in range(burn + n):
            yn = net.step(ys, Tt, g)
            ys = torch.cat([yn[:, None], ys[:, :-1]], 1)
            if i >= burn:
                frames.append(yn.cpu())
    fr = torch.stack(frames)
    f = []
    dmax = max(LAGS)
    for i0 in range(0, fr.shape[0], 500):
        f.append(obs.series(fr[max(0, i0 - dmax):i0 + 500].to(DEV))[dmax if i0 else 0:].cpu())
    f = torch.cat(f).numpy()                             # [n, B, F]
    return f.reshape(n, len(temps), C, -1), obs.fnames


def main():
    out, system, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 20000       # round 4 (A09/P2): long runs; 3000 underestimated tau by ~10 %
    cfg = json.load(open(os.path.join(HERE, 'configs', 'full.json')))
    temps = [2.3, 2.7] if system.startswith('gate') else cfg['train']['r1']['temps']
    if system.startswith('gate'):
        L = 4
    C = 128
    t0 = time.time()
    f, names = series(system, L, temps, C, 1000, n)
    res = dict(system=system, L=L, n=n, chains=C, temps=list(temps), tau={})
    for ti, T in enumerate(temps):
        res['tau'][str(T)] = {nm: tau_int(f[max(LAGS):, ti, :, k], min(n // 3, 2000)) for k, nm in enumerate(names)}
    res['tau_max_per_T'] = {T: max(v.values()) for T, v in res['tau'].items()}
    res['tau_max'] = max(res['tau_max_per_T'].values())
    res['seconds'] = time.time() - t0
    print(json.dumps(res), flush=True)
    with open(out, 'a') as fh:
        fh.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
