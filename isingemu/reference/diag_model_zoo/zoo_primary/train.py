"""Parametrised copy of legacy_core jobs.job_train. Only the hidden width, the number of iterations and the
output file names are parameters; everything else (data generation, temperatures linspace(1.6, 3.6, 21) + TC_NN,
chains cfg['ch']['train'], burn-in, Adam 2e-3, cosine schedule, 3 decorrelation sweeps, held-out NLL scan) is the
legacy_core code line by line, calling the same functions of legacy_core sim.py in the same order."""
import os
import numpy as np
import torch
from .common import S, save_json


def train_param(cfg, out, seed, hidden, iters_nominal, tag):
    """cfg needs root_seed, scale, ch.train. Writes <out>/train_<tag>.pt and .json."""
    root = cfg['root_seed']
    torch.manual_seed(S.stream_seed(root, 'train_init', seed))
    gen = S.make_gen(root, 'train_data', seed)
    net = S.Emu(hidden).to(S.DEV)
    iters = max(int(iters_nominal * cfg.get('scale', 1.0)), 50)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    Tg = np.r_[np.linspace(1.6, 3.6, 21), S.TC_NN]
    T = np.repeat(Tg, cfg['ch'].get('train', 255))
    sm = S.IsingSim(16, T, 0., gen); Tt = torch.as_tensor(T, dtype=torch.float32, device=S.DEV)
    s = sm.init(len(T))
    for _ in range(3000 if cfg.get('scale', 1.0) >= 1 else 200):
        s = sm.step(s)
    curve = []
    for it in range(iters):
        y = S.coarse(s)
        for _ in range(S.TAU):
            s = sm.step(s)
        tgt = (S.coarse(s) * 2 + 2).long()
        loss = torch.nn.functional.cross_entropy(net(y, Tt), tgt)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        for _ in range(3):
            s = sm.step(s)
        if it % 500 == 0 or it == iters - 1:
            curve.append([it, float(loss.detach())])
    net.eval()
    deltas = np.linspace(-.1, .5, 31); gen2 = S.make_gen(root, 'train_heldout', seed)
    B = 2046; sm2 = S.IsingSim(16, np.full(B, S.TC_NN), 0., gen2); s2 = sm2.init(B); acc = np.zeros(len(deltas))
    Tc = torch.full((B,), S.TC_NN, device=S.DEV)
    with torch.no_grad():
        for _ in range(1000 if cfg.get('scale', 1.0) >= 1 else 50):
            s2 = sm2.step(s2)
        reps = 40
        for _ in range(reps):
            y = S.coarse(s2)
            for _ in range(S.TAU):
                s2 = sm2.step(s2)
            tgt = (S.coarse(s2) * 2 + 2).long()
            for i, d in enumerate(deltas):
                acc[i] += float(torch.nn.functional.cross_entropy(net(y, Tc + d), tgt))
            for _ in range(10):
                s2 = sm2.step(s2)
    tmp = str(out / f'train_{tag}.pt.tmp'); torch.save(net.state_dict(), tmp); os.replace(tmp, out / f'train_{tag}.pt')
    save_json(out / f'train_{tag}.json', dict(seed=seed, hidden=hidden, iters=iters, iters_nominal=iters_nominal, curve=curve,
                                             nll_delta=deltas.tolist(), nll=(acc / reps).tolist()))
    return net
