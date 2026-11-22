"""Parametrised copy of legacy_core jobs.job_train for the held-out zoo (copy of zoo_primary/train.py plus four options).
Legend: main = the calibration study using lib/legacy_core (its jobs.job_train).

Parameters (the primary zoo / main values are the defaults; at the defaults every call below is the call of main's job_train, in the
same order, so the result is the primary zoo/main training):
  hidden          width of the hidden layers                                  (64 in main)
  iters_nominal   optimiser steps before cfg['scale']                          (main train_iters = 8000)
  chains          training chains per temperature                              (cfg['ch']['train'] = 255)
  temps           training temperature preset:
                    'main'        linspace(1.6, 3.6, 21) + TC_NN               (main / the primary zoo)
                    'narrow'      linspace(2.0, 2.6, 13) + TC_NN
                    'wide_noTc'   linspace(1.6, 3.6, 21) only
  L_src           side of the microscopic source lattice of the training data  (16 in main); coarse side L_src/2
  n_hidden_1x1    number of hidden 1x1 conv layers                             (1 in main, i.e. sim.Emu itself)
                  0: conv3x3 -> SiLU -> conv1x1(5);  2: conv3x3 -> SiLU -> [conv1x1 -> SiLU] x 2 -> conv1x1(5)
                  All depths keep the 3x3 receptive field, so the exact lookup table sim.Table is unchanged in form.
Unchanged for every option: seeds/streams (train_init, train_data, train_heldout), Adam 2e-3, cosine schedule, burn-in
3000 sweeps (200 when scale < 1), TAU-sweep targets, 3 decorrelation sweeps, the held-out NLL scan at L = 16, TC_NN
(input temperatures are always encoded relative to the exact NN Tc, as sim.Emu.raw does)."""
import os
import numpy as np
import torch
from torch import nn
from .common import S, save_json

TEMP_PRESETS = ('main', 'narrow', 'wide_noTc')
DEFAULTS = dict(chains=None, temps='main', L_src=16, n_hidden_1x1=1)


def train_temps(preset='main'):
    """Training temperature grid of a preset (see module doc)."""
    if preset == 'main':
        return np.r_[np.linspace(1.6, 3.6, 21), S.TC_NN]
    if preset == 'narrow':
        return np.r_[np.linspace(2.0, 2.6, 13), S.TC_NN]
    if preset == 'wide_noTc':
        return np.linspace(1.6, 3.6, 21)
    raise ValueError(f'unknown temperature preset {preset!r}')


class EmuDepth(S.Emu):
    """sim.Emu with a different number of hidden 1x1 layers (same input encoding, same exact Z2 symmetrisation)."""

    def __init__(self, hidden=64, n_hidden_1x1=1):
        nn.Module.__init__(self)
        layers = [nn.Conv2d(2, hidden, 3, padding=1, padding_mode='circular'), nn.SiLU()]
        for _ in range(int(n_hidden_1x1)):
            layers += [nn.Conv2d(hidden, hidden, 1), nn.SiLU()]
        layers += [nn.Conv2d(hidden, 5, 1)]
        self.net = nn.Sequential(*layers)
        self.n_hidden_1x1 = int(n_hidden_1x1)


def make_emu(hidden=64, n_hidden_1x1=1):
    """The main architecture sim.Emu itself at depth 1 (so that defaults are bit-identical), EmuDepth otherwise."""
    if int(n_hidden_1x1) == 1:
        return S.Emu(hidden)
    if int(n_hidden_1x1) < 0:
        raise ValueError('n_hidden_1x1 must be >= 0')
    return EmuDepth(hidden, n_hidden_1x1)


def check_options(L_src, temps, n_hidden_1x1, chains):
    if int(L_src) % 2 or int(L_src) < 4:
        raise ValueError('L_src must be even and >= 4')
    train_temps(temps)
    if int(n_hidden_1x1) < 0:
        raise ValueError('n_hidden_1x1 must be >= 0')
    if chains is not None and int(chains) < 1:
        raise ValueError('chains must be >= 1')


def train_param(cfg, out, seed, hidden, iters_nominal, tag, chains=None, temps='main', L_src=16, n_hidden_1x1=1):
    """cfg needs root_seed, scale, ch.train. Writes <out>/train_<tag>.pt and .json."""
    check_options(L_src, temps, n_hidden_1x1, chains)
    root = cfg['root_seed']
    torch.manual_seed(S.stream_seed(root, 'train_init', seed))
    gen = S.make_gen(root, 'train_data', seed)
    net = make_emu(hidden, n_hidden_1x1).to(S.DEV)
    iters = max(int(iters_nominal * cfg.get('scale', 1.0)), 50)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    Tg = train_temps(temps)
    n_ch = cfg['ch'].get('train', 255) if chains is None else int(chains)
    T = np.repeat(Tg, n_ch)
    sm = S.IsingSim(int(L_src), T, 0., gen); Tt = torch.as_tensor(T, dtype=torch.float32, device=S.DEV)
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
                                             nll_delta=deltas.tolist(), nll=(acc / reps).tolist(),
                                             options=dict(chains_per_T=n_ch, temps=temps, T_train=Tg.tolist(), L_src=int(L_src),
                                                          n_hidden_1x1=int(n_hidden_1x1), n_train_chains=int(len(T)))))
    return net
