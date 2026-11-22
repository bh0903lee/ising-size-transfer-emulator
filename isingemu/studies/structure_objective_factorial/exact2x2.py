"""Exact 2x2-coarse-lattice system (L = 4, 625 states) for estimator tests and the r1 gate.

The exact kernel P_T(b|a) of an FEmu with hist = 1 is built from fmodel.logp (teacher forcing; the staged joint is checked to
be normalised in tests/structure_objective_factorial/test_model.py), the stationary law by
pi = 1^T (I - P + J)^{-1}, stationary moments of the r1 observable vector (lag products pi^T diag(m) P^d m), and the exact parameter gradient of any function of P via dfun/dP on a
leaf copy and a row-chunked chain rule (bounded memory).
"""
import itertools, math
import numpy as np
import torch

import fcore
from fmodel import FEmu


def all_states(device, dtype=torch.float32):
    s = torch.tensor(list(itertools.product(range(5), repeat=4)), dtype=dtype, device=device).view(-1, 2, 2)
    return (s - 2) / 2


def exact_kernel(net, T, states, rows=None):
    n = len(states)
    a = states if rows is None else states[rows]
    ys = a[:, None].repeat_interleave(n, 0)
    y = states.repeat(len(a), 1, 1)
    lp = net.logp(ys, torch.full((len(a) * n,), T, device=states.device, dtype=states.dtype), y).view(len(a), n)
    return torch.exp(lp)


def full_kernel(net, T, states, chunk=125):
    with torch.no_grad():
        return torch.cat([exact_kernel(net, T, states, torch.arange(i, min(i + chunk, len(states)), device=states.device))
                          for i in range(0, len(states), chunk)]).double()


def stationary(P):
    n = P.shape[0]
    A = torch.eye(n, device=P.device, dtype=P.dtype) - P + 1.0
    return torch.linalg.solve(A.T, torch.ones(n, device=P.device, dtype=P.dtype))


def exact_grad(net, T, states, fun, chunk=125):
    """Value and flat parameter gradient of fun(P) with P the exact double kernel."""
    P0 = full_kernel(net, T, states, chunk)
    P = P0.clone().requires_grad_(True)
    val = fun(P)
    gP, = torch.autograd.grad(val, P)
    params = list(net.parameters())
    acc = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    n = len(states)
    for r0 in range(0, n, chunk):
        rows = torch.arange(r0, min(r0 + chunk, n), device=states.device)
        gs = torch.autograd.grad((exact_kernel(net, T, states, rows).double() * gP[rows]).sum(), params)
        acc = [x + y.double() for x, y in zip(acc, gs)]
    return float(val.detach()), torch.cat([x.reshape(-1) for x in acc]), P0


def moments(P, states, obs):
    """Exact stationary expectation of obs.fnames (m2, m4, e, S1, S11, c{d}) for kernel P (double)."""
    pi = stationary(P)
    m, fr = fcore.Obs.frame(states.double())
    row = [(pi * fr[:, j]).sum() for j in range(5)]
    for d in obs.lags:
        row.append((pi * m * (torch.linalg.matrix_power(P, d) @ m)).sum())
    return torch.stack(row)


def sticky_net(ar, seed=5, keep=0.9, steps=400, device='cuda', hidden=8):
    """Slowly mixing FEmu on 2x2 (|lambda_2| ~ 0.95-0.97): fitted to copy the previous site value w.p. `keep`, else a
    temperature-dependent draw biased towards the sign of the frame magnetisation (so stationary statistics depend on T)."""
    torch.backends.cudnn.deterministic = True          # identical net in every run
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    net = FEmu(hist=1, rf=3, ar=ar, hidden=hidden).to(device)
    g = torch.Generator(device=device).manual_seed(seed + 1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        ys = (torch.randint(0, 5, (512, 1, 2, 2), generator=g, device=device).float() - 2) / 2
        T = 2.0 + torch.rand(512, generator=g, device=device)
        kp = torch.rand(512, 2, 2, generator=g, device=device) < keep
        mag = torch.sign(ys[:, 0].mean((1, 2), keepdim=True) + 1e-3)
        biased = torch.where(torch.rand(512, 2, 2, generator=g, device=device) < (2.6 - T)[:, None, None].clamp(0, 1),
                             (mag * 2 + 2).long().expand(-1, 2, 2), torch.randint(0, 5, (512, 2, 2), generator=g, device=device))
        tgt = torch.where(kp, (ys[:, 0] * 2 + 2).round().long(), biased)
        loss = net.nll(ys, T, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p in net.parameters():
        p.grad = None
    return net


def lambda2(net, T, states):
    P = full_kernel(net, T, states)
    return float(torch.linalg.eigvals(P).abs().sort(descending=True).values[1])
