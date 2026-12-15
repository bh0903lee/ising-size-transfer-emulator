"""Training for the factorial: phase 'pre' (NLL on the pilot L16 pool, shared by all arms) and phase 'fine' (arm-specific).

Arms (config 'arms'; after review F05/M8, M1):
  pool  'l16'     NLL minibatches from the pilot L16 pool only (pilot 2 data);
        'matched' NLL minibatches from the pilot pool PLUS the stored coarse frames of the R1 training reference pool
                  (L8 and L16 microscopic trajectories from which R1's reference statistics are computed). An NLL-only arm
                  with this pool has the same trajectory access as an R1 arm (information-matched control).
  r1    false / true: add the R1 gradient.
  rho   R1 strength (only with r1): the R1 gradient is rescaled so that ||scaled g_R|| / ||g_NLL|| = rho (see balance).
Fine phase: Adam (fresh state) lr `lr_fine`, cosine to 0 over `iters_fine`; every iteration one NLL minibatch per pool
component (pilot pool: all chains at one frame; reference pools: all chains at one frame), frame indices from labelled
RandomStates that are the SAME for every arm with the same pool, so 'matched' and 'matched + R1' see identical minibatches.
The NLL loss of a matched minibatch is the site-weighted mean over its components.

Gradient balancing (M1). Raw R1 gradients are 1e4-1e6 x the NLL gradient (verifier V3), so g_NLL + lam g_R is R1-only and
lam is meaningless under Adam. The combined gradient is g = g_NLL + c * g_R with
  balance 'calibrated' (default): c = rho * median_k ||g_NLL,k|| / median_k ||g_R,k|| over `calib_updates` gradient pairs
                                  measured at the START of the fine phase (fixed parameters, separate calibration frames),
                                  then held fixed for the run; rho is a preregistered grid value;
  balance 'per_step'          : c_t = rho * ||g_NLL,t|| / ||g_R,t|| at every R1 iteration (noise is rescaled too);
  balance 'none'              : c = lam (v1 behaviour, kept only for comparison).
Logged at every R1 iteration: ||g_NLL||, ||g_R||, ||c g_R|| / ||g_NLL|| (per-iteration ratio = rho at calibration),
the same ratio for the 50-iteration window SUM and for Adam-like EMAs (beta 0.9), cos(g_NLL, g_R), R_unbiased, R_plugin.
N3: rho is a per-iteration NORM ratio. Near convergence the NLL minibatch gradients are mostly noise that cancels on
averaging while g_R is directionally consistent, so the ratio of MEAN gradients is much larger (round-2 verifier: 1.23 for F3,
1.33 for C4r5 at rho = 0.3); both are logged (info['mean_grad_ratio']).
With every > 1, R1 enters only on iterations it % every == 0 with the same c (c is per R1 iteration, not averaged).
Held-out NLL (independent validation chains): per-temperature means, SE from per-temperature chain variances
(equal temperature weights; F13). The allowed NLL degradation is a preregistered threshold checked in analysis.py.
"""
import time, math
import numpy as np
import torch

import fcore
from fcore import seed_of, from_code
from fmodel import build
from r1 import R1Objective, MemPlan, check_finite


def setup_determinism():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def minibatch(fr, T, t, hist, dev):
    ys = torch.stack([from_code(fr[t - 1 - h], dev) for h in range(hist)], 1)
    tgt = fr[t]
    tgt = torch.from_numpy(np.ascontiguousarray(tgt)) if isinstance(tgt, np.ndarray) else tgt
    return ys, tgt.to(dev).long()


def heldout_nll(net, val, dev, start):
    """Per-chain mean NLL on target frames start, start+3, ...; temperatures taken from the data (not assumed)."""
    vfr, vT = val
    vTd = vT.to(dev)
    net.eval()
    with torch.no_grad():
        acc = []
        for t in range(start, vfr.shape[0], 3):
            ys, tgt = minibatch(vfr, vTd, t, net.hist, dev)
            acc.append(net.nll_per_chain(ys, vTd, tgt))
    pc = torch.stack(acc).mean(0).cpu().numpy()
    Tv = vT.cpu().numpy()
    temps = np.unique(Tv)
    m = np.array([pc[Tv == t].mean() for t in temps])
    v = np.array([pc[Tv == t].var(ddof=1) / (Tv == t).sum() for t in temps])
    iTc = int(np.argmin(np.abs(temps - fcore.TC)))
    out = dict(val_nll=float(m.mean()), val_nll_se=float(np.sqrt(v.sum()) / len(temps)),
               val_nll_Tc=float(m[iTc]), val_nll_Tc_se=float(np.sqrt(v[iTc])), val_nll_per_T=m.tolist(), val_temps=temps.tolist())
    net.train()
    return out


class Pool:
    """One NLL data component: frames [N, B, l, l] (torch int8 or np.memmap int8) and temperatures [B]."""

    def __init__(s, name, frames, T):
        s.name, s.fr, s.T = name, frames, torch.as_tensor(np.asarray(T), dtype=torch.float32)
        s.N, s.B, s.l = frames.shape[0], frames.shape[1], frames.shape[-1]


def nll_loss_backward(net, pools, idx, dev, plan, scale=1.0):
    """Site-weighted mean NLL over the pool components at frame indices idx (one per pool); backward in micro-batches of
    chains so that memory stays under plan.sites. Mathematically equal to one full-batch mean (up to float summation order);
    when everything fits in one micro-batch per pool and there is one pool, the arithmetic is exactly p2's."""
    tot_sites = sum(p.B * p.l * p.l for p in pools)
    val = 0.
    for p, t in zip(pools, idx):
        cb = max(1, plan.sites // (p.l * p.l)) if plan is not None else p.B
        Td = p.T.to(dev)
        if cb >= p.B:
            ys, tgt = minibatch(p.fr, Td, t, net.hist, dev)
            l = net.nll(ys, Td, tgt) * (p.B * p.l * p.l / tot_sites) * scale
            l.backward()
            val += float(l.detach())
        else:
            for c0 in range(0, p.B, cb):
                sl = slice(c0, min(c0 + cb, p.B))
                ys = torch.stack([from_code(p.fr[t - 1 - h][sl], dev) for h in range(net.hist)], 1)
                tg = p.fr[t][sl]
                tg = (torch.from_numpy(np.ascontiguousarray(tg)) if isinstance(tg, np.ndarray) else tg).to(dev).long()
                n = tg.numel()
                l = net.nll(ys, Td[sl], tg) * (n / tot_sites) * scale
                l.backward()
                val += float(l.detach())
    return val


def flat_grad(net):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in net.parameters()])


def set_grad(net, g):
    i = 0
    for p in net.parameters():
        n = p.numel()
        p.grad = g[i:i + n].view_as(p).clone()
        i += n


def orders(pools, iters, order_min, seed, phase):
    """Frame-index sequence per pool. Pilot pool: RandomState(seed) for 'pre' (p2 rule) / seed_of('fine-order', seed) for
    'fine'; reference pools: seed_of(phase, 'order', pool name, seed). Same for every arm that uses the pool."""
    out = []
    for p in pools:
        if p.name == 'pilot':
            rs = np.random.RandomState(seed if phase == 'pre' else seed_of('fine-order', seed) % 2 ** 32)
        else:
            rs = np.random.RandomState(seed_of(phase, 'order', p.name, seed) % 2 ** 32)
        out.append(rs.randint(int(order_min), p.N, size=iters))
    return out


def pretrain(spec, seed, data, val, cfg, dev, log=None):
    """p2.train-equivalent NLL phase on the pilot pool (one pool, full minibatch -> identical arithmetic to p2)."""
    torch.manual_seed(seed)                      # p2 convention: global seed before construction -> deterministic init
    net = build(spec, dev)
    pool = Pool('pilot', data[0], data[1].numpy())
    iters = int(cfg['iters_pre'])
    order = orders([pool], iters, cfg['order_min'], seed, 'pre')[0]
    plan = MemPlan(net, float(cfg.get('nll_mem_gb', 6.0))) if cfg.get('nll_mem_gb') else None
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg['lr_pre']))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time()
    hist = []
    for it in range(iters):
        opt.zero_grad()
        l = nll_loss_backward(net, [pool], [int(order[it])], dev, plan)
        opt.step()
        sch.step()
        if (it + 1) % 500 == 0 or it == iters - 1:
            hist.append(dict(it=it, nll=l, s=time.time() - t0))
            if log is not None:
                print(hist[-1], file=log, flush=True)
    info = dict(train_s=time.time() - t0, log=hist[-5:], nll_updates=iters, nll_pool_sites=pool.B * pool.l ** 2)
    info.update(heldout_nll(net, val, dev, int(cfg['order_min'])))
    return net, info


def calibrate(net, pools, obj, ncal, dev, seed, order_min, plan):
    """Median gradient norms at the current parameters (no update). Calibration NLL frames from their own label."""
    rs = np.random.RandomState(seed_of('calib-order', seed) % 2 ** 32)
    gn, gr, cos = [], [], []
    for k in range(int(ncal)):
        for p in net.parameters():
            p.grad = None
        nll_loss_backward(net, pools, [int(rs.randint(int(order_min), p.N)) for p in pools], dev, plan)
        g1 = flat_grad(net)
        for p in net.parameters():
            p.grad = None
        obj.step(net, 1.0)
        g2 = flat_grad(net)
        gn.append(float(g1.norm()))
        gr.append(float(g2.norm()))
        cos.append(float(torch.nn.functional.cosine_similarity(g1, g2, 0)))
    for p in net.parameters():
        p.grad = None
    return dict(gnll_median=float(np.median(gn)), gR_median=float(np.median(gr)), gnll=gn, gR=gr, cos=cos)


def finetune(net, arm, seed, pools, val, refs, cfg, job, dev, log=None):
    """arm: dict(pool=..., r1=bool, rho=float, balance=str). pools: list of Pool for this arm. Modifies net; returns info."""
    rc = cfg['r1']
    use_r1 = bool(arm.get('r1', False))
    iters = int(cfg['iters_fine'])
    order = orders(pools, iters, cfg['order_min'], seed, 'fine')
    plan = MemPlan(net, float(cfg.get('nll_mem_gb', 6.0))) if cfg.get('nll_mem_gb') else None
    obj = R1Objective(net, refs, rc, job, dev) if use_r1 else None
    every = int(rc.get('every', 1))
    balance = arm.get('balance', rc.get('balance', 'calibrated'))
    rho = float(arm.get('rho', rc.get('rho', 0.3)))
    info = dict(arm=arm, fine_s=0., r1_s=0., nll_updates=iters, r1_updates=0,
                nll_sites_per_update=sum(p.B * p.l ** 2 for p in pools), pools=[p.name for p in pools])
    c_fix = None
    if use_r1:
        obj.burn(net)
        if balance == 'calibrated':
            cal = calibrate(net, pools, obj, int(rc.get('calib_updates', 8)), dev, seed, cfg['order_min'], plan)
            c_fix = rho * cal['gnll_median'] / max(cal['gR_median'], 1e-30)
            info['calibration'] = dict(cal, c=c_fix, rho=rho)
        elif balance == 'none':
            c_fix = float(arm.get('lam', 1.0))
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg['lr_fine']))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time()
    hist = []
    acc = dict(n=0, sN=None, sR=None, eN=None, eR=None, win=[])   # N3: mean-gradient and Adam-like (EMA 0.9) ratios
    for it in range(iters):
        opt.zero_grad()
        l = nll_loss_backward(net, pools, [int(o[it]) for o in order], dev, plan)
        rec = None
        if use_r1 and it % every == 0:
            t1 = time.time()
            gN = flat_grad(net)
            for p in net.parameters():
                p.grad = None
            d = obj.step(net, 1.0)
            gR = flat_grad(net)
            nN, nR = float(gN.norm()), float(gR.norm())
            c = c_fix if c_fix is not None else rho * nN / max(nR, 1e-30)
            g = gN + c * gR
            check_finite(g, 'combined gradient')
            set_grad(net, g)
            info['r1_s'] += time.time() - t1
            info['r1_updates'] += 1
            cg = c * gR
            for k_, v_ in (('sN', gN), ('sR', cg)):
                acc[k_] = v_.clone() if acc[k_] is None else acc[k_] + v_
            acc['eN'] = gN.clone() if acc['eN'] is None else 0.9 * acc['eN'] + 0.1 * gN
            acc['eR'] = cg.clone() if acc['eR'] is None else 0.9 * acc['eR'] + 0.1 * cg
            acc['n'] += 1
            acc['win'].append((gN, cg))
            if len(acc['win']) > 50:
                acc['win'].pop(0)
            wN = sum(x for x, _ in acc['win'])
            wR = sum(y for _, y in acc['win'])
            rec = dict(it=it, nll=l, gnll=nN, gR=nR, c=c, ratio=c * nR / max(nN, 1e-30),
                       ratio_mean50=float(wR.norm() / max(float(wN.norm()), 1e-30)),
                       ratio_ema=float(acc['eR'].norm() / max(float(acc['eN'].norm()), 1e-30)),
                       cos=float(torch.nn.functional.cosine_similarity(gN, gR, 0)), R_unbiased=d['R_unbiased'],
                       R_plugin=d['R_plugin'], **{k: v for k, v in d.items() if k.startswith('R_') and k[-1].isdigit()})
        opt.step()
        sch.step()
        if rec is None and ((it + 1) % 200 == 0 or it == iters - 1):
            rec = dict(it=it, nll=l)
        if rec is not None:
            rec['s'] = time.time() - t0
            hist.append(rec)
            if log is not None and (it % 50 == 0 or it == iters - 1):
                print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}, file=log, flush=True)
    info['fine_s'] = time.time() - t0
    info['log'] = hist
    if acc['n']:
        info['mean_grad_ratio'] = float(acc['sR'].norm() / max(float(acc['sN'].norm()), 1e-30))   # ||sum c g_R|| / ||sum g_NLL||
        info['ema_grad_ratio_final'] = float(acc['eR'].norm() / max(float(acc['eN'].norm()), 1e-30))
    info.update(heldout_nll(net, val, dev, int(cfg['order_min'])))
    return info


def validate(net, struct, seed, vrefs, rc, vcfg, dev, role='val'):
    """L24 validation (selection statistic, F05-A / F08): R_unbiased (with SE) of the trained emulator against the VALIDATION
    reference pool, rollouts labelled ('val', struct, seed, L) so every arm of one structure x seed uses the same random
    stream. Never touches L >= 32 data. Also reports in-sample R at the training sizes for diagnostics."""
    out = {}
    net.eval()
    vr = dict(rc, chains=int(vcfg['chains']), burn={str(L): int(vcfg['burn'][str(L)]) for L in vcfg['sizes']})
    obj = R1Objective(net, vrefs, vr, f'val|{struct}|s{seed}', dev, role=role, sizes=vcfg['sizes'])
    for L in obj.sizes:          # label the persistent chains by structure x seed only (common across arms)
        obj.g[L] = fcore.gen('val', struct, seed, L, device=dev) if role == 'val' else fcore.gen(role, struct, seed, L, device=dev)
    t0 = time.time()
    out['val'] = obj.measure(net, int(vcfg['windows']), int(vcfg.get('batches', 5)))
    out['val_s'] = time.time() - t0
    net.train()
    return out
