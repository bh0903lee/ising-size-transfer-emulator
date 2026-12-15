"""Training of the G family (Gao rules) and the D family (Tan rules); PLAN.md s4. Contract TRAIN chains only.

G (Gao): Adam(lr) over the pair pool in batches of `batch` pairs; loss = mean over the batch's target sites of w * CE
  (WBCE: w = data.wbce_table weight of the site's 3 x 3 input context; plain CE: w = 1). Epoch = one pass over the pool;
  epoch training loss = site mean of the batch losses of that epoch (running, as reported by Keras-style trainers).
  ReduceLROnPlateau on the epoch training loss (factor, patience, threshold 1e-4 relative, min_lr), early stopping after
  `early_patience` epochs without a decrease of the epoch training loss, at most max_epochs; the parameters of the epoch
  with the LOWEST training loss are kept (Gao s3). Nothing here reads a validation chain.
D (Tan): Adam(lr) on the DSM loss (models.DiffusionKernel.dsm; s ~ U[s_eps, 1], eta ~ N(0,1) from a torch.Generator
  seeded from the model seed), batches of `batch` pairs from the pool, every pair used with both signs (data.flip_augment),
  EMA of the weights (decay `ema`), `iters` iterations; the stored model holds the EMA weights (sampling uses them, Tan
  S3C). Resumable: a checkpoint (weights, EMA, Adam state, iteration, generator state) every ckpt_every iterations; a
  resumed run continues the identical batch / noise sequence (tests: bitwise on CPU).
Determinism: cudnn.deterministic = True, benchmark = False during training (the U-Net upsamples by repeat, whose
backward is a plain reduction). Non-finite losses raise (GPU fault policy).
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .models import Sigma
from . import frozen  # noqa: F401
from h2hlib.sim import seed_of  # noqa: E402


def _det():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def pool_to(pool, device, wtab=None):
    """Pool tensors on the device; with a WBCE table also the per-site weight maps (float32)."""
    out = []
    W = None if wtab is None else torch.as_tensor(wtab, dtype=torch.float32)
    for d in pool:
        e = dict(d, prev=d['prev'].to(device), tgt=d['tgt'].to(device), T=d['T'].to(device))
        if W is not None:
            e['w'] = torch.cat([W[D.context_codes(d['prev'][i:i + 65536])] for i in range(0, d['n'], 65536)]).to(device)
        out.append(e)
    return out


def train_gao(m, pool, tc, seed, device, wtab=None, log=print, sync_every=200, keep=None):
    """Returns (record dict). m is left holding the best-training-loss parameters. keep (dict, tests): receives the final
    optimizer state ('opt'). Not resumable: an interrupted G job restarts from iteration 0 (torch.manual_seed in pw.py);
    the batch order is a function of (seed, epoch) only (numpy RandomState, no state to restore)."""
    _det(); P = pool_to(pool, device, wtab); m.to(device).train()
    opt = torch.optim.Adam(m.parameters(), lr=tc['lr'])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=tc['plateau_factor'], patience=tc['plateau_patience'], threshold=1e-4, min_lr=tc['min_lr'])
    best, best_ep, best_state, bad, hist = math.inf, -1, None, 0, []; t0 = time.time(); nstep = 0
    for ep in range(tc['max_epochs']):
        tot = torch.zeros((), dtype=torch.float64, device=device); n = 0
        for e, idx in D.batches(pool, tc['batch'], seed, ep):
            d = P[e]; ix = idx.to(device)
            y = (d['prev'][ix].float() - 2) / 2; tg = d['tgt'][ix].long(); T = d['T'][ix]
            ce = F.cross_entropy(m(y[:, None], T), tg, reduction='none')
            if wtab is not None:
                ce = ce * d['w'][ix]
            loss = ce.mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); nstep += 1
            tot += loss.detach().double() * ce.numel(); n += ce.numel()
        L = float(tot / n)
        if not math.isfinite(L):
            raise RuntimeError(f'non-finite training loss at epoch {ep} (GPU fault policy: failure)')
        lr = opt.param_groups[0]['lr']; hist.append(dict(epoch=ep, loss=L, lr=lr))
        if L < best:
            best, best_ep, bad = L, ep, 0; best_state = copy.deepcopy(m.state_dict())
        else:
            bad += 1
        sch.step(L)
        log(f'epoch {ep} loss {L:.6f} lr {lr:.2e} best {best:.6f} (epoch {best_ep}) {time.time() - t0:.0f} s')
        if bad >= tc['early_patience']:
            break
    if keep is not None:
        keep['opt'] = copy.deepcopy(opt.state_dict())
    m.load_state_dict(best_state); m.eval()
    stop = 'early_stopping' if bad >= tc['early_patience'] else 'max_epochs'
    return dict(train_loss_best=best, best_epoch=best_ep, epochs_run=len(hist), stop=stop, history=hist, steps=nstep, train_s=time.time() - t0)


def batch_stream(pool, batch, seed, it0):
    """(iteration, entry, idx) from iteration it0 on, epoch by epoch (identical sequence for any it0)."""
    nb = len(D.batches(pool, batch, seed, 0)); ep, j = divmod(it0, nb); it = it0
    while True:
        bs = D.batches(pool, batch, seed, ep)
        for e, idx in bs[j:]:
            yield it, e, idx; it += 1
        ep += 1; j = 0


def diff_inputs(m, y, tg, T, flip=True):
    """(psi, phi, tf) of a batch: psi = (y_{t+1} - y_t) / A_res, phi = y_t / A_cond, with the sign-flipped copies."""
    yn = (tg.float() - 2) / 2
    if flip:
        y, yn, T = D.flip_augment(y, yn, T)
    phi, tf = m.cond(y[:, None], T)
    return ((yn - y) / m.A_res)[:, None], phi, tf


def train_diff(m, pool, tc, seed, device, ckpt=None, log=print, stop_at=None, guard=None, keep=None):
    """DSM training; returns a record. stop_at: stop after this iteration (tests / resumption checks; the record then
    has finished False). guard(): called before every checkpoint write (claim check)."""
    _det(); P = pool_to(pool, device); m.to(device).train(); net = m.net
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=tc['lr'])
    gen = torch.Generator(device=device); gen.manual_seed(seed_of('pw_dsm', seed)); it0 = 0; losses = []; t_prev = 0.
    if ckpt is not None and ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)                 # tensors -> device; the generator state is moved back below
        net.load_state_dict(ck['net']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt']); gen.set_state(ck['gen'].cpu().contiguous())   # Generator state = CPU ByteTensor on every device (Audit N18-01)
        it0 = ck['it']; losses = ck['losses']; t_prev = ck['train_s']; log(f'resumed DSM training at iteration {it0}')
    n_it = tc['iters'] if stop_at is None else min(tc['iters'], stop_at); t0 = time.time(); acc = torch.zeros((), dtype=torch.float64, device=device); na = 0
    for it, e, idx in batch_stream(pool, tc['batch'], seed, it0):
        if it >= n_it:
            break
        d = P[e]; ix = idx.to(device)
        psi, phi, tf = diff_inputs(m, (d['prev'][ix].float() - 2) / 2, d['tgt'][ix], d['T'][ix], tc.get('flip', True))
        loss = m.dsm(psi, phi, tf, gen).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(tc['ema']).add_(pn.detach(), alpha=1 - tc['ema'])
            for be, bn in zip(ema.buffers(), net.buffers()):
                be.copy_(bn)
        acc += loss.detach().double(); na += 1
        if (it + 1) % tc['log_every'] == 0 or it + 1 == n_it:
            Lm = float(acc / na); acc.zero_(); na = 0; losses.append([it + 1, Lm])
            if not math.isfinite(Lm):
                raise RuntimeError(f'non-finite DSM loss before iteration {it + 1} (GPU fault policy: failure)')
            log(f'iter {it + 1}/{tc["iters"]} DSM {Lm:.5f} {(it + 1 - it0) / (time.time() - t0):.2f} it/s')
        if ckpt is not None and ((it + 1) % tc['ckpt_every'] == 0 or it + 1 == n_it) and it + 1 < tc['iters']:
            if guard:
                guard()
            from lklib import aio
            aio.save_torch(ckpt, dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), it=it + 1, losses=losses,
                                      train_s=t_prev + time.time() - t0))
    done = n_it >= tc['iters']
    if keep is not None:                                   # tests: final raw weights, Adam state, EMA and generator state
        keep.update(net=copy.deepcopy(net.state_dict()), opt=copy.deepcopy(opt.state_dict()), ema=copy.deepcopy(ema.state_dict()), gen=gen.get_state().clone())
    m.net.load_state_dict(ema.state_dict()); m.eval()
    return dict(iters=tc['iters'], iters_run=n_it, finished=bool(done), dsm_history=losses, train_s=t_prev + time.time() - t0,
                it_per_s=(n_it - it0) / max(time.time() - t0, 1e-9))


@torch.no_grad()
def val_dsm(m, vpool, device, seed=20261205, batch=256):
    """DSM loss of the (EMA) model on the validation pool with FIXED s and eta (cpu generator, seed): per entry and the
    pool-weighted mean (weights w_e of the pool). Reported, never used for selection. Sign-flip copies not added."""
    g = torch.Generator().manual_seed(seed); per = []
    for d in vpool:
        tot = 0.; n = 0
        for i in range(0, d['n'], batch):
            y = (d['prev'][i:i + batch].float() - 2) / 2; yn = (d['tgt'][i:i + batch].float() - 2) / 2; T = d['T'][i:i + batch]
            B = y.shape[0]; su = m.s_eps + (1 - m.s_eps) * torch.rand(B, generator=g, dtype=torch.float64)
            sg = Sigma(su, m.sigma).float(); eta = torch.randn((B, 1) + y.shape[1:], generator=g)
            psi = ((yn - y) / m.A_res)[:, None]; phi, tf = m.cond(y[:, None].to(device), T.to(device))
            o = m.net((psi + sg[:, None, None, None] * eta).to(device), phi, tf, sg.to(device))
            tot += float(((o + eta.to(device)) ** 2).mean((1, 2, 3)).double().sum()); n += B
        per.append(tot / n)
    w = np.array([d['weight'] for d in vpool])
    return float((w * np.array(per)).sum() / w.sum()), per
