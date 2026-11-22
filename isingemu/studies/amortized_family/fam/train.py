"""End-to-end training of FamilyModel across training systems.

Per iteration (all randomness from numpy RandomState(seed); torch.manual_seed(seed) for the initialisation):
  1. choose `systems_per_iter` training systems without replacement;
  2. for each: one target frame index t (shared by its chains, as in the output-structure pilot) and `chains_per_iter` chains of its
     'fit' block -> (y_{t-1}, y_t, T);
  3. z per system: oracle code (oracle modes) or the encoder on a fresh random context set drawn WITHOUT replacement
     from one randomly chosen context realisation of that system (independent chains from 'fit'); its size is uniform
     in [ctx_min, ctx_max] so the encoder sees varied budgets; context_view() applies the mode's information view;
  4. loss = mean per-site staged NLL over all samples; Adam + cosine schedule + gradient clipping.
Only systems with split == 'train' are accepted (assert), so holdout data cannot enter training by construction.

Data dict of one system (written by run.py stage_data):
  dict(split, code, Tref, ctx_reps=[[block, ...] per realisation], fit=block, fitval=block)  (fit/fitval: train only)
"""
import time

import numpy as np
import torch

from .model import FamilyModel, context_view, oracle_code
from .sim import ising_code_to_value
from .util import DEV, stream_seed


def pool_size(blocks):
    """Number of distinct (frame t, t+1) pairs available in a context realisation."""
    return sum((b['frames'].shape[0] - 1) * b['frames'].shape[1] for b in blocks)


def sample_context(blocks, n, rs, mode, Tref):
    """n distinct frame pairs (without replacement) from one context realisation (list of coarse blocks, any sizes),
    passed through context_view(mode). Returns encoder groups [(pairs', feat)]."""
    sizes = [(b['frames'].shape[0] - 1) * b['frames'].shape[1] for b in blocks]
    tot = sum(sizes)
    if n > tot:
        raise ValueError(f'context size {n} exceeds the realisation pool {tot}')
    pick = np.sort(rs.choice(tot, n, replace=False))
    groups, start = [], 0
    for b, sz in zip(blocks, sizes):
        sel = pick[(pick >= start) & (pick < start + sz)] - start
        start += sz
        if len(sel) == 0:
            continue
        nch = b['frames'].shape[1]
        t_, ch_ = torch.as_tensor(sel // nch), torch.as_tensor(sel % nch)
        pairs = ising_code_to_value(torch.stack([b['frames'][t_, ch_], b['frames'][t_ + 1, ch_]], 1).to(DEV))
        groups.append(context_view(mode, pairs, b['T'][ch_].to(DEV), float(Tref)))
    return groups


def eval_context(sysd, n, mode, label):
    """Deterministic evaluation context: realisation label[-1] of the system, element choice seeded by the full label
    (e.g. (target, seed, rep)), so different seeds / realisations use different, reproducible elements."""
    rep = label[-1]
    rs = np.random.RandomState(stream_seed('ctx_eval', *label) % 2 ** 32)
    return sample_context(sysd['ctx_reps'][rep], n, rs, mode, sysd['Tref'])


def system_z(model, sysd, rs=None, n_ctx=None, label=None):
    """z of one system. Training: rs given (random realisation and elements). Evaluation: label = (..., rep)."""
    if model.is_oracle:
        return model.system_code(oracle_code=oracle_code(model.mode, sysd['code'], sysd['Tref']).to(DEV))
    if rs is not None:
        blocks = sysd['ctx_reps'][rs.randint(len(sysd['ctx_reps']))]
        return model.system_code(context=sample_context(blocks, n_ctx, rs, model.mode, sysd['Tref']))
    return model.system_code(context=eval_context(sysd, n_ctx, model.mode, label))


def check_cfg(cfg, sets):
    lo, hi, ev = cfg.get('ctx_min', 32), cfg.get('ctx_max', 256), cfg.get('ctx_eval', 128)
    if not lo <= ev <= hi:
        raise ValueError(f'ctx_eval {ev} must lie inside the training range [{lo}, {hi}]')
    for n, d in sets.items():
        for blocks in d['ctx_reps']:
            if pool_size(blocks) < hi:
                raise ValueError(f'{n}: context realisation pool {pool_size(blocks)} < ctx_max {hi}')


def build_model(cfg):
    return FamilyModel(cfg['mode'], z_dim=cfg.get('z_dim', 4), hidden=cfg.get('hidden', 64), rf=cfg.get('rf', 5),
                       ar=cfg.get('ar', 4), enc_width=cfg.get('enc_width', 32)).to(DEV)


def train(train_sets, cfg, seed, log=print):
    """train_sets: dict name -> system data dict (see module docstring). Returns (model, info)."""
    for name, d in train_sets.items():
        assert d['split'] == 'train', f'non-training system {name} passed to train()'
    check_cfg(cfg, train_sets)
    torch.manual_seed(seed)
    model = build_model(cfg)
    names = sorted(train_sets)
    fit = {n: (train_sets[n]['fit']['frames'].to(DEV), train_sets[n]['fit']['T'].to(DEV)) for n in names}
    iters = cfg['iters']
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get('lr', 2e-3))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    rs = np.random.RandomState(seed)
    S = min(cfg['systems_per_iter'], len(names))
    t0, hist = time.time(), []
    model.train()
    for it in range(iters):
        chosen = rs.choice(len(names), S, replace=False)
        ys, tgt, cs = [], [], []
        for k in chosen:
            n = names[k]
            fr, T = fit[n]
            t = rs.randint(1, fr.shape[0])
            ch = torch.as_tensor(rs.choice(fr.shape[1], min(cfg['chains_per_iter'], fr.shape[1]), replace=False), device=DEV)
            ys.append(ising_code_to_value(fr[t - 1, ch])[:, None])
            tgt.append(fr[t, ch].long())
            n_ctx = int(rs.randint(cfg.get('ctx_min', 32), cfg.get('ctx_max', 256) + 1))
            z = system_z(model, train_sets[n], rs=rs, n_ctx=n_ctx)
            cs.append(model.cond(T[ch], z))
        # one batched forward over all chosen systems (per-sample conditioning); equal chains per system, so the
        # mean over samples equals the mean over systems of per-system means
        loss = model.emu.nll_sites(torch.cat(ys), torch.cat(cs), torch.cat(tgt)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('clip', 1.0))
        opt.step()
        sch.step()
        if it % max(1, iters // 20) == 0 or it == iters - 1:
            hist.append((it, loss.item()))
            log(f'it {it} loss {loss.item():.5f} {time.time() - t0:.1f}s')
    model.eval()
    blocks = sorted(tuple(train_sets[n][k]['id']) for n in names for k in ('fit', 'fitval')) + \
        sorted(tuple(b['id']) for n in names for r in train_sets[n]['ctx_reps'] for b in r)
    info = dict(train_seconds=time.time() - t0, loss_history=hist, train_systems=names, seed=seed, mode=cfg['mode'],
                n_params=sum(p.numel() for p in model.parameters()), training_blocks=[list(b) for b in blocks])
    info['val'] = validate(model, train_sets, cfg)
    return model, info


@torch.no_grad()
def validate(model, sets, cfg, role='fitval', max_t=64):
    """Mean per-site NLL on independent chains (role block) with a fixed context (realisation 0). Per system dict."""
    out = {}
    for n in sorted(sets):
        d = sets[n]
        if role not in d:
            continue
        fr, T = d[role]['frames'].to(DEV), d[role]['T'].to(DEV)
        z = system_z(model, d, n_ctx=cfg.get('ctx_eval', 128), label=('val', n, 0))
        c = model.cond(T, z)
        v = []
        for t in range(1, min(fr.shape[0], max_t)):
            v.append(model.emu.nll_sites(ising_code_to_value(fr[t - 1])[:, None], c, fr[t].long()))
        pc = torch.stack(v).mean(0)
        out[n] = dict(nll=float(pc.mean()), nll_se=float(pc.std() / pc.numel() ** .5))
    return out
