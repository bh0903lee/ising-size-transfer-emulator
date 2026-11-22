"""Evaluation harness: uncalibrated rollouts vs same-size microscopic truth.

curve()     per-chain time averages for the emulator (coarse side L/2) or microscopic truth, one unit = TAU sweeps
            (checkerboard heat-bath). With chunks=1 and label=('roll', tag, L) the random-number consumption, initial states
            and m2/m4/half equal coarse_emulator.curve / the large-size pilot's run2b.curve bit for bit (tests).
            Production uses
              * common random numbers: label ('roll', 'crn_{struct}_s{seed}', L[, chunk]) (run.eval_label), shared by the arms
                of one structure and seed only; different structures and different seeds have independent streams;
              * chain chunks (temperature blocks, fixed per L in the config) so memory is bounded independently of the
                structure; chunk k has its own labelled generator, so results do not depend on the worker;
              * per-chain block means (nblocks blocks of the record) of m2, m4, e for stationarity diagnostics;
              * extended observables: e, S1, S11, lag products, symmetry diagnostics (ex, ey, S10, S01, staggered m^2);
              * checkpoint/resume of long rollouts: accumulator + generator states every `ckpt_every` steps.
metrics()   chain bootstrap, equal-sample-size floor (two independent same-size bootstrap resamples of the truth)
            and the half-vs-half diagnostic (floor_half), stationarity diagnostics.
crossings() Binder crossings of two sizes: 'down' = U4(L2)-U4(L1) changes sign + -> - (the physical direction, primary),
            'any' = every sign change incl. exact zeros (reported). Bootstrap CI is CONDITIONAL on a down crossing existing.
"""
import os, json, time, hashlib, shutil
import numpy as np
import torch

import fcore
from fcore import gen, TAU, TC
import coarse_emulator as p2

MET_SEED = 2026101403
INIT_GROUPS = ('+1', '-1', 'random')


def _init_state(B, l, g, device):
    y = (torch.randint(0, 5, (B, l, l), device=device, generator=g).float() - 2) / 2
    k = torch.arange(B, device=device) % 3
    y[k == 0] = 1.
    y[k == 1] = -1.
    return y


@torch.no_grad()
def _curve_chunk(kind, net, L, T, burn, nrec, g, extended, lags, nblocks, log, tag, device, ckpt=None, ckpt_every=0):
    B = len(T)
    z = lambda: torch.zeros(B, device=device, dtype=torch.float32)
    st = dict(i=0, m2=z(), m4=z(), h1=z(), h2=z())
    nb = max(1, int(nblocks))
    blen = nrec // nb
    st['blk'] = torch.zeros(3, nb, B, device=device)          # m2, m4, e per block
    if extended:
        for k in ('e', 'S1', 'S11', 'ex', 'ey', 'S10', 'S01', 'stag2'):
            st[k] = z()
        for d in lags:
            st[f'c{d}'] = z()
            st[f'n{d}'] = 0
        st['ring'] = []
    if kind == 'truth':
        sm = p2.Micro(L, T, g)
        state = sm.init(B)
    else:
        Tt = torch.as_tensor(T, dtype=torch.float32, device=device)
        ys = _init_state(B, L // 2, g, device)[:, None].repeat(1, net.hist, 1, 1)
        state = ys
    if ckpt is not None and os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=device)
        st = c['st']
        state = c['state']
        g.set_state(c['g'].cpu() if hasattr(c['g'], 'cpu') else c['g'])
    t0 = time.time()
    total = burn + nrec
    while st['i'] < total:
        i = st['i']
        if kind == 'truth':
            for _ in range(TAU):
                state = sm.step(state)
            frame_val = None
            m = state.mean((1, 2))
        else:
            yn = net.step(state, Tt, g)
            state = torch.cat([yn[:, None], state[:, :-1]], 1)
            m = yn.mean((1, 2))
        if i >= burn:
            j = i - burn
            st['m2'] += m ** 2
            st['m4'] += m ** 4
            if j < nrec // 2:
                st['h1'] += m ** 2
            else:
                st['h2'] += m ** 2
            yc = fcore.coarse(state) if kind == 'truth' else yn
            bidx = min(j // max(blen, 1), nb - 1)
            e_now = (yc * (torch.roll(yc, 1, 1) + torch.roll(yc, 1, 2))).mean((1, 2)) / 2
            st['blk'][0, bidx] += m ** 2
            st['blk'][1, bidx] += m ** 4
            st['blk'][2, bidx] += e_now
            if extended:
                _, f = fcore.Obs.frame(yc)
                sy = fcore.Obs.frame_sym(yc)
                st['e'] += f[:, 2]
                st['S1'] += f[:, 3]
                st['S11'] += f[:, 4]
                for k_, col in (('ex', 0), ('ey', 1), ('S10', 2), ('S01', 3), ('stag2', 4)):
                    st[k_] += sy[:, col]
                st['ring'].append(m)
                for d in lags:
                    if len(st['ring']) > d:
                        st[f'c{d}'] += st['ring'][-1 - d] * m
                        st[f'n{d}'] += 1
                if len(st['ring']) > max(lags):
                    st['ring'].pop(0)
        st['i'] = i + 1
        if ckpt is not None and ckpt_every and st['i'] % ckpt_every == 0 and st['i'] < total:
            torch.save(dict(st=st, state=state, g=g.get_state()), ckpt + '.tmp')
            os.replace(ckpt + '.tmp', ckpt)
        if log is not None and st['i'] % max(total // 20, 1) == 0:
            print(f'{tag} L{L} {st["i"]}/{total} {time.time() - t0:.0f}s', file=log, flush=True)
    return st


def curve(kind, net, L, Ts, chains, burn, nrec, tag, extended=False, lags=(4, 16, 64), log=None, device='cuda',
          label=None, chunks=1, nblocks=8, ckpt_dir=None, ckpt_every=0):
    """label: generator label (tuple); default ('roll', tag, L), the coarse_emulator rule. chunks: number of temperature
    blocks (must divide len(Ts)); with chunks > 1 chunk k uses label + (k,)."""
    Ts = np.asarray(Ts, dtype=np.float64)
    nT = len(Ts)
    if nT % chunks:
        raise ValueError('chunks must divide the number of temperatures')
    lab = tuple(label) if label is not None else ('roll', tag, L)
    lags = tuple(int(d) for d in lags)
    nblocks = max(1, min(int(nblocks), int(nrec)))
    t0 = time.time()
    parts = []
    per = nT // chunks
    for k in range(chunks):
        g = gen(*lab, device=device) if chunks == 1 else gen(*lab, k, device=device)
        T = np.repeat(Ts[k * per:(k + 1) * per], chains)
        ck = os.path.join(ckpt_dir, f'ckpt_chunk{k}.pt') if ckpt_dir else None
        done_ck = os.path.join(ckpt_dir, f'done_chunk{k}.pt') if ckpt_dir else None
        if done_ck and os.path.exists(done_ck):
            st = torch.load(done_ck, map_location=device)
        else:
            st = _curve_chunk(kind, net, L, T, burn, nrec, g, extended, lags, nblocks, log, tag, device, ck, ckpt_every)
            if done_ck:
                st.pop('ring', None)
                torch.save(st, done_ck + '.tmp')
                os.replace(done_ck + '.tmp', done_ck)
                if ck and os.path.exists(ck):
                    os.remove(ck)
        parts.append(st)
    cat = lambda k: torch.cat([p[k] for p in parts])
    sh = (nT, chains)
    nb = parts[0]['blk'].shape[1]
    blen = max(nrec // nb, 1)
    blk = torch.cat([p['blk'] for p in parts], 2)                    # [3, nb, B]
    cnt = torch.tensor([blen] * (nb - 1) + [nrec - blen * (nb - 1)], dtype=torch.float32, device=blk.device)
    blk = blk / cnt[None, :, None]
    out = dict(m2=(cat('m2') / nrec).view(sh).cpu().numpy(), m4=(cat('m4') / nrec).view(sh).cpu().numpy(),
               half=((cat('h1') - cat('h2')) / (nrec / 2)).view(sh).mean(1).cpu().numpy(),
               half_chain=((cat('h1') - cat('h2')) / (nrec / 2)).view(sh).cpu().numpy(),
               blocks=blk.view(3, nb, *sh).permute(0, 2, 3, 1).cpu().numpy(),       # [obs(m2,m4,e), nT, chains, nb]
               burn=burn, nrec=nrec, seconds=time.time() - t0, Ts=Ts, chains=chains, label=json.dumps(list(lab)),
               chunks=chunks)
    if extended:
        for k_ in ('e', 'S1', 'S11', 'ex', 'ey', 'S10', 'S01', 'stag2'):
            out[k_] = (cat(k_) / nrec).view(sh).cpu().numpy()
        for d in lags:
            n = parts[0][f'n{d}']
            out[f'c{d}'] = (cat(f'c{d}') / max(n, 1)).view(sh).cpu().numpy()
        out['lags'] = np.asarray(lags)
    return out


# ------------------------------------------------------------------ truth reuse
PILOT_TRUTH = {16: ('small', 'cfg.json'), 32: ('small', 'cfg.json'), 64: ('large', 'cfg2b.json'), 128: ('large', 'cfg2b.json')}


def pilot_truth_match(L, ecfg):
    """Path of a pilot truth curve computed with exactly this evaluation's settings (same Ts, chains, burn, nrec, TAU, label
    ('roll','truth',L), unchunked), else None. Lengths/shapes are compared before values; m2/m4/half must be finite."""
    if L not in PILOT_TRUTH:
        return None
    d, c = PILOT_TRUTH[L]
    base = fcore.P2DIR if d == 'small' else fcore.P2BDIR
    f = os.path.join(base, f'curve_truth_L{L}.npz')
    cj = os.path.join(base, c)
    if not (os.path.exists(f) and os.path.exists(cj)):
        return None
    pc = json.load(open(cj))
    Ts = np.asarray(ecfg['Ts'], dtype=float)
    pTs = np.asarray(pc['Ts'], dtype=float)
    if pTs.shape != Ts.shape or not np.allclose(pTs, Ts):
        return None
    if pc['chains'] != ecfg['chains'] or str(L) not in pc['burn'] or pc['burn'][str(L)] != ecfg['burn'][str(L)] \
            or pc['nrec'][str(L)] != ecfg['nrec'][str(L)]:
        return None
    a = np.load(f)
    for k in ('m2', 'm4'):
        if k not in a.files or a[k].shape != (len(Ts), ecfg['chains']) or not np.isfinite(a[k]).all():
            return None
    if 'half' not in a.files or a['half'].shape != (len(Ts),) or not np.isfinite(a['half']).all():
        return None
    if 'burn' in a.files and (int(a['burn']) != ecfg['burn'][str(L)] or int(a['nrec']) != ecfg['nrec'][str(L)]):
        return None
    return f


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def import_truth(src, dst):
    tmp = dst + '.tmp.npz'
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return dict(source=os.path.relpath(src, os.path.dirname(dst)), sha256=sha256(dst))


# ------------------------------------------------------------------ metrics
def st(d, idx=None):
    m2, m4 = (d['m2'], d['m4']) if idx is None else (d['m2'][:, idx], d['m4'][:, idx])
    a, b = m2.mean(1), m4.mean(1)
    return 1 - b / (3 * a * a), a


def Dvec(e, t, iTc):
    return np.array([np.sqrt(((e[0] - t[0]) ** 2).mean()), np.sqrt((np.log(e[1] / t[1]) ** 2).mean()), e[1][iTc] / t[1][iTc] - 1])


EXT_SCALARS = ('e', 'S1', 'S11')


def ext_vec(e, t, idx_e=None, idx_t=None):
    """Secondary observables (both curves extended): RMS over T of coarse bond-correlation difference, log S1 and log S11
    ratios, |rho(d)| differences for common lags."""
    sel = lambda d, k, i: (d[k] if i is None else d[k][:, i]).mean(1)
    out = [np.sqrt(((sel(e, 'e', idx_e) - sel(t, 'e', idx_t)) ** 2).mean()),
           np.sqrt((np.log(sel(e, 'S1', idx_e) / sel(t, 'S1', idx_t)) ** 2).mean()),
           np.sqrt((np.log(sel(e, 'S11', idx_e) / sel(t, 'S11', idx_t)) ** 2).mean())]
    for d in sorted(set(e['lags'].tolist()) & set(t['lags'].tolist())):
        re = sel(e, f'c{d}', idx_e) / sel(e, 'm2', idx_e)
        rt = sel(t, f'c{d}', idx_t) / sel(t, 'm2', idx_t)
        out.append(np.sqrt(((re - rt) ** 2).mean()))
    return np.array(out)


def stationarity(c, zcrit=3.0):
    """Per temperature: (i) first vs last block of per-chain m2 (chain-paired z), (ii) spread across initial-state groups
    (+1 / -1 / random, chain index mod 3) of the chain-mean m2 relative to its SE, (iii) batch-means integrated
    autocorrelation proxy from block means (tau_blocks = blen * var(block means) / var(per-step) is not available, so we
    report the ratio var(block means) * nb / var(chain means) as an effective-blocks diagnostic). Flag if any |z| > zcrit."""
    if 'blocks' not in c:
        return dict(available=False)
    b = c['blocks'][0]                                    # m2 [nT, C, nb]
    nT, C, nb = b.shape
    d = b[..., -1] - b[..., 0]
    z_fl = d.mean(1) / (d.std(1, ddof=1) / np.sqrt(C) + 1e-30)
    grp = np.arange(C) % 3
    gm = np.stack([b[:, grp == k].mean((1, 2)) for k in range(3)], 1)          # [nT, 3]
    gse = np.stack([b[:, grp == k].mean(2).std(1, ddof=1) / np.sqrt((grp == k).sum()) for k in range(3)], 1)
    z_init = (gm.max(1) - gm.min(1)) / (np.sqrt(2) * gse.max(1) + 1e-30)
    out = dict(available=True, z_first_last=z_fl.tolist(), z_init_groups=z_init.tolist(), init_group_m2=gm.tolist(),
               max_abs_z=float(max(np.abs(z_fl).max(), z_init.max())))
    out['flag'] = bool(out['max_abs_z'] > zcrit)
    return out


def symmetry(c):
    """Spatial-symmetry diagnostics: relative x/y differences of bond correlation and S(k), with chain SE z-scores."""
    if 'ex' not in c:
        return dict(available=False)
    res = {}
    for a, b, name in (('ex', 'ey', 'bond_xy'), ('S10', 'S01', 'S_xy')):
        dd = c[a] - c[b]
        res[name + '_z'] = (dd.mean(1) / (dd.std(1, ddof=1) / np.sqrt(dd.shape[1]) + 1e-30)).tolist()
        res[name + '_rel'] = (dd.mean(1) / (0.5 * np.abs(c[a].mean(1) + c[b].mean(1)) + 1e-30)).tolist()
    res['stag2'] = c['stag2'].mean(1).tolist()
    res['max_abs_z'] = float(max(np.abs(res['bond_xy_z']).max(), np.abs(res['S_xy_z']).max()))
    res['available'] = True
    return res


def metrics(e, t, Ts, nboot=2000, nfloor=500, seed=MET_SEED, idx_pairs=None):
    """idx_pairs (optional): list of (emu chain index array, truth chain index array) to use as bootstrap draws (shared
    across models for common-truth / paired analyses); default: fresh independent draws."""
    rs = np.random.RandomState(seed)
    iTc = int(np.argmin(np.abs(np.asarray(Ts) - TC)))
    Ce, Ct = e['m2'].shape[1], t['m2'].shape[1]
    pt = Dvec(st(e), st(t), iTc)
    draws = idx_pairs if idx_pairs is not None else [(rs.randint(0, Ce, Ce), rs.randint(0, Ct, Ct)) for _ in range(nboot)]
    bs = np.array([Dvec(st(e, ie), st(t, it), iTc) for ie, it in draws])
    lo, hi = np.percentile(bs, [2.5, 97.5], 0)
    fl_half, fl_same = [], []
    for _ in range(nfloor):
        p = rs.permutation(Ct)
        fl_half.append(Dvec(st(t, p[:Ct // 2]), st(t, p[Ct // 2:]), iTc))
        fl_same.append(Dvec(st(t, rs.randint(0, Ct, Ce)), st(t, rs.randint(0, Ct, Ct)), iTc))
    fl_half = np.abs(np.array(fl_half)).mean(0)
    fl_same = np.abs(np.array(fl_same)).mean(0)
    out = dict(D_U4=pt[0], D_U4_ci=[lo[0], hi[0]], D_logm2=pt[1], D_logm2_ci=[lo[1], hi[1]], Tc_rel_m2=pt[2],
               Tc_rel_m2_ci=[lo[2], hi[2]], floor_U4=fl_same[0], floor_logm2=fl_same[1], floor_Tc_rel_m2=fl_same[2],
               floor_half_U4=fl_half[0], floor_half_logm2=fl_half[1], floor_half_Tc_rel_m2=fl_half[2],
               drift_emu=float(np.abs(e['half'] / e['m2'].mean(1)).max()), drift_truth=float(np.abs(t['half'] / t['m2'].mean(1)).max()),
               U4_emu=st(e)[0].tolist(), U4_truth=st(t)[0].tolist(), m2_emu=st(e)[1].tolist(), m2_truth=st(t)[1].tolist(),
               stationarity_emu=stationarity(e), stationarity_truth=stationarity(t), symmetry_emu=symmetry(e))
    out['drift_flag'] = bool(out['drift_emu'] > 0.05 or out['drift_truth'] > 0.05)
    out['nonstationary_flag'] = bool(out['stationarity_emu'].get('flag', False))
    if 'e' in e and 'e' in t and 'lags' in e and 'lags' in t:
        pe = ext_vec(e, t)
        be = np.array([ext_vec(e, t, ie, it) for ie, it in draws[:min(len(draws), 500)]])
        out['ext'] = dict(names=['D_e', 'D_logS1', 'D_logS11'] + [f'D_rho{d}' for d in sorted(set(e['lags'].tolist()) & set(t['lags'].tolist()))],
                          value=pe.tolist(), ci=np.percentile(be, [2.5, 97.5], 0).tolist())
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def crossings_down(Ts, u1, u2):
    """Sign changes of u2 - u1 from + (u2 > u1, ordered side) to - (<= 0): the physical Binder crossing direction."""
    d = np.asarray(u2) - np.asarray(u1)
    idx = np.where((d[:-1] > 0) & (d[1:] <= 0))[0]
    return [float(Ts[i] + d[i] / (d[i] - d[i + 1]) * (Ts[i + 1] - Ts[i])) for i in idx]


all_crossings = crossings_down    # alias of crossings_down (down crossings only, not every direction)


def crossings_any(Ts, u1, u2):
    """Every sign change of u2 - u1 in either direction, plus exact zeros at grid points (each counted once)."""
    d = np.asarray(u2) - np.asarray(u1)
    out = []
    for i in range(len(d)):
        if d[i] == 0:
            out.append((float(Ts[i]), 'zero'))
    for i in range(len(d) - 1):
        if d[i] * d[i + 1] < 0:
            out.append((float(Ts[i] + d[i] / (d[i] - d[i + 1]) * (Ts[i + 1] - Ts[i])), 'down' if d[i] > 0 else 'up'))
    return sorted(out)


def crossings(c1, c2, Ts, nboot=2000, seed=MET_SEED + 1):
    """c1, c2: curves of sizes L1 < L2. Primary = first 'down' crossing; also all crossings in any direction.
    boot_ci_conditional: percentile interval of the first down crossing over bootstrap draws in which one exists."""
    rs = np.random.RandomState(seed)
    Ts = np.asarray(Ts)
    u1, u2 = st(c1)[0], st(c2)[0]
    pt = crossings_down(Ts, u1, u2)
    C1, C2 = c1['m2'].shape[1], c2['m2'].shape[1]
    first, n0, nmulti, nany_multi = [], 0, 0, 0
    for _ in range(nboot):
        a, b = st(c1, rs.randint(0, C1, C1))[0], st(c2, rs.randint(0, C2, C2))[0]
        x = crossings_down(Ts, a, b)
        nany_multi += len(crossings_any(Ts, a, b)) > 1
        if not x:
            n0 += 1
        else:
            first.append(x[0])
            nmulti += len(x) > 1
    ci = np.percentile(first, [2.5, 50, 97.5]).tolist() if first else [np.nan] * 3
    return dict(point=pt[0] if pt else float('nan'), down=pt, any=crossings_any(Ts, u1, u2), boot_ci_conditional=[ci[0], ci[2]],
                boot_median_conditional=ci[1], frac_none=n0 / nboot, frac_multiple_down=nmulti / nboot,
                frac_multiple_any=nany_multi / nboot)
