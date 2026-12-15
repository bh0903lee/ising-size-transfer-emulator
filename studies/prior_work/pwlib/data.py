"""Training-pair pool, WBCE weights, batches and sign-flip augmentation (PLAN.md s4). Contract TRAIN chains only.

Pool (one fixed sample shared by every family and seed; 'epoch' = one pass over it):
  * entries = lk.Ctx(cfg).tr, the train chains of the frozen chain split (L16 eq, L24 eq, L16 quench, L24 quench);
  * n_e = round(n_pairs * w_e) pairs from entry e, w_e = lklib.fit.weights_of (equilibrium (1 - qf)/n_eq, quench qf/n_q,
    the emulator's quench_fraction 0.25);
  * a pair = (chain b, target frame t >= 2) drawn uniformly without replacement by RandomState(pool_seed + 7919 e);
    input = frame t - 1, target = frame t (first_target = 2 as h2hlib train_kernel).
  The validation pool (DSM loss of the D family; reported, not used for selection) is drawn the same way from the
  VALIDATION chains with pool_seed + 1 and n_val_pairs.
Batches: every batch holds pairs of ONE entry (one lattice size). Per epoch the pairs of each entry are permuted by
RandomState([seed, epoch, e]) and cut into batches of `batch` pairs (the last one may be smaller); the order of all
batches of the epoch is permuted by RandomState([seed, epoch, 99991]). seed = the model seed.
WBCE (Gao Eq. 6-7): the local configuration c of a target site is the 3 x 3 window of the INPUT frame around it
(circular), coded c = sum_j v_j 5^j (v = block value index 0..4, j = window position in row-major order), 5^9 codes. n_c =
occurrences among all target sites of the pool, K = number of codes with n_c > 0, S = sum_c n_c (all target sites);
w_c = S / (K n_c) (mean weight over pool sites = 1). Integer counting: deterministic.
"""
import hashlib

import numpy as np
import torch

from . import frozen  # noqa: F401

NCODE = 5 ** 9


def pool_sizes(entries, n_pairs, qf):
    from lklib.fit import weights_of
    w = weights_of([dict(kind=k) for _, _, k in entries], qf)
    return [int(round(n_pairs * x)) for x in w], w


def draw_pairs(entries, n_pairs, qf, seed, first_target=2):
    """[dict(prev int8 [n, l, l], tgt int8 [n, l, l], T float32 [n], kind, l, entry, idx_sha256)] (cpu)."""
    sizes, w = pool_sizes(entries, n_pairs, qf); out = []
    for e, ((fr, T, kind), n) in enumerate(zip(entries, sizes)):
        nf, B = fr.shape[0], fr.shape[1]; tot = (nf - first_target) * B
        if n > tot:
            raise ValueError(f'entry {e}: {n} pairs requested, {tot} available')
        rs = np.random.RandomState(seed + 7919 * e); flat = np.sort(rs.choice(tot, size=n, replace=False))
        t = flat // B + first_target; b = flat % B
        tt, bb = torch.as_tensor(t), torch.as_tensor(b)
        out.append(dict(prev=fr[tt - 1, bb].contiguous(), tgt=fr[tt, bb].contiguous(), T=torch.as_tensor(T, dtype=torch.float32)[bb].contiguous(),
                        kind=kind, l=int(fr.shape[-1]), entry=e, n=int(n), weight=float(w[e]),
                        idx_sha256=hashlib.sha256(np.stack([t, b]).astype(np.int64).tobytes()).hexdigest()))
    return out


def pool_digest(pool):
    h = hashlib.sha256()
    for d in pool:
        h.update(d['idx_sha256'].encode()); h.update(str(d['n']).encode())
    return h.hexdigest()


def context_codes(prev, r=1):
    """Code of the (2r+1)^2 window (circular) of int8 frames [n, l, l] (values 0..4) at every site: int64 [n, l, l]."""
    x = prev.long(); code = torch.zeros_like(x); p = 1
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            code += torch.roll(x, (-di, -dj), (1, 2)) * p; p *= 5
    return code


def wbce_table(pool):
    """(weight per code float64 numpy [5^9], dict of counts) - Gao Eq. 7 over all target sites of the pool."""
    n = np.zeros(NCODE, np.int64)
    for d in pool:
        for i in range(0, d['n'], 65536):
            n += np.bincount(context_codes(d['prev'][i:i + 65536]).reshape(-1).numpy(), minlength=NCODE)
    K = int((n > 0).sum()); S = int(n.sum()); w = np.zeros(NCODE)
    w[n > 0] = S / (K * n[n > 0])
    return w, dict(K=K, S=S, n_max=int(n.max()), n_min_observed=int(n[n > 0].min()), w_max=float(w.max()), w_min_observed=float(w[n > 0].min()),
                   w_mean_over_sites=float((w * n).sum() / S), counts_sha256=hashlib.sha256(n.tobytes()).hexdigest())


def batches(pool, batch, seed, epoch):
    """[(entry index, index tensor)] of one epoch (see module docstring)."""
    out = []
    for e, d in enumerate(pool):
        p = np.random.RandomState([seed, epoch, e]).permutation(d['n'])
        out += [(e, torch.as_tensor(p[i:i + batch])) for i in range(0, d['n'], batch)]
    order = np.random.RandomState([seed, epoch, 99991]).permutation(len(out))
    return [out[i] for i in order]


def get_batch(pool, e, idx, device):
    """(y_prev [b, l, l] float32 in {-1..1}, target class int64 [b, l, l], T [b]) on device."""
    d = pool[e]
    return (d['prev'][idx].to(device).float() - 2) / 2, d['tgt'][idx].to(device).long(), d['T'][idx].to(device)


def flip_augment(y, tgt_y, T):
    """Tan S3B: every pair is also used with both signs reversed: (y_t, dy) -> (-y_t, -dy), temperature unchanged.
    Inputs y, tgt_y float [b, l, l]; returns the doubled batch (original first)."""
    return torch.cat([y, -y]), torch.cat([tgt_y, -tgt_y]), torch.cat([T, T])
