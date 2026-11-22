"""KL projections of an exact multi-frame coarse joint onto staged / factorised output families.

The joint tensor has one axis per (frame, coarse site); the last frame is the output. For output site s in stage k the
family's conditional is q_s(y'_s | y_{N(s)} of every earlier frame, y'_{N(s) ∩ earlier stages}); its KL-optimal value
(= infinite-data NLL limit with unrestricted capacity) is the exact conditional of the joint marginal on those axes.
"""
import numpy as np


def coarse_sites(br, bc):
    return [(I, J) for I in range(br) for J in range(bc)]


def neighbourhood(br, bc, kind):
    sites = coarse_sites(br, bc); idx = {p: k for k, p in enumerate(sites)}
    out = []
    for (I, J) in sites:
        if kind == 'full': out.append(set(range(len(sites))))
        elif kind == 'site': out.append({idx[(I, J)]})
        elif kind == 'plus':
            out.append({idx[(I, J)], idx[((I + 1) % br, J)], idx[((I - 1) % br, J)], idx[(I, (J + 1) % bc)], idx[(I, (J - 1) % bc)]})
        else: raise ValueError(kind)
    return out


def stages(br, bc, ar):
    """Same staging as coarse_emulator.stage_masks: ar=1 all at once, ar=2 (I+J)%2, ar=4 (I%2)*2 + J%2."""
    lab = []
    for (I, J) in coarse_sites(br, bc):
        lab.append(0 if ar == 1 else (I + J) % 2 if ar == 2 else (I % 2) * 2 + J % 2)
    return [[s for s, l in enumerate(lab) if l == k] for k in range(ar) if any(l == k for l in lab)]


def project(joint, n, nframes, stg, nbr):
    """joint: array with nframes*n axes of size 5 (normalised). Returns log-kernel with the same shape:
    log K(last frame | earlier frames)."""
    assert joint.ndim == n * nframes
    out_ax = lambda s: (nframes - 1) * n + s
    logK = np.zeros(joint.shape)
    done = set()
    for st in stg:
        for s in st:
            keep = {f * n + t for f in range(nframes - 1) for t in nbr[s]}
            keep |= {out_ax(t) for t in nbr[s] if t in done}
            keep.add(out_ax(s))
            other = tuple(a for a in range(joint.ndim) if a not in keep)
            M = joint.sum(axis=other, keepdims=True) if other else joint
            cond = M / M.sum(axis=out_ax(s), keepdims=True)
            logK += np.log(cond)
        done |= set(st)
    return logK


def kernel_from_log(logK, Ny, nframes):
    K = np.exp(logK).reshape(Ny ** (nframes - 1), Ny)
    return K / K.sum(1, keepdims=True)   # renormalise only removes rounding (rows already sum to 1 analytically)
