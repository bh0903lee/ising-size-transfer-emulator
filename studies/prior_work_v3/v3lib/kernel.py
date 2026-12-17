"""DiffusionKernel with the DPM-Solver-v3 sampler (PLAN.md s3). The frozen pwlib.models.DiffusionKernel is subclassed,
never edited: the network, conditioning, projection, EM and DPM-Solver++(2M) paths are the frozen code.

Sampler names: 'em<N>' and 'dpmpp2m<N>' (frozen), 'dpmv3_<N>' (this file; N = NFE = steps).
Noise prediction of our network (frozen models.py: out = Sigma * score):  eps(x, lambda) = -out(x, phi, t, Sigma = e^{-lambda})
(Tan Eq. S23 eps = -sigma s_theta). VE schedule: alpha = 1, sigma = e^{-lambda} (official NoiseScheduleEDM).
Sampling interval: lambda from -log Sigma(1) to -log Sigma(s_eps) (the frozen samplers' interval). The initial noise
x ~ N(0, Sigma(1)^2) is drawn from the step generator g exactly as the frozen samplers do (one randn of the increment
shape); v3 itself is deterministic, so g is consumed once per physical step.
EMS: one scalar per lambda on the grid of the EMS file (ems.py); the file's lambda range must equal the sampling range
(checked) and its net sha256 must be the loaded net's (checked by the caller, v3.py).
"""
import math

import numpy as np
import torch

from . import frozen  # noqa: F401
from pwlib import models as PM  # noqa: E402  (frozen)
from .solver import DPMSolverV3, VE

V3 = 'dpmv3_'
SOLVER_DEFAULTS = dict(order=3, p_pseudo=False, use_corrector=False, c_pseudo=False, lower_order_final=True)   # official edm sample.py for steps > 6


def parse(name):
    if name.startswith(V3) and name[len(V3):].isdigit():
        return 'dpmv3', int(name[len(V3):])
    return PM.parse_sampler(name)


def lam_range(sigma, s_eps):
    """(lambda_T, lambda_0) = (-log Sigma(1), -log Sigma(s_eps)) as the frozen DPM-Solver++(2M) uses."""
    return -math.log(float(PM.Sigma(1., sigma))), -math.log(float(PM.Sigma(s_eps, sigma)))


class V3Kernel(PM.DiffusionKernel):
    """Frozen DiffusionKernel + 'dpmv3_<N>'. sampler/ems/solver options are attributes; the frozen parent stores the
    sampler name in s.sampler and validates it with parse_sampler, so the v3 name is kept in s.v3 instead."""

    def __init__(s, *a, v3=None, ems=None, solver_opts=None, **k):
        super().__init__(*a, **k)
        s.v3 = None; s.ems = None; s.opts = dict(SOLVER_DEFAULTS, **(solver_opts or {})); s._solver = None
        if v3 is not None:
            s.set_v3(v3, ems)

    def set_v3(s, name, ems):
        kind, n = parse(name)
        if kind != 'dpmv3':
            raise ValueError(name)
        lT, l0 = lam_range(s.sigma, s.s_eps); lam = np.asarray(ems['lam'], np.float64)
        if not (abs(lam[0] - lT) < 1e-9 and abs(lam[-1] - l0) < 1e-9):
            raise ValueError(f'EMS lambda range [{lam[0]}, {lam[-1]}] != sampling range [{lT}, {l0}]')
        s.v3, s.ems = name, ems; s._solver = DPMSolverV3(ems, VE, steps=n)

    def describe(s):
        d = super().describe()
        if s.v3:
            d.update(sampler=s.v3, solver='DPM-Solver-v3 (official port, v3lib/solver.py)', solver_opts=s.opts, ems_grid=len(s.ems['lam']) - 1)
        return d

    def eps_fn(s, phi, tf):
        """eps(x, lam [B] tensor or float) for fixed conditioning (EMS and sampling)."""
        def f(x, lam):
            lt = lam if torch.is_tensor(lam) else torch.full((x.shape[0],), float(lam), device=x.device, dtype=x.dtype)
            return -s.out(x, phi, tf, torch.exp(-lt))
        return f

    @torch.no_grad()
    def sample_increment(s, phi, tf, g, sampler=None, score_fn=None):
        name = sampler or s.v3 or s.sampler
        if parse(name)[0] != 'dpmv3':
            return super().sample_increment(phi, tf, g, sampler=name, score_fn=score_fn)
        if s._solver is None or name != s.v3:
            raise ValueError(f'sampler {name}: no EMS loaded (set_v3)')
        B = phi.shape[0]; ok = []
        f0 = (lambda x, lam: -score_fn(x, torch.full((B,), math.exp(-lam), device=x.device, dtype=x.dtype))) if score_fn else s.eps_fn(phi, tf)

        def f(x, lam):
            e = f0(x, lam); ok.append(torch.isfinite(e).all()); return e
        x = torch.randn(phi.shape, generator=g, device=phi.device, dtype=torch.float32) * float(PM.Sigma(1., s.sigma))
        x = s._solver.sample(f, x, counter=s, **s.opts)
        if not bool(torch.stack(ok + [torch.isfinite(x).all()]).all()):
            raise PM.NonFinite('non-finite D noise prediction or v3 sampler state (GPU fault policy: failure, no result published)')
        return x


def load(pt, rec, device, sampler, ems=None, solver_opts=None):
    """Frozen pwlib.models.load semantics (record arch), as a V3Kernel. sampler: 'em2000' | 'dpmpp2m<N>' | 'dpmv3_<N>'."""
    a = rec['arch']
    if rec['type'] != 'diffusion':
        raise ValueError(rec['type'])
    kind, _ = parse(sampler)
    m = V3Kernel(a['nf'], tuple(a['mult']), a['sigma'], a['s_eps'], a['A_res'], a['A_cond'], sampler if kind != 'dpmv3' else 'em2000', a.get('chunk', 0), solver_opts=solver_opts)
    m.load_state_dict(torch.load(pt, map_location=device)); m = m.to(device).eval()
    if kind == 'dpmv3':
        m.set_v3(sampler, ems)
    return m
