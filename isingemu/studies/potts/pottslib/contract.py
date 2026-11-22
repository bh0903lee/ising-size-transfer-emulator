"""Potts information contract (mirror of h2hlib/contract.py; same file layout and Contract interface).

Generated (microscopic, then 2x2 block counts; only coarse codes are stored):
  eq_wide_L{L}.pt   equilibrium trajectories on the wide grid T_wide, L in sizes (8, 16, 24)
  eq_fine_L{L}.pt   fine grid T_fine = c0 (1 + fine_rel) around a TRUTH-FREE pilot centre c0 (rule below)
  quench_L{L}.pt    quench trajectories from infinite temperature to Tq (task definition; Tq = exact Tc, as in the Ising study)
Each .pt: dict(frames=int8 codes [nframes, B, L/2, L/2], T float32 [B], grid, chains, L, ...); chains temperature-major.

PILOT CENTRE RULE (differs from the Ising study, reason below). c0 = the (pilot_Ls[0], pilot_Ls[1]) = (8, 16) Binder crossing on the
wide grid, U4 from chain-pooled moments, linear interpolation (h2hlib.stats.crossing_info brackets: adjacent finite
temperatures with d = U16 - U8 > 0 >= d_next). If several brackets exist (noise in the flat tails), the one closest to the
temperature where U4(16) falls through the midpoint 1/2 of its two limits (1/3, 2/3) is used. The Ising study used 'L16 U4 falls
through 0.61', and 0.61 is the Ising universal crossing value (class knowledge). A replication in a new class must not
assume its U*, so the crossing itself is used; it is still contract-only (no exact Tc).

RNG: gen('potts_contract', seed, tag, L) - disjoint from every Ising label and from all Potts evaluation labels.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .rollout import micro_run
from .sim import DEV, TAU, PottsMicro, coarse_codes, frac_of, gen, mag_codes
from h2hlib.lock import sha256  # noqa: E402
from h2hlib.stats import U4, crossing_info, summarize_series  # noqa: E402


def _pack(x):
    return coarse_codes(x).to(torch.int8).cpu()


def _g(seed, tag, L):
    return gen('potts_contract', int(seed), tag, L)


def run_eq(L, grid, chains, burn_sweeps, nframes, tag, seed=0):
    T = np.repeat(np.asarray(grid, float), chains); g = _g(seed, tag, L)
    sm = PottsMicro(L, T, g); x = sm.init(len(T))
    for _ in range(burn_sweeps):
        x = sm.step(x)
    fr = [_pack(x)]
    micro_run(sm, x, nframes - 1, None, lambda k, x: fr.append(_pack(x)))
    return dict(frames=torch.stack(fr), T=torch.as_tensor(T, dtype=torch.float32), grid=list(map(float, grid)),
                chains=chains, L=L, kind='equilibrium', burn_sweeps=burn_sweeps, frame_sweeps=TAU, model='potts3')


def run_quench(L, Tq, chains, nblocks, seed=0):
    g = _g(seed, 'quench', L); T = np.full(chains, float(Tq))
    sm = PottsMicro(L, T, g); x = sm.init_random(chains)
    fr = [_pack(x)]
    micro_run(sm, x, nblocks, None, lambda k, x: fr.append(_pack(x)))
    return dict(frames=torch.stack(fr), T=torch.as_tensor(T, dtype=torch.float32), grid=[float(Tq)], chains=chains, L=L,
                kind='quench', t_sweeps=(TAU * np.arange(nblocks + 1)).tolist(), frame_sweeps=TAU, model='potts3')


def mag_series(d, batch=64):
    """|M| [nframes, B] from stored codes (exactly the microscopic |M|)."""
    fr = d['frames']; out = []
    for a in range(0, fr.shape[0], batch):
        out.append(mag_codes(fr[a:a + batch].long().flatten(0, 1)).view(-1, fr.shape[1]))
    return torch.cat(out).numpy().astype(np.float64)


def binder_curve(d):
    m = mag_series(d); C = d['chains']; grid = np.asarray(d['grid'])
    return grid, np.array([U4((m[:, i * C:(i + 1) * C] ** 2).ravel(), (m[:, i * C:(i + 1) * C] ** 4).ravel()) for i in range(len(grid))])


def pilot_centre(d_small, d_large, mid=.5):
    """Contract-only crossing rule (module docstring). Returns (c0, info)."""
    T, us = binder_curve(d_small); T2, ul = binder_curve(d_large)
    if not np.allclose(T, T2):
        raise ValueError('pilot grids differ')
    dd = ul - us; br = [i for i in range(len(T) - 1) if dd[i] > 0 >= dd[i + 1]]
    if not br:
        raise RuntimeError(f'no (small, large) Binder crossing on the wide grid: {dd}')
    j = np.where((ul[:-1] >= mid) & (ul[1:] < mid))[0]
    tmid = T[j[0]] + (ul[j[0]] - mid) / (ul[j[0]] - ul[j[0] + 1]) * (T[j[0] + 1] - T[j[0]]) if len(j) else float(np.median(T))
    i = min(br, key=lambda b: abs(.5 * (T[b] + T[b + 1]) - tmid))
    c0 = float(T[i] + dd[i] / (dd[i] - dd[i + 1]) * (T[i + 1] - T[i]))
    return c0, dict(brackets=[[float(T[b]), float(T[b + 1])] for b in br], T_mid_crossing=float(tmid), U_small=us.tolist(),
                    U_large=ul.tolist(), check=crossing_info(T, us, ul))


def generate(cfg, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'contract.json').exists():
        raise FileExistsError(out / 'contract.json')
    seed = cfg.get('seed', 0); meta = dict(schema='potts_contract_v1', cfg=cfg, files={}, timing_s={}); t00 = time.time()
    wide = {}
    for L in cfg['sizes']:
        t0 = time.time()
        wide[L] = run_eq(L, cfg['T_wide'], cfg['chains'], cfg['burn_sweeps'][str(L)], cfg['nframes'][str(L)], 'wide', seed)
        torch.save(wide[L], out / f'eq_wide_L{L}.pt'); meta['timing_s'][f'eq_wide_L{L}'] = time.time() - t0
    a, b = cfg['pilot_Ls']
    c0, pinfo = pilot_centre(wide[a], wide[b]); meta['pilot'] = dict(Ls=[a, b], centre=c0, rule='(8,16) wide-grid Binder crossing', **pinfo)
    T_fine = np.round(c0 * (1 + np.asarray(cfg['fine_rel'], float)), 6).tolist(); meta['T_fine'] = T_fine
    for L in cfg['sizes']:
        t0 = time.time()
        d = run_eq(L, T_fine, cfg['chains'], cfg['burn_sweeps'][str(L)], cfg['nframes'][str(L)], 'fine', seed)
        torch.save(d, out / f'eq_fine_L{L}.pt'); meta['timing_s'][f'eq_fine_L{L}'] = time.time() - t0
    q = cfg.get('quench')
    if q:
        for L in cfg['sizes']:
            t0 = time.time(); d = run_quench(L, q['Tq'], q['chains'], q['t_max'] // TAU, seed)
            torch.save(d, out / f'quench_L{L}.pt'); meta['timing_s'][f'quench_L{L}'] = time.time() - t0
    meta['timing_s']['total'] = time.time() - t00
    meta['files'] = {p.name: sha256(p) for p in sorted(out.glob('*.pt'))}
    meta['device'] = torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu'
    (out / 'contract.json').write_text(json.dumps(meta, indent=1))
    return meta


class Contract:
    """Read-only access, file hashes verified on open; the h2hlib.contract.Contract interface (used by h2h.gpfss_input,
    h2hlib.eqcurve.EqCurve, proto.fit_tau)."""

    def __init__(s, d, verify=True):
        s.dir = Path(d); s.meta = json.loads((s.dir / 'contract.json').read_text()); s.cfg = s.meta['cfg']
        if verify:
            for n, h in s.meta['files'].items():
                if sha256(s.dir / n) != h:
                    raise RuntimeError(f'contract file changed: {n}')
        s._cache = {}

    def load(s, name):
        if name not in s._cache:
            s._cache[name] = torch.load(s.dir / f'{name}.pt')
        return s._cache[name]

    @property
    def sizes(s):
        return list(s.cfg['sizes'])

    def eq_cells(s, tag, L):
        d = s.load(f'eq_{tag}_L{L}'); m = mag_series(d); C = d['chains']; grid = np.asarray(d['grid'])
        rows = [summarize_series(m[:, i * C:(i + 1) * C]) for i in range(len(grid))]
        return dict(T=grid, m2c=np.array([r['m2c'] for r in rows]), m4c=np.array([r['m4c'] for r in rows]),
                    mabsc=np.array([r['mabsc'] for r in rows]), rhat_m2=np.array([r['rhat_m2'] for r in rows]),
                    ess_m2=np.array([r['ess_m2'] for r in rows]), tau_m2=np.array([r['tau_m2'] for r in rows]),
                    tau_closed=np.array([r['tau_m2_closed'] for r in rows]))

    def training_data(s, sizes=None, quench=False):
        out = []
        for L in sizes or s.sizes:
            a, b = s.load(f'eq_wide_L{L}'), s.load(f'eq_fine_L{L}')
            out.append((torch.cat([a['frames'], b['frames']], 1), torch.cat([a['T'], b['T']]), 'eq'))
        if quench:
            for L in sizes or s.sizes:
                q = s.load(f'quench_L{L}'); out.append((q['frames'], q['T'], 'quench'))
        return out

    def ec_eq_fn(s):
        """Quasi-static coarse energy of the largest contract size, np.interp over cell means (Potts version of
        proto.ec_eq_fn, same rule)."""
        from .sim import coarse_energy
        Ls = max(s.sizes); T, e = [], []
        for tag in ('wide', 'fine'):
            d = s.load(f'eq_{tag}_L{Ls}'); fr = d['frames']; Cn = d['chains']
            ec = torch.stack([coarse_energy(fr[i].long()) for i in range(fr.shape[0])]).numpy()
            for i, t in enumerate(d['grid']):
                T.append(t); e.append(ec[:, i * Cn:(i + 1) * Cn].mean())
        o = np.argsort(T); T, e = np.asarray(T)[o], np.asarray(e)[o]
        return lambda t: float(np.interp(t, T, e))


def contract_id(d):
    return sha256(Path(d) / 'contract.json')
