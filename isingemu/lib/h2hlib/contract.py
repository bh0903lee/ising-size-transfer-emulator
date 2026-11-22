"""Same-system information contract: small-system coarse trajectories of the TARGET system, shared by every method.

What is generated (all microscopic, then coarse-grained 2x2; only the coarse frames are stored):
  eq_wide_L{L}.pt   equilibrium trajectories on the wide grid T_wide (cfg), every L in sizes (default 8, 16, 24)
  eq_fine_L{L}.pt   equilibrium trajectories on a fine grid around a TRUTH-FREE pilot centre c0:
                    c0 = temperature where the wide-grid U4 at size pilot_L falls through pilot_U (0.61, the scan rule of the
                    Tc-precision study, diag_tc_precision), T_fine = c0 (1 + fine_rel). The fine-grid DESIGN uses no exact Tc.
                    The quench temperature Tq is part of the TASK definition (cfg), and for the NN target the configs set it
                    to the exact Tc_NN (as the quench study did): that is the task being asked, not information given to a method.
  quench_L{L}.pt    critical-quench trajectories (infinite-temperature start, quench to Tq at t = 0), every block.
Each .pt holds dict(frames=int8 [nframes, B, L/2, L/2] with value 2y+2, T=float32 [B], grid=[nT], chains, L, ...).
Chains are ordered temperature-major: chain index = iT * chains + c (np.repeat(grid, chains)).

Equilibrium chains: burn_sweeps sweeps from coarse_emulator's start (thirds +1 / -1 / random), then nframes frames every TAU sweeps.
Every derived classical statistic (per-chain moments, R-hat, ESS, quench curves) is a deterministic function of these frames,
so the classical methods and the emulator receive literally the same information. The microscopic spins are discarded.
RNG streams: gen('contract', J2, tag, L) for contract seed 0 (the original label) and gen('contract', J2, seed, tag, L)
for cfg['seed'] = 1, 2, ... (contract replication) - disjoint from all evaluation streams.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .lock import sha256
from .rollout import micro_run
from .sim import DEV, TAU, Micro, coarse, gen
from .stats import U4, summarize_series


def _pack(x):
    return (coarse(x) * 2 + 2).to(torch.int8).cpu()


def _g(J2, seed, tag, L):
    return gen('contract', float(J2), tag, L) if not seed else gen('contract', float(J2), int(seed), tag, L)


def run_eq(L, grid, chains, burn_sweeps, nframes, J2, tag, seed=0):
    T = np.repeat(np.asarray(grid, float), chains); g = _g(J2, seed, tag, L)
    sm = Micro(L, T, g, J2=J2); x = sm.init(len(T))
    for _ in range(burn_sweeps):
        x = sm.step(x)
    fr = [_pack(x)]
    x = micro_run(sm, x, nframes - 1, None, lambda k, x: fr.append(_pack(x)))
    return dict(frames=torch.stack(fr), T=torch.as_tensor(T, dtype=torch.float32), grid=list(map(float, grid)),
                chains=chains, L=L, J2=float(J2), kind='equilibrium', burn_sweeps=burn_sweeps, frame_sweeps=TAU)


def run_quench(L, Tq, chains, nblocks, J2, seed=0):
    g = _g(J2, seed, 'quench', L); T = np.full(chains, float(Tq))
    sm = Micro(L, T, g, J2=J2); x = sm.init_random(chains)
    fr = [_pack(x)]
    micro_run(sm, x, nblocks, None, lambda k, x: fr.append(_pack(x)))
    return dict(frames=torch.stack(fr), T=torch.as_tensor(T, dtype=torch.float32), grid=[float(Tq)], chains=chains, L=L,
                J2=float(J2), kind='quench', t_sweeps=(TAU * np.arange(nblocks + 1)).tolist(), frame_sweeps=TAU)


def mag_series(d):
    """m[nframes, B] from stored frames (exactly the micro-lattice magnetisation)."""
    return ((d['frames'].float() - 2) / 2).mean((2, 3)).numpy().astype(np.float64)


def pilot_centre(d, target_U):
    """Temperature where U4(T) (chain-pooled moments of the wide-grid trajectories) first falls through target_U."""
    m = mag_series(d); grid = np.asarray(d['grid']); C = d['chains']
    u = np.array([U4((m[:, i * C:(i + 1) * C] ** 2).ravel(), (m[:, i * C:(i + 1) * C] ** 4).ravel()) for i in range(len(grid))])
    i = np.where((u[:-1] >= target_U) & (u[1:] < target_U))[0]
    if not len(i):
        raise RuntimeError(f'pilot U4 never crosses {target_U}: {u}')
    i = i[0]
    return float(grid[i] + (u[i] - target_U) / (u[i] - u[i + 1]) * (grid[i + 1] - grid[i])), u.tolist()


def generate(cfg, out):
    """cfg = the 'contract' block. Writes the .pt files and contract.json into out (refuses to overwrite contract.json)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'contract.json').exists():
        raise FileExistsError(out / 'contract.json')
    J2 = float(cfg['J2']); meta = dict(schema='h2h_contract_v1', cfg=cfg, files={}, timing_s={}); t00 = time.time()
    for L in cfg['sizes']:
        t0 = time.time()
        d = run_eq(L, cfg['T_wide'], cfg['chains'], cfg['burn_sweeps'][str(L)], cfg['nframes'][str(L)], J2, 'wide', cfg.get('seed', 0))
        torch.save(d, out / f'eq_wide_L{L}.pt'); meta['timing_s'][f'eq_wide_L{L}'] = time.time() - t0
        if L == cfg['pilot_L']:
            c0, u = pilot_centre(d, cfg['pilot_U']); meta['pilot'] = dict(L=L, U=cfg['pilot_U'], centre=c0, U4_wide=u)
    if 'pilot' not in meta:
        raise ValueError('pilot_L must be one of the contract sizes')
    T_fine = np.round(meta['pilot']['centre'] * (1 + np.asarray(cfg['fine_rel'], float)), 6).tolist(); meta['T_fine'] = T_fine
    for L in cfg['sizes']:
        t0 = time.time()
        d = run_eq(L, T_fine, cfg['chains'], cfg['burn_sweeps'][str(L)], cfg['nframes'][str(L)], J2, 'fine', cfg.get('seed', 0))
        torch.save(d, out / f'eq_fine_L{L}.pt'); meta['timing_s'][f'eq_fine_L{L}'] = time.time() - t0
    q = cfg.get('quench')
    if q:
        for L in cfg['sizes']:
            t0 = time.time(); d = run_quench(L, q['Tq'], q['chains'], q['t_max'] // TAU, J2, cfg.get('seed', 0))
            torch.save(d, out / f'quench_L{L}.pt'); meta['timing_s'][f'quench_L{L}'] = time.time() - t0
    meta['timing_s']['total'] = time.time() - t00
    meta['files'] = {p.name: sha256(p) for p in sorted(out.glob('*.pt'))}
    meta['device'] = torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu'
    (out / 'contract.json').write_text(json.dumps(meta, indent=1))
    return meta


class Contract:
    """Read-only access to a generated contract directory; verifies file hashes on open."""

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
        """Per-temperature summaries (per-chain moments, R-hat, ESS) of the equilibrium frames: GP-FSS input."""
        d = s.load(f'eq_{tag}_L{L}'); m = mag_series(d); C = d['chains']; grid = np.asarray(d['grid'])
        rows = [summarize_series(m[:, i * C:(i + 1) * C]) for i in range(len(grid))]
        return dict(T=grid, m2c=np.array([r['m2c'] for r in rows]), m4c=np.array([r['m4c'] for r in rows]),
                    mabsc=np.array([r['mabsc'] for r in rows]), rhat_m2=np.array([r['rhat_m2'] for r in rows]),
                    ess_m2=np.array([r['ess_m2'] for r in rows]), tau_m2=np.array([r['tau_m2'] for r in rows]),
                    tau_closed=np.array([r['tau_m2_closed'] for r in rows]))

    def training_data(s, sizes=None, quench=False):
        """[(frames int8 [nf, B, l, l], T [B], kind)] per size: wide and fine chains concatenated (kind 'eq'); with
        quench=True also the quench trajectories of the same sizes (kind 'quench'), so that the kernels can see exactly
        the data the dynamic-scaling baseline M4 sees. How often quench entries are used is set by train_kernel's weights."""
        out = []
        for L in sizes or s.sizes:
            a, b = s.load(f'eq_wide_L{L}'), s.load(f'eq_fine_L{L}')
            out.append((torch.cat([a['frames'], b['frames']], 1), torch.cat([a['T'], b['T']]), 'eq'))
        if quench:
            for L in sizes or s.sizes:
                if not (s.dir / f'quench_L{L}.pt').exists():
                    raise FileNotFoundError(f'quench_L{L}.pt missing but train_on_quench requested')
                q = s.load(f'quench_L{L}'); out.append((q['frames'], q['T'], 'quench'))
        return out

    def quench_curves(s):
        """{L: m[len(t), chains]} and t (sweeps), excluding t = 0 (log <m^2> fits need t > 0)."""
        cur = {}; t = None
        for L in s.sizes:
            q = s.load(f'quench_L{L}'); m = mag_series(q); t = np.asarray(q['t_sweeps'])
            cur[L] = m[1:]
        return t[1:], cur


def contract_id(d):
    """Identity of a contract = sha256 of its contract.json (which itself hashes every data file)."""
    return sha256(Path(d) / 'contract.json')


class CoarseView:
    """What an EXTERNAL provider receives: coarse frames and their temperatures only - no generator config
    (no J2, no seeds, no grid design), no microscopic anything. `contract_id` lets the provider record provenance."""

    def __init__(s, C):
        s._C = C; s.sizes = list(C.sizes); s.contract_id = contract_id(C.dir)

    def training_data(s, sizes=None, quench=False):
        return s._C.training_data(sizes, quench)
