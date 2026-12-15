"""Shared truth-free fixtures for the N3 operational tests (CPU, tiny architectures, tiny budgets).

tiny_ext(root): a freshly GENERATED tiny contract (h2hlib.contract.generate, L 8/16, a few chains and frames) plus a
    synthetic external I5 run (cfg_effective with an emu reference method and tiny targets, pred/eval_grid.json) and a
    synthetic external I9 run (two short protocols) that use this contract. Used by the provenance and runner tests:
    contract / split / grid changes can be injected freely. No truth of any kind exists in these runs.
smoke_cfg(root): the frozen headtohead/smoke_r4 and protocol/smoke_r5 SMOKE runs (read-only; smoke truth, never main
    truth) for the end-to-end score/decide test.
"""
import json
import os
import shutil
from pathlib import Path

import mlblib
from h2hlib.sim import DEV  # noqa: E402  (after mlblib, which puts h2hlib on the path)

ON_CPU = DEV == 'cpu'
CPU_ONLY = 'operational test with CPU fixtures and CPU worker processes; skipped when H2H_DEVICE=cuda'
LONG = os.environ.get('MLB_LONG_TESTS') == '1'
LONG_ONLY = 'long test (real worker processes on the CPU, several minutes); set MLB_LONG_TESTS=1 to run'

SMOKE_I5 = mlblib.H2H / 'smoke_r4'
SMOKE_I9 = mlblib.PROTO / 'smoke_r5'
TINY = {'dilres': dict(family='dilres', width=6, dilations=[1, 2, 1]), 'mpnn': dict(family='mpnn', width=6, steps=2)}
CONTRACT = dict(J2=0.0, sizes=[8, 16], T_wide=[1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0], fine_rel=[-0.02, 0.02], pilot_L=8, pilot_U=0.61,
                chains=4, burn_sweeps={'8': 40, '16': 40}, nframes={'8': 24, '16': 24}, quench=dict(Tq=2.2691853, chains=4, t_max=20))
SEL = dict(lr=[0.002], iters=[2], eval_every=2, val_frac=0.25, split_seed=20261020, expand_on_edge=True, criterion='rollout_val',
           rollout=dict(chains=2, burn=2, nrec=2))
PROTOCOLS = [dict(name='ramp', kind='linear', T_start=2.6, T_end=2.2, ramp_sweeps=12, hold_sweeps=4, rec_every=1),
             dict(name='cyc', kind='periodic', period=8, n_periods=3, rec_every=1, T_mid=2.27, amp=0.2)]


def tiny_ext(root):
    """(ext_i5, ext_i9) under root (created once per root)."""
    from h2hlib.contract import generate
    root = Path(root); e5 = root / 'ext_i5'; e9 = root / 'ext_i9'
    if not (e5 / 'contract' / 'contract.json').exists():
        generate(CONTRACT, e5 / 'contract')
        (e5 / 'pred').mkdir(parents=True, exist_ok=True)
        ec = dict(methods={'emu': dict(type='p2', seed=1, train_sizes=[8, 16], train_on_quench=True, quench_fraction=0.25, selection=SEL),
                           'emu_s2': dict(type='p2', seed=2, train_sizes=[8, 16], train_on_quench=True, quench_fraction=0.25, selection=SEL)},
                  targets=dict(sizes=[16, 24], Ts=[2.2, 2.3], chains=2, burn={'16': 6, '24': 6}, nrec={'16': 8, '24': 8},
                               quench=dict(sizes=[16], Tq=2.2691853, chains=3, t=[2, 4, 6, 10])))
        (e5 / 'cfg_effective.json').write_text(json.dumps(ec, indent=1))
        (e5 / 'pred' / 'eval_grid.json').write_text(json.dumps(dict(grid={'16': [2.2, 2.3], '24': [2.2, 2.25, 2.3]}, cross={}), indent=1))
        e9.mkdir(parents=True, exist_ok=True)
        ic = dict(contract=str((e5 / 'contract').resolve()), eval=dict(sizes=[16], chains=3, burn=4), protocols=PROTOCOLS,
                  kernels={'emu': {}}, primary=dict(protocol='cyc', L=16, metric='A_m_rel', pair=['emu', 'fss_t']))
        (e9 / 'cfg_effective.json').write_text(json.dumps(ic, indent=1))
    return e5, e9


def tiny_cfg(root, families=('dilres', 'mpnn'), seeds=(1, 2), **kw):
    root = Path(root); e5, e9 = tiny_ext(root)
    c = dict(lock_note='TEST FIXTURE (not a result)', i5_runs={'0': str(e5)}, i9_run=str(e9), i9_contract_seed=0, ref_method='emu',
             contract_seeds=[0], model_seeds=list(seeds), families={f: TINY[f] for f in families}, noise_grid=[0.0, 0.02],
             nboot=20, nboot_i9=20, decision={'i5_stat': 'E_m2_L24'}, ledger=str(root / 'LEDGER.txt'),
             exec=dict(fwd_chunk=0, ckpt_interval_s=1e9, device='cpu'))
    c.update(kw); return c


def smoke_cfg(root, families=('dilres', 'mpnn'), seeds=(1,), **kw):
    """Frozen smoke externals (read-only), tiny selection / rollout budget, CPU."""
    c = dict(lock_note='TEST FIXTURE e2e smoke (not a result)', i5_runs={'0': str(SMOKE_I5)}, i9_run=str(SMOKE_I9), i9_contract_seed=0,
             ref_method='emu', contract_seeds=[0], model_seeds=list(seeds), families={f: TINY[f] for f in families}, noise_grid=[0.0, 0.02],
             selection_override=dict(lr=[0.002], iters=[2], eval_every=2, criterion='rollout_val', rollout=dict(chains=2, burn=2, nrec=2)),
             i5_targets_override=dict(chains=2, burn={'32': 6, '48': 6}, nrec={'32': 8, '48': 8},
                                      quench=dict(sizes=[32, 48], Tq=2.2691853, chains=3, t=[2, 4, 6, 10, 16, 26, 40, 64, 100, 160, 250, 400])),
             i9_protocols=['kz_lin', 'hyst'], i9_eval_override=dict(chains=3, burn=4), smoke_allow_external_integrity_failure=True,
             nboot=20, nboot_i9=20, decision={'i5_stat': 'E_m2_L48'}, ledger=str(Path(root) / 'LEDGER.txt'),
             exec=dict(fwd_chunk=0, ckpt_interval_s=1e9, device='cpu'))
    c.update(kw); return c


def write_cfg(root, cfg, name='cfg.json'):
    p = Path(root) / name; p.write_text(json.dumps(cfg, indent=1)); return p


def copytree(a, b):
    shutil.copytree(a, b); return Path(b)
