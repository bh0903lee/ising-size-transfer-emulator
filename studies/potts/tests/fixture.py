"""Tiny CPU fixture of the real pipeline (configs + the smoke contract). Plumbing only.

make(root) writes root/cfg_eq.json and returns (cfg_eq_path, eq_out). proto_cfg(root, eq_out) writes root/cfg_proto.json with the verified
net hashes of the EQ selection (smoke: true -> no precal binding)."""
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


TINY_CONTRACT = dict(sizes=[8, 16, 24], fine_rel=[-0.03, -0.01, 0.01, 0.03], pilot_Ls=[8, 16], chains=12,
                     burn_sweeps={'8': 200, '16': 200, '24': 200}, nframes={'8': 200, '16': 200, '24': 200},
                     quench=dict(Tq=0.9949729, chains=12, t_max=40), seed=0)


def eq_cfg():
    base = json.loads((HERE / 'cfg_smoke.json').read_text())
    sel = dict(lr=[0.002, 0.005], iters=[4, 8], eval_every=8, val_frac=0.25, split_seed=20261020, expand_on_edge=True,
               criterion='rollout_val', rollout=dict(chains=3, burn=4, nrec=8))
    m = lambda s: dict(type='potts_emu', variant='AR4-RF5', hidden=8, seed=s, train_sizes=[16], train_on_quench=True,
                       quench_fraction=0.25, selection=sel)
    return dict(target_name='POTTSfixture', lock_note='test fixture (plumbing only)', contract=base['contract'],
                methods={'emu_s1': m(1), 'emu_s2': m(2)},
                targets=dict(sizes=[8, 12], Ts=base['targets']['Ts'], chains=6, burn={'8': 4, '12': 4}, nrec={'8': 8, '12': 8},
                             crossing_pairs=[[8, 12]], focus_T=0.9949729, n_dense=3, n_cross=3, support_scan=dict(n=201, pad=0.01)),
                gpfss_method='all', gpfss_relative_window=0.08, nboot=20, score_ref='emu_s1',
                stationarity=dict(tol_m2=0.05, tol_U4=0.02, tol_group_sd=0.06), penalty=dict(m2=1.0, U4=1.0))


def make(root, contract_src=HERE / 'smoke_eq' / 'contract'):
    """contract_src: the smoke contract (real Potts data from the smoke run; its cfg = cfg_smoke.json contract) is copied,
    so the eq:contract job is complete from the start (generating a contract big enough for the GP-FSS mixing gates on
    CPU is slower than the rest of the fixture). contract_src=None: the eq:contract job generates TINY_CONTRACT (too few
    frames for the GP-FSS gates: the runner then stops 'blocked' at eq:classical - used as the exhausted-job case)."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True); eo = root / 'eq'
    if contract_src is not None and not (eo / 'contract').exists():
        shutil.copytree(contract_src, eo / 'contract')
    c = eq_cfg()
    if contract_src is None:
        c['contract'] = dict(TINY_CONTRACT, T_wide=json.loads((HERE / 'cfg_main_draft.json').read_text())['contract']['T_wide'])
    p = root / 'cfg_eq.json'; p.write_text(json.dumps(c, indent=1)); return p, eo


def proto_cfg(root, eo, net_sha):
    root = Path(root)
    c = dict(lock_note='test fixture protocol (plumbing only)', smoke=True, eq_run=os.path.relpath(eo, HERE),
             kernels={'emu': 'emu_s1', 'emu_s2': 'emu_s2'}, replication_methods=['emu', 'emu_s2'], net_sha256=net_sha,
             protocols=[dict(name='hyst', kind='periodic', T_mid=0.995, amp=0.1096, period=8, n_periods=6, rec_every=2, burn=4, window_start=2)],
             eval=dict(sizes=[8], chains=6, burn=4), tierB=dict(chains=6),
             periodic=dict(min_cycles=3, delta_cycle=0.05, delta_window=0.1, delta_phase=0.15, area_floor=0.005, nb=20),
             primary=dict(protocol='hyst', L=8, metric='A_m_rel', pair=['emu', 'fss_t']), gpfss_relative_window=0.25, gpfss_method='all',
             nboot=20, precal=dict(sizes=[8], chains=[6], n_rep=1, schedule=[6], max_tries=1, accept_chains=6, verify_reps=0))
    p = root / 'cfg_proto.json'; p.write_text(json.dumps(c, indent=1)); return p, root / 'proto'
