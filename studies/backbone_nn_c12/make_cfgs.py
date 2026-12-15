"""Writes the two configs of the NN contract 1 / 2 MPNN study (cfg_nc1.json, cfg_nc2.json) for the FROZEN
studies/ml_baselines/mlb.py (through nn_mlb.py -> backbone_j2_potts/j2_mlb.py). Run once before the freeze:
    python -B make_cfgs.py        (refuses to overwrite a config that differs unless --force)

Architecture, noise grid, model seeds, bootstrap counts and execution options are COPIED from the frozen N3 main config
(studies/ml_baselines/cfg_main.json; family 'mpnn' only) and asserted equal to it here. Training sizes, candidate
grid, rollout_val budget, chain split, protocols (all ten), chains and burn are NOT in these configs: mlb reads them from
the emulator runs' cfg_effective.json:
    i5 run (contract + emulator training / selection settings, method emu_s1): studies/headtohead/MAIN_OUT/s<k>
    i9 run (ten temperature protocols, emulator units emu / emu_s2 / emu_s3, classical baselines, reference):
                                                                               studies/protocol/REP_OUT_s<k>
These are the runs behind cs.rep.nn1 / nn2 and cs.tp.nn1 / nn2 (paper/numbers/sources/claim_scope.py DRIVE).
The 'g1' block keeps its name because the reused G1 code (j2_mlb.py, bq.py) reads it (expect_J2, mem_GiB, est_s,
max_gpu_h, smoke); 'nc' is this study's own block (PLAN.md).
"""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent; CN = H.parent
N3 = json.loads((CN / 'ml_baselines' / 'cfg_main.json').read_text())
PLAN = 'studies/backbone_nn_c12/PLAN.md r1'
CONTRACTS = (1, 2)
I5_RUN = '../headtohead/MAIN_OUT/s{k}'      # relative to studies/ml_baselines (mlb.rpath)
I9_RUN = '../protocol/REP_OUT_s{k}'
LEDGER = '../backbone_nn_c12/LOCK_LEDGER_GLOBAL.txt'
# Cost (PLAN.md section 9). Per contract, from N3's MEASURED MPNN job times on contract 0 (A6000, shared cards;
# ml_baselines/MAIN_OUT/timing: select 36 jobs 60.5 h, build 3 jobs 33.3 h, ten-protocol rollouts 30 jobs 234.7 h) =
# 328.6 GPU-h. This is the conservative estimate (G1's J2 MPNN jobs on dedicated cards took 0.3-0.5 of these times).
# Stop limit 1.5 x the estimate (resource rule, not a result rule).
EST_GPU_H = 328.6
MAX_GPU_H = round(1.5 * EST_GPU_H)
EST_S = dict(select_mpnn=round(1.68 * 3600), build_mpnn=round(11.09 * 3600))      # N3 means per job (stall watchdog)
# planned peak GPU memory per job (GiB): N3's GPU-measured peaks (cfg_main.json mem_estimates_GiB); chain count 1320 = N3
MEM = dict(train_mpnn=N3['mem_estimates_GiB']['train_mpnn'], roll_mpnn=N3['mem_estimates_GiB']['i9_mpnn'])


def alias(k):
    return f'n{k}mpnn'


def nc(k):
    a = alias(k)
    return dict(lock_note=f'backbone_nn_c12: N3 MPNN on the NN contract {k} ({PLAN})',
                i5_runs={str(k): I5_RUN.format(k=k)}, i9_run=I9_RUN.format(k=k), i9_contract_seed=k, ref_method='emu_s1',
                contract_seeds=[k], model_seeds=list(N3['model_seeds']), families={a: json.loads(json.dumps(N3['families']['mpnn']))},
                noise_grid=list(N3['noise_grid']), nboot=N3['nboot'], nboot_i9=N3['nboot_i9'], ledger=LEDGER,
                exec=dict(fwd_chunk={a: N3['exec']['fwd_chunk']['mpnn']}, ckpt_interval_s=N3['exec']['ckpt_interval_s'], device='cuda'),
                g1=dict(task=f'nc{k}', plan=PLAN, expect_J2=0.0, max_gpu_h=MAX_GPU_H, est_gpu_h=EST_GPU_H, mem_GiB=dict(MEM), est_s=dict(EST_S),
                        note='block name kept for the reused G1 code (j2_mlb.py check_cfg reads expect_J2 / smoke; bq.plan_j2 reads mem_GiB / est_s / '
                             'max_gpu_h). The NN contracts have J2 = 0.0 in contract.json.'),
                nc=dict(study='backbone_nn_c12', contract=k, expect_i5_run=f'studies/headtohead/MAIN_OUT/s{k}',
                        expect_i9_run=f'studies/protocol/REP_OUT_s{k}', unit_alias=a,
                        reference_note='i5_runs = the run that holds the NN contract and the emulator (AR4-RF5, variant C4r5) training / '
                                       'selection settings (method ref_method); i9_run = the ten-protocol run whose emulator units (emu, emu_s2, '
                                       'emu_s3), classical baselines and reference our units are scored against (claim_scope.py DRIVE nn1 / nn2).',
                        alias_note=f'family key {a} is an alias of the N3 family mpnn (the "family" field): unit names {a}_s<j> (= RNG labels '
                                   'of the evaluation rollouts and file prefixes) are unique to this study and contract.'))


def main():
    assert N3['families']['mpnn'] == dict(family='mpnn', width=32, steps=7, compile=True), N3['families']
    assert N3['noise_grid'] == [0.0, 0.02] and N3['model_seeds'] == [1, 2, 3] and N3['exec']['fwd_chunk']['mpnn'] == 0
    out = {f'cfg_nc{k}.json': nc(k) for k in CONTRACTS}
    for n, c in out.items():
        p = H / n; txt = json.dumps(c, indent=1) + '\n'
        if p.exists() and p.read_text() != txt and '--force' not in sys.argv:
            raise SystemExit(f'{n} exists and differs (use --force before the freeze only)')
        if not p.exists() or p.read_text() != txt:
            p.write_text(txt); print('wrote', n)
        else:
            print('unchanged', n)


if __name__ == '__main__':
    main()
