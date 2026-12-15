"""Writes the four G1 configs (cfg_j2_s0/1/2.json for the frozen mlb.py, cfg_potts.json for pbb.py). Run once before the
freeze:  python -B make_cfgs.py   (refuses to overwrite a config that differs unless --force).

Architectures, noise grid, bootstrap counts and execution options are COPIED from the frozen N3 main config
(studies/ml_baselines/cfg_main.json) and asserted equal to it here, so the backbones are the N3 backbones.
Training sizes, candidate grid, rollout_val budget, chain split, protocols, chains and burn are NOT in these configs:
the code reads them from the external runs' cfg_effective.json (the emulator's own settings).
"""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent; CN = H.parent
N3 = json.loads((CN / 'ml_baselines' / 'cfg_main.json').read_text())
PLAN = 'studies/backbone_j2_potts/PLAN.md r2'
J2_PROTOCOLS = ['hyst', 'hystslow']      # PLAN.md section 3 (scope A); None = every protocol of the J2 protocol run (scope B)
# J2 cost (PLAN.md 9): N3's measured job times (A6000, shared cards) x 1.3 for the A5000 cards; stop limit 1.5 x that.
A5000_FACTOR = 1.3
J2_EST_GPU_H = 400. * A5000_FACTOR       # per contract, scope A
J2_MAX_GPU_H = round(1.5 * J2_EST_GPU_H)
J2_EST_S = dict(select_dilres=round(1.55 * 3600 * A5000_FACTOR), select_mpnn=round(1.68 * 3600 * A5000_FACTOR),
                build_dilres=round(7.94 * 3600 * A5000_FACTOR), build_mpnn=round(11.09 * 3600 * A5000_FACTOR))
# planned peak GPU memory per job (GiB; PLAN.md section 9.1): J2 = N3's GPU-measured peaks (cfg_main.json mem_estimates_GiB),
# rollouts x 1.5 for 1980 chains; Potts = CPU probe (mem_probe_cpu.json) calibrated by the NN models, WITH chunked
# activation checkpointing in training. To be replaced by bench_potts.py GPU peaks before the freeze.
J2_MEM = dict(train_dilres=14, train_mpnn=9, roll_dilres=5, roll_mpnn=11)
POTTS_MEM = dict(train_dilres=4, train_mpnn=6, roll_dilres=3, roll_mpnn=4)   # CPU-derived estimate, used until measured
BENCH = H / 'bench_a5000.json'   # bench_potts.py bench.json from an A5000 card (PLAN.md 11): freeze precondition (run_g1.sh)
POTTS_TRAIN_CKPT_SITES = 16384   # exec.train_ckpt_sites: about 113 chains of the L = 24 entry per checkpointed chunk
POTTS_MAX_GPU_H_PROVISIONAL = 2250.      # until the bench record exists (then 1.5 x the bench-based estimate)


def fam(kind):
    return json.loads(json.dumps(N3['families'][kind]))


def j2(k):
    d, m = f'j{k}dilres', f'j{k}mpnn'
    c = dict(lock_note=f'G1 backbone_j2_potts: N3 backbones on the J2 = 0.5 contract {k} ({PLAN})',
             i5_runs={str(k): f'../protocol_j2/C_OUT/s{k}'}, i9_run=f'../protocol_j2/I9_OUT_s{k}', i9_contract_seed=k, ref_method='emu_s1',
             contract_seeds=[k], model_seeds=list(N3['model_seeds']), families={d: fam('dilres'), m: fam('mpnn')}, noise_grid=list(N3['noise_grid']),
             nboot=N3['nboot'], nboot_i9=N3['nboot_i9'], ledger='../backbone_j2_potts/LOCK_LEDGER_GLOBAL.txt',
             exec=dict(fwd_chunk={d: N3['exec']['fwd_chunk']['dilres'], m: N3['exec']['fwd_chunk']['mpnn']},
                       ckpt_interval_s=N3['exec']['ckpt_interval_s'], device='cuda'),
             g1=dict(task=f'j2s{k}', plan=PLAN, expect_J2=0.5, max_gpu_h=J2_MAX_GPU_H, est_gpu_h=J2_EST_GPU_H, mem_GiB=dict(J2_MEM), est_s=dict(J2_EST_S),
                     reference_note='EMULATOR ENTRY: i5_runs = the run that holds the contract and the emulator training / selection settings '
                                    '(method ref_method); i9_run = the protocol run whose emulator units (emu, emu_s2, emu_s3), classical baselines and '
                                    'reference our units are scored against. If the main emulator structure is replaced, point both at the new runs.',
                     alias_note=f'family keys {d}, {m} are aliases of the N3 families dilres, mpnn (the "family" field): unit names (= RNG labels of the '
                                'evaluation rollouts and file prefixes) are unique to this study and this contract.'))
    if J2_PROTOCOLS:
        c['i9_protocols'] = list(J2_PROTOCOLS)
    return c


def potts():
    return dict(name='G1 backbone_j2_potts, Potts task: N3 backbones on the 3-state Potts contract', plan=PLAN,
                lock_note=f'N3 backbones on the Potts contract ({PLAN})',
                reference=dict(eq_run='../potts/MAIN_OUT_eq', proto_run='../potts/MAIN_OUT_proto', ref_method='emu_s1',
                               emu_of_seed={'1': 'emu', '2': 'emu_s2', '3': 'emu_s3'},
                               note='EMULATOR ENTRY: eq_run = contract + the emulator training / selection settings (method ref_method, incl. its '
                                    'structure variant / hidden for the parameter budget; n_params may be given instead); proto_run = protocols, chains, '
                                    'burn, emulator and classical predictions and the reference. If the main emulator structure is replaced, point '
                                    'both at the new runs.'),
                model_seeds=list(N3['model_seeds']), families={'pdilres': fam('dilres'), 'pmpnn': fam('mpnn')}, noise_grid=list(N3['noise_grid']),
                param_budget_rel=0.25, nboot=N3['nboot_i9'], ledger='LOCK_LEDGER_GLOBAL.txt',
                exec=dict(device='cuda', ckpt_every_s=900.0, max_sites=None, train_ckpt_sites=POTTS_TRAIN_CKPT_SITES), **potts_bench(),
                alias_note='family keys pdilres, pmpnn are aliases of the N3 families (the "family" field): unit names (= RNG labels of the evaluation '
                           'rollouts and file prefixes) are unique to this study.')


def potts_bench():
    """Memory plan, expected job times, GPU-hour estimate and stop limit of the Potts task. From the A5000 bench record
    (bench_potts.py bench.json copied to bench_a5000.json) if present, else the provisional CPU-derived values with
    bench_status 'missing' (run_g1.sh refuses production then)."""
    import hashlib
    if not BENCH.exists():
        return dict(mem_GiB=dict(POTTS_MEM), mem_note='estimate (CPU probe, mem_probe_cpu.json); bench missing', bench_status='missing',
                    max_gpu_h=POTTS_MAX_GPU_H_PROVISIONAL)
    b = json.loads(BENCH.read_text()); rows = {(r['model'], r['phase']): r for r in b['rows']}
    if b.get('tiny') or any(v is None for v in b['mem_plan'].values()) or set(b['mem_plan']) != set(POTTS_MEM):
        raise SystemExit(f'{BENCH.name}: not a complete production bench (tiny, or a phase failed: see its rows)')
    cards = {r.get('card') for (m, _), r in rows.items() if m != 'emulator'}
    if not all(c and 'A5000' in c for c in cards):
        raise SystemExit(f'{BENCH.name}: measured on {cards}, not on an A5000')
    pc = json.loads((CN / 'potts' / 'MAIN_OUT_proto' / 'cfg_effective.json').read_text()); pe = json.loads((CN / 'potts' / 'MAIN_OUT_eq' / 'cfg_effective.json').read_text())
    sel = pe['methods']['emu_s1']['selection']; n_noise = len(N3['noise_grid']); n_lr = len(sel['lr']); its = list(sel['iters']); ee = sel['eval_every']
    it_base = n_lr * sum(its); it_exp = 2 * max(its)                         # base grid + one edge expansion (<= 2 candidates)
    ev_base = n_lr * sum(i // ee + 1 for i in its); ev_exp = 2 * (2 * max(its) // ee + 1)
    tsz = pe['methods']['emu_s1']['train_sizes']   # held-out NLL: every 3rd frame of every validation entry (eq + quench per training size)
    nframes = sum(int(pe['contract']['nframes'][str(L)]) for L in tsz) // 3 + len(tsz) * (int(pe['contract']['quench']['t_max']) // 2) // 3
    est_s, gpu_h = {}, 0.
    for al, ar in FAMS_POTTS.items():
        f = ar['family']; t = rows[(al, 'train')]['seconds_per_iteration']; v = rows[(al, 'val')]['seconds_per_frame']
        rv = rows[(al, 'rollval')]['seconds_per_step']; ro = rows[(al, 'roll')]['seconds_per_step']
        n_cands = n_lr * len(its) + 2; rv_steps = n_cands * (sel['rollout']['burn'] + sel['rollout']['nrec']) * 2   # 2 equilibrium validation entries
        cand = max(its) * t + (max(its) // ee + 1) * nframes * v                # one select job (4000 iterations + its evaluations)
        build = it_exp * t + ev_exp * nframes * v + rv_steps * rv               # expansion training + rollout_val of every candidate
        p = pc['protocols'][0]; roll = (int(p.get('burn', pc['eval']['burn'])) + int(p['n_periods']) * int(p['period']) // 2) * ro
        est_s[f'select_{f}'] = round(cand); est_s[f'build_{f}'] = round(build)
        unit = n_noise * ((it_base) * t + ev_base * nframes * v) + n_noise * build + roll
        gpu_h += len(N3['model_seeds']) * unit / 3600
    return dict(mem_GiB={k: int(v) for k, v in b['mem_plan'].items()}, mem_note=f'measured on an A5000 (bench_potts.py), {BENCH.name}',
                bench_status='measured', bench_sha256=hashlib.sha256(BENCH.read_bytes()).hexdigest(), est_s=est_s, est_gpu_h=round(gpu_h, 1),
                max_gpu_h=round(1.5 * gpu_h, 1))


FAMS_POTTS = None


CHECK_DIR = 'SCRATCH_cudacheck'   # PLAN.md 11.2: scratch outputs and ledger of the cuda-identity check (never the production ledgers)


def check_cfgs(j2c, pc):
    """Real-shape but short production configs for the cuda-identity check (PLAN.md 11.2): the real contracts, training
    data, emulator settings, external runs and output structure; one seed, one noise level, one candidate (40 iterations),
    a short rollout_val; J2: protocol 'pulse' with 66 chains; Potts: 'hyst' with 12 chains. Unit names differ from
    production (prefix c). Outputs and the task ledger are in SCRATCH_cudacheck/."""
    sel = dict(lr=[0.002], iters=[40], eval_every=40, expand_on_edge=False, rollout=dict(chains=8, burn=20, nrec=40))
    j = json.loads(json.dumps(j2c)); fams = {f'c{k}': v for k, v in j['families'].items()}
    j.update(lock_note='G1 cuda-identity check (PLAN.md 11.2; not a result)', families=fams, model_seeds=[1], noise_grid=[0.0], selection_override=sel,
             i9_protocols=['pulse'], i9_eval_override=dict(chains=66), nboot=20, nboot_i9=20, ledger=f'../backbone_j2_potts/{CHECK_DIR}/LEDGER.txt')
    j['exec'] = dict(j['exec'], fwd_chunk={f'c{k}': v for k, v in j['exec']['fwd_chunk'].items()})
    j['g1'] = dict(j['g1'], smoke=True, task='check_j2', max_gpu_h=20)
    q = json.loads(json.dumps(pc)); q.update(name='G1 cuda-identity check, Potts (PLAN.md 11.2; not a result)', smoke=True, lock_note='cuda-identity check',
                                             families={f'c{k}': v for k, v in pc['families'].items()}, model_seeds=[1], noise_grid=[0.0],
                                             selection_override=sel, eval_override=dict(chains=12), nboot=20, max_gpu_h=20,
                                             ledger=f'{CHECK_DIR}/LEDGER.txt')
    q['reference'] = dict(q['reference'], emu_of_seed={'1': 'emu'})
    return j, q


def main():
    global FAMS_POTTS
    FAMS_POTTS = {'pdilres': fam('dilres'), 'pmpnn': fam('mpnn')}
    assert N3['families']['dilres'] == dict(family='dilres', width=28, dilations=[1, 2, 4, 8, 4, 2, 1]), N3['families']
    assert N3['families']['mpnn'] == dict(family='mpnn', width=32, steps=7, compile=True), N3['families']
    assert N3['noise_grid'] == [0.0, 0.02] and N3['model_seeds'] == [1, 2, 3]
    out = {f'cfg_j2_s{k}.json': j2(k) for k in (0, 1, 2)}; out['cfg_potts.json'] = potts()
    out['cfg_check_j2.json'], out['cfg_check_potts.json'] = check_cfgs(out['cfg_j2_s0.json'], out['cfg_potts.json'])
    for n, c in out.items():
        p = H / n; txt = json.dumps(c, indent=1) + '\n'
        if p.exists() and p.read_text() != txt and '--force' not in sys.argv:
            raise SystemExit(f'{n} exists and differs (use --force before the freeze only)')
        p.write_text(txt); print('wrote', n)


if __name__ == '__main__':
    main()
