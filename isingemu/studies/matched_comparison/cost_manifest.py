"""Job manifest and GPU-time estimate for a matched-comparison main configuration.

Usage: python cost_manifest.py CONFIG.json OUT_PREFIX     -> OUT_PREFIX.json / OUT_PREFIX.md

Jobs = contract seed x method (model seeds are separate methods) x target size, plus training (selection grid), quench
rollouts, GP-FSS / dynamic scaling M4 (CPU) and truth. Time = work / measured throughput, with the throughputs ASSUMED
below (measured on a shared GPU; source given per constant; m3 / m3c4 = 18- / 22-parameter parametric kernels, emu = the
emulator). The evaluation grid size per target size is
taken as the UPPER BOUND n_broad + n_dense + n_cross (the real grid is known only after the contract-based support scan).
Not included: retries, stationarity extensions (policy: factor 2 on burn+record for flagged cells), queueing.
"""
import json
import sys
from pathlib import Path

THROUGHPUT = dict(
    large_pilot_chain1728=1.16e7,   # large-size pilot C4r5 L128: 1728 chains x 5200 steps x 64^2 coarse sites / 3183 s
    measured_chain192=8.9e6,    # C4r5 L128 at the main chain count 192 on a dedicated GPU (default: conservative)
)
ASSUME = dict(
    emu_site_steps_per_s=THROUGHPUT['measured_chain192'],
    m3c4_rel_cost=.62,                # smoke L48: m3c4 224 s vs emu 362 s
    m3_rel_cost=.14,                  # smoke L48: m3 50 s vs emu 362 s
    truth_spin_updates_per_s=2.6e9,   # large-size pilot truth L128: 1728 chains x 104000 blocks x 2 sweeps x 128^2 / 2263 s
    # training incl. validation-NLL evaluation, measured in a smoke run (shared GPU):
    emu_train_s_per_1000_iters=515.,  # smoke emu: 309 s for candidates 200 + 400 iters
    m3_train_s_per_1000_iters=115.,   # smoke m3: 1310 s for 3 x (400 + 1500) iters
    m3c4_train_s_per_1000_iters=242., # smoke m3c4: 2759 s for 3 x (400 + 1500) iters
    edge_expansion_candidates=1,      # edge policy: at most one expansion round, assume 1 extra candidate per method
)


def main(cfg_path, prefix, throughput='measured_chain192'):
    ASSUME['emu_site_steps_per_s'] = THROUGHPUT[throughput]
    cfg = json.loads(Path(cfg_path).read_text()); tg = cfg['targets']; seeds = cfg.get('contract_seeds', [0]); jobs = []
    ngrid = len(tg['Ts']) + tg.get('n_dense', 9) + len(tg.get('crossing_pairs', [])) * tg.get('n_cross', 9)
    for cs in seeds:
        for name, mc in cfg['methods'].items():
            rel = 1. if mc['type'] == 'p2' else ASSUME['m3c4_rel_cost'] if mc.get('ar', 1) == 4 else ASSUME['m3_rel_cost']
            sel = mc.get('selection')
            per = ASSUME['emu_train_s_per_1000_iters'] if mc['type'] == 'p2' else ASSUME['m3c4_train_s_per_1000_iters'] if mc.get('ar', 1) == 4 else ASSUME['m3_train_s_per_1000_iters']
            cands = [(lr, it) for lr in sel['lr'] for it in sel['iters']] if sel else [(mc.get('lr'), mc['iters'])]
            cands += [('edge-expansion', 2 * max(c[1] for c in cands))] * ASSUME['edge_expansion_candidates'] if sel else []
            for lr, it in cands:   # one job per selection candidate
                jobs.append(dict(kind='train_candidate', contract_seed=cs, method=name, lr=lr, iters=it, gpu_h=it / 1000 * per / 3600))
                if sel and sel.get('criterion') == 'rollout_val':   # rollout_val criterion: rollout of every candidate on the validation entries
                    ro = sel['rollout']; nT = len(cfg['contract']['T_wide']) + len(cfg['contract']['fine_rel'])
                    work = sum(ro['chains'] * nT * (ro['burn'] + ro['nrec']) * (Lc // 2) ** 2 for Lc in (mc.get('train_sizes') or cfg['contract']['sizes']))
                    jobs.append(dict(kind='select_rollout', contract_seed=cs, method=name, lr=lr, iters=it, gpu_h=rel * work / ASSUME['emu_site_steps_per_s'] / 3600))
            for L in tg['sizes']:
                work = tg['chains'] * ngrid * (tg['burn'][str(L)] + tg['nrec'][str(L)]) * (L // 2) ** 2
                jobs.append(dict(kind='rollout_eq', contract_seed=cs, method=name, L=L, gpu_h=rel * work / ASSUME['emu_site_steps_per_s'] / 3600))
            if 'quench' in tg:
                q = tg['quench']
                for L in q['sizes']:
                    work = q['chains'] * (max(q['t']) // 2) * (L // 2) ** 2
                    jobs.append(dict(kind='rollout_quench', contract_seed=cs, method=name, L=L, gpu_h=rel * work / ASSUME['emu_site_steps_per_s'] / 3600))
        for L in tg['sizes']:
            work = tg['chains'] * ngrid * (tg['burn'][str(L)] + tg['nrec'][str(L)]) * 2 * L * L
            jobs.append(dict(kind='truth_eq', contract_seed=cs, L=L, gpu_h=work / ASSUME['truth_spin_updates_per_s'] / 3600))
    tot = sum(j['gpu_h'] for j in jobs); by = {}
    for j in jobs:
        by[j['kind']] = by.get(j['kind'], 0) + j['gpu_h']
    sc = sum(j['gpu_h'] for j in jobs if j['kind'] in ('rollout_eq', 'rollout_quench', 'select_rollout')); fixed = tot - sc
    alt = {k: fixed + sc * ASSUME['emu_site_steps_per_s'] / v for k, v in THROUGHPUT.items()}   # kernel-rollout jobs scale ~1/throughput
    out = dict(cfg=str(cfg_path), throughput_used=throughput, throughput_options=THROUGHPUT, total_gpu_h_by_throughput=alt, assumptions=ASSUME, eval_grid_upper_bound=ngrid, n_jobs=len(jobs), total_gpu_h=tot, by_kind=by, jobs=jobs,
               not_included=['retries', 'stationarity extensions (x2 for flagged cells)', 'queueing / sharing slowdown', 'temperature-gradient and driven-protocol studies'])
    Path(prefix + '.json').write_text(json.dumps(out, indent=1))
    lines = [f'# Matched-comparison job manifest for {cfg_path}', '', f'{len(jobs)} jobs, total {tot:.0f} GPU-h (6 GPUs: {tot / 6 / 24:.1f} days if perfectly packed)',
             f"throughput used: {throughput} = {ASSUME['emu_site_steps_per_s']:.3g} site-steps/s; totals under each option: " + ', '.join(f'{k} {v:.0f} GPU-h' for k, v in alt.items()), '',
             f'eval grid per size (upper bound): {ngrid}; contract seeds {seeds}', '', '| kind | GPU-h |', '|---|---|']
    lines += [f'| {k} | {v:.1f} |' for k, v in by.items()]
    lines += ['', 'assumptions:', ''] + [f'- {k} = {v}' for k, v in ASSUME.items()] + ['', f"not included: {out['not_included']}"]
    Path(prefix + '.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]))
