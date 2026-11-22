"""Temperature gradient: run `inh.py` stage by stage, one process per job, in the production order.

Per contract k (output OUT/contract<k>): kernels (one process per kernel), classical, lock, truth, score, decision
(the preregistered per-contract decision, contract_decision.py). Then pooled (pooled_decision.py over contracts 0, 1, 2
-> OUT/pooled_decision.json; only when all three contracts are run).
Contract 0 uses --config; contract k > 0 uses the sibling replication config (main.json -> contract<k>.json,
<name>.json -> <name>_contract<k>.json) when it exists, else --config.

    python experiments/temperature_gradient/run_study.py all --config experiments/temperature_gradient/configs/main.json \\
        --out OUT --contracts 0 1 2
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isingemu import runner  # noqa: E402

STUDY, CLI = 'temperature_gradient', 'inh.py'
STAGES = ['kernels', 'classical', 'lock', 'truth', 'score', 'decision', 'pooled']


def contract_configs(args, out, cfg_path, contracts, root):
    """{k: expanded config path}; contract 0 = --config; k > 0 = the sibling replication config if present
    (main.json -> contract<k>.json, <name>.json -> <name>_contract<k>.json), else --config."""
    src = Path(args.config).resolve(); res = {}
    for k in contracts:
        sib = src.with_name(f'contract{k}.json' if src.stem == 'main' else f'{src.stem}_contract{k}.json')
        if k == 0 or not sib.exists():
            res[k] = cfg_path
        else:
            p = out / f'cfg_input_contract{k}.json'
            p.write_text(json.dumps(runner.expand(json.loads(sib.read_text()), root), indent=1))
            res[k] = p
    return res


def protocol_steps(study, cli, names, args, runs):
    """runs: {k: (config path, output dir)} -> list of (stage, argv) for the protocol pipeline."""
    s = runner.script(study, cli); dec = runner.script(study, 'contract_decision.py'); steps = []
    for k, (cp, o) in runs.items():
        cfg = json.loads(Path(cp).read_text()); base = ['--cfg', cp, '--out', o]; tag = f'contract{k}'
        for st in names:
            if st == 'kernels':
                steps += [(f'{tag} kernels {n}', [s, 'kernels'] + base + ['--only', n]) for n in cfg['kernels']]
            elif st in ('classical', 'lock'):
                steps.append((f'{tag} {st}', [s, st] + base))
            elif st == 'truth':
                steps.append((f'{tag} truth', [s, 'truth'] + base + (['--lock-digest', args.lock_digest] if args.lock_digest else [])))
            elif st == 'score':
                steps.append((f'{tag} score', [s, 'score'] + base + (['--no-code-hash'] if args.no_code_hash else [])))
            elif st == 'decision':
                steps.append((f'{tag} decision', [dec, o] + (['--no-code-hash'] if args.no_code_hash else [])))
    return steps


def pooled_step(study, runs, out, args, script='pooled_decision.py'):
    if sorted(runs) != [0, 1, 2]:
        print('pooled: skipped (needs contracts 0, 1, 2 in this run)', flush=True)
        return []
    return [('pooled', [runner.script(study, script)] + [runs[k][1] for k in (0, 1, 2)] + ['--out', out / 'pooled_decision.json']
             + (['--no-code-hash'] if args.no_code_hash else []))]


def main(argv=None):
    ap = runner.parser(STAGES)
    ap.add_argument('--contracts', type=int, nargs='*', default=[0], help='contract seeds to run (default 0)')
    args = ap.parse_args(argv)
    out, cfg, cfg_path, env = runner.prepare(args)
    names = list(STAGES) if args.stage == 'all' else [args.stage]
    cps = contract_configs(args, out, cfg_path, args.contracts, env['ISEMU_DATA'])
    runs = {k: (cps[k], out / f'contract{k}') for k in args.contracts}
    steps = protocol_steps(STUDY, CLI, names, args, runs)
    if 'pooled' in names:
        steps += pooled_step(STUDY, runs, out, args)
    runner.run_steps(steps, out, env, args.dry_run)


if __name__ == '__main__':
    main()
