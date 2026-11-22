"""Matched comparison: run the pipeline of `h2h.py` stage by stage, one process per job, in the production job order.

Per contract seed k (output OUT/contract<k>): contract; classical; select (one process per method and (lr, iters)
candidate); expand (one process per method); kernels (one process per method and part eq<L> / quench); lock; truth;
score. Then aggregate over all contract seeds into OUT/aggregate.

    python experiments/matched_comparison/run_study.py all --config experiments/matched_comparison/configs/main.json --out OUT
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isingemu import runner  # noqa: E402

STAGES = ['contract', 'classical', 'select', 'expand', 'kernels', 'lock', 'truth', 'score', 'aggregate']


def build(names, args, out, cfg, cfg_path):
    h2h = runner.script('matched_comparison', 'h2h.py')
    seeds = args.contract_seeds if args.contract_seeds is not None else cfg.get('contract_seeds', [0])
    tg = cfg['targets']
    parts = [f'eq{L}' for L in tg['sizes']] + (['quench'] if 'quench' in tg else [])
    steps = []
    for k in seeds:
        base = ['--cfg', cfg_path, '--out', out / f'contract{k}', '--contract-seed', k]
        for st in names:
            tag = f'contract{k} {st}'
            if st in ('contract', 'classical', 'lock'):
                steps.append((tag, [h2h, st] + base))
            elif st == 'select':
                for m, mc in cfg['methods'].items():
                    sel = mc.get('selection')
                    if not sel:
                        continue
                    for lr in sel['lr']:
                        for it in sel['iters']:
                            steps.append((f'{tag} {m} {lr:g},{it}', [h2h, 'select'] + base + ['--only', m, '--candidate', f'{lr},{it}']))
            elif st == 'expand':
                for m, mc in cfg['methods'].items():
                    if mc.get('selection'):
                        steps.append((f'{tag} {m}', [h2h, 'select'] + base + ['--only', m, '--candidate', 'expand']))
            elif st == 'kernels':
                for m in cfg['methods']:
                    for part in parts:
                        steps.append((f'{tag} {m} {part}', [h2h, 'kernels'] + base + ['--only', m, '--part', part]))
            elif st == 'truth':
                steps.append((tag, [h2h, 'truth'] + base + (['--lock-digest', args.lock_digest] if args.lock_digest else [])))
            elif st == 'score':
                steps.append((tag, [h2h, 'score'] + base + (['--no-code-hash'] if args.no_code_hash else [])))
    if 'aggregate' in names:
        steps.append(('aggregate', [h2h, 'aggregate', '--outs'] + [out / f'contract{k}' for k in seeds] + ['--out', out / 'aggregate']))
    return steps


def main(argv=None):
    ap = runner.parser(STAGES)
    ap.add_argument('--contract-seeds', type=int, nargs='*', default=None, help='subset of the configured contract seeds')
    args = ap.parse_args(argv)
    out, cfg, cfg_path, env = runner.prepare(args)
    names = list(STAGES) if args.stage == 'all' else [args.stage]
    runner.run_steps(build(names, args, out, cfg, cfg_path), out, env, args.dry_run)


if __name__ == '__main__':
    main()
