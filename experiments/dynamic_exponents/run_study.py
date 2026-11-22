"""Dynamic exponents and memory: run the registered job list with dz.py, one process per job, then analyze_main.py.

  python experiments/dynamic_exponents/run_study.py <stage|all> --config CONFIG --out OUT [--data-root D] [--device cpu|cuda]

Stages: train, eq, quench (the job-list lines of that mode, in list order), analyze. Outputs: OUT/raw (series),
OUT/nets (nets trained by 'train' jobs; without train jobs the released nets are used), OUT/analysis (results_main.json,
RESULT_TABLE.md, expected_jobs_used.json)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isingemu import runner  # noqa: E402

STUDY = 'dynamic_exponents'
STAGES = ['train', 'eq', 'quench', 'analyze']


def main(argv=None):
    args = runner.parser(STAGES).parse_args(argv)
    out, cfg, cfg_path, env = runner.prepare(args)
    jobs = [j for j in cfg['jobs'] if j.strip()]
    (out / 'jobs.txt').write_text('\n'.join(jobs) + '\n')
    env.update({k: str(v) for k, v in cfg.get('env', {}).items()})
    env['DZ_RAW'] = str(out / 'raw')
    env['DZ_JOBS'] = str(out / 'jobs.txt')
    if any(j.split()[0] == 'train' for j in jobs):
        env['DZ_NETS'] = str(out / 'nets')
    names = STAGES if args.stage == 'all' else [args.stage]
    dz = runner.script(STUDY, 'dz.py')
    steps = []
    for st in names:
        if st == 'analyze':
            (out / 'analysis').mkdir(exist_ok=True)
            steps.append((st, [runner.script(STUDY, 'analyze_main.py'), out / 'analysis']))
        else:
            steps += [(f'{st}:{j}', [dz] + j.split()) for j in jobs if j.split()[0] == st]
    runner.run_steps(steps, out, env, args.dry_run)


if __name__ == '__main__':
    main()
