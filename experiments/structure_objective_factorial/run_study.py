"""Structure x objective factorial: run every job of the configuration, one process per job, then the analysis.

  python experiments/structure_objective_factorial/run_study.py <stage|all> --config CONFIG --out OUT [--data-root D]

Stages (job kinds in dependency order): data, ref, truth, pre, fine, val, select, eval, evalsel, summarize. Each job runs as
`run.py OUT/cfg_input.json run --only <job> --exact --no-claim --root OUT`; the job store is OUT. The jobs need CUDA.
The gate scripts are separate commands (README.md)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import isingemu  # noqa: E402
from isingemu import runner  # noqa: E402

STUDY = 'structure_objective_factorial'
KINDS = ['data', 'ref', 'truth', 'pre', 'fine', 'val', 'select', 'eval', 'evalsel']
STAGES = KINDS + ['summarize']


def job_list(cfg):
    isingemu.use(STUDY)
    import run
    return [(n, j['kind']) for n, j in run.jobs(cfg).items()]


def build(names, args, out, cfg, cfg_path):
    jobs = job_list(cfg)
    run_py = runner.script(STUDY, 'run.py')
    steps = []
    for st in names:
        if st == 'summarize':
            steps.append((st, [runner.script(STUDY, 'summarize.py'), cfg_path, out]))
            continue
        for n, kind in jobs:
            if kind == st:
                steps.append((f'{st}:{n}', [run_py, cfg_path, 'run', '--only', n, '--exact', '--no-claim', '--root', out]))
    return steps


if __name__ == '__main__':
    runner.main(STAGES, build)
