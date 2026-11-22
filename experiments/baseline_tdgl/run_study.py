"""TDGL baseline (post-hoc, exploratory): run `tdgl_pipeline.py` stage by stage, one process per job.

Output: OUT/contract0. Stages: targets, fit, predict (one process per protocol), lock, verify, score. The score stage reads the reference
driven-protocols run named by the config key 'ref_dir' (default ${DATA}/driven_protocols/contract0); --ref-dir
replaces it (e.g. a driven-protocols smoke output).

    python experiments/baseline_tdgl/run_study.py all --config experiments/baseline_tdgl/configs/main.json --out OUT
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isingemu import runner  # noqa: E402

STAGES = ['targets', 'fit', 'predict', 'lock', 'verify', 'score']


def build(names, args, out, cfg, cfg_path):
    s = runner.script('baseline_tdgl', 'tdgl_pipeline.py'); base = ['--cfg', cfg_path, '--out', out / 'contract0']; steps = []
    for st in names:
        if st == 'predict':
            steps += [(f"predict {p['name']}", [s, 'predict'] + base + ['--only', p['name']]) for p in cfg['protocols']]
        elif st in ('verify', 'score'):
            steps.append((st, [s, st] + base + (['--no-code-hash'] if args.no_code_hash else [])))
        else:
            steps.append((st, [s, st] + base))
    return steps


def main(argv=None):
    ap = runner.parser(STAGES)
    ap.add_argument('--ref-dir', default=None, help='reference driven-protocols run directory (replaces cfg ref_dir)')
    args = ap.parse_args(argv)
    out, cfg, cfg_path, env = runner.prepare(args)
    if args.ref_dir:
        cfg['ref_dir'] = str(Path(args.ref_dir).resolve())
        cfg_path = out / 'cfg_input_ref.json'; cfg_path.write_text(json.dumps(cfg, indent=1))
    names = list(STAGES) if args.stage == 'all' else [args.stage]
    runner.run_steps(build(names, args, out, cfg, cfg_path), out, env, args.dry_run)


if __name__ == '__main__':
    main()
