"""Learned-backbone baselines: runs the job list of mlb.plan_jobs(cfg) in dependency order, one job per process.

    python experiments/learned_backbones/run_study.py <stage|all> --config CFG --out OUT [--data-root D] [--device cpu|cuda]
        [--no-code-hash] [--matched-run DIR] [--protocols-run DIR]

Stages (job kinds, in this order): select, build, i5roll, i9roll, lock, score, decide. Each job runs as
`python mlb.py <job args> --cfg OUT/cfg_input.json --out OUT`. The configuration names the upstream matched-comparison
runs (i5_runs) and the driven-protocol run (i9_run; legacy identifiers: i5 = matched comparison, i9 = driven
protocols); the smoke configuration takes them from --matched-run and
--protocols-run (tokens ${MATCHED_RUN} and ${PROTOCOLS_RUN}), i.e. from smoke runs of those two studies."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isingemu import runner  # noqa: E402

STAGES = ['select', 'build', 'i5roll', 'i9roll', 'lock', 'score', 'decide']
STUDY = 'learned_backbones'


def main(argv=None):
    ap = runner.parser(STAGES)
    ap.add_argument('--matched-run', help='replaces ${MATCHED_RUN} in the configuration')
    ap.add_argument('--protocols-run', help='replaces ${PROTOCOLS_RUN} in the configuration')
    args = ap.parse_args(argv)
    text = Path(args.config).read_text()
    for tok, val in (('${MATCHED_RUN}', args.matched_run), ('${PROTOCOLS_RUN}', args.protocols_run)):
        if tok in text:
            if not val:
                raise SystemExit(f'the configuration uses {tok}: give --{tok[2:-1].lower().replace("_", "-")}')
            text = text.replace(tok, str(Path(val).resolve()))
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    src = out / 'cfg_source.json'
    if not src.exists() or src.read_text() != text:
        src.write_text(text)
    args.config = str(src)
    if args.lock_digest:
        print('note: this study has no truth stage of its own; --lock-digest is ignored', flush=True)
    out, cfg, cfg_path, env = runner.prepare(args)
    mlb = runner.script(STUDY, 'mlb.py')
    plan = subprocess.run([sys.executable, mlb, 'plan', '--cfg', str(cfg_path), '--out', str(out)], env=env, cwd=str(out),
                          capture_output=True, text=True)
    if plan.returncode != 0:
        sys.stderr.write(plan.stdout + plan.stderr)
        raise SystemExit('mlb.py plan failed')
    jobs = [ln.split() for ln in plan.stdout.splitlines() if ln.strip()]
    names = STAGES if args.stage == 'all' else [args.stage]
    steps = []
    for name in names:
        for j in jobs:
            if j[0] == name:
                extra = ['--no-code-hash'] if args.no_code_hash and name in ('lock', 'score', 'decide') else []
                steps.append((name, [mlb] + j + ['--cfg', str(cfg_path), '--out', str(out)] + extra))
    runner.run_steps(steps, out, env, args.dry_run)
    if 'decide' in names and not args.dry_run:
        d = json.loads((out / 'decision.json').read_text())
        print('decision status:', d.get('_status'), flush=True)


if __name__ == '__main__':
    main()
