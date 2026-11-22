"""Correlation length under periodic driving: plan, small, emu, baseline, lock, truth, score of driven_xi.py.

    python experiments/driven_correlation_length/run_study.py <stage|all> --config CFG --out OUT [--data-root D]
        [--device cpu|cuda] [--lock-digest HEX] [--no-code-hash]

small, emu and truth run driven_xi.py's worker with one local worker (claims under OUT/jobs); truth first writes the
TRUTH_GO gate after the lock preflight. The benchmark stage is not run: cfg stop_rule.bench names the locked
benchmark of the original run (<data root>/driven_correlation_length/bench/bench.json)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isingemu import runner  # noqa: E402

STAGES = ['plan', 'small', 'emu', 'baseline', 'lock', 'truth', 'score']
STUDY = 'driven_correlation_length'


def build(names, args, out, cfg, cfg_path):
    cli = runner.script(STUDY, 'driven_xi.py'); steps = []
    for s in names:
        extra = []
        if s == 'truth' and args.lock_digest:
            extra += ['--lock-digest', args.lock_digest]
        if s in ('truth', 'score') and args.no_code_hash:
            extra += ['--no-code-hash']
        steps.append((s, [cli, s, '--cfg', cfg_path, '--out', out] + extra))
    return steps


if __name__ == '__main__':
    runner.main(STAGES, build)
