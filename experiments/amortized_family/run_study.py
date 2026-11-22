"""Amortized family emulator: runs the stages of run.py in production order, each in a fresh process.

    python experiments/amortized_family/run_study.py all --config experiments/amortized_family/configs/main.json --out OUT

Order: design, tref, tref_gate (tref_gate.py OUT, fails if a system's Tref is not refined), data, train, eval, fss,
ctxcurve, summary. The gate is skipped when the config sets tref.on_fail = "exclude" (run.py then lists the excluded
systems in excluded.json). All outputs go to OUT (the config's "out" key is overridden)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import isingemu  # noqa: E402
from isingemu import runner  # noqa: E402

STUDY = 'amortized_family'
STAGES = ['design', 'tref', 'tref_gate', 'data', 'train', 'eval', 'fss', 'ctxcurve', 'summary']


def build(names, args, out, cfg, cfg_path):
    steps = []
    for st in names:
        if st == 'tref_gate':
            if cfg['tref'].get('on_fail', 'abort') == 'exclude':  # systems were excluded explicitly (excluded.json)
                continue
            steps.append((st, [runner.script(STUDY, 'tref_gate.py'), out]))
        else:
            steps.append((st, [runner.script(STUDY, 'run.py'), cfg_path, st, '--out', out]))
    return steps


if __name__ == '__main__':
    runner.main(STAGES, build)
