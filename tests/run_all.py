"""Run every test folder, one process per folder (the studies reuse module names such as `run`, so they cannot share
one interpreter).

    python tests/run_all.py [folder ...]

Each folder runs as `python -m unittest discover -s tests/<folder> -t .` with the repository on PYTHONPATH; then
`tests.test_imports` and, if present, the tests of the verification package. `ISEMU_DEVICE` defaults to `cpu` (tests
that need CUDA are skipped); data are read from `$ISEMU_DATA`, else `data/store`, else `results/`. Tests that need
files of the verification archive skip when those are absent; slow CPU tests run only with `ISEMU_SLOW_TESTS=1`.
A summary table (tests run, skipped, failed, seconds per folder) is printed at the end."""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def units(names=None):
    folders = sorted(p.name for p in (REPO / 'tests').iterdir() if p.is_dir() and (p / '__init__.py').exists())
    out = [(n, ['-m', 'unittest', 'discover', '-s', f'tests/{n}', '-t', '.']) for n in folders if not names or n in names]
    if not names:
        out.append(('test_imports', ['-m', 'unittest', 'tests.test_imports']))
        if (REPO / 'verify' / 'tests').is_dir():
            out.append(('verify', ['-m', 'unittest', 'discover', '-s', 'verify/tests', '-t', '.']))
    return out


SUMMARY = []


def run(name, argv):
    """Run one unit, echo its output and record (name, tests run, skipped, failures + errors, seconds)."""
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.setdefault('ISEMU_DEVICE', 'cpu')
    env.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    t0 = time.time()
    r = subprocess.run([sys.executable] + argv, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout, end='', flush=True)
    ran = re.search(r'^Ran (\d+) tests?', r.stdout, re.M)
    verdict = re.findall(r'^(?:OK|FAILED)(?: \(.*\))?$', r.stdout, re.M)
    count = lambda key: sum(int(x) for x in re.findall(key + r'=(\d+)', verdict[-1] if verdict else ''))
    SUMMARY.append((name, int(ran.group(1)) if ran else 0, count('skipped'), count('failures') + count('errors'), time.time() - t0))
    return r.returncode


def main(names):
    failed = []
    for name, argv in units(names):
        print(f'=== {name}', flush=True)
        if run(name, argv) != 0:
            failed.append(name)
    print(f"\n{'folder':32s} {'run':>5s} {'skipped':>8s} {'failed':>7s} {'seconds':>8s}")
    for name, ran, skipped, bad, sec in SUMMARY:
        print(f'{name:32s} {ran:5d} {skipped:8d} {bad:7d} {sec:8.0f}')
    print('FAILED: ' + ', '.join(failed) if failed else 'ALL TEST FOLDERS PASSED')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
