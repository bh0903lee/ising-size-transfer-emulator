"""Shared driver of the `experiments/<study>/run_study.py` wrappers.

A wrapper builds an ordered list of steps `(stage, argv)` from the configuration and calls `main()`. Each step runs as a
fresh `python <argv>` subprocess with `PYTHONPATH=<repo>`, `ISEMU_DATA` and `ISEMU_DEVICE` set and the working
directory set to the output directory."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import isingemu

TOKEN = '${DATA}'


def expand(obj, root):
    if isinstance(obj, dict):
        return {k: expand(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v, root) for v in obj]
    if isinstance(obj, str) and TOKEN in obj:
        return obj.replace(TOKEN, str(root))
    return obj


def parser(stages):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=list(stages) + ['all'])
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    ap.add_argument('--lock-digest', default=None, help='hex digest used in the truth RNG label instead of LOCK.json')
    ap.add_argument('--no-code-hash', action='store_true', help='skip code-file hashes when the score stage verifies the lock')
    ap.add_argument('--dry-run', action='store_true', help='print the commands only')
    return ap


def script(study, name):
    return str(isingemu.path(f'studies/{study}/{name}'))


def prepare(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root).resolve() if args.data_root else isingemu.data_root().resolve()
    cfg = expand(json.loads(Path(args.config).read_text()), root)
    cfg_path = out / 'cfg_input.json'
    text = json.dumps(cfg, indent=1)
    if cfg_path.exists() and cfg_path.read_text() != text:
        raise SystemExit(f'{cfg_path} exists with a different configuration; use a new --out')
    if not cfg_path.exists():
        cfg_path.write_text(text)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(isingemu.REPO)
    env['ISEMU_DATA'] = str(root)
    env.setdefault('ISEMU_WORK', str(out / 'work'))
    env.setdefault('TORCHINDUCTOR_CACHE_DIR', str(Path(env['ISEMU_WORK']) / 'torchinductor'))
    if args.device:
        env['ISEMU_DEVICE'] = env['H2H_DEVICE'] = env['DZ_DEVICE'] = args.device
    return out, cfg, cfg_path, env


def run_steps(steps, out, env, dry_run=False, cwd=None):
    log = out / 'run_study.log'
    for stage, argv in steps:
        cmd = [sys.executable] + [str(a) for a in argv]
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {stage}: ' + ' '.join(cmd)
        print(line, flush=True)
        if dry_run:
            continue
        with open(log, 'a') as f:
            f.write(line + '\n')
        r = subprocess.run(cmd, env=env, cwd=str(cwd or out))
        if r.returncode != 0:
            raise SystemExit(f'step {stage} failed with exit code {r.returncode}')


def main(stages, build, argv=None):
    """stages: ordered stage names; build(stage_names, args, out, cfg, cfg_path) -> list of (stage, argv)."""
    args = parser(stages).parse_args(argv)
    out, cfg, cfg_path, env = prepare(args)
    names = list(stages) if args.stage == 'all' else [args.stage]
    steps = build(names, args, out, cfg, cfg_path)
    run_steps(steps, out, env, args.dry_run)
