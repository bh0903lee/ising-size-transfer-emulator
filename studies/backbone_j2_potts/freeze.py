"""G1 freeze (PLAN.md 11.3): writes FREEZE_MANIFEST.json = sha256 of every file run_g1.sh requires (NEED, the single
source of that list), after checking the freeze preconditions. Run on the NAS after the independent audit:

  python -B freeze.py            refuses if FREEZE_MANIFEST.json exists (a new freeze = remove it deliberately first)
  python -B freeze.py --check    exit 0 iff the manifest exists, lists NEED and every sha256 matches the files now

Preconditions checked before writing: every NEED file exists; cfg_potts.json is bound to the A5000 bench record
(bench_status measured, bench_sha256 = sha256(bench_a5000.json)); the configs equal make_cfgs.py's output; the four
frozen folders' files present here match their own manifests (same walk as run_g1.sh).
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
G = 'studies/backbone_j2_potts/'
NEED = sorted({G + f for f in ('PLAN.md', 'cfg_j2_s0.json', 'cfg_j2_s1.json', 'cfg_j2_s2.json', 'cfg_potts.json', 'make_cfgs.py', 'j2_mlb.py', 'pbb.py',
                               'bq.py', 'copy_list.py', 'summarize.py', 'run_g1.sh', 'launch.py', 'nodes_nodeE.json', 'bench_potts.py',
                               'bench_a5000.json', 'freeze.py', 'bjplib/__init__.py', 'bjplib/truthguard.py', 'bjplib/pmodels.py', 'bjplib/jq.py',
                               'bjplib/divergence.py', 'tests/test_g1.py')}
              | {'studies/ml_baselines/mlb.py', 'studies/ml_baselines/mlblib/models.py'}
              | {f'studies/{x}/FREEZE_MANIFEST.json' for x in ('ml_baselines', 'potts', 'headtohead', 'protocol')})
FROZEN = [f for f in NEED if f.endswith('FREEZE_MANIFEST.json') and not f.startswith(G)]
MANIFEST = HERE / 'FREEZE_MANIFEST.json'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pairs(o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, str) and len(v) == 64 and all(ch in '0123456789abcdef' for ch in v):
                out.append((k, v))
            else:
                pairs(v, out)
    elif isinstance(o, list):
        for v in o:
            pairs(v, out)
    return out


def frozen_problems(root=REPO):
    bad = []
    for fm in FROZEN:
        for f, h in pairs(json.loads((root / fm).read_text()), []):
            for q in (Path(f) if os.path.isabs(f) else root / f, root / os.path.dirname(fm) / f):
                if q.is_file():
                    if sha(q) != h:
                        bad.append(f)
                    break
    return bad


def preconditions():
    bad = [f for f in NEED if not (REPO / f).is_file()]
    c = json.loads((HERE / 'cfg_potts.json').read_text())
    if c.get('bench_status') != 'measured' or c.get('bench_sha256') != (sha(HERE / 'bench_a5000.json') if (HERE / 'bench_a5000.json').exists() else None):
        bad.append('cfg_potts.json is not bound to bench_a5000.json (A5000 bench, PLAN.md 11.1)')
    r = subprocess.run([sys.executable, '-B', str(HERE / 'make_cfgs.py')], capture_output=True, text=True)
    if r.returncode != 0:
        bad.append('configs differ from make_cfgs.py output: ' + (r.stdout + r.stderr).strip()[-300:])
    bad += [f'frozen file changed: {f}' for f in frozen_problems()]
    return bad


def check():
    if not MANIFEST.exists():
        return ['FREEZE_MANIFEST.json missing']
    m = json.loads(MANIFEST.read_text())['files']
    bad = [f'not listed: {f}' for f in NEED if f not in m]
    bad += [f'changed: {f}' for f, h in m.items() if not (REPO / f).is_file() or sha(REPO / f) != h]
    return bad


def main():
    if '--check' in sys.argv:
        bad = check(); print('manifest verifies' if not bad else '\n'.join(bad)); return 1 if bad else 0
    if MANIFEST.exists():
        raise SystemExit('FREEZE_MANIFEST.json exists: refusing to overwrite (remove it deliberately for a new freeze)')
    bad = preconditions()
    if bad:
        raise SystemExit('refusing to freeze:\n  ' + '\n  '.join(bad))
    rec = dict(study='G1 backbone_j2_potts', frozen_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), plan='studies/backbone_j2_potts/PLAN.md',
               files={f: sha(REPO / f) for f in NEED})
    fd = os.open(str(MANIFEST), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444); os.write(fd, json.dumps(rec, indent=1).encode()); os.close(fd)
    print('wrote', MANIFEST, len(rec['files']), 'files'); return 0


if __name__ == '__main__':
    sys.exit(main())
