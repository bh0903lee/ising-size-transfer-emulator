"""G1 analysis freeze (Audit full-followups audit 2026-12-01, m01): an ADDITIVE manifest for the phase post-processing.

phase_metrics.py (PLAN.md 5.1) and its analysis-only dependencies are not in FREEZE_MANIFEST.json (the running G1 freeze,
NEED in freeze.py). That manifest and freeze.py are NOT changed. This script writes a separate ANALYSIS_MANIFEST.json =
sha256 of every file under studies/ that the phase analysis loads, plus the gate (phase_metrics_gated.py) and this
script. The set is the ACTUAL import closure: a clean subprocess imports phase_metrics, j2_mlb and pbb (the two modules
phase_metrics.bases() imports lazily) and lists every loaded module file inside studies/.

  python -B freeze_analysis.py            write ANALYSIS_MANIFEST.json (refuses if it exists: a new analysis freeze =
                                          remove it deliberately first; results keep the manifest sha they were made with)
  python -B freeze_analysis.py --check    exit 0 iff the manifest exists, every listed sha256 matches, and the import
                                          closure now has no file outside the manifest
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
REPO = NEXT.parent
MANIFEST = HERE / 'ANALYSIS_MANIFEST.json'
SCHEMA = 'g1_analysis_manifest_v1'
EXTRA = ('phase_metrics_gated.py', 'freeze_analysis.py')   # the gate and this script (not imported by the analysis)
ENTRY = ('phase_metrics', 'j2_mlb', 'pbb')

_PROBE = r"""
import json, os, sys
here, nxt = sys.argv[1], os.path.realpath(sys.argv[2])
sys.path.insert(0, here)
import importlib
for m in sys.argv[3:]:
    importlib.import_module(m)
fs = set()
for mod in list(sys.modules.values()):
    f = getattr(mod, '__file__', None)
    if not f or not os.path.isabs(f):     # e.g. torch.ops reports a bare '_ops.py'; those are not files of studies
        continue
    r = os.path.realpath(f)
    if r.startswith(nxt + os.sep) and os.path.isfile(r):
        fs.add(r)
print(json.dumps(sorted(fs)))
"""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    return os.path.relpath(os.path.realpath(p), REPO)


def closure():
    """Repository-relative paths of the files under studies/ that importing the analysis entry modules loads (CPU)."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu')
    r = subprocess.run([sys.executable, '-B', '-c', _PROBE, str(HERE), str(NEXT), *ENTRY], capture_output=True, text=True, env=env,
                       cwd=str(HERE))
    if r.returncode != 0:
        raise RuntimeError('import closure probe failed:\n' + r.stderr[-2000:])
    return sorted({rel(f) for f in json.loads(r.stdout.strip().splitlines()[-1])} | {rel(HERE / f) for f in EXTRA})


def check(m_path=MANIFEST):
    if not Path(m_path).exists():
        return [f'{Path(m_path).name} missing']
    m = json.loads(Path(m_path).read_text())
    if m.get('schema') != SCHEMA:
        return [f'schema {m.get("schema")!r} != {SCHEMA}']
    files = m['files']
    bad = [f'changed: {f}' for f, h in files.items() if not (REPO / f).is_file() or sha(REPO / f) != h]
    bad += [f'not listed (in the import closure now): {f}' for f in closure() if f not in files]
    return bad


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if '--check' in argv:
        bad = check(); print('analysis manifest verifies' if not bad else '\n'.join(bad)); return 1 if bad else 0
    if MANIFEST.exists():
        raise SystemExit(f'{MANIFEST.name} exists: refusing to overwrite (remove it deliberately for a new analysis freeze)')
    files = closure()
    missing = [f for f in files if not (REPO / f).is_file()]
    if missing:
        raise SystemExit(f'refusing: missing files {missing}')
    run_fm = HERE / 'FREEZE_MANIFEST.json'   # read only: which analysis files the running freeze also pins (information)
    run_files = json.loads(run_fm.read_text())['files'] if run_fm.exists() else {}
    rec = dict(schema=SCHEMA, study='G1 backbone_j2_potts phase post-processing (additive; FREEZE_MANIFEST.json unchanged)',
               frozen_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), audit='audit/full_followups_20261201 m01',
               entry_modules=list(ENTRY), files={f: sha(REPO / f) for f in files},
               also_in_run_freeze=sorted(f for f in files if f in run_files),
               run_freeze_manifest_sha256=sha(run_fm) if run_fm.exists() else None)
    disagree = [f for f in rec['also_in_run_freeze'] if run_files[f] != rec['files'][f]]
    if disagree:
        raise SystemExit(f'refusing: files differ from the running FREEZE_MANIFEST.json: {disagree}')
    fd = os.open(str(MANIFEST), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    os.write(fd, json.dumps(rec, indent=1).encode()); os.close(fd)
    print('wrote', MANIFEST, len(files), 'files'); return 0


if __name__ == '__main__':
    sys.exit(main())
