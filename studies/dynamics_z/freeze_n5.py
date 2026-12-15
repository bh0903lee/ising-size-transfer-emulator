"""N5 freeze manifest: sha256 of the code that determines the computation and analysis, the registered job list, the pinned
model checkpoints, the worker environment, and the .py listing of the import path (a module added there could shadow an
import). `write` once; `check` reports mismatches as warnings (code / config hashes are not enforced in the released code;
the pinned checkpoints are verified by dz.load at use)."""
import hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; NEXT = HERE.parent; ROOT = NEXT.parent
os.environ.setdefault('DZ_DEVICE', 'cpu'); sys.path.insert(0, str(HERE))
import dz  # noqa: E402
FILES = [HERE / f for f in ('dz.py', 'worker.py', 'worker.sh', 'analyze_main.py', 'jobs_main.txt', 'progress_n5.py')] + \
        [NEXT / 'observables' / 'obs.py', NEXT / 'pilot2' / 'p2.py'] + \
        [Path(m['path']) for m in dz.MODELS.values() if 'path' in m and Path(m['path']).exists()]
# models whose checkpoint does not exist yet are TRAINED BY THIS RUN (train jobs); they are bound by their training manifest at run time
TRAINED_HERE = [rel(m['path']) if False else str(m['path']) for m in dz.MODELS.values() if 'path' in m and not Path(m['path']).exists()]
DIRS = [HERE, NEXT / 'observables', NEXT / 'pilot2']
ENV = dict(DZ_DEVICE='unset (cuda)', DZ_GPU_CAP_GB=os.environ.get('DZ_GPU_CAP_GB', 'default 6'), note='worker.py sets CUDA_VISIBLE_DEVICES=<gpu>, CUDA_DEVICE_ORDER=PCI_BUS_ID, OMP_NUM_THREADS=1 for dz.py')
MAN = HERE / 'FREEZE_MANIFEST.json'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if str(p).startswith(str(ROOT)) else str(p)


def listing():
    return {rel(d): sorted(p.name for p in d.glob('*.py')) for d in DIRS}


def main(cmd):
    if cmd == 'write':
        if MAN.exists():
            sys.exit('FREEZE_MANIFEST.json exists; refusing to overwrite')
        MAN.write_text(json.dumps(dict(note='N5 freeze 2026-10-20 after Audit re-audit + internal audit (audit/reaudit2_20261020)',
                                       files={rel(p): sha(p) for p in FILES}, trained_by_this_run=TRAINED_HERE, env=ENV, py_listing=listing()), indent=1))
        print('written'); return
    M = json.loads(MAN.read_text())
    bad = [k for k, v in M['files'].items() if not (ROOT / k).exists() or sha(ROOT / k) != v]
    if bad:
        print(f'WARNING freeze check (code / config hashes are not enforced in the released code): {bad}')
    cur = listing(); added = {d: sorted(set(cur.get(d, [])) - set(v)) for d, v in M['py_listing'].items() if set(cur.get(d, [])) - set(v)}
    if added:
        print(f'WARNING freeze check: new .py modules on the import path: {added}')
    print(f'freeze check done ({len(M["files"])} files)')


if __name__ == '__main__':
    main(sys.argv[1])
