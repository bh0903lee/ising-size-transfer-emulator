"""N3 freeze manifest: sha256 of the N3 code (CLI, runner, mlblib), the main config, the S5 stop file and the ledger it binds,
the frozen code imported read-only (h2hlib, h2h.py, proto.py, inh.py), and the .py listing of the import path (a module
added there could shadow an import). `write` once; `check` exits 0 only if everything matches (orchestrator freeze_check_cmd)."""
import hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; NEXT = HERE.parent; ROOT = NEXT.parent
FILES = [HERE / f for f in ('mlb.py', 'runner.py', 'cfg_main.json', 'S5_STOP_LIMIT.json', 'cost_ledger_r1_20261019.json', 'progress_n3.py')] + \
        sorted((HERE / 'mlblib').glob('*.py')) + sorted((NEXT / 'headtohead' / 'h2hlib').glob('*.py')) + \
        [NEXT / 'headtohead' / 'h2h.py', NEXT / 'protocol' / 'proto.py', NEXT / 'inhomog' / 'inh.py']
DIRS = [HERE, HERE / 'mlblib', NEXT / 'headtohead', NEXT / 'headtohead' / 'h2hlib', NEXT / 'protocol', NEXT / 'inhomog']
MAN = HERE / 'FREEZE_MANIFEST.json'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rel = lambda p: str(Path(p).resolve().relative_to(ROOT))
listing = lambda: {rel(d): sorted(p.name for p in d.glob('*.py')) for d in DIRS}


def main(cmd):
    if cmd == 'write':
        if MAN.exists():
            sys.exit('FREEZE_MANIFEST.json exists; refusing to overwrite')
        if (HERE / 'MAIN_OUT').exists():
            sys.exit('MAIN_OUT exists before the freeze')
        MAN.write_text(json.dumps(dict(note='N3 freeze 2026-10-20 (scope A) after Audit re-audit + internal audit', files={rel(p): sha(p) for p in FILES},
                                       py_listing=listing()), indent=1)); print('written'); return
    M = json.loads(MAN.read_text())
    bad = [k for k, v in M['files'].items() if not (ROOT / k).exists() or sha(ROOT / k) != v]
    if bad:
        sys.exit(f'freeze check FAILED: {bad}')
    cur = listing(); added = {d: sorted(set(cur.get(d, [])) - set(v)) for d, v in M['py_listing'].items() if set(cur.get(d, [])) - set(v)}
    if added:
        sys.exit(f'freeze check FAILED: new .py modules on the import path: {added}')
    print(f'freeze check ok ({len(M["files"])} files)')


if __name__ == '__main__':
    main(sys.argv[1])
