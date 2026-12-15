"""N2 freeze manifest. `write` records sha256 of the code, config and frozen dependencies; `check` re-verifies them
(a mismatch is reported as a warning: code / config hashes are not enforced in the released code)."""
import hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; NEXT = HERE.parent
FILES = [HERE / f for f in ('b2.py', 'fit.py', 'tdgl.py', 'run_main.sh', 'cfg_main.json')] + \
        [NEXT / 'protocol' / 'proto.py', NEXT / 'headtohead' / 'h2h.py', NEXT / 'inhomog' / 'inh.py'] + \
        sorted((NEXT / 'headtohead' / 'h2hlib').glob('*.py'))
MAN = HERE / 'FREEZE_MANIFEST.json'
# directories on b2.py's sys.path: a module ADDED here could shadow an import (audit 2026-10-20 P2) -> their .py listing is frozen too
DIRS = [HERE, NEXT / 'protocol', NEXT / 'headtohead', NEXT / 'headtohead' / 'h2hlib', NEXT / 'inhomog']


def listing():
    return {str(d.relative_to(NEXT.parent)): sorted(p.name for p in d.glob('*.py')) for d in DIRS}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(cmd):
    if cmd == 'write':
        if MAN.exists():
            sys.exit('FREEZE_MANIFEST.json exists; refusing to overwrite')
        MAN.write_text(json.dumps(dict(note='N2 freeze 2026-10-19 after Audit re-audit (conditional pass, exploratory)',
                                       files={str(p.relative_to(NEXT.parent)): sha(p) for p in FILES if p.exists()}), indent=1))
        print('written'); return
    M = json.loads(MAN.read_text()); m = M['files']; root = NEXT.parent
    bad = [k for k, v in m.items() if not (root / k).exists() or sha(root / k) != v]
    if bad:
        print(f'WARNING freeze check (code / config hashes are not enforced in the released code): {bad}')
    if 'py_listing' in M:
        cur = listing(); added = {d: sorted(set(cur.get(d, [])) - set(v)) for d, v in M['py_listing'].items() if set(cur.get(d, [])) - set(v)}
        if added:
            print(f'WARNING freeze check: new .py modules on the import path: {added}')
    if cmd == 'add-listing':   # one-time, additive (hashes untouched): record the import-path listing
        if 'py_listing' in M:
            sys.exit('py_listing already recorded')
        M['py_listing'] = listing(); MAN.write_text(json.dumps(M, indent=1)); print('listing added'); return
    print(f'freeze check done ({len(m)} files)')


if __name__ == '__main__':
    main(sys.argv[1])
