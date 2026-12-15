"""N4 code freeze (stage A analogue of N7's ops/stage_a.py): sha256 of every N4 source file, the two draft configs, the
frozen h2hlib / headtohead entry code they import, and the .py listing of the import path (a module added there could shadow
an import). `write` once, BEFORE any main output (precal_L128/, MAIN_OUT_eq/, MAIN_OUT_proto/ must not exist);
`check` reports every difference as a WARNING (code / config hash pins are not enforced; exit code 0).
The EQ main config (cfg_main.json, placeholder removed) and the generated protocol config are recorded by `add-config`
(additive; refuses to change a recorded hash)."""
import hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; NEXT = HERE.parent; ROOT = NEXT.parent
FILES = sorted(HERE.glob('*.py')) + sorted((HERE / 'pottslib').glob('*.py')) + \
        [HERE / 'cfg_main_draft.json', HERE / 'cfg_proto_main_draft.json'] + \
        sorted((NEXT / 'headtohead' / 'h2hlib').glob('*.py')) + [NEXT / 'headtohead' / 'h2h.py', NEXT / 'protocol' / 'proto.py']
DIRS = [HERE, HERE / 'pottslib', NEXT / 'headtohead', NEXT / 'headtohead' / 'h2hlib', NEXT / 'protocol']
OUTPUTS = [HERE / 'precal_L128', HERE / 'MAIN_OUT_eq', HERE / 'MAIN_OUT_proto']
MAN = HERE / 'FREEZE_MANIFEST.json'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def listing():
    return {rel(d): sorted(p.name for p in d.glob('*.py')) for d in DIRS}


def main(cmd, *args):
    if cmd == 'write':
        if MAN.exists():
            sys.exit('FREEZE_MANIFEST.json exists; refusing to overwrite')
        busy = [str(o) for o in OUTPUTS if o.exists() and any(o.iterdir())]
        if busy:
            sys.exit(f'outputs exist before the freeze: {busy}')
        MAN.write_text(json.dumps(dict(note='N4 code freeze 2026-10-20 after Audit re-audit + internal audit (audit/reaudit2_20261020)',
                                       files={rel(p): sha(p) for p in FILES if p.exists()}, py_listing=listing(), configs={}), indent=1))
        print('written'); return
    if cmd != 'add-config' and not MAN.exists():
        print('WARNING: no FREEZE_MANIFEST.json (not part of the release); nothing to check'); return
    M = json.loads(MAN.read_text())
    if cmd == 'add-config':   # add-config <path>: record the EQ main config / generated protocol config (additive)
        p = Path(args[0]).resolve(); k = rel(p)
        if k in M['configs'] and M['configs'][k] != sha(p):
            sys.exit(f'{k} already recorded with another hash; refusing')
        M['configs'][k] = sha(p); MAN.write_text(json.dumps(M, indent=1)); print('recorded', k); return
    bad = [k for k, v in {**M['files'], **M['configs']}.items() if not (ROOT / k).exists() or sha(ROOT / k) != v]
    cur = listing(); added = {d: sorted(set(cur.get(d, [])) - set(v)) for d, v in M['py_listing'].items() if set(cur.get(d, [])) - set(v)}
    if bad or added:   # code / config hash pins: warning only
        print(f'WARNING: freeze check differences: changed {bad}; new .py modules on the import path {added}')
    print(f'freeze check done ({len(M["files"])} files, {len(M["configs"])} configs)')


if __name__ == '__main__':
    main(*sys.argv[1:])
