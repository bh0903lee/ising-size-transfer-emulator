"""Pre-run freeze check of N16 (Audit r1 F07). Warns (public release: code / config hashes are not enforced) unless FREEZE_MANIFEST.json
  (a) lists EVERY file the stage actually uses, and
  (b) every listed sha256 equals the file's current hash, and
  (c) every file listed INSIDE a referenced manifest (another experiment's FREEZE_MANIFEST.json that is part of the set,
      e.g. studies/driven_xi/FREEZE_MANIFEST.json, studies/headtohead/FREEZE_MANIFEST.json) still has the hash
      recorded there.

Usage:  python -B freeze_check.py sel|dxi          exit 0 (problems are printed and issued as a warning)
        python -B freeze_check.py list sel|dxi     print the required set (for whoever writes the manifest)

The required set is DERIVED, not hand-listed:
  imports   the stage's entry modules are imported in a clean child process (H2H_DEVICE=cpu) and every module file under
            the project root is collected - direct and transitive imports, including the lazily imported ones, which the
            scan triggers explicitly (h2h for the reference gates, pilot2/p2.py for the C4r5 checkpoints);
            sel: lk, lk_worker, lklib.*;   dxi: additionally lk_dxi (-> dxi, proto, inh, b1.*, ...), lk_post;
  data      the contract's contract.json (which hashes the contract frames), the reference checkpoints and their
            manifests; for dxi the full dxi lock list lock_code(cfg_dxi) (nets, manifests, selection records, libraries);
  static    this folder's plan, configs, launchers, tests; the referenced manifests.
Paths in the manifest are relative to the project root P3. The Python environment (torch, scipy, ...) is not part of
the freeze.
"""
import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
P3 = HERE.parents[1]
LK = 'studies/local_kernel/'
STATIC = dict(sel=['PLAN.md', 'cfg_lk.json', 'cfg_dxi_template.json', 'freeze_check.py', 'tests_lk.py', 'smoke_lk.py', 'run_sel.sh', 'lk_sel_worker.sh',
                   'lk_worker.py', 'lk.py'],
              dxi=['lk_dxi.py', 'lk_post.py', 'lk_pair.py', 'lk_cards.py', 'run_n16.sh', 'lk_dxi_worker.sh', 'cfg_dxi.json', 'OUT/SELECTION.json'])
REF_MANIFESTS = dict(sel=['studies/headtohead/FREEZE_MANIFEST.json'], dxi=['studies/driven_xi/FREEZE_MANIFEST.json'])
SCAN = r'''
import json, os, sys
os.environ['H2H_DEVICE'] = 'cpu'; sys.dont_write_bytecode = True
here, p3, stage = sys.argv[1], sys.argv[2], sys.argv[3]; sys.path.insert(0, here)
import lk, lk_worker                                   # selection stage entry points
import lklib.aio, lklib.claims, lklib.cards, lklib.fit, lklib.gate, lklib.kernel, lklib.specs, lklib.frozen
import h2h                                             # lazily imported by lk.cmd_ref_gate
from h2hlib.kernels import import_p2
import_p2()                                            # lazily imported when a C4r5 checkpoint is built
from h2hlib import fssw
fssw.import_fss()                                      # shared/fss/fss.py: lazily imported by fssw (internal audit r3 m7)
extra = []
cfg = json.load(open(os.path.join(here, 'cfg_lk.json')))
extra.append(str((lk.resolve(cfg['contract']) / 'contract.json').resolve()))
for net in cfg.get('refs', {}).values():
    p = lk.resolve(net).resolve(); extra += [str(p), str(p.with_name(p.stem + '.manifest.json'))]
if stage == 'dxi':
    import lk_dxi, lk_post, lk_pair, lk_cards
    dxi = lk_dxi.install(); c = os.path.join(here, 'cfg_dxi.json')
    extra += [str(x) for x in dxi.lock_code(json.load(open(c)), c)]
mods = [m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)]
print('SCAN' + json.dumps(sorted({os.path.realpath(f) for f in mods + extra if os.path.isabs(f) and os.path.isfile(f) and os.path.realpath(f).startswith(os.path.realpath(p3) + os.sep)})))
'''


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scan(stage, here=HERE, p3=P3):
    """Project files imported / used by the stage (absolute real paths), from a clean child process."""
    r = subprocess.run([sys.executable, '-B', '-c', SCAN, str(here), str(p3), stage], capture_output=True, text=True, cwd=str(here))
    line = [x for x in r.stdout.splitlines() if x.startswith('SCAN')]
    if r.returncode != 0 or not line:
        raise RuntimeError('dependency scan failed:\n' + r.stderr[-2000:])
    return json.loads(line[-1][4:])


def required(stage, here=HERE, p3=P3, scanned=None):
    """Sorted P3-relative paths the manifest must contain for `stage` ('sel' or 'dxi'; dxi includes sel)."""
    p3 = Path(p3); rel = lambda f: os.path.relpath(os.path.realpath(f), os.path.realpath(p3))
    need = {rel(f) for f in (scan(stage, here, p3) if scanned is None else scanned)}
    stages = ('sel',) if stage == 'sel' else ('sel', 'dxi')
    for st in stages:
        need |= {rel(Path(here) / f) for f in STATIC[st]} | set(REF_MANIFESTS[st])
    return sorted(need)


def inner_entries(manifest_path, p3=P3):
    """{absolute path: sha256} recorded inside a referenced manifest ('files': P3-relative, or 'code_files': absolute)."""
    m = json.loads(Path(manifest_path).read_text()); out = {}
    for key in ('files', 'code_files'):
        for k, h in (m.get(key) or {}).items():
            out[str(k if os.path.isabs(k) else Path(p3) / k)] = h if isinstance(h, str) else h.get('sha256')
    return out


def check(stage, manifest=None, here=HERE, p3=P3, scanned=None):
    """[] if the freeze holds, else a list of human-readable problems."""
    manifest = Path(manifest or Path(here) / 'FREEZE_MANIFEST.json'); p3 = Path(p3)
    if not manifest.exists():
        return ['FREEZE_MANIFEST.json missing (independent audit and freeze first)']
    try:
        m = json.loads(manifest.read_text())['files']
    except (ValueError, KeyError) as e:
        return [f'FREEZE_MANIFEST.json unreadable: {e!r}']
    bad = []
    try:
        need = required(stage, here, p3, scanned)
    except Exception as e:
        return [f'required file set could not be derived: {e}']
    bad += [f'not in FREEZE_MANIFEST.json: {x}' for x in need if x not in m]
    for x, h in m.items():
        f = p3 / x
        if not f.is_file():
            bad.append(f'listed file missing: {x}')
        elif sha(f) != h:
            bad.append(f'differs from FREEZE_MANIFEST.json: {x}')
    for x in sorted(set(m) | set(need)):                       # referenced manifests: re-verify what THEY list
        if Path(x).name == 'FREEZE_MANIFEST.json' and (p3 / x).resolve() != manifest.resolve() and (p3 / x).is_file():
            for f, h in inner_entries(p3 / x, p3).items():
                if not Path(f).is_file():
                    bad.append(f'{x} lists a missing file: {f}')
                elif sha(f) != h:
                    bad.append(f'{x} lists {os.path.relpath(f, p3)} with another hash than the current file')
    return bad


def main(stage, quiet=False, **kw):
    """Always 0: in the public release the freeze of code and configuration files is reported, not enforced (data files are
    verified by the stages themselves: net sha256 in the configs and manifests, LOCK.json)."""
    bad = check(stage, **kw)
    if bad:
        if not quiet:
            print('warning (freeze check, stage %s, not enforced):' % stage); print('\n'.join('  ' + b for b in bad[:60]) + ('' if len(bad) <= 60 else f'\n  ... {len(bad) - 60} more'))
        warnings.warn(f'freeze check, stage {stage}: {len(bad)} problem(s), not enforced (first: {bad[0]})')
    return 0


if __name__ == '__main__':
    if sys.argv[1] == 'list':
        print('\n'.join(required(sys.argv[2])))
    else:
        sys.exit(main(sys.argv[1]))
