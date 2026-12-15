"""Pre-run freeze check of N18 (same rules as N16's freeze_check.py, whose sha / inner_entries helpers are imported).
Warns (public release: code / config hashes are not enforced) unless FREEZE_MANIFEST.json
  (a) lists EVERY file the stage actually uses, and
  (b) every listed sha256 equals the file's current hash, and
  (c) every file listed INSIDE a referenced manifest (studies/headtohead/FREEZE_MANIFEST.json for the selection stage,
      studies/driven_xi/FREEZE_MANIFEST.json for the driven runs) still has the hash recorded there.

Usage:  python -B pw_freeze_check.py sel|dxiA|dxiB          exit 0 (problems are printed and issued as a warning)
        python -B pw_freeze_check.py smoke-manifest sel dxiA ...  (PW_SMOKE_DIR only) write $PW_SMOKE_DIR/MANIFEST.json
        python -B pw_freeze_check.py list sel|dxiA|dxiB     print the required set (for the manifest writer, and the file
                                                            list of a repository copy such as nodeC:~/copy18, to which
                                                            the contract frames listed in contract.json are added)
The required set is DERIVED, not hand-listed:
  imports   the stage's entry modules are imported in a clean child process (H2H_DEVICE=cpu) and every module file under
            the project root is collected (direct and transitive imports, the lazily imported h2h, pilot2/p2.py and
            shared/fss/fss.py triggered explicitly): sel: pw, pw_worker, pwlib.* (n13 -> N13 dstr.py, fmodel, eligibility), lk, lk_worker, lklib.*;
            dxiA/dxiB: additionally pw_dxi (-> lk_dxi, dxi, proto, inh, b1.*, ...), pw_post, lk_post, lk_pair, lk_cards;
  data      contract.json (it hashes the contract frames), the reference checkpoints (main model = cfg main_model, now C4r5 net_emu_s1..s3: N13 net,
            manifest, selection record, bundle listing, train done record, N13 cfg_effective); dxiA/dxiB: the full
            dxi lock list lock_code(cfg_dxi_A|B.json) (nets, manifests, selection and sampler-check records, libraries);
  static    this folder's plan, brief, benchmark record, configs, launchers, tests; the referenced manifests
            (headtohead and drive_structure (N13: dstr.py, the reference loader and H2 runner) for sel, + driven_xi for dxi).
Smoke mode (launcher smoke runs only; never production): env PW_SMOKE_DIR=D (absolute, a path component containing
'smoke', not inside this folder's production outputs). Then the manifest is D/MANIFEST.json (written by
`smoke-manifest`, never this folder's FREEZE_MANIFEST.json), the dxi cfg is D/cfg_dxi_<run>.json and the selection
record D/OUT/SELECTION.json; the selection cfg D/cfg_pw.json is added. The launchers use the same layout (D/OUT,
D/OUT_dxi_<run>).
The N16 code is covered through the import scan (file hashes); N16's own FREEZE_MANIFEST.json is NOT referenced (it
changes when N16 freezes its large-system stage). Paths are relative to the project root P3. The Python environment is
not part of the freeze.
"""
import importlib.util
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
P3 = HERE.parents[1]
_spec = importlib.util.spec_from_file_location('lk_freeze_check', HERE.parent / 'local_kernel' / 'freeze_check.py')
LKF = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(LKF)          # frozen N16 helpers (import only)
sha = LKF.sha
NAS_P3 = '.'


def inner_entries(manifest_path, p3=P3):
    """N16's inner_entries; absolute paths recorded on the NAS (headtohead's 'code_files') are mapped to the same file
    under p3 when the repository is a copy (nodeC:~/copy18): the hashes are compared unchanged."""
    out = {}
    for k, h in LKF.inner_entries(manifest_path, p3).items():
        if str(Path(p3)) != NAS_P3 and k.startswith(NAS_P3 + os.sep):
            k = str(Path(p3) / os.path.relpath(k, NAS_P3))
        out[k] = h
    return out

STAGES = ('sel', 'dxiA', 'dxiB')
STATIC = dict(sel=['../local_kernel/freeze_check.py', 'PLAN.md', 'DESIGN_BRIEF.md', 'BENCH.md', 'cfg_pw.json', 'cfg_dxi_A_template.json', 'cfg_dxi_B_template.json', 'pw_freeze_check.py',
                   'tests_pw.py', 'smoke_pw.py', 'run_sel.sh', 'pw_sel_worker.sh', 'pw_worker.py', 'pw.py', 'pw_copy.py', 'pw_main.py', 'resume_check.py'],
              dxi=['pw_dxi.py', 'pw_post.py', 'run_n18.sh', 'pw_dxi_worker.sh', 'OUT/SELECTION.json'])
REF_MANIFESTS = dict(sel=['studies/headtohead/FREEZE_MANIFEST.json', 'studies/drive_structure/FREEZE_MANIFEST.json'],
                     dxi=['studies/driven_xi/FREEZE_MANIFEST.json'])
SCAN = r'''
import json, os, sys
os.environ['H2H_DEVICE'] = 'cpu'; sys.dont_write_bytecode = True
here, p3, stage = sys.argv[1], sys.argv[2], sys.argv[3]; sys.path.insert(0, here)
import pw, pw_worker, lk, lk_worker
import pwlib.data, pwlib.models, pwlib.train, pwlib.frozen, pwlib.n13
_d = pwlib.n13.dstr()   # imported by path: not in sys.modules, listed explicitly with its by-path imports
import lklib.aio, lklib.claims, lklib.cards, lklib.fit, lklib.gate, lklib.kernel, lklib.specs, lklib.frozen
import h2h
from h2hlib.kernels import import_p2
import_p2()
from h2hlib import fssw
fssw.import_fss()
extra = [_d.__file__, str(_d.FMODEL_PY), str(_d.ELIG_PY)]
cfg = json.load(open(os.path.join(here, 'cfg_pw.json')))
extra.append(str((lk.resolve(cfg['contract']) / 'contract.json').resolve()))
for net in cfg.get('refs', {}).values():
    p = lk.resolve(net).resolve(); extra += [str(p), str(p.with_name(p.stem + '.manifest.json'))]
for sp in [s for s in cfg.get('ref_spec', {}).values() if s.get('loader') == 'n13']:
    extra += [str(x) for x in pwlib.n13.bundle_files(sp, lk.HERE)]
if stage in ('dxiA', 'dxiB', 'dxicode'):
    import pw_dxi, pw_post, lk_post, lk_pair, lk_cards
    dxi = pw_dxi.install()
if stage in ('dxiA', 'dxiB'):
    c = os.environ.get('PW_SCAN_DXI_CFG') or os.path.join(here, 'cfg_dxi_%s.json' % stage[-1])
    extra += [str(x) for x in dxi.lock_code(json.load(open(c)), c)]
if stage == 'dxicode':      # copy lists only (pw_copy.py): the dxi-stage code without a filled cfg (no nets, no records)
    extra += [str(x) for x in dxi.LIBS if os.path.isfile(str(x))]
mods = [m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)]
print('SCAN' + json.dumps(sorted({os.path.realpath(f) for f in mods + extra if os.path.isabs(f) and os.path.isfile(f) and os.path.realpath(f).startswith(os.path.realpath(p3) + os.sep)})))
'''


def smoke_dir():
    """PW_SMOKE_DIR as a Path, validated; None when not set."""
    d = os.environ.get('PW_SMOKE_DIR')
    if not d:
        return None
    d = Path(d)
    if not d.is_absolute() or not any('smoke' in x.lower() for x in d.parts):
        raise SystemExit(f'PW_SMOKE_DIR must be absolute with a component containing "smoke": {d}')
    prod = [HERE / 'OUT', HERE / 'OUT_dxi_A', HERE / 'OUT_dxi_B']
    if d.resolve() == HERE.resolve() or any(d.resolve() == q.resolve() or q.resolve() in d.resolve().parents for q in prod):
        raise SystemExit(f'PW_SMOKE_DIR inside a production location: {d}')
    return d


def dxi_cfg_path(run, here=HERE):
    d = smoke_dir(); return (d if d else Path(here)) / f'cfg_dxi_{run}.json'


def scan(stage, here=HERE, p3=P3):
    env = dict(os.environ); d = smoke_dir()
    if d:
        env['PW_SCAN_DXI_CFG'] = str(d / f'cfg_dxi_{stage[-1]}.json')
    r = subprocess.run([sys.executable, '-B', '-c', SCAN, str(here), str(p3), stage], capture_output=True, text=True, cwd=str(here), env=env)
    line = [x for x in r.stdout.splitlines() if x.startswith('SCAN')]
    if r.returncode != 0 or not line:
        raise RuntimeError('dependency scan failed:\n' + r.stderr[-2000:])
    return json.loads(line[-1][4:])


def required(stage, here=HERE, p3=P3, scanned=None):
    """Sorted P3-relative paths the manifest must contain for `stage` (dxiA / dxiB include sel)."""
    if stage not in STAGES:
        raise ValueError(stage)
    p3 = Path(p3); rel = lambda f: os.path.relpath(os.path.realpath(f), os.path.realpath(p3))
    need = {rel(f) for f in (scan(stage, here, p3) if scanned is None else scanned)}
    groups = [('sel', None)] + ([('dxi', stage[-1])] if stage != 'sel' else [])
    d = smoke_dir() if Path(here).resolve() == HERE.resolve() else None
    for g, run in groups:
        st = [f for f in STATIC[g] if not (d and f == 'OUT/SELECTION.json')]
        need |= {rel(Path(here) / f) for f in st} | set(REF_MANIFESTS[g])
        if d and g == 'sel':
            need.add(rel(d / 'cfg_pw.json'))
        if d and g == 'dxi':
            need.add(rel(d / 'OUT' / 'SELECTION.json'))
        if run:
            need.add(rel(dxi_cfg_path(run, here) if d else Path(here) / f'cfg_dxi_{run}.json'))
    return sorted(need)


def check(stage, manifest=None, here=HERE, p3=P3, scanned=None):
    """[] if the freeze holds, else a list of problems."""
    d = smoke_dir() if Path(here).resolve() == HERE.resolve() else None
    manifest = Path(manifest or ((d / 'MANIFEST.json') if d else Path(here) / 'FREEZE_MANIFEST.json')); p3 = Path(p3)
    if not manifest.exists():
        return ['FREEZE_MANIFEST.json missing (independent audit and freeze first)']
    try:
        m = json.loads(manifest.read_text())['files']
    except (ValueError, KeyError) as e:
        return [f'FREEZE_MANIFEST.json unreadable: {e!r}']
    try:
        need = required(stage, here, p3, scanned)
    except Exception as e:
        return [f'required file set could not be derived: {e}']
    bad = [f'not in FREEZE_MANIFEST.json: {x}' for x in need if x not in m]
    for x, h in m.items():
        f = p3 / x
        if not f.is_file():
            bad.append(f'listed file missing: {x}')
        elif sha(f) != h:
            bad.append(f'differs from FREEZE_MANIFEST.json: {x}')
    for x in sorted(set(m) | set(need)):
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


def smoke_manifest(stages):
    """Smoke mode only: D/MANIFEST.json with the current hashes of the union of the required sets (NOT a freeze)."""
    d = smoke_dir()
    if d is None:
        raise SystemExit('smoke-manifest needs PW_SMOKE_DIR (never written for production)')
    files = sorted(set().union(*[required(s) for s in stages]))
    m = dict(note='SMOKE manifest for launcher smoke runs; NOT a freeze', stages=list(stages), files={f: sha(P3 / f) for f in files})
    (d / 'MANIFEST.json').write_text(json.dumps(m, indent=1)); print(f'wrote {d / "MANIFEST.json"} ({len(files)} files)')


if __name__ == '__main__':
    if sys.argv[1] == 'smoke-manifest':
        smoke_manifest(sys.argv[2:]); sys.exit(0)
    if sys.argv[1] == 'list':
        print('\n'.join(required(sys.argv[2])))
    else:
        sys.exit(main(sys.argv[1]))
