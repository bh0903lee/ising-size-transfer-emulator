"""G2 freeze and freeze check (PLAN.md r3 section 11; Audit r2-A G2-B01). The ONE checker used by run_g2.sh (before any
run) and post_g2.sh (before eligibility / S(k)).

  python -B freeze_g2.py            write FREEZE_MANIFEST.json (refuses while models.json is provisional, or if one exists)
  python -B freeze_g2.py --check    report whether the manifest verifies COMPLETELY (rules below); code / config hashes
                                    are not enforced in the released code: the reasons are printed as a warning, exit 0
  python -B freeze_g2.py --list     print the file set a freeze would record (dry run, nothing written)

The manifest records sha256 of
  * the direct files: this folder's PLAN, models.json, make_cfgs.py, cfg_c1/2.json (r4: contract 0 = N9, not run), sk_c012.py,
    post_g2.sh, run_g2.sh, g2_launch_lib.sh, g2_ops.py (r4: card pinning, watcher, finite check), smoke_g2_tiny.py,
    g2_worker.py (Audit re-audit 12-05 R03: the worker wrapper the launcher runs, quarantine check before every claim),
    driven_addons/card_watch.py,
    tests_g2.py, freeze_g2.py; dxi.py and its FREEZE_MANIFEST.json; sk_long.py, the N9 cfg.json and N9's FREEZE_MANIFEST;
    driven_addons/eligibility.py;
  * the IMPORT CLOSURE inside the repository, traced by a subprocess that imports dxi, sk_long, sk_c012 and eligibility
    and loads every checkpoint of models.json through dxi.kernel_of (lazy imports of the model type included, e.g.
    pilot2/p2.py for type p2);
  * the model inputs named by models.json: every checkpoint file, its sibling provenance manifest <stem>.manifest.json
    (read by h2h.load_trained and locked by dxi.lock_code; Audit re-audit 12-05 R05) and every contract.json.
--check reports (warning) when: the manifest is missing; a direct file or a closure file traced NOW is not listed; any listed
file is missing or differs; or any (path, sha256) entry inside a listed nested FREEZE_MANIFEST.json (transitively) is
missing or differs. A nested manifest whose own hash still matches therefore cannot hide a changed dependency.
Repository copies (nodeC mirror /home/user/mirror, user decision 2026-12-05): a nested entry recorded as an absolute
NAS path (e.g. the code_files of driven_xi/FREEZE_MANIFEST.json) is checked as the same relative path under this copy's
root, with the recorded hash unchanged (same rule as prior_work/pw_freeze_check.inner_entries).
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
NAS_P3 = '.'


def nas_to_copy(f, root=REPO):
    """An absolute NAS path inside the repository -> the same relative path under `root` when `root` is a copy (nodeC
    mirror); anything else unchanged (rule of pw_freeze_check.inner_entries)."""
    if os.path.isabs(f) and str(Path(root)) != NAS_P3 and f.startswith(NAS_P3 + os.sep):
        return str(Path(root) / os.path.relpath(f, NAS_P3))
    return f
G = 'studies/driven_long_c12/'
DIRECT = sorted([G + f for f in ('PLAN.md', 'models.json', 'make_cfgs.py', 'cfg_c1.json', 'cfg_c2.json', 'sk_c012.py', 'post_g2.sh',
                                 'run_g2.sh', 'tests_g2.py', 'freeze_g2.py', 'g2_launch_lib.sh', 'g2_ops.py', 'smoke_g2_tiny.py',
                                 'g2_worker.py')]   # Audit re-audit 12-05 R03: worker wrapper (quarantine before every claim)
                + ['studies/driven_addons/card_watch.py']   # r4 (Audit final audit G2-01): the watcher the launcher runs
                + ['studies/driven_xi/dxi.py', 'studies/driven_xi/FREEZE_MANIFEST.json', 'studies/driven_xi_long/sk_long.py',
                   'studies/driven_xi_long/cfg.json', 'studies/driven_xi_long/FREEZE_MANIFEST.json', 'studies/driven_addons/eligibility.py'])
TRACE = r'''
import json, os, sys
root, here = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(root, 'studies/driven_xi')); sys.path.insert(0, os.path.join(root, 'studies/driven_xi_long'))
sys.path.insert(0, here); sys.path.insert(0, os.path.join(root, 'studies/driven_addons'))
import dxi, sk_long, sk_c012, eligibility, g2_ops
for f in sys.argv[3:]:
    cfg = json.load(open(f))
    for name in cfg['kernels']:
        dxi._KERNELS.clear(); dxi.kernel_of(cfg, name)
files = sorted({os.path.relpath(os.path.realpath(m.__file__), root) for m in list(sys.modules.values())
                if getattr(m, '__file__', None) and os.path.isabs(m.__file__) and os.path.realpath(m.__file__).startswith(root + os.sep)})
print(json.dumps(files))
'''


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cfg_files(here=HERE):
    final = json.loads((here / 'models.json').read_text())['final'] is True
    ks = sorted(json.loads((here / 'models.json').read_text())['contracts'], key=int)   # r4: contracts 1, 2
    return [here / f'cfg_c{k}.json' for k in ks] if final else [here / 'SCRATCH_plan' / f'cfg_c{k}.provisional.json' for k in ks]


def model_inputs(root=REPO, here=HERE):
    m = json.loads((here / 'models.json').read_text()); dxi_dir = root / 'studies' / 'driven_xi'; r = set()
    for c in m['contracts'].values():
        r.add(os.path.relpath(os.path.realpath(dxi_dir / c['contract'] / 'contract.json'), root))
        for u in c['units'].values():
            p = Path(os.path.realpath(dxi_dir / u['net']))
            r.add(os.path.relpath(p, root))
            r.add(os.path.relpath(p.with_name(p.stem + '.manifest.json'), root))   # Audit re-audit 12-05 R05: provenance manifest
    return sorted(r)


def closure(root=REPO, here=HERE):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu')
    r = subprocess.run([sys.executable, '-B', '-c', TRACE, str(root), str(here)] + [str(f) for f in cfg_files(here)], capture_output=True, text=True, env=env,
                       cwd=str(root / 'studies' / 'driven_xi'))
    if r.returncode != 0:
        raise SystemExit(f'import closure trace failed:\n{r.stderr[-3000:]}')
    return json.loads(r.stdout.strip().splitlines()[-1])


def required(root=REPO, here=HERE, traced=None):
    return sorted(set(DIRECT) | set(traced if traced is not None else closure(root, here)) | set(model_inputs(root, here)))


def nested_pairs(o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, str) and len(v) == 64 and all(ch in '0123456789abcdef' for ch in v):
                out.append((k, v))
            else:
                nested_pairs(v, out)
    elif isinstance(o, list):
        for v in o:
            nested_pairs(v, out)
    return out


def check(root=REPO, here=HERE, traced=None):
    """Problems ([] = the freeze verifies completely)."""
    mp = here / 'FREEZE_MANIFEST.json'
    if not mp.exists():
        return ['FREEZE_MANIFEST.json missing']
    files = json.loads(mp.read_text())['files']; bad = []
    bad += [f'not listed: {f}' for f in required(root, here, traced) if f not in files]
    seen = set(); todo = []
    for f, h in files.items():
        q = root / f
        if not q.is_file():
            bad.append(f'missing: {f}')
        elif sha(q) != h:
            bad.append(f'changed: {f}')
        elif f.endswith('FREEZE_MANIFEST.json'):
            todo.append(f)
    while todo:   # transitive: every entry of every listed nested manifest
        fm = todo.pop()
        if fm in seen:
            continue
        seen.add(fm)
        for f, h in nested_pairs(json.loads((root / fm).read_text()), []):
            g = nas_to_copy(f, root)   # repository copy: recorded NAS absolute path -> same relative path under root
            q = next((x for x in ((Path(g) if os.path.isabs(g) else root / g), root / os.path.dirname(fm) / g) if x.is_file()), None)
            if q is None:
                bad.append(f'missing (listed in {fm}): {f}')
            elif sha(q) != h:
                bad.append(f'changed (listed in {fm}): {f}')
            elif str(f).endswith('FREEZE_MANIFEST.json'):
                todo.append(os.path.relpath(q, root))
    return bad


def main():
    if '--check' in sys.argv:
        bad = check(); print('freeze verifies' if not bad else 'WARNING freeze does not verify (not enforced):\n' + '\n'.join(bad)); return 0
    req = required()
    if '--list' in sys.argv:
        print('\n'.join(req)); print(len(req), 'files', file=sys.stderr); return 0
    if json.loads((HERE / 'models.json').read_text())['final'] is not True:
        raise SystemExit('refusing: models.json is the provisional checkpoint set')
    mp = HERE / 'FREEZE_MANIFEST.json'
    if mp.exists():
        raise SystemExit('FREEZE_MANIFEST.json exists: refusing to overwrite')
    missing = [f for f in req if not (REPO / f).is_file()]
    if missing:
        raise SystemExit(f'missing: {missing}')
    rec = dict(study='G2 driven_long_c12', frozen_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), files={f: sha(REPO / f) for f in req})
    fd = os.open(str(mp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444); os.write(fd, json.dumps(rec, indent=1).encode()); os.close(fd)
    print('wrote', mp, len(req), 'files'); return 0


if __name__ == '__main__':
    sys.exit(main())
