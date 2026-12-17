"""Freeze of prior_work_v3 (PLAN.md s7). Refuses unless FREEZE_MANIFEST.json
  (a) lists every file the study uses: the import scan (v3.py, v3lib.*, v3_dxi.py, v3_score.py and everything they import
      from the project tree, frozen prior_work / headtohead / local_kernel / driven_xi modules included), the static list
      (plan, cfgs, launcher, tests, this file) and the bound inputs (net, its record / manifest, cfg_pw.json,
      contract.json, prior_work/FREEZE_MANIFEST.json, the D_s1 arrays of the descriptive ODE-limit context, the EM-2000
      gate record of D_s2, run A's reference files of cfg_v3 drive.reference_sha256, driven_xi/PLAN.md);
  (b) every listed sha256 equals the file's current hash;
  (c) every file listed inside the referenced manifest studies/prior_work/FREEZE_MANIFEST.json still has the hash
      recorded there (so the frozen prior_work code and its own references are unchanged).
Usage:  python -B v3_freeze.py list | write [--note TEXT] | check      (exit 0 ok, 1 refused)
'write' is run once after the audit fixes (never by a job); 'check' runs in the launcher, before every job and before
every publish (v3.guard). Paths are relative to the project root; a repository copy (nodeC:~/mirror) uses the
same relative paths. The Python environment is not part of the freeze.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P3 = HERE.parents[1]
MANIFEST = HERE / 'FREEZE_MANIFEST.json'
STATIC = ['PLAN.md', 'cfg_v3.json', 'cfg_dxi_v3.json', 'run_v3.sh', 'v3_worker.sh', 'tests_v3.py', 'v3_freeze.py', 'v3.py', 'v3_dxi.py', 'v3_score.py', 'v3_mirror.sh',
          'v3_cards.py', 'v3_return.py']
REF_MANIFEST = 'studies/prior_work/FREEZE_MANIFEST.json'
SCAN = r'''
import json, os, sys
os.environ['H2H_DEVICE'] = 'cpu'; sys.dont_write_bytecode = True
here, p3 = sys.argv[1], sys.argv[2]; sys.path.insert(0, here)
import v3, v3lib.ems, v3lib.kernel, v3lib.solver, v3lib.frozen, v3_dxi, v3_score, lk_pair, lk_post, pw_post, pw_dxi
fs = set()
for m in list(sys.modules.values()):
    f = getattr(m, '__file__', None)
    if f and os.path.isabs(f) and os.path.exists(f) and os.path.realpath(f).startswith(os.path.realpath(p3) + os.sep):   # relative __file__ (torch._classes) excluded
        fs.add(os.path.relpath(os.path.realpath(f), os.path.realpath(p3)))
print(json.dumps(sorted(fs)))
'''


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def relp(p):
    return os.path.relpath(os.path.realpath(p), os.path.realpath(P3))


def required():
    """Sorted list of project-relative paths the stage uses (derived, not hand-listed except STATIC)."""
    r = subprocess.run([sys.executable, '-B', '-c', SCAN, str(HERE), str(P3)], capture_output=True, text=True, env=dict(os.environ, H2H_DEVICE='cpu'))
    if r.returncode:
        raise SystemExit('import scan failed:\n' + r.stderr[-3000:])
    files = set(json.loads(r.stdout.strip().splitlines()[-1]))
    files |= {relp(HERE / s) for s in STATIC}
    cfg = json.loads((HERE / 'cfg_v3.json').read_text()); n = cfg['net']
    for k in ('path', 'record', 'manifest'):            # SELECTION.json: bound by content in v3.verify (mirror paths differ)
        files.add(relp(HERE / n[k]))
    files.add(relp(HERE / cfg['pw_cfg']))
    pwc = json.loads((HERE / cfg['pw_cfg']).read_text())
    files.add(relp(P3 / 'studies' / 'local_kernel' / pwc['contract'] / 'contract.json'))
    files.add(REF_MANIFEST)
    o = cfg['convergence']['odelimit_reference']                  # descriptive stage A context (existing D_s1 arrays)
    files |= {relp(HERE / o['dir'] / f"{o['net']}.{smp}.{pt}.npz") for pr in o['pairs'] for smp in pr for pt in ('eq', 'tau', 'quench')}
    files.add(relp(HERE / cfg['gate']['em2000_record']))
    dr = cfg['drive']                                            # run A reference (stage C scoring)
    files |= {relp(HERE / dr['reference_dir'] / k) for k in dr['reference_sha256']}
    files.add(relp(P3 / 'studies' / 'driven_xi' / 'PLAN.md'))
    return sorted(f for f in files if not f.startswith('..'))


def inner_ok(p3=P3):
    """Every file in the referenced prior_work manifest still has its recorded hash."""
    m = json.loads((p3 / REF_MANIFEST).read_text()); bad = []
    for k, h in m['files'].items():
        p = p3 / k
        if not p.exists() or sha(p) != h:
            bad.append(k)
    return bad


def check(manifest=MANIFEST):
    if not manifest.exists():
        return ['FREEZE_MANIFEST.json missing']
    m = json.loads(manifest.read_text()); fl = m['files']; bad = []
    for k, h in fl.items():
        p = P3 / k
        if not p.exists() or sha(p) != h:
            bad.append(f'changed: {k}')
    need = set(required())
    bad += [f'not listed: {k}' for k in sorted(need - set(fl))]
    bad += [f'referenced manifest: {k}' for k in inner_ok()]
    return bad


def check_or_die():
    bad = check()
    if bad:
        raise SystemExit('v3 freeze check REFUSED:\n  ' + '\n  '.join(bad[:40]))


def main(argv):
    if not argv or argv[0] not in ('list', 'write', 'check'):
        print(__doc__); return 1
    if argv[0] == 'list':
        print('\n'.join(required())); return 0
    if argv[0] == 'write':
        note = argv[argv.index('--note') + 1] if '--note' in argv else ''
        bad = inner_ok()
        if bad:
            print('referenced prior_work manifest does not match:', bad[:10]); return 1
        fl = {k: sha(P3 / k) for k in required()}
        MANIFEST.write_text(json.dumps(dict(study='N18 prior_work_v3', note=note, frozen_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), files=fl), indent=1))
        print(f'wrote {MANIFEST} ({len(fl)} files)'); return 0
    bad = check()
    print('freeze check ' + ('ok' if not bad else 'REFUSED:\n  ' + '\n  '.join(bad[:40]))); return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
