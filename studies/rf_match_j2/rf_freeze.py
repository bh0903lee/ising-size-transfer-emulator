"""rf_match_j2 freeze (PLAN.md section 11): writes FREEZE_MANIFEST.json = sha256 of every file the study needs (NEED,
the single source of that list), after checking the freeze preconditions. Run on the NAS AFTER the independent audits:

  python -B rf_freeze.py            refuses if FREEZE_MANIFEST.json exists (a new freeze = remove it deliberately first)
  python -B rf_freeze.py --check    exit 0 iff the manifest exists, lists NEED, every sha256 matches the files now, every
                                    file of the frozen folders' manifests exists and matches, and the reused G1 files
                                    match G1's own frozen hashes (called by every worker / seed and by every card-loop pass)
  python -B rf_freeze.py --dry      print the precondition problems (nothing written)
  python -B rf_freeze.py --amend REASON
                                    (r4, after outputs exist) replace the manifest by an amended one iff it exists, OUT_*
                                    exist, no OUT_*/i9/rf_post*.json exists yet, every precondition except 'no OUT_*' passes, NEED is unchanged and the ONLY
                                    changed files are AMENDABLE (post-processing code, its tests, PLAN.md, this script;
                                    none of them is in any LOCK.json code list). The new manifest keeps the original
                                    frozen_utc and appends {utc, reason, previous_manifest_sha256, changed} to 'amendments';
                                    FREEZE_LEDGER.txt gets one line (utc, amend, old sha, new sha, reason) before the
                                    manifest is replaced (atomic os.replace). Anything else -> refusal, nothing written.

Preconditions: every NEED file exists; the 18 configs equal make_cfgs.py's output; the reused G1 files equal G1's
FREEZE_MANIFEST.json / ANALYSIS_MANIFEST.json entries; every file of the frozen folders (ml_baselines, headtohead,
protocol, factorial = fmodel.py) matches their manifests (a missing file fails); the external runs of the three data sets
are complete (protocol_j2/C_OUT/s<k>/contract/contract.json, protocol_j2/I9_OUT_s<k>/LOCK.json + truth/TRUTH_MANIFEST.json)
and the radius-7 reference outputs exist (backbone_j2_potts/OUT_j2_s<k>/i9/LOCK.json, score_i9.json; existence only, their
content is read by rf_post.py after our lock); no output folder OUT_* exists yet.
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
S = 'studies/rf_match_j2/'
G = 'studies/backbone_j2_potts/'
ARMS, KS = ('a', 'ap', 'b'), (0, 1, 2)
CFGS = tuple(f'cfg_{a}{k}{s}.json' for a in ARMS for k in KS for s in ('', '_p400'))
OURS = ('PLAN.md', 'make_cfgs.py', 'rf_mlb.py', 'rq.py', 'rf_post.py', 'rf_summary.py', 'rf_freeze.py', 'rf_mem_probe.py', 'run_rf.sh', 'launch_cards.sh',
        'cards_nas.json', 'rflib/__init__.py', 'rflib/femu.py', 'rflib/guard_extra.py', 'tests/test_rf.py') + CFGS
G1_REUSED = ('j2_mlb.py', 'bq.py', 'phase_metrics.py', 'bjplib/__init__.py', 'bjplib/truthguard.py', 'bjplib/jq.py', 'bjplib/divergence.py',
             'FREEZE_MANIFEST.json', 'ANALYSIS_MANIFEST.json')
FROZEN_DIRS = ('ml_baselines', 'headtohead', 'protocol', 'factorial')
NEED = sorted({S + f for f in OURS} | {G + f for f in G1_REUSED}
              | {'studies/ml_baselines/mlb.py', 'studies/ml_baselines/mlblib/models.py', 'studies/factorial/fmodel.py'}
              | {f'studies/{x}/FREEZE_MANIFEST.json' for x in FROZEN_DIRS})
FROZEN = [f'studies/{x}/FREEZE_MANIFEST.json' for x in FROZEN_DIRS]
EXTERNAL = ([f'studies/protocol_j2/C_OUT/s{k}/contract/contract.json' for k in KS]
            + [f'studies/protocol_j2/I9_OUT_s{k}/{f}' for k in KS for f in ('LOCK.json', 'truth/TRUTH_MANIFEST.json')]
            + [f'{G}OUT_j2_s{k}/i9/{f}' for k in KS for f in ('LOCK.json', 'score_i9.json')])
MANIFEST = HERE / 'FREEZE_MANIFEST.json'
LEDGER = HERE / 'FREEZE_LEDGER.txt'
AMENDABLE = ('rf_post.py', 'tests/test_rf.py', 'PLAN.md', 'rf_freeze.py')   # r4: files an amendment may change (not in any lock)
FILE_KEYS = ('files', 'code_files', 'contract_json', 'nets', 'precal', 'result_template')   # the file maps of the frozen manifests


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest_files(fm, root=REPO):
    """[(listed path, resolved path or None, sha256)] of every file map of a frozen folder's manifest (explicit keys).
    Absolute paths inside this repository are re-rooted; relative paths are tried against root, then the manifest's folder."""
    m = json.loads((root / fm).read_text()); out = []
    for key in FILE_KEYS:
        v = m.get(key)
        if not isinstance(v, dict):
            continue
        for f, h in v.items():
            if not (isinstance(h, str) and len(h) == 64):
                continue
            if os.path.isabs(f):
                try:
                    q = [root / Path(f).relative_to(REPO)]
                except ValueError:
                    q = [Path(f)]
            else:
                q = [root / f, root / os.path.dirname(fm) / f]
            out.append((f, next((x for x in q if x.is_file()), None), h))
    return out


def frozen_problems(root=REPO):
    bad = []
    for fm in FROZEN:
        if not (root / fm).is_file():
            bad.append(f'missing: {fm}'); continue
        for f, q, h in manifest_files(fm, root):
            if q is None:
                bad.append(f'missing: {fm}: {f}')
            elif sha(q) != h:
                bad.append(f'{fm}: {f}')
    return bad


def g1_problems(root=REPO):
    """Reused G1 files must be the bytes G1 froze (FREEZE_MANIFEST.json, or ANALYSIS_MANIFEST.json for phase_metrics.py)."""
    rd = lambda f: json.loads((root / G / f).read_text())['files'] if (root / G / f).is_file() else {}
    fz, an = rd('FREEZE_MANIFEST.json'), rd('ANALYSIS_MANIFEST.json')
    bad = [f'missing: {G}{f}' for f in ('FREEZE_MANIFEST.json', 'ANALYSIS_MANIFEST.json') if not (root / G / f).is_file()]
    for f in G1_REUSED:
        if f.endswith('MANIFEST.json'):
            continue
        want = fz.get(G + f) or an.get(G + f)
        if want is None or not (root / G / f).is_file() or sha(root / G / f) != want:
            bad.append(f'G1 file differs from its frozen hash: {G + f}')
    return bad


def outputs():
    return sorted(p.name for p in HERE.glob('OUT_*'))


def preconditions(allow_outputs=False):
    bad = [f'missing: {f}' for f in NEED if not (REPO / f).is_file()]
    if bad:
        return bad
    r = subprocess.run([sys.executable, '-B', str(HERE / 'make_cfgs.py')], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu'))
    if r.returncode != 0 or 'wrote' in r.stdout:
        bad.append('configs differ from make_cfgs.py output: ' + (r.stdout + r.stderr).strip()[-300:])
    bad += g1_problems()
    bad += [f'frozen file changed: {f}' for f in frozen_problems()]
    bad += [f'external run / reference incomplete: {f}' for f in EXTERNAL if not (REPO / f).is_file()]
    if not allow_outputs:
        bad += [f'output folder exists before the freeze: {o}' for o in outputs()]
    return bad


def check():
    if not MANIFEST.exists():
        return ['FREEZE_MANIFEST.json missing']
    m = json.loads(MANIFEST.read_text())['files']
    bad = [f'not listed: {f}' for f in NEED if f not in m]
    bad += [f'changed or missing: {f}' for f, h in m.items() if not (REPO / f).is_file() or sha(REPO / f) != h]
    bad += [f'frozen file changed or missing: {f}' for f in frozen_problems()] + g1_problems()
    return bad


def amend_problems(old, new):
    """Why an amendment from the old manifest's file map to the new one (sha256 now) is refused ([] = allowed)."""
    bad = [f'in the old manifest but not in NEED: {f}' for f in sorted(set(old) - set(new))]
    bad += [f'in NEED but not in the old manifest: {f}' for f in sorted(set(new) - set(old))]
    changed = sorted(f for f in set(old) & set(new) if old[f] != new[f])
    allowed = {S + f for f in AMENDABLE}
    bad += [f'changed but not amendable: {f}' for f in changed if f not in allowed]
    if not changed and not bad:
        bad.append('nothing changed: no amendment needed')
    return bad


def amend(reason):
    if not MANIFEST.exists():
        raise SystemExit('refusing to amend: FREEZE_MANIFEST.json missing (use the plain freeze)')
    if not outputs():
        raise SystemExit('refusing to amend: no OUT_* exists (remove the manifest deliberately and use the plain freeze)')
    done = sorted(str(p.relative_to(HERE)) for p in HERE.glob('OUT_*/i9/rf_post*.json'))
    if done:   # audit 2026-12-12 MAJOR-1: no post-processing change once its results exist
        raise SystemExit('refusing to amend: post-processing results exist: ' + ', '.join(done))
    bad = preconditions(allow_outputs=True)
    if bad:
        raise SystemExit('refusing to amend:\n  ' + '\n  '.join(bad))
    old_sha = sha(MANIFEST); old = json.loads(MANIFEST.read_text()); new = {f: sha(REPO / f) for f in NEED}
    bad = amend_problems(old['files'], new)
    if bad:
        raise SystemExit('refusing to amend:\n  ' + '\n  '.join(bad))
    utc = time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())
    changed = {f: dict(old=old['files'][f], new=new[f]) for f in sorted(new) if old['files'][f] != new[f]}
    rec = dict(old, files=new, amendments=list(old.get('amendments') or []) + [
        dict(utc=utc, reason=reason, previous_manifest_sha256=old_sha, changed=changed, outputs_present=outputs())])
    tmp = MANIFEST.with_name(f'.{MANIFEST.name}.tmp.{os.getpid()}')
    try:
        tmp.write_text(json.dumps(rec, indent=1)); os.chmod(tmp, 0o444); new_sha = sha(tmp)
        if sha(MANIFEST) != old_sha:
            raise SystemExit('refusing to amend: FREEZE_MANIFEST.json changed during the amendment')
        with open(LEDGER, 'a') as fh:
            fh.write(f'{utc} amend {old_sha} -> {new_sha} {json.dumps(reason)}\n')
        os.replace(tmp, MANIFEST)
    finally:
        if tmp.exists():
            tmp.unlink()
    bad = check()
    print('amended', MANIFEST, f'{old_sha[:12]} -> {new_sha[:12]};', len(changed), 'files changed:', ', '.join(changed),
          '| check:', 'manifest verifies' if not bad else bad); return 1 if bad else 0


def main():
    if '--amend' in sys.argv:
        i = sys.argv.index('--amend')
        if i + 1 >= len(sys.argv) or not sys.argv[i + 1].strip() or sys.argv[i + 1].startswith('--'):
            raise SystemExit('usage: rf_freeze.py --amend REASON (a non-empty reason is required)')
        return amend(sys.argv[i + 1].strip())
    if '--check' in sys.argv:
        bad = check(); print('manifest verifies' if not bad else '\n'.join(bad)); return 1 if bad else 0
    if '--dry' in sys.argv:
        bad = preconditions(); print('preconditions pass' if not bad else '\n'.join(bad)); return 1 if bad else 0
    if MANIFEST.exists():
        raise SystemExit('FREEZE_MANIFEST.json exists: refusing to overwrite (remove it deliberately for a new freeze)')
    bad = preconditions()
    if bad:
        raise SystemExit('refusing to freeze:\n  ' + '\n  '.join(bad))
    rec = dict(study='rf_match_j2 (receptive radius: emulator AR4-RF9 and MPNN radius 2 on the J2 = 0.5 data sets 0-2)',
               frozen_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), plan=S + 'PLAN.md', files={f: sha(REPO / f) for f in NEED})
    tmp = MANIFEST.with_name(f'.{MANIFEST.name}.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(rec, indent=1)); os.chmod(tmp, 0o444)
    try:
        os.link(tmp, MANIFEST)
    finally:
        tmp.unlink()
    print('wrote', MANIFEST, len(rec['files']), 'files'); return 0


if __name__ == '__main__':
    sys.exit(main())
