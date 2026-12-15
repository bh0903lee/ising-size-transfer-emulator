"""backbone_nn_c12 freeze (PLAN.md section 11): writes FREEZE_MANIFEST.json = sha256 of every file the study needs (NEED,
the single source of that list), after checking the freeze preconditions. Run on the NAS AFTER the independent audit:

  python -B nc_freeze.py            refuses if FREEZE_MANIFEST.json exists (a new freeze = remove it deliberately first)
  python -B nc_freeze.py --check    exit 0 iff the manifest exists, lists NEED, every sha256 matches the files now, every
                                    file of the frozen folders' manifests still matches, and the reused G1 files match G1's hashes
  python -B nc_freeze.py --dry      print the precondition problems (nothing written)

r4 (pool): in a production copy (bjplib.site() != 'nas', $REPO/G1_SITE.json) --check is the same except for ONE rule: a
file listed in a frozen folder's manifest may be ABSENT iff it is not in COPY_LIST_POOL.txt (files the GPU stages never
read: e.g. the data set 0 emulator nets and calibration files listed by protocol/FREEZE_MANIFEST.json; they stay on
the NAS). Every file that IS in COPY_LIST_POOL.txt must be present, and every present file must match its hash.
Absolute NAS paths in the frozen manifests are re-rooted onto the copy (NAS_ROOT).

Preconditions: every NEED file exists; the configs equal make_cfgs.py's output; the reused G1 files equal G1's own
FREEZE_MANIFEST.json / ANALYSIS_MANIFEST.json entries; every file of the frozen folders (ml_baselines, headtohead,
protocol) present here matches their manifests (G1 freeze.py walk); the external runs of both contracts have LOCK.json
and truth/TRUTH_MANIFEST.json; no output folder OUT_nc1 / OUT_nc2 exists yet.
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
S = 'studies/backbone_nn_c12/'
G = 'studies/backbone_j2_potts/'
OURS = ('PLAN.md', 'cfg_nc1.json', 'cfg_nc2.json', 'make_cfgs.py', 'nn_mlb.py', 'nq.py', 'nc_post.py', 'nc_summary.py', 'nc_freeze.py',
        'run_nc12.sh', 'launch_cards.sh', 'cards_nas.json', 'tests/test_nc12.py', 'cards_pool.json', 'pool_copy.py', 'COPY_LIST_POOL.txt')
G1_REUSED = ('j2_mlb.py', 'bq.py', 'phase_metrics.py', 'bjplib/__init__.py', 'bjplib/truthguard.py', 'bjplib/jq.py', 'bjplib/divergence.py',
             'FREEZE_MANIFEST.json', 'ANALYSIS_MANIFEST.json')
NEED = sorted({S + f for f in OURS} | {G + f for f in G1_REUSED}
              | {'studies/ml_baselines/mlb.py', 'studies/ml_baselines/mlblib/models.py'}
              | {f'studies/{x}/FREEZE_MANIFEST.json' for x in ('ml_baselines', 'headtohead', 'protocol')})
FROZEN = [f for f in NEED if f.endswith('FREEZE_MANIFEST.json') and not f.startswith((S, G))]
EXTERNAL = [f'studies/headtohead/MAIN_OUT/s{k}' for k in (1, 2)] + [f'studies/protocol/REP_OUT_s{k}' for k in (1, 2)]
MANIFEST = HERE / 'FREEZE_MANIFEST.json'
NAS_ROOT = Path('.')   # absolute paths of the frozen manifests (r4)
COPY_LIST = HERE / 'COPY_LIST_POOL.txt'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


FILE_KEYS = ('files', 'code_files', 'contract_json', 'nets', 'precal', 'result_template')   # the file maps of the three manifests


def manifest_files(fm, root=REPO):
    """[(listed path, resolved path under root, sha256)] of every file map of a frozen folder's manifest (explicit keys,
    no hex heuristic). Absolute paths inside this repository are re-rooted (so a copied tree is checked as itself);
    relative paths are tried against root, then against the manifest's folder."""
    m = json.loads((root / fm).read_text()); out = []
    for key in FILE_KEYS:
        for f, h in (m.get(key) or {}).items():
            if os.path.isabs(f):
                q = []
                for base in (REPO, NAS_ROOT):   # r4: NAS absolute paths are re-rooted in a copy too
                    try:
                        q.append(root / Path(f).relative_to(base))
                    except ValueError:
                        pass
                q = q or [Path(f)]
            else:
                q = [root / f, root / os.path.dirname(fm) / f]
            out.append((f, next((x for x in q if x.is_file()), None), h))
    return out


def rel_of(f, fm):
    """Repository-relative candidate forms of a path listed in the frozen manifest fm: an absolute REPO / NAS path ->
    its one relative form; a relative path -> as written and relative to the manifest's folder (as manifest_files)."""
    if os.path.isabs(f):
        for base in (REPO, NAS_ROOT):
            try:
                return {str(Path(f).relative_to(base))}
            except ValueError:
                pass
        return {f}
    return {f, os.path.normpath(os.path.join(os.path.dirname(fm), f))}


def frozen_problems(root=REPO, optional=()):
    """Every file listed in the frozen folders' manifests must exist and match (audit Audit M2: a missing file fails).
    r4: a file whose repository-relative path is in `optional` may be absent (pool copy: not in COPY_LIST_POOL.txt)."""
    bad = []; optional = set(optional)
    for fm in FROZEN:
        if not (root / fm).is_file():
            bad.append(f'missing: {fm}'); continue
        for f, q, h in manifest_files(fm, root):
            if q is None:
                if not rel_of(f, fm) & optional:
                    bad.append(f'missing: {f}')
            elif sha(q) != h:
                bad.append(f)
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


def preconditions():
    bad = [f'missing: {f}' for f in NEED if not (REPO / f).is_file()]
    if bad:
        return bad
    r = subprocess.run([sys.executable, '-B', str(HERE / 'make_cfgs.py')], capture_output=True, text=True)
    if r.returncode != 0 or 'wrote' in r.stdout:
        bad.append('configs differ from make_cfgs.py output: ' + (r.stdout + r.stderr).strip()[-300:])
    bad += g1_problems()
    bad += [f'frozen file changed: {f}' for f in frozen_problems()]
    for e in EXTERNAL:
        for f in ('LOCK.json',) + (('truth/TRUTH_MANIFEST.json',) if 'protocol' in e else ()):
            if not (REPO / e / f).is_file():
                bad.append(f'external run incomplete: {e}/{f}')
    bad += [f'output folder exists before the freeze: {o}' for o in ('OUT_nc1', 'OUT_nc2') if (HERE / o).exists()]
    return bad


def pool_optional(root=REPO):
    """Frozen-manifest files a pool copy may lack: those not in COPY_LIST_POOL.txt (r4)."""
    listed = set(COPY_LIST.read_text().split())
    out = set()
    for fm in FROZEN:
        for f, q, h in manifest_files(fm, root):
            c = rel_of(f, fm)
            if not c & listed:          # optional only if NO candidate form of the entry is in the copy list
                out |= c
    return out


def check():
    if not MANIFEST.exists():
        return ['FREEZE_MANIFEST.json missing']
    m = json.loads(MANIFEST.read_text())['files']
    bad = [f'not listed: {f}' for f in NEED if f not in m]
    bad += [f'changed: {f}' for f, h in m.items() if not (REPO / f).is_file() or sha(REPO / f) != h]
    # r4: in a production copy (site != nas) frozen-manifest files outside COPY_LIST_POOL.txt may be absent
    sys.path.insert(0, str(REPO / G))
    import bjplib
    opt = pool_optional() if bjplib.site() != 'nas' and COPY_LIST.is_file() else ()
    # audits m3 / Audit M2: also every file of the frozen folders' manifests (missing = failure) and the reused G1 files
    bad += [f'frozen file changed or missing: {f}' for f in frozen_problems(optional=opt)] + g1_problems()
    return bad


def main():
    if '--check' in sys.argv:
        bad = check(); print('manifest verifies' if not bad else '\n'.join(bad)); return 1 if bad else 0
    if '--dry' in sys.argv:
        bad = preconditions(); print('preconditions pass' if not bad else '\n'.join(bad)); return 1 if bad else 0
    if MANIFEST.exists():
        raise SystemExit('FREEZE_MANIFEST.json exists: refusing to overwrite (remove it deliberately for a new freeze)')
    bad = preconditions()
    if bad:
        raise SystemExit('refusing to freeze:\n  ' + '\n  '.join(bad))
    rec = dict(study='backbone_nn_c12 (MPNN on NN contracts 1 and 2)', frozen_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
               plan=S + 'PLAN.md', files={f: sha(REPO / f) for f in NEED})
    fd = os.open(str(MANIFEST), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444); os.write(fd, json.dumps(rec, indent=1).encode()); os.close(fd)
    print('wrote', MANIFEST, len(rec['files']), 'files'); return 0


if __name__ == '__main__':
    sys.exit(main())
