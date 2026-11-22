"""Hash lock for predictions made before any truth exists.

Guarantee: a TAMPER-EVIDENT record. After the lock, any change, addition or deletion of locked predictions, config,
code, external checkpoints or contract files, any re-creation of the lock, and truth files that pre-date the lock or do
not carry the lock digest are detected (verify -> ok False with the reason). The digest in the truth RNG label ties the
scored truth to this lock.
Not guaranteed: a blind evaluation. The truth stream is a deterministic function of config + lock digest, so anyone
with write access can compute it and build a new output directory; detection also relies on the ledger files being
intact (record the printed digest externally to cover that).

create()
  * refuses if any truth file already exists (by glob), if LOCK.json exists, or if ANY ledger already has an entry for
    this lock path (a deleted-and-recreated lock is refused at creation and detected by verify);
  * records UTC time, sha256 of every prediction file (the LOCKED SET), of the code files (including imported
    unchanged code from other folders, trained external nets and the contract manifest) and of the config;
  * writes LOCK.json (exclusive create) and appends "<utc> <sha256(LOCK.json)> <abs lock path>" to every ledger:
    <base>/LOCK_LEDGER.txt and an optional task-level ledger outside <base> (passed by the caller; the released pipelines pass none). The digest is also printed
    so it can be pasted into a message/commit.
verify() -> ok only if ALL hold (each failure is reported by name):
  * every locked artifact directory (contract) has exactly its locked file set and hashes;   (artifact_changes)
  * every locked prediction still has its locked hash;           (changed_predictions)
  * no file matching the prediction globs exists outside the locked set;   (unlocked_predictions)
  * the config and every locked code file are unchanged;         (config_changed, code_changed)
  * every ledger has exactly one entry for this lock path and it carries the current LOCK.json digest;  (ledger)
  * truth files exist, all with mtime strictly after the lock, and every truth .npz carries lock_sha == digest
    (the truth stages put the digest into the truth RNG label and store it, so truth cannot be generated before the
    lock and copied in);                                         (truth_*)
Scoring reads predictions only through Locked (membership + hash checked at read time).
"""
import glob
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

RESERVED = ('truth', 'hom', 'tierb', 'small', 'gpfss', 'm4', 'relax', 'fss_t', 'lea', 'oracle')


def check_method_names(names):
    """Method names become RNG labels and file prefixes; refuse names that collide with truth/baseline streams/files."""
    for n in names:
        if not n or any(n.lower() == r or n.lower().startswith(r) for r in RESERVED) or '/' in n:
            raise ValueError(f'reserved or invalid method name: {n!r} (reserved prefixes {RESERVED})')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _expand(globs, base):
    out = []
    for gpat in globs:
        out += sorted(glob.glob(str(Path(base) / gpat), recursive=True))
    return sorted(set(p for p in out if os.path.isfile(p)))


def _dir_hashes(d):
    d = Path(d)
    return {os.path.relpath(p, d): sha256(p) for p in _expand(['**'], d)}


def _ledger_entries(ledger, lock_path):
    if not Path(ledger).exists():
        return []
    key = str(Path(lock_path).resolve())
    out = []
    for ln in Path(ledger).read_text().splitlines():   # "<YYYY-mm-dd HH:MM:SS UTC> <sha256> <abs path>"
        parts = ln.split()
        if len(parts) >= 5 and parts[-1] == key:
            out.append(parts[-2])
    return out


def create(lock_path, base, pred_globs, code_files, cfg_path, truth_globs, note='', task_ledger=None, artifact_dirs=(),
           required=()):
    """artifact_dirs: directories (e.g. the contract) whose EXACT file set and hashes are locked (additions, deletions
    and changes are all detected by verify)."""
    lock_path = Path(lock_path).resolve(); base = Path(base)
    ledgers = [base / 'LOCK_LEDGER.txt'] + ([Path(task_ledger)] if task_ledger else [])
    truth = _expand(truth_globs, base)
    if truth:
        raise RuntimeError(f'refusing to lock: truth files already exist: {truth[:5]}')
    for lg in ledgers:
        if _ledger_entries(lg, lock_path):
            raise RuntimeError(f'refusing to lock: {lg} already has an entry for {lock_path} (re-locking is not allowed)')
    preds = _expand(pred_globs, base)
    if not preds:
        raise RuntimeError('nothing to lock')
    missing_req = [r for r in required if not (base / r).is_file()]
    if missing_req:   # the full prediction set the config promises must exist
        raise RuntimeError(f'refusing to lock: {len(missing_req)} expected prediction files missing, e.g. {missing_req[:5]}')
    missing = [p for p in code_files if not os.path.isfile(p)]
    if missing:
        raise RuntimeError(f'code files to lock do not exist: {missing}')
    rel = lambda p: os.path.relpath(p, base)
    rec = dict(schema='h2h_lock_v2', created_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
               created_epoch=time.time(), note=note, pred_globs=list(pred_globs),
               predictions={rel(p): sha256(p) for p in preds},
               code={str(Path(p).resolve()): sha256(p) for p in code_files},
               config={str(Path(cfg_path).resolve()): sha256(cfg_path)},
               truth_globs=list(truth_globs), ledgers=[str(Path(l).resolve()) for l in ledgers],
               artifacts={str(Path(a).resolve()): _dir_hashes(a) for a in artifact_dirs}, required=list(required))
    with open(lock_path, 'x') as f:
        json.dump(rec, f, indent=1)
    d = sha256(lock_path)
    for lg in ledgers:
        Path(lg).parent.mkdir(parents=True, exist_ok=True)
        with open(lg, 'a') as f:
            f.write(f"{rec['created_utc']} {d} {lock_path}\n")
    return d, rec


def verify(lock_path, base, check_code=True):
    """check_code=False skips the code-file hashes (the released code is not the hashed code)."""
    base = Path(base); lock_path = Path(lock_path).resolve(); rec = json.loads(lock_path.read_text()); d = sha256(lock_path)
    out = dict(lock_sha256=d, created_utc=rec['created_utc'], n_predictions=len(rec['predictions']))
    out['changed_predictions'] = {p: 'missing' if not (base / p).exists() else 'changed'
                                  for p, h in rec['predictions'].items() if not (base / p).exists() or sha256(base / p) != h}
    out['unlocked_predictions'] = [os.path.relpath(p, base) for p in _expand(rec.get('pred_globs', []), base)
                                   if os.path.relpath(p, base) not in rec['predictions']]
    out['config_changed'] = [p for p, h in rec['config'].items() if not os.path.exists(p) or sha256(p) != h]
    out['code_changed'] = [p for p, h in rec['code'].items() if not os.path.exists(p) or sha256(p) != h] if check_code else []
    out['artifact_changes'] = {}
    for a, files in rec.get('artifacts', {}).items():
        now = _dir_hashes(a) if os.path.isdir(a) else {}
        diff = dict(added=sorted(set(now) - set(files)), removed=sorted(set(files) - set(now)),
                    changed=sorted(k for k in set(now) & set(files) if now[k] != files[k]))
        if any(diff.values()):
            out['artifact_changes'][a] = diff
    led = {}
    for lg in rec.get('ledgers', [str(base / 'LOCK_LEDGER.txt')]):
        e = _ledger_entries(lg, lock_path)
        if e != [d]:
            led[lg] = e
    out['ledger_problems'] = led
    truth = _expand(rec['truth_globs'], base)
    out['truth_files'] = len(truth)
    out['truth_not_after_lock'] = [os.path.relpath(p, base) for p in truth if os.path.getmtime(p) <= rec['created_epoch']]
    bad = []
    for p in truth:
        if p.endswith('.npz'):
            with np.load(p) as z:
                if 'lock_sha' not in z.files or str(z['lock_sha']) != d:
                    bad.append(os.path.relpath(p, base))
    out['truth_without_lock_sha'] = bad
    out['ok'] = bool(truth) and not any(out[k] for k in ('changed_predictions', 'unlocked_predictions', 'config_changed',
                                                          'code_changed', 'artifact_changes', 'ledger_problems', 'truth_not_after_lock',
                                                          'truth_without_lock_sha'))
    return out


PREFLIGHT_KEYS = ('changed_predictions', 'unlocked_predictions', 'config_changed', 'code_changed', 'artifact_changes',
                  'ledger_problems')


def preflight(lock_path, base, check_code=True):
    """Checks that must pass BEFORE an (expensive) truth computation starts: every verify item except the truth
    ones, including artifact (contract) changes. Raises with the failing items."""
    v = verify(lock_path, base, check_code); bad = {k: v[k] for k in PREFLIGHT_KEYS if v[k]}
    if bad:
        raise RuntimeError(f'lock preflight failed before truth: {bad}')
    return v


def write_truth_manifest(base, expected, lock_sha, digest_source='lock'):
    """After the truth stage: hashes of the exact expected truth set (relative paths). Refuses if any is missing or if
    other files exist under truth/."""
    base = Path(base); have = sorted(os.path.relpath(p, base) for p in _expand(['truth/**'], base))
    missing = sorted(set(expected) - set(have)); extra = sorted(set(have) - set(expected) - {'truth/TRUTH_MANIFEST.json'})
    if missing or extra:
        raise RuntimeError(f'truth set incomplete or unexpected: missing {missing[:5]}, extra {extra[:5]}')
    rec = dict(schema='h2h_truth_manifest_v1', lock_sha=lock_sha, lock_digest_source=digest_source, completed_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
               files={r: sha256(base / r) for r in sorted(expected)})
    with open(base / 'truth' / 'TRUTH_MANIFEST.json', 'x') as f:
        json.dump(rec, f, indent=1)
    return sha256(base / 'truth' / 'TRUTH_MANIFEST.json')


def verify_truth_manifest(base, lock_sha):
    """ok if the manifest exists, belongs to this lock, and the truth files are exactly the manifest's, unchanged."""
    base = Path(base); p = base / 'truth' / 'TRUTH_MANIFEST.json'
    if not p.exists():
        return dict(ok=False, reason='no truth manifest')
    rec = json.loads(p.read_text()); have = sorted(os.path.relpath(q, base) for q in _expand(['truth/**'], base))
    have = [h for h in have if h != 'truth/TRUTH_MANIFEST.json']
    changed = [r for r, h in rec['files'].items() if not (base / r).exists() or sha256(base / r) != h]
    extra = sorted(set(have) - set(rec['files']))
    ok = rec['lock_sha'] == lock_sha and not changed and not extra
    return dict(ok=ok, manifest_sha256=sha256(p), lock_match=rec['lock_sha'] == lock_sha, changed=changed, extra=extra, n=len(rec['files']))


def current_sha(lock_path):
    """Digest of an existing LOCK.json (used by truth stages for their RNG label and the lock_sha field)."""
    return sha256(lock_path)


class Locked:
    """Read-only access to the locked prediction set: membership and hash are checked on every read."""

    def __init__(s, lock_path, base):
        s.base = Path(base); s.rec = json.loads(Path(lock_path).read_text())

    def path(s, rel):
        rel = str(rel)
        if rel not in s.rec['predictions']:
            raise PermissionError(f'{rel} is not in the locked prediction set')
        p = s.base / rel
        if sha256(p) != s.rec['predictions'][rel]:
            raise RuntimeError(f'{rel} changed after the lock')
        return p

    def npz(s, rel):
        return dict(np.load(s.path(rel)))

    def json(s, rel):
        return json.loads(s.path(rel).read_text())

    def names(s, prefix=''):
        return sorted(p for p in s.rec['predictions'] if p.startswith(prefix))
