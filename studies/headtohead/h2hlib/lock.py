"""Hash lock for predictions made before any truth exists (successor of shared/fss/runs/E2_BLIND_LOCK.txt).

WHAT THE LOCK GUARANTEES (and what it does not). It is a TAMPER-EVIDENT EXPERIMENT RECORD: after the lock, any change,
addition or deletion of locked predictions, config, code, external checkpoints or contract files, any re-creation of the
lock, and truth files that pre-date the lock or do not carry the lock digest are DETECTED (verify -> ok False with the
reason; changes of the config or of locked code / document files are reported with a warning only). It is NOT a
blind evaluation: anyone with write access to the file system can still compute the truth
themselves (the truth stream is a deterministic function of config + lock digest), look at it, and then build a new
output directory. Preventing that requires an independent custodian who holds the truth (or the truth seed) outside
the experimenter's reach; this code does not provide one. Detection also relies on the ledgers themselves: whoever
edits BOTH ledger files (output-folder and task-level) can make a re-created lock look original; paste the printed digest
into an external record (message/commit) to close that gap. Mixing the digest into the truth RNG label gives provenance
(the scored truth was generated for THIS lock) and forces any pre-computation to happen after the lock, nothing more.
This lock is unrelated to job-ownership / mutual-exclusion locks of other pipelines (e.g. studies/factorial).

create()
  * refuses if any truth file already exists (by glob), if LOCK.json exists, or if ANY ledger already has an entry for
    this lock path (a deleted-and-recreated lock is refused at creation and detected by verify);
  * records UTC time, sha256 of every prediction file (the LOCKED SET), of the code files (including imported
    unchanged code from other folders, trained external nets and the contract manifest) and of the config;
  * writes LOCK.json (exclusive create) and appends "<utc> <sha256(LOCK.json)> <abs lock path>" to every ledger:
    <base>/LOCK_LEDGER.txt and a task-level ledger outside <base> (passed by the caller). The digest is also printed
    so it can be pasted into a message/commit.
verify() -> ok only if ALL hold (each failure is reported by name):
  * every locked artifact directory (contract) has exactly its locked file set and hashes;   (artifact_changes)
  * every locked prediction still has its locked hash;           (changed_predictions)
  * no file matching the prediction globs exists outside the locked set;   (unlocked_predictions)
  * every locked external checkpoint / array (DATA_SUFFIXES) is unchanged;   (input_changed)
  * the config and every other locked code / document file are unchanged;   (config_changed, code_changed: reported
    with a warning, NOT fatal, so that released or relocated code can still verify the locked data)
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
import warnings
from pathlib import Path

import numpy as np

RESERVED = ('truth', 'hom', 'tierb', 'small', 'gpfss', 'm4', 'relax', 'fss_t', 'lea', 'oracle')


DATA_SUFFIXES = ('.pt', '.pth', '.ckpt', '.npz', '.npy')   # locked 'code' entries that are data (checkpoints, arrays)


def check_method_names(names):
    """Method names become RNG labels and file prefixes; refuse names that collide with truth/baseline streams/files."""
    for n in names:
        if not n or any(n.lower() == r or n.lower().startswith(r) for r in RESERVED) or '/' in n:
            raise ValueError(f'reserved or invalid method name: {n!r} (reserved prefixes {RESERVED})')


_RELEASE_MAP = None


def release_map():
    """Public release: result files that were edited for release (machine paths and host names in their text; listed in
    results/EDITED_FILES.tsv) are identified by the sha256 of the original file. This matters for LOCK.json: its digest
    is the identifier from which the reference RNG label is derived ('truth|' + first 16 hex digits), so an exact
    regeneration of a released reference needs the original digest. Files whose digest is not in the table (every file a
    new run writes) keep their own digest. Set ISEMU_EDITED_FILES to another table, or to an empty string to disable."""
    global _RELEASE_MAP
    if _RELEASE_MAP is None:
        _RELEASE_MAP = {}
        t = os.environ.get('ISEMU_EDITED_FILES', str(Path(__file__).resolve().parents[3] / 'results' / 'EDITED_FILES.tsv'))
        if t and Path(t).is_file():
            for line in Path(t).read_text().splitlines()[1:]:
                f = line.split('\t')
                if len(f) == 3:
                    _RELEASE_MAP[f[2]] = f[1]
    return _RELEASE_MAP


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    d = h.hexdigest()
    return release_map().get(d, d)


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
    if missing_req:   # the full prediction set the config promises must exist (Audit A11)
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


def verify(lock_path, base):
    base = Path(base); lock_path = Path(lock_path).resolve(); rec = json.loads(lock_path.read_text()); d = sha256(lock_path)
    out = dict(lock_sha256=d, created_utc=rec['created_utc'], n_predictions=len(rec['predictions']))
    out['changed_predictions'] = {p: 'missing' if not (base / p).exists() else 'changed'
                                  for p, h in rec['predictions'].items() if not (base / p).exists() or sha256(base / p) != h}
    out['unlocked_predictions'] = [os.path.relpath(p, base) for p in _expand(rec.get('pred_globs', []), base)
                                   if os.path.relpath(p, base) not in rec['predictions']]
    out['config_changed'] = [p for p, h in rec['config'].items() if not os.path.exists(p) or sha256(p) != h]
    drift = [p for p, h in rec['code'].items() if not os.path.exists(p) or sha256(p) != h]
    out['input_changed'] = [p for p in drift if p.endswith(DATA_SUFFIXES)]   # locked checkpoints / arrays: data, fatal
    out['code_changed'] = [p for p in drift if not p.endswith(DATA_SUFFIXES)]   # code, configs, documents: warning only
    if out['config_changed'] or out['code_changed']:   # code/config hash pins are informative only (not fatal)
        warnings.warn(f"{lock_path}: config/code differ from the locked hashes (config {len(out['config_changed'])}, "
                      f"code {len(out['code_changed'])} files); continuing, locked data are still checked")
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
    out['ok'] = bool(truth) and not any(out[k] for k in ('changed_predictions', 'unlocked_predictions', 'input_changed',
                                                          'artifact_changes', 'ledger_problems', 'truth_not_after_lock', 'truth_without_lock_sha'))
    return out


PREFLIGHT_KEYS = ('changed_predictions', 'unlocked_predictions', 'input_changed', 'artifact_changes',
                  'ledger_problems')   # config_changed / code_changed: warning only


def preflight(lock_path, base):
    """Checks that must pass BEFORE an (expensive) truth computation starts (A11): every verify item except the truth
    ones, including artifact (contract) changes. Raises with the failing items."""
    v = verify(lock_path, base); bad = {k: v[k] for k in PREFLIGHT_KEYS if v[k]}
    if bad:
        raise RuntimeError(f'lock preflight failed before truth: {bad}')
    return v


def write_truth_manifest(base, expected, lock_sha):
    """After the truth stage: hashes of the exact expected truth set (relative paths). Refuses if any is missing or if
    other files exist under truth/."""
    base = Path(base); have = sorted(os.path.relpath(p, base) for p in _expand(['truth/**'], base))
    missing = sorted(set(expected) - set(have)); extra = sorted(set(have) - set(expected) - {'truth/TRUTH_MANIFEST.json'})
    if missing or extra:
        raise RuntimeError(f'truth set incomplete or unexpected: missing {missing[:5]}, extra {extra[:5]}')
    rec = dict(schema='h2h_truth_manifest_v1', lock_sha=lock_sha, completed_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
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
