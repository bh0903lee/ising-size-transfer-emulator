"""Provenance, atomic IO, resumable checkpoints and file-access evidence for the Potts replication (Audit N4-01/02/03/05).

Identity. Every expensive unit (selection candidate, rollout (method, L), protocol rollout, truth pass, precal rep) has an
IDENTITY dict (what determines its numbers: parent hashes, shape, RNG label, code hash, device type, torch version,
compile flag). identity_sha = sha256 of its canonical JSON. A checkpoint or a final output is accepted only if it carries
the identity_sha of the job that wants it; otherwise it is moved to work/invalidated/ with a reason record (never
silently reused, never deleted).

Final outputs: write_output() = temporary file -> fsync -> os.replace (atomic) for the .npz, then the sidecar
<file>.sidecar.json (identity, identity_sha, sha256, shapes, dtypes, steps, wall time). is_complete() requires all of: the
sidecar exists and parses, its identity_sha is the expected one, the file hash equals the sidecar's, the arrays load and
have the recorded shapes. A file that exists but fails any of these is invalidated (moved), not trusted.

Checkpoints (Ckpt): torch.save of the full sampler state (coarse/micro state, generator state, float64 accumulators,
completed step index k = number of finished steps, i.e. the next step to run is k) to a temporary file and os.replace.
Saved every `every_s` seconds of wall time (default 900 s = 15 min; positions do not change the numbers: resume is exact)
or every `every_steps` steps (tests). Removed after the final output and its sidecar are committed.

Fault injection (tests only): environment variable POTTS_FAULT='<point>@<job-substring>@<k>' makes maybe_fault() kill the
process with os._exit(91) at that point (points: burn, record, before_output, before_sidecar, after_lock, ...).
Production never sets it.

Fencing (re-audit 2026-10-19, item 7): while pottslib.runner executes a job it sets a per-thread fence (claim file +
attempt token); check_fence() - called at every commit point (write_output before the data and before the sidecar,
candidate commit, pass-1 state, decisions, locks, truth manifests) - raises FencedOut if the claim no longer carries the
token. Outside the runner (direct stage calls, tests) no fence is set.

AccessLog: sys.addaudithook-based record of every file opened while active (used by precal and truth to show that no
method output was read). Python audit hooks cannot be removed, so one global hook dispatches to the active logs.
"""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCHEMA = 'potts_guard_v1'


class ProvenanceError(RuntimeError):
    pass


class FencedOut(RuntimeError):
    """The runner claim this process was working under is no longer ours (re-audit 2026-10-19, item 7): every commit
    point refuses to write."""


# ------------------------------------------------------------------------------------------------ attempt-token fencing
import threading as _threading
_FENCE = _threading.local()


def set_fence(claim_path, token):
    """Set by pottslib.runner while a job runs (per thread): commit points then require that <claim_path> still carries
    <token>. None/None clears it (direct stage calls outside the runner are not fenced)."""
    _FENCE.claim, _FENCE.token = (Path(claim_path) if claim_path else None), token


def check_fence(what=''):
    claim = getattr(_FENCE, 'claim', None); token = getattr(_FENCE, 'token', None)
    if claim is None:
        return True
    try:
        rec = json.loads(Path(claim).read_text())
    except (OSError, ValueError):
        rec = {}
    if rec.get('token') != token:
        raise FencedOut(f'claim {Path(claim).name} no longer carries this attempt token ({what}): refusing to commit')
    return True


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), default=_jdefault)


def _jdefault(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def sha_obj(obj):
    return hashlib.sha256(canon(obj).encode()).hexdigest()


def code_sha(paths):
    return {Path(p).name if Path(p).parent.name != 'h2hlib' else 'h2hlib/' + Path(p).name: sha256(p) for p in paths}


def utc():
    return time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())


# ------------------------------------------------------------------------------------------------ atomic IO
def _fsync_replace(tmp, path):
    with open(tmp, 'rb+') as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text); _fsync_replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=1, default=_jdefault))


def exclusive_write_json(path, obj):
    """Create-once AND crash-safe (internal audit 2026-10-20, N-2): the JSON is written to a temporary file in the same
    directory, fsynced, then hard-linked to `path` (os.link fails with FileExistsError if `path` exists: the exclusive
    semantics of open(path, 'x') are kept; a crash before the link leaves only the temporary file, never a truncated
    `path`). The temporary file is removed afterwards."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{time.time_ns()}.tmp')
    try:
        tmp.write_text(json.dumps(obj, indent=1, default=_jdefault))
        with open(tmp, 'rb+') as f:
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def unreadable_json(path):
    """None if `path` parses as JSON (or does not exist); otherwise the parse/IO error text (truncated file)."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        json.loads(path.read_text()); return None
    except (ValueError, OSError) as e:
        return f'{type(e).__name__}: {e}'


def quarantine_unreadable_json(path, work, what):
    """N-2 recovery for files written create-once by frozen code (LOCK.json, TRUTH_MANIFEST.json) or by old writers: an
    existing file that does NOT parse (crash inside its write) is moved to <work>/invalidated/ with a reason record so
    the stage can run again. A file that parses is never touched here (a parseable but wrong file is handled by the
    semantic checks, not by quarantine). Returns the reason if quarantined, else None."""
    why = unreadable_json(path)
    if why is None:
        return None
    invalidate(path, work, f'{what}: unreadable/truncated (crash inside its write): {why}')
    return why


def atomic_savez(path, **arrs):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **arrs); _fsync_replace(tmp, path)


def atomic_torch_save(path, obj):
    """Serialised in memory first: torch.save names the zip root after the target file, so saving straight to a
    pid-named temporary file would make the bytes (and the sha256 used for provenance) depend on the pid."""
    import io
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO(); torch.save(obj, buf)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(buf.getvalue()); _fsync_replace(tmp, path)


def invalidate(path, work, reason):
    """Move a rejected file (and its sidecar) to <work>/invalidated/<utc-stamp>/ with a reason record."""
    path = Path(path); dest = Path(work) / 'invalidated' / time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    dest.mkdir(parents=True, exist_ok=True); moved = []
    for p in (path, sidecar_of(path)):
        if p.exists():
            q = dest / (p.name if not (dest / p.name).exists() else f'{p.name}.{os.getpid()}.{time.time_ns()}')
            shutil.move(str(p), str(q)); moved.append(str(q))
    with open(dest / 'INVALIDATED.jsonl', 'a') as f:
        f.write(json.dumps(dict(utc=utc(), source=str(path), moved=moved, reason=reason)) + '\n')
    return moved


# ------------------------------------------------------------------------------------------------ final outputs
def sidecar_of(path):
    path = Path(path); return path.with_name(path.name + '.sidecar.json')


def write_output(path, arrays, identity, extra=None, job=''):
    """Atomic .npz + sidecar (sidecar written LAST; a crash in between leaves an output without sidecar = incomplete)."""
    maybe_fault('before_output', job)
    check_fence(f'output {Path(path).name}')
    atomic_savez(path, **arrays)
    maybe_fault('before_sidecar', job)
    check_fence(f'sidecar {Path(path).name}')
    with np.load(path) as z:
        shapes = {k: list(z[k].shape) for k in z.files}; dtypes = {k: str(z[k].dtype) for k in z.files}
    sc = dict(schema=SCHEMA, file=Path(path).name, identity=identity, identity_sha=sha_obj(identity), sha256=sha256(path),
              shapes=shapes, dtypes=dtypes, written_utc=utc(), host=os.uname().nodename, **(extra or {}))
    atomic_write_json(sidecar_of(path), sc)
    return sc


def check_output(path, identity):
    """(ok, reason). ok only for a committed output of exactly this identity."""
    path = Path(path); sc = sidecar_of(path)
    if not path.exists():
        return False, 'missing'
    if not sc.exists():
        return False, 'no sidecar (interrupted before commit)'
    try:
        rec = json.loads(sc.read_text())
    except (ValueError, OSError) as e:
        return False, f'sidecar unreadable: {e}'
    if rec.get('identity_sha') != sha_obj(identity):
        return False, 'identity differs (parent/config/code/device changed)'
    if sha256(path) != rec.get('sha256'):
        return False, 'file hash differs from sidecar'
    try:
        with np.load(path) as z:
            if {k: list(z[k].shape) for k in z.files} != rec.get('shapes'):
                return False, 'shapes differ from sidecar'
    except Exception as e:      # noqa: BLE001 - any unreadable file is incomplete
        return False, f'unreadable: {e}'
    return True, 'ok'


def ensure_or_invalidate(path, identity, work):
    """True if complete for this identity; otherwise any existing file is invalidated (with reason) and False returned."""
    ok, why = check_output(path, identity)
    if ok:
        return True
    if Path(path).exists() or sidecar_of(path).exists():
        invalidate(path, work, why)
    return False


# ------------------------------------------------------------------------------------------------ checkpoints
class Ckpt:
    def __init__(s, path, identity, work, every_s=900., every_steps=None, job=''):
        s.path = Path(path); s.identity = identity; s.isha = sha_obj(identity); s.work = Path(work)
        s.every_s, s.every_steps, s.job = every_s, every_steps, job; s.t_last = time.time(); s.saves = []; s.io_s = 0.

    def load(s):
        """State dict or None. A checkpoint of another identity or an unreadable one is invalidated (reason kept)."""
        if not s.path.exists():
            return None
        try:
            st = torch.load(s.path, map_location='cpu', weights_only=False)
        except Exception as e:  # noqa: BLE001
            invalidate(s.path, s.work, f'checkpoint unreadable: {e}'); return None
        if st.get('identity_sha') != s.isha:
            invalidate(s.path, s.work, 'checkpoint identity differs'); return None
        return st

    def due(s, k):
        if s.every_steps is not None:
            return k % s.every_steps == 0
        return time.time() - s.t_last >= s.every_s

    def save(s, k, state):
        t0 = time.time()
        atomic_torch_save(s.path, dict(schema=SCHEMA, identity_sha=s.isha, identity=s.identity, k=int(k), saved_utc=utc(), **state))
        s.t_last = time.time(); s.io_s += s.t_last - t0; s.saves.append(int(k))

    def done(s):
        if s.path.exists():
            s.path.unlink()


def gen_state(g):
    return g.get_state().clone()


# ------------------------------------------------------------------------------------------------ fault injection
def maybe_fault(point, job='', k=None):
    spec = os.environ.get('POTTS_FAULT')
    if not spec:
        return
    p, j, kk = (spec.split('@') + ['', ''])[:3]
    if p == point and (not j or j in job) and (not kk or k is None or int(kk) == int(k)):
        sys.stdout.flush(); sys.stderr.flush(); os._exit(91)


# ------------------------------------------------------------------------------------------------ file-access evidence
_ACTIVE = []


def _hook(event, args):
    if event == 'open' and _ACTIVE and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            p = os.path.abspath(os.fsdecode(args[0]))
        except Exception:  # noqa: BLE001
            return
        for log in _ACTIVE:
            log.add(p)


_HOOKED = False


class AccessLog:
    """with AccessLog(roots) as a: ...  ->  a.files = sorted absolute paths opened under any of roots."""

    def __init__(s, roots):
        s.roots = [os.path.abspath(str(r)) for r in roots]; s._files = set()

    def add(s, p):
        if any(p == r or p.startswith(r + os.sep) for r in s.roots):
            s._files.add(p)

    def __enter__(s):
        global _HOOKED
        if not _HOOKED:
            sys.addaudithook(_hook); _HOOKED = True
        _ACTIVE.append(s); return s

    def __exit__(s, *a):
        _ACTIVE.remove(s)

    @property
    def files(s):
        return sorted(s._files)


def assert_no_method_outputs(files, forbidden_dirs, allowed=()):
    """Raise if any opened file lies in a forbidden directory (method outputs) and is not explicitly allowed."""
    allowed = {os.path.abspath(str(a)) for a in allowed}
    bad = [f for f in files if f not in allowed and any(f.startswith(os.path.abspath(str(d)) + os.sep) for d in forbidden_dirs)]
    if bad:
        raise ProvenanceError(f'method outputs were opened: {bad[:5]}')
    return True
