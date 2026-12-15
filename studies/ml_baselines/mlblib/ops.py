"""Operational IO for long N3 jobs (Audit N3-02 / N3-04, R3-02 / R3-03, 2026-10-19): atomic writes, job identities,
final-file sidecars, preserved invalidation records, claim fencing and fault injection for the runner tests.

NOT a numerical file (not hashed into mlb.TRAIN_CODE / ROLL_CODE; see CHANGES_after_audit_reaudit_20261019.md R3-03):
nothing here decides a number. Everything that does - serialisation (mlblib.serial), checkpoint payload and RNG
restore (mlblib.ckstate), kernel factory / runtime options / state restore (mlblib.numerics), rollout adapters
(mlblib.roll_adapter) - lives in hashed files. The old names ops.Checkpoint / rng_state / set_rng_state / npz_bytes /
torch_bytes are forwarded (module __getattr__) to those files for existing callers.

Commit protocol of one output (atomic, tmp -> fsync -> os.replace on the same file system):
    final checkpoint (k == nsteps)  ->  <final>.npz  ->  <final>.npz.sidecar.json  ->  info json
A final file counts as complete only if its sidecar exists, carries the expected identity, and the file's sha256,
array names, shapes and dtypes match the sidecar. A final without a valid sidecar (crash between the two writes, or a
changed parent) is MOVED to <base>/invalidated/ with a JSON-lines record (never silently deleted); the job resumes from
its final checkpoint, so nothing is recomputed.

Fencing (R3-02): a job process started by runner.py gets MLB_CLAIM_STATE (its claim's state.json) and MLB_CLAIM_TOKEN
(the unique token of its attempt). Every commit (atomic write, invalidation move, checkpoint save/removal, lock) first
calls fence(): if the claim is no longer running under this token the process raises FencedError (exit 76) and writes
nothing. Without these variables (tests, manual stage calls) fence() is a no-op.
"""
import hashlib
import json
import os
import shutil
import socket
import time
from pathlib import Path

import numpy as np
import torch

from .serial import npz_bytes

SCHEMA_SIDECAR = 'mlb_sidecar_v1'
EXIT_FENCED = 76


class FencedError(RuntimeError):
    """This process no longer owns its runner claim: it must not commit anything."""


def fence(what):
    """Raise FencedError unless the runner claim named by MLB_CLAIM_STATE is still 'running' under MLB_CLAIM_TOKEN."""
    sp, tok = os.environ.get('MLB_CLAIM_STATE'), os.environ.get('MLB_CLAIM_TOKEN')
    if not sp or not tok:
        return
    st, err = None, None
    for _ in range(3):   # a transient NFS read error is retried; still unreadable -> refuse (the runner retries the job)
        try:
            st = json.loads(Path(sp).read_text()); break
        except Exception as e:   # noqa: BLE001
            err = e; time.sleep(0.2)
    if st is None:
        raise FencedError(f'{what}: claim state {sp} unreadable ({err}); refusing to commit')
    if st.get('token') != tok or st.get('state') != 'running':
        raise FencedError(f'{what}: claim no longer owned by this attempt (token {st.get("token")!r}, state {st.get("state")!r}); refusing to commit')


def utc():
    return time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f'not JSON-serialisable: {type(o)}')


def canon(o):
    """Canonical JSON text of an identity object (sorted keys, no whitespace variation)."""
    return json.dumps(o, sort_keys=True, separators=(',', ':'), default=_jsonable)


def sha_obj(o):
    return sha_bytes(canon(o).encode())


# ------------------------------------------------------------------------------------------------ atomic writes

def _fsync_dir(d):
    try:
        fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_bytes(path, data):
    fence(f'write {Path(path).name}')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{socket.gethostname()}.{os.getpid()}')
    with open(tmp, 'wb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path); _fsync_dir(path.parent)


def atomic_write_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=1, default=_jsonable).encode())


def read_json_strict(path):
    """JSON load that REJECTS duplicate keys (a duplicated unit would otherwise silently keep the last value)."""
    def hook(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f'{path}: duplicate key {k!r}')
            d[k] = v
        return d
    return json.loads(Path(path).read_text(), object_pairs_hook=hook)


# ------------------------------------------------------------------------------------------------ invalidation

def invalidate(paths, reason, base, extra=None):
    """Move files to <base>/invalidated/<utc-stamp>/ and append a record to <base>/invalidated/INVALIDATED.jsonl.
    Missing paths are ignored. Returns the record."""
    fence('invalidate')
    base = Path(base); stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + f'_{os.getpid()}_{time.time_ns() % 10 ** 9}'
    dest = base / 'invalidated' / stamp; moved = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        try:
            rel = p.resolve().relative_to(base.resolve())
        except ValueError:
            rel = Path(p.name)
        q = dest / rel; q.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(q)); moved.append(dict(src=str(rel), dst=str(q.relative_to(base)), sha256=sha_file(q)))
    rec = dict(utc=utc(), reason=reason, moved=moved, host=socket.gethostname(), pid=os.getpid(), **(extra or {}))
    if moved:
        (base / 'invalidated').mkdir(parents=True, exist_ok=True)
        with open(base / 'invalidated' / 'INVALIDATED.jsonl', 'a') as f:
            f.write(json.dumps(rec, default=_jsonable) + '\n')
    return rec


# ------------------------------------------------------------------------------------------------ final files + sidecars

def sidecar_path(p):
    p = Path(p); return p.with_name(p.name + '.sidecar.json')


def write_final_npz(path, arrays, identity, extra=None):
    """Atomic final npz, then its sidecar (identity, sha, names/shapes/dtypes, counts). Fault points:
    before_final_save (nothing written yet) and before_sidecar (npz written, sidecar not)."""
    fault('before_final_save')
    data = npz_bytes(arrays); atomic_write_bytes(path, data)
    fault('before_sidecar')
    sc = dict(schema=SCHEMA_SIDECAR, file=Path(path).name, sha256=sha_bytes(data), identity_sha=sha_obj(identity), identity=identity,
              arrays={k: dict(shape=list(np.shape(v)), dtype=str(np.asarray(v).dtype), n_finite=int(np.isfinite(np.asarray(v, float)).sum())
                              if np.asarray(v).dtype.kind in 'fiu' else None) for k, v in arrays.items()},
              written_utc=utc(), host=socket.gethostname(), **(extra or {}))
    atomic_write_json(sidecar_path(path), sc)
    return sc


def verify_final(path, identity):
    """(ok, reason). ok only if file + sidecar exist, identity matches, sha matches and the arrays match the sidecar."""
    path = Path(path); sp = sidecar_path(path)
    if not path.exists():
        return False, 'missing'
    if not sp.exists():
        return False, 'no sidecar (incomplete commit)'
    try:
        sc = json.loads(sp.read_text())
    except Exception as e:   # noqa: BLE001
        return False, f'unreadable sidecar: {e}'
    if sc.get('schema') != SCHEMA_SIDECAR:
        return False, 'sidecar schema'
    if sc.get('identity_sha') != sha_obj(identity):
        return False, 'identity differs (changed parent / config / code / seed / shape)'
    if sha_file(path) != sc.get('sha256'):
        return False, 'file sha differs from sidecar (corrupted or replaced)'
    if path.suffix == '.npz':
        try:
            with np.load(path) as z:
                got = {k: dict(shape=list(z[k].shape), dtype=str(z[k].dtype)) for k in z.files}
        except Exception as e:   # noqa: BLE001
            return False, f'unreadable npz: {e}'
        want = {k: dict(shape=v['shape'], dtype=v['dtype']) for k, v in sc['arrays'].items()}
        if got != want:
            return False, 'array names / shapes / dtypes differ from sidecar'
    return True, 'ok'


def write_identity_json(path, obj, identity):
    """Small JSON outputs (info / manifest) carry their identity inline."""
    o = dict(obj, identity_sha=sha_obj(identity), identity=identity); atomic_write_json(path, o); return o


def verify_identity_json(path, identity):
    path = Path(path)
    if not path.exists():
        return False, 'missing'
    try:
        o = json.loads(path.read_text())
    except Exception as e:   # noqa: BLE001
        return False, f'unreadable: {e}'
    if o.get('identity_sha') != sha_obj(identity) or o.get('identity') != json.loads(canon(identity)):
        return False, 'identity differs'
    return True, 'ok'


# ------------------------------------------------------------------------------------------------ fault injection (tests)

def fault(point):
    """Test hook: MLB_FAULT='p1,p2' + MLB_FAULT_DIR=<dir>. The first time point p is reached (marker file absent) the
    marker is created and the process dies with os._exit(137) (no cleanup, like SIGKILL). 'oom' raises an OOM error
    instead. Inactive unless both variables are set."""
    pts = os.environ.get('MLB_FAULT'); d = os.environ.get('MLB_FAULT_DIR')
    if not pts or not d or point not in pts.split(','):
        return
    mk = Path(d) / f'fired_{point}'
    if mk.exists():
        return
    Path(d).mkdir(parents=True, exist_ok=True); mk.write_text(utc())
    if point.startswith('oom'):
        raise torch.cuda.OutOfMemoryError('MLB_FAULT simulated CUDA out of memory')
    os._exit(137)


def pause(point):
    """Test hook (R3-02 process tests): MLB_PAUSE='point:seconds' sleeps that long every time `point` is reached, so a
    tiny CPU rollout lives long enough to be killed / stopped from outside. Inactive unless set. Never changes a number."""
    v = os.environ.get('MLB_PAUSE')
    if not v:
        return
    p, _, sec = v.partition(':')
    if p == point:
        time.sleep(float(sec or 0))


# ------------------------------------------------------------------------------------------------ forwarded names

_FORWARD = {'Checkpoint': 'ckstate', 'rng_state': 'ckstate', 'set_rng_state': 'ckstate', 'SCHEMA_CKPT': 'ckstate', 'torch_bytes': 'serial'}


def __getattr__(name):   # PEP 562: old callers of ops.Checkpoint etc. get the (hashed) implementation
    if name in _FORWARD:
        import importlib
        return getattr(importlib.import_module(f'{__package__}.{_FORWARD[name]}'), name)
    raise AttributeError(name)
