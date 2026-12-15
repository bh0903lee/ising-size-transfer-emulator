"""Run-time coordination shared by N14b, E3 and E7 (Audit r2-B R2B-C-B01, R2B-C-M01). Adapted from the reviewed
candidate audit/followups_r2b_20261127/repair_candidates.py (atomic_json, local_mutex, pin_driver_host,
unique_driver); no top-level side effects.

DRIVER UNIQUENESS. One driver per OUT: (1) the host is pinned by an exclusive os.link of a COMPLETE marker file
OUT/DRIVER_HOST (a foreign or malformed marker fails closed; host handover is a checked manual step), (2) inside that
host a process-lifetime fcntl.flock on a HOST-LOCAL file (/tmp/p3-coordination-<uid>/driver_<sha256(OUT)>.lock; never
unlinked, released by the OS when the process dies) admits exactly one driver; OUT/DRIVER_PID is diagnostic only.
"""
import contextlib
import fcntl
import hashlib
import json
import os
import socket
import uuid
from pathlib import Path


def local_root():
    return Path('/tmp') / f'p3-coordination-{os.getuid()}'


def atomic_json(path, obj):
    path = Path(path); tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('x') as f:
            json.dump(obj, f, sort_keys=True, indent=1); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def publish_exclusive(path, obj):
    """Complete JSON published by exclusive link: True if created, False if `path` already existed."""
    path = Path(path); tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('x') as f:
            json.dump(obj, f, sort_keys=True, indent=1); f.flush(); os.fsync(f.fileno())
        try:
            os.link(tmp, path); return True
        except FileExistsError:
            return False
    finally:
        tmp.unlink(missing_ok=True)


@contextlib.contextmanager
def local_mutex(key_path, purpose, root=None, *, blocking=False):
    """Process-lifetime flock on a LOCAL file keyed by the canonical path; the lock inode is never unlinked."""
    root = Path(root or local_root()); root.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = hashlib.sha256(str(Path(key_path).resolve()).encode()).hexdigest()
    fd = os.open(root / f'{purpose}_{key}.lock', os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def pin_driver_host(out, host):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); tmp = out / f'.driver_host.{uuid.uuid4().hex}.tmp'
    try:
        with tmp.open('x') as f:
            f.write(host + '\n'); f.flush(); os.fsync(f.fileno())
        try:
            os.link(tmp, out / 'DRIVER_HOST')
        except FileExistsError:
            pass
    finally:
        tmp.unlink(missing_ok=True)
    have = (out / 'DRIVER_HOST').read_text().strip()
    if have != host:
        raise RuntimeError(f'OUT/DRIVER_HOST names {have!r}, this host is {host!r}: another host owns this OUT (checked manual handover only)')


@contextlib.contextmanager
def unique_driver(out, root=None, host=None):
    """Hold around the WHOLE driver: host pin + host-local process lock. BlockingIOError: another local driver."""
    out = Path(out); host = host or socket.gethostname(); pin_driver_host(out, host)
    with local_mutex(out, 'driver', root):
        owner = dict(host=host, pid=os.getpid(), token=uuid.uuid4().hex); atomic_json(out / 'DRIVER_PID', owner)
        yield owner


def run_driver(argv, call):
    """Adapter entry for the dxi 'driver' stage: call() only while this process holds the driver of OUT."""
    out = Path(argv[argv.index('--out') + 1]).resolve()
    try:
        with unique_driver(out):
            return call()
    except BlockingIOError:
        print(f'refusing: another driver on this host holds {out}', flush=True); return 1
    except RuntimeError as e:
        print(f'refusing: {e}', flush=True); return 1
