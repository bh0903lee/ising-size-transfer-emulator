"""Job claims of the N16 selection workers (Audit r1 F04). A claim is the directory <root>/<job>/ holding
    owner.json   {token, host, pid}  written once by the claimant (atomic)
    hb.<token>   heartbeat file, rewritten by the owner every heartbeat interval

Clock. The NAS stamps file times with ITS clock (about 8.8 h ahead of the clients). Ages are therefore computed from two
NAS times only: `nas_now` = mtime of a probe file written just now by the observer, minus the newest heartbeat mtime of
the claim. No client clock enters.

Heartbeat (internal audit r3, B1). The heartbeat sets the mtimes of hb.<token> AND of the claim directory with
os.utime(path, None), which sends an explicit SETATTR (time set by the server). Rewriting an empty file with O_TRUNC
does NOT advance the mtime on the NFS 4.2 NAS (measured: delta 0.0 s after 3 s; os.utime: +3 s). tests_lk.py test 19
checks this on the NAS itself.

Ownership. Every operation that acts on a claim checks that owner.json still carries the caller's token:
  beat      returns True (beat done), False when the claim was taken over (the owner token differs or the claim
            directory is gone) -> the worker stops its job and neither publishes nor releases, or None when the claim
            could not be read or touched within `tries` attempts (I/O trouble; internal audit m3): the caller keeps
            going and tries again at the next heartbeat;
  release   removes the claim only if it is the caller's (rename to a token-named path, re-check, delete);
  verify    raises ClaimLost when the token differs / the claim is gone, ClaimIOError when ownership could not be read
            within `tries` attempts; lk.py calls it immediately before every publish (os.replace of a record or a net).
A stale claim is taken over by an atomic rename (exactly one of several observers succeeds), then a fresh claim is made.
Residual window: between `verify` and the os.replace that follows it (microseconds) - closed in practice because a
takeover needs STALE seconds without heartbeat and a displaced job is terminated by its worker; records are in any case
tied together by hashes (fit record <-> net <-> gate record), which select checks.
"""
import os
import shutil
import socket
import uuid
from pathlib import Path

from .aio import put_json, read_json


class ClaimLost(RuntimeError):
    pass


class ClaimIOError(RuntimeError):
    pass


LOST, MINE, UNKNOWN = 'lost', 'mine', 'unknown'


class Claim:
    def __init__(s, d, token):
        s.dir = Path(d); s.token = token

    def __repr__(s):
        return f'Claim({s.dir.name}, {s.token})'


def new_token():
    return f'{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:12]}'


def nas_now(root):
    """Current time on the clock that stamps files under `root` (mtime of a file written now)."""
    p = Path(root) / f'.probe.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}'
    try:
        p.write_bytes(b'x'); return p.stat().st_mtime
    finally:
        if p.exists():
            p.unlink()


def last_beat(d):
    """Newest NAS mtime among the heartbeat files, owner.json and the claim directory itself (None if it vanished)."""
    d = Path(d); ts = []
    try:
        ts.append(d.stat().st_mtime)
        for p in list(d.iterdir()):
            if p.name.startswith('hb.') or p.name == 'owner.json':
                try:
                    ts.append(p.stat().st_mtime)
                except OSError:
                    pass
    except OSError:
        return None
    return max(ts) if ts else None


def age(d, root=None):
    """Seconds since the last heartbeat on the NAS clock (None if the claim is gone)."""
    t = last_beat(d)
    return None if t is None else nas_now(root or Path(d).parent) - t


def owner_of(d):
    o, _ = read_json(Path(d) / 'owner.json', need=('token',))
    return None if o is None else o['token']


def owned(c):
    return owner_of(c.dir) == c.token


def ownership(d, token, tries=3, wait=1., sleep=None):
    """MINE / LOST / UNKNOWN. LOST only on evidence: the directory is gone, or owner.json is readable and names another
    token. An unreadable owner.json or an OSError is retried `tries` times, then UNKNOWN."""
    import time as _t
    sleep = sleep or _t.sleep; d = Path(d)
    for i in range(tries):
        try:
            if not d.is_dir():
                return LOST
            o, err = read_json(d / 'owner.json', need=('token',))
        except OSError:
            o, err = None, 'oserror'
        if o is not None:
            return MINE if o['token'] == token else LOST
        if err == 'missing' and not d.is_dir():
            return LOST
        if i + 1 < tries:
            sleep(wait)
    return UNKNOWN


def acquire(root, job, stale_s, token=None, log=None):
    """Claim `job` or return None. A claim whose last heartbeat is older than stale_s (NAS clock) is taken over."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True); d = root / job; token = token or new_token()
    if d.exists():
        a = age(d, root)
        if a is not None and a > stale_s:
            gone = root / f'{job}.stale.{token}'
            try:
                os.rename(d, gone)                                  # atomic: one observer wins
            except OSError:
                return None
            if log:
                log(f'stale claim {job} taken over (no heartbeat for {a:.0f} s on the NAS clock; previous owner {owner_of(gone)})')
            shutil.rmtree(gone, ignore_errors=True)
        else:
            return None
    try:
        os.mkdir(d)
    except OSError:
        return None
    c = Claim(d, token)
    put_json(d / 'owner.json', dict(token=token, host=socket.gethostname(), pid=os.getpid(), job=job)); (d / f'hb.{token}').write_bytes(b'')
    _touch(c)
    return c if owned(c) else None


def _touch(c):
    os.utime(c.dir / f'hb.{c.token}', None); os.utime(c.dir, None)


def beat(c, tries=3, wait=1., sleep=None):
    """Heartbeat: True done, False claim lost (nothing touched), None ownership / touch failed `tries` times (I/O)."""
    import time as _t
    sleep = sleep or _t.sleep
    for i in range(tries):
        st = ownership(c.dir, c.token, tries=1)
        if st == LOST:
            return False
        if st == MINE:
            try:
                _touch(c)
                return True if ownership(c.dir, c.token, tries=1) != LOST else False
            except FileNotFoundError:
                if ownership(c.dir, c.token, tries=1) == LOST:
                    return False
            except OSError:
                pass
        if i + 1 < tries:
            sleep(wait)
    return None


def verify(claim_dir, token, tries=3, wait=1.):
    st = ownership(claim_dir, token, tries=tries, wait=wait)
    if st == LOST:
        raise ClaimLost(f'claim {claim_dir} is not held by {token} (owner now: {owner_of(claim_dir)})')
    if st == UNKNOWN:
        raise ClaimIOError(f'ownership of {claim_dir} could not be read in {tries} attempts')


def release(c):
    """Remove the claim if (and only if) it is ours. Returns True if released."""
    if not owned(c):
        return False
    gone = c.dir.with_name(f'{c.dir.name}.released.{c.token}')
    try:
        os.rename(c.dir, gone)
    except OSError:
        return False
    if owner_of(gone) != c.token:        # a takeover slipped in between the check and the rename: give it back
        try:
            os.rename(gone, c.dir)
        except OSError:
            pass
        return False
    shutil.rmtree(gone, ignore_errors=True)
    return True


def live(root):
    """Names of the claims currently present (helper directories of takeovers / releases excluded)."""
    root = Path(root)
    return sorted(p.name for p in root.iterdir() if p.is_dir() and '.stale.' not in p.name and '.released.' not in p.name) if root.exists() else []
