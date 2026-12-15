"""frt - follow-up runtime guards shared by E4 tau_rf and E5 clock_rescale (Audit r2-B response; adapted from
audit/followups_r2b_20261127/repair_candidates.py). Imported by taurf.py and (by path) by clk.py; in both freeze
lists and lock code lists. No top-level side effects.

  unique_driver      R2B-C-B01: ONE driver per OUT - host pin (complete-content exclusive link of OUT/DRIVER_HOST) plus a
                     host-local, process-lifetime fcntl.flock keyed by the canonical OUT path (dies with the process; no
                     clock-based staleness). Hold it around the WHOLE driver loop.
  local_mutex        host-local flock (also the E4 RAM gate's critical section, R2B-E4-M01).
  locked_json        R2B-C-M03: read bytes once, check them against the expected (upstream LOCK) sha256, parse those bytes.
  finite_checkpoint  R2B-C-B02: content check of a dxi / dstr rollout checkpoint (state range and finiteness, record
                     lengths, finite records - S30 / S40 excepted where undefined by lattice size).
  safe_ckpts, isolate_failed, ckpt_guard
                     R2B-C-B02: resume candidates exclude checkpoints of FAILED attempts (token in fail_attempts/) and
                     checkpoints failing finite_checkpoint; a CUDA / non-finite failure moves the attempt's OWN checkpoint
                     to ckpt/suspect/ and records its token; ckpt_guard rebinds dstr.ckpts_of (the name dstr.run_job looks
                     up at call time) for one job.
"""
import contextlib
import fcntl
import hashlib
import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path

LOCAL_ROOT = Path('/tmp') / f'p3-coordination-{os.getuid()}'   # host-local (never the NAS); tests may rebind it
HOST = socket.gethostname()


def atomic_json(path, obj):
    """Complete JSON written to a unique temporary file, fsync'ed, renamed over path."""
    path = Path(path); tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('x') as f:
            json.dump(obj, f, sort_keys=True, indent=1); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextlib.contextmanager
def local_mutex(out, purpose, local_root=None, *, blocking=False):
    """Process-lifetime fcntl.flock on a LOCAL filesystem, keyed by (purpose, canonical OUT path). The lock inode is never
    unlinked (an unlinked-and-recreated file would allow two holders). A dead process releases the lock. Raises
    BlockingIOError when not blocking and the lock is held (also by another open file description of this process)."""
    lr = Path(local_root or LOCAL_ROOT); lr.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = hashlib.sha256(str(Path(out).resolve()).encode()).hexdigest()
    fd = os.open(lr / f'{purpose}_{key}.lock', os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def pin_driver_host(out, host=None):
    """OUT/DRIVER_HOST published by exclusive link of a complete file (text 'host\\n', the former format). A foreign or
    malformed marker refuses (RuntimeError); host handover is a person's checked decision (move the file aside)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); host = host or HOST
    tmp = out / f'.driver_host.{uuid.uuid4().hex}.tmp'
    try:
        with tmp.open('x') as f:
            f.write(host + '\n'); f.flush(); os.fsync(f.fileno())
        try:
            os.link(tmp, out / 'DRIVER_HOST')
        except FileExistsError:
            pass
    finally:
        tmp.unlink(missing_ok=True)
    h = (out / 'DRIVER_HOST').read_text().strip()
    if h != host:
        raise RuntimeError(f'the driver host is {h!r} (OUT/DRIVER_HOST); this is {host}: explicit checked handover required')


@contextlib.contextmanager
def unique_driver(out, local_root=None):
    """Host pin + host-local process lock for the whole driver lifetime. Raises RuntimeError (foreign host) or
    BlockingIOError (another driver of this OUT runs on this host). OUT/DRIVER_PID is diagnostic only."""
    pin_driver_host(out)
    with local_mutex(out, 'driver', local_root):
        owner = dict(host=HOST, pid=os.getpid(), token=uuid.uuid4().hex, t=time.time())
        atomic_json(Path(out) / 'DRIVER_PID', owner)
        yield owner


def locked_json(out, rel, sha256):
    """Read bytes once, hash those exact bytes against the expected sha256 (from the upstream LOCK), then parse them."""
    raw = (Path(out) / rel).read_bytes()
    if not isinstance(sha256, str) or hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f'upstream lock mismatch: {rel}')
    return json.loads(raw)


def finite_checkpoint(ck, L):
    """Content filter for dxi / dstr rollout checkpoints (the runner still checks the run signature). Does not need SkG."""
    import torch
    try:
        tag, state = ck['state']; state = torch.as_tensor(state)
        if tag not in ('i8', 'f32') or not bool(torch.isfinite(state.to(torch.float64)).all()):
            return False
        if not bool((state.to(torch.float64).abs() <= (2 if tag == 'i8' else 1)).all()):
            return False
        nr = int(ck['nr'])
        if nr < 0 or int(ck['k']) < 0 or not isinstance(ck['sig'], str):
            return False
        for q, v in ck['R'].items():
            v = torch.as_tensor(v)
            if len(v) != nr:
                return False
            if q in ('S30', 'S40') and int(q[1]) > (L // 2) // 2:
                continue
            if not bool(torch.isfinite(v).all()):
                return False
        for q in ('Sk', 'SkA'):
            v = torch.as_tensor(ck[q])
            if len(v) != nr or not bool(torch.isfinite(v).all()):
                return False
        return True
    except (KeyError, ValueError, TypeError, IndexError, RuntimeError):
        return False


FAULT_WORDS = ('cuda', 'cublas', 'cudnn', 'illegal memory', 'xid', 'ecc', 'device-side', 'out of memory')


def fault_class(tb):
    """'cuda_error' / 'non_finite' / 'error' of a traceback (dstr._fail's rule, plus CUDA out-of-memory)."""
    low = tb.lower()
    return 'cuda_error' if any(x in low for x in FAULT_WORDS) else 'non_finite' if 'non-finite output' in low else 'error'


def ckpt_token(path, job_id):
    n = Path(path).name
    return n[len(job_id) + 1:-len('.pt')] if n.startswith(job_id + '.') and n.endswith('.pt') else None


def failed_tokens(out, job_id):
    d = Path(out) / 'fail_attempts'
    return {p.name[len(job_id) + 1:-len('.json')] for p in d.glob(f'{job_id}.*.json')} if d.exists() else set()


def isolate_failed(out, j, token, tb, log=print):
    """After a failed attempt (any kind): record its token (OUT/fail_attempts/<id>.<token>.json; its checkpoint is never
    resumed). For a CUDA / non-finite failure also move the attempt's OWN checkpoint to ckpt/suspect/ (never another
    attempt's file). Errors here are logged; the original traceback is kept by the caller."""
    out = Path(out); kind = fault_class(tb)
    try:
        (out / 'fail_attempts').mkdir(parents=True, exist_ok=True)
        atomic_json(out / 'fail_attempts' / f"{j['id']}.{token}.json", dict(job=j['id'], token=token, kind=kind, host=HOST, t=time.time()))
        own = out / 'ckpt' / f"{j['id']}.{token}.pt"
        if kind in ('cuda_error', 'non_finite') and own.exists():
            (out / 'ckpt' / 'suspect').mkdir(parents=True, exist_ok=True); os.replace(own, out / 'ckpt' / 'suspect' / own.name)
    except OSError as e:
        log(f'isolate_failed: could not record / move the checkpoint of {j["id"]}.{token}: {e}')
    return kind


def safe_ckpts(ckpts_of, out, j, log=print):
    """Resume candidates of a job: ckpts_of(out, j) minus checkpoints of failed attempts and checkpoints whose content
    fails finite_checkpoint (each loaded once, on the CPU, and dropped). Other attempts' files are not moved or deleted.
    Limit (documented): the check precedes the runner's own load; candidates belong to attempts that no longer hold the
    job's claim, whose files are no longer written."""
    import torch
    bad = failed_tokens(out, j['id']); good = []
    for p in ckpts_of(out, j):
        if ckpt_token(p, j['id']) in bad:
            log(f'checkpoint skipped (failed attempt): {Path(p).name}'); continue
        try:
            ck = torch.load(p, map_location='cpu', weights_only=False); ok = finite_checkpoint(ck, j['L']); del ck
        except Exception as e:
            log(f'checkpoint skipped (unreadable): {Path(p).name}: {e}'); continue
        if ok:
            good.append(p)
        else:
            log(f'checkpoint skipped (invalid content): {Path(p).name}')
    return good


_GUARD = threading.Lock()


@contextlib.contextmanager
def ckpt_guard(dstr_module, log=print):
    """For one job: rebind dstr.ckpts_of (looked up by dstr.run_job at call time; it feeds dxi.run_driven and
    dstr.run_driven_h) to the safe_ckpts filter; restored afterwards. Refuses nesting."""
    if not _GUARD.acquire(blocking=False):
        raise RuntimeError('ckpt_guard: already active')
    orig = dstr_module.ckpts_of
    try:
        dstr_module.ckpts_of = lambda out, j: safe_ckpts(orig, out, j, log)
        yield
    finally:
        dstr_module.ckpts_of = orig; _GUARD.release()


def boot_id():
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        return None
