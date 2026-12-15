"""Claim-state job runner for the Potts replication (Audit N4-05; efficiency audit sec. 4; re-audit 2026-10-19 R-OPS-01).

A Job has an id, parent ids, a run() callable and a done() callable. done() is the AUTHORITATIVE completion test (it
verifies sidecars / manifests / locks / decisions); the runner's own state files are bookkeeping (attempt history), never
trusted for completion. Several workers (processes on ONE host sharing the file system) may run the same graph:

  claim     <state>/<job>.claim is created with O_EXCL (worker, host, pid, pid start time, attempt token, attempt, utc);
            a heartbeat thread rewrites <state>/<job>.hb every heartbeat_s seconds while the job runs and the claim
            still carries this attempt's token.
  liveness  a same-host claim is ALIVE while its pid exists with the recorded /proc start time - regardless of the
            heartbeat age (a delayed heartbeat never hands a running job to a second writer). It is reclaimed (moved to
            <state>/stale/ with a record) only when the pid is gone or the pid was reused (start time differs). A claim
            whose record cannot be parsed (crash between O_EXCL create and write) is reclaimed after stale_s.
  host pin  the first worker writes <state>/HOST_PIN.json; a worker on another host refuses to start (claims of
            another host cannot be checked for liveness, and heartbeat-only reclaim could produce two writers). An
            explicit allow_cross_host=True falls back to heartbeat-timeout reclaim for foreign claims (not used in N4).
  fencing   while a job runs, pottslib.guard.set_fence(claim, token) is active in that thread: every commit point
            (guard.write_output, candidate commit, truth manifest, decisions) re-reads the claim and refuses to write
            if the token is no longer this attempt's (FencedOut). release() deletes a claim only if it is still ours.
  gpu card  jobs with kind == 'gpu' are run only while holding an exclusive flock on a per-host/per-card lock file
            (card_lock); two workers that see the same card can never run GPU jobs at the same time, even if
            misconfigured. The card lock is taken BEFORE the memory admission check and the claim, and released after
            the job (also after an OOM).
  admission admit(job) is evaluated after the card lock and before the claim; a job that is not admitted is not claimed
            (retried at the next poll).
  failure   an exception (torch.cuda.OutOfMemoryError recorded as 'oom') is recorded in <state>/<job>.json with its
            traceback tail; the job is retried up to max_retries times (after an OOM not before oom_backoff_s), then
            marked exhausted and the run stops with status 'blocked' listing it (no infinite retry, no silent skip).
  skip      a job whose done() is True is never re-run.
Events are appended to <state>/events.jsonl (run_start, run_ok, run_fail, stale_reclaimed, skip_done; the waiting events
admission_wait, card_lock_wait, foreign_claim_wait at most once per wait_event_s per job set).
"""
import fcntl
import json
import os
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import guard as G_


class Job:
    def __init__(s, jid, run, done, parents=(), kind='', mem_gib=None):
        s.id, s.run, s.done, s.parents, s.kind, s.mem_gib = jid, run, done, list(parents), kind, mem_gib


def _safe(jid):
    return jid.replace('/', '_').replace(':', '__')


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def proc_start(pid):
    """Start time of a pid (clock ticks since boot, /proc/<pid>/stat field 22) or None if unavailable."""
    try:
        with open(f'/proc/{int(pid)}/stat') as f:
            s = f.read()
        return int(s.rsplit(')', 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


class CardLock:
    """Exclusive non-blocking flock on a host-local lock file (one per physical GPU). flock conflicts between separate
    open file descriptions, so two Runner objects (threads or processes) on the same card exclude each other."""

    def __init__(s, path):
        s.path = Path(path); s.path.parent.mkdir(parents=True, exist_ok=True); s.fd = None; s.held = False

    def try_acquire(s):
        if s.held:
            return True
        if s.fd is None:
            s.fd = os.open(s.path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            fcntl.flock(s.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        s.held = True
        try:
            os.ftruncate(s.fd, 0); os.write(s.fd, f'{socket.gethostname()} {os.getpid()} {time.time()}\n'.encode())
        except OSError:
            pass
        return True

    def release(s):
        if s.held:
            fcntl.flock(s.fd, fcntl.LOCK_UN); s.held = False


class Runner:
    def __init__(s, state_dir, jobs, worker=None, max_retries=2, stale_s=900., heartbeat_s=30., poll_s=10., max_wait_s=None,
                 card_lock=None, oom_backoff_s=0., allow_cross_host=False, pin=True, post_gpu=None, wait_event_s=600.):
        """pin=False: read-only use (--status): no HOST_PIN write, no pin check. post_gpu: callable run after EVERY gpu job
        (success or failure), e.g. torch.cuda.empty_cache (N-1). wait_event_s: admission_wait / card_lock_wait /
        foreign_claim_wait events are written at most once per this many seconds per job set (events.jsonl growth)."""
        s.dir = Path(state_dir); s.dir.mkdir(parents=True, exist_ok=True); (s.dir / 'stale').mkdir(exist_ok=True)
        s.jobs = {j.id: j for j in jobs}; s.order = [j.id for j in jobs]
        s.worker = worker or f'{socket.gethostname()}:{os.getpid()}'; s.host = socket.gethostname()
        s.max_retries, s.stale_s, s.heartbeat_s, s.poll_s, s.max_wait_s = max_retries, stale_s, heartbeat_s, poll_s, max_wait_s
        s.card_lock = CardLock(card_lock) if isinstance(card_lock, (str, Path)) else card_lock
        s.oom_backoff_s, s.allow_cross_host = oom_backoff_s, allow_cross_host; s._oom_until = {}; s._warned = set()
        s.post_gpu, s.wait_event_s, s._last_wait = post_gpu, wait_event_s, {}
        missing = [(j.id, p) for j in jobs for p in j.parents if p not in s.jobs]
        if missing:
            raise ValueError(f'unknown parents: {missing[:5]}')
        if pin:
            s._pin_host()

    def _pin_host(s):
        p = s.dir / 'HOST_PIN.json'
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, 'w') as f:
                json.dump(dict(host=s.host, utc=G_.utc()), f)
        except FileExistsError:
            pass
        try:
            pin = json.loads(p.read_text()).get('host')
        except ValueError:
            pin = None
        if pin not in (None, s.host) and not s.allow_cross_host:
            raise RuntimeError(f'runner state {s.dir} is pinned to host {pin}; this worker runs on {s.host} (jobs are pinned to '
                               'one host: foreign claims cannot be checked for liveness)')

    # ---------------------------------------------------------------- bookkeeping
    def event(s, **kw):
        with open(s.dir / 'events.jsonl', 'a') as f:
            f.write(json.dumps(dict(utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), worker=s.worker, **kw)) + '\n')

    def wait_event(s, ev, **kw):
        """Rate-limited event (at most once per wait_event_s for the same (ev, payload))."""
        key = (ev, json.dumps(kw, sort_keys=True, default=str)); now = time.time()
        if now - s._last_wait.get(key, -1e18) >= s.wait_event_s:
            s._last_wait[key] = now; s.event(ev=ev, **kw)

    def record(s, jid):
        p = s.dir / f'{_safe(jid)}.json'
        return json.loads(p.read_text()) if p.exists() else dict(job=jid, attempts=0, history=[], state='pending')

    def _write_record(s, jid, rec):
        p = s.dir / f'{_safe(jid)}.json'; tmp = p.with_name(f'.{p.name}.{os.getpid()}.{threading.get_ident()}.tmp')
        tmp.write_text(json.dumps(rec, indent=1)); os.replace(tmp, p)

    def _claim_path(s, jid):
        return s.dir / f'{_safe(jid)}.claim'

    def _read_claim(s, jid):
        try:
            return json.loads(s._claim_path(jid).read_text())
        except (OSError, ValueError):
            return None

    def _is_done(s, jid, cache):
        if jid not in cache:
            try:
                cache[jid] = bool(s.jobs[jid].done())
            except Exception:  # noqa: BLE001 - an unverifiable state is "not done"
                cache[jid] = False
        return cache[jid]

    def _claim_alive(s, jid):
        c = s._claim_path(jid)
        if not c.exists():
            return False
        rec = s._read_claim(jid) or {}
        hb = s.dir / f'{_safe(jid)}.hb'
        try:
            last = hb.stat().st_mtime if hb.exists() else c.stat().st_mtime
        except FileNotFoundError:
            return False
        reason = None
        if rec.get('host') == s.host and rec.get('pid') is not None:
            if not _pid_alive(rec['pid']):
                reason = 'pid dead'
            elif rec.get('pid_start') is not None and proc_start(rec['pid']) != rec['pid_start']:
                reason = 'pid reused (start time differs)'
            else:
                return True                       # live same-host owner: never reclaimed, whatever the heartbeat age
        elif rec.get('host') is None:
            if time.time() - last > s.stale_s:
                reason = 'unparseable claim older than stale_s'
        elif s.allow_cross_host and time.time() - last > s.stale_s:
            reason = 'foreign host heartbeat timeout (allow_cross_host)'
        else:
            s.wait_event('foreign_claim_wait', job=jid, claim=rec)
        if reason is None:
            return True
        dest = s.dir / 'stale' / f'{_safe(jid)}.{int(time.time() * 1e3)}.claim'
        try:
            os.replace(c, dest)
        except FileNotFoundError:
            return False
        s.event(ev='stale_reclaimed', job=jid, claim=rec, reason=reason)
        return False

    def _try_claim(s, jid, attempt):
        try:
            fd = os.open(s._claim_path(jid), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return None
        token = uuid.uuid4().hex
        with os.fdopen(fd, 'w') as f:
            json.dump(dict(job=jid, worker=s.worker, host=s.host, pid=os.getpid(), pid_start=proc_start(os.getpid()), token=token,
                           attempt=attempt, utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())), f)
            f.flush(); os.fsync(f.fileno())
        return token

    def _ours(s, jid, token):
        rec = s._read_claim(jid); return rec is not None and rec.get('token') == token

    def _release(s, jid, token):
        """Delete the claim (and heartbeat) only while it still carries our token: a reclaimed claim of another worker
        is never removed by the old owner."""
        if not s._ours(jid, token):
            s.event(ev='release_skipped_not_ours', job=jid); return
        for p in (s._claim_path(jid), s.dir / f'{_safe(jid)}.hb'):
            try:
                p.unlink()
            except FileNotFoundError:
                pass

    # ---------------------------------------------------------------- run
    def _execute(s, jid, token):
        rec = s.record(jid); attempt = rec['attempts'] + 1; stop = threading.Event(); hb = s.dir / f'{_safe(jid)}.hb'
        lost = []

        def beat():
            while not stop.wait(s.heartbeat_s):
                if not s._ours(jid, token):
                    lost.append(time.time()); return
                hb.write_text(str(time.time()))
        hb.write_text(str(time.time())); th = threading.Thread(target=beat, daemon=True); th.start()
        s.event(ev='run_start', job=jid, attempt=attempt, token=token); t0 = time.time(); err = None
        G_.set_fence(s._claim_path(jid), token)
        try:
            s.jobs[jid].run()
            G_.check_fence(f'job {jid} end')
            if not s.jobs[jid].done():
                raise RuntimeError('job returned but its completion check fails')
        except Exception as e:  # noqa: BLE001
            oom = type(e).__name__ == 'OutOfMemoryError' or 'out of memory' in str(e).lower()
            err = dict(type='oom' if oom else ('fenced' if isinstance(e, G_.FencedOut) else type(e).__name__), msg=str(e)[:2000],
                       tb=traceback.format_exc()[-4000:])
            if oom:
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
                s._oom_until[jid] = time.time() + s.oom_backoff_s
        finally:
            G_.set_fence(None, None); stop.set(); th.join(timeout=5)
        rec = s.record(jid)                                          # re-read: never overwrite a newer owner's history
        rec['attempts'] = max(rec['attempts'], attempt)
        rec['history'].append(dict(attempt=attempt, worker=s.worker, token=token, wall_s=time.time() - t0, error=err,
                                   heartbeat_lost=bool(lost)))
        rec['state'] = 'done' if err is None else ('exhausted' if attempt > s.max_retries else 'failed')
        s._write_record(jid, rec); s._release(jid, token)
        s.event(ev='run_ok' if err is None else 'run_fail', job=jid, attempt=attempt, wall_s=time.time() - t0, error=None if err is None else err['type'])
        return err is None

    def run(s, select=None, admit=None):
        """Run until every selected job is done ('complete'), or nothing is runnable because of exhausted jobs ('blocked').
        select: optional predicate on job ids (the jobs this worker may run; parents are still required).
        admit: optional predicate on Job objects evaluated just before claiming (e.g. free-GPU-memory admission); a job
        that is not admitted now is retried at the next poll."""
        t_wait = None
        while True:
            cache = {}; pending = [j for j in s.order if not s._is_done(j, cache) and (select is None or select(j))]
            if not pending:
                return dict(status='complete')
            exhausted = [j for j in pending if s.record(j).get('state') == 'exhausted']
            now = time.time()
            ready = [j for j in pending if j not in exhausted and all(s._is_done(p, cache) for p in s.jobs[j].parents)
                     and s._oom_until.get(j, 0) <= now and not s._claim_alive(j)]
            ran = False; held = []; cardwait = []
            for j in ready:
                gpu = s.jobs[j].kind == 'gpu'
                if gpu and s.card_lock is not None and not s.card_lock.try_acquire():
                    cardwait.append(j); continue
                try:
                    if admit is not None and not admit(s.jobs[j]):
                        held.append(j); continue
                    token = s._try_claim(j, s.record(j)['attempts'] + 1)
                    if token is None:
                        continue
                    if s._is_done(j, {}):          # finished by another worker meanwhile
                        s._release(j, token); s.event(ev='skip_done', job=j); continue
                    s._execute(j, token); ran = True; break
                finally:
                    if gpu and s.post_gpu is not None:
                        try:
                            s.post_gpu()
                        except Exception:  # noqa: BLE001
                            pass
                    if gpu and s.card_lock is not None:
                        s.card_lock.release()
            if held:
                s.wait_event('admission_wait', jobs=held[:5])
            if cardwait:
                s.wait_event('card_lock_wait', jobs=cardwait[:5])
            if ran:
                t_wait = None; continue

            def blocked_by_exhausted(j, seen=()):
                return j in exhausted or any(blocked_by_exhausted(p, seen + (j,)) for p in s.jobs[j].parents
                                             if not s._is_done(p, cache) and p not in seen)
            if all(blocked_by_exhausted(j) for j in pending):
                return dict(status='blocked', exhausted=exhausted, pending=pending)
            running_elsewhere = [j for j in pending if s._claim_path(j).exists()]
            if not running_elsewhere and not ready and admit is None and not s._oom_until:
                waiting = [j for j in pending if j not in exhausted]
                if all(any(not s._is_done(p, cache) and (select is not None and not select(p)) for p in s.jobs[j].parents) for j in waiting):
                    return dict(status='waiting_for_unselected_parents', pending=pending)
            t_wait = t_wait or time.time()
            if s.max_wait_s is not None and time.time() - t_wait > s.max_wait_s:
                return dict(status='timeout_waiting', pending=pending, running_elsewhere=running_elsewhere)
            time.sleep(s.poll_s)
