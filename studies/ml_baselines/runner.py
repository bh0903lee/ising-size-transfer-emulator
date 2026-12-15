"""Main runner for N3 (Audit N3-04, 2026-10-19): file-system job queue with claim states, heartbeats, stale-claim
recovery, bounded retry, lock-after rules and GPU memory admission. Every job is one `mlb.py` stage; a job is DONE only
when the stage exited 0 AND `mlb.py <stage> ... --check` verifies its outputs against the CURRENT identity.

  python runner.py plan      --cfg CFG --out OUT          write OUT/queue/plan.json (refuses a different existing plan)
  python runner.py worker    --out OUT --gpu G|cpu        run jobs (any number of workers / hosts; NFS-safe mkdir claims)
  python runner.py status    --out OUT                    counts per state, failed jobs with reasons
  python runner.py reconcile --out OUT                    re-check every DONE job (+ dependents); stale ones -> pending
  python runner.py release   --out OUT --job ID --reason TEXT [--owner-host-dead]   operator release of one claim
  python runner.py usage     --out OUT                    cumulative GPU-h of all attempts vs the frozen S5 stop limit

Claims (Audit R3-02, 2026-10-19): OUT/queue/claims/<job>/state.json, state in {running, failed, done, refused}. mkdir
is the atomic claim; every attempt gets a unique token. The job process gets PR_SET_PDEATHSIG(SIGKILL) (it dies with
its worker) and MLB_CLAIM_STATE / MLB_CLAIM_TOKEN: every commit it makes is fenced (mlblib.ops.fence; exit 76 if the
claim is no longer its own); the worker's own state writes are fenced the same way, and a worker that sees its claim
taken kills ITS OWN child (exact pid) and writes nothing. HOST PINNING: a running or failed claim is re-claimed ONLY by
a worker on the claim's host, and only when both the worker pid and the child pid are gone (/proc + start time, so a
reused pid is not mistaken for the owner); an expired heartbeat alone never frees a claim. A claim of a host that is
permanently gone is freed only by `release --owner-host-dead` (operator); the job then restarts from step 0 on another
host because checkpoint identities contain the host (cross-host resume refused, not bitwise-tested). Archived claims are
never deleted; the new claim carries the attempt history. Events: OUT/queue/events.jsonl.
Final-stage freshness (R3-01): DONE lock / score / decide jobs are re-checked (read-only --check) every --recheck-s and
before the worker exits; a done job whose check fails, or whose dependency is no longer done, is archived -> pending,
and a stale decision.json is moved to decision_history/ (never silently overwritten).
S5 (prereg): no new GPU job is claimed once the cumulative GPU-h of ALL attempts (failed, retried, compile, selection
included) reaches the frozen limit of S5_STOP_LIMIT.json (5,209.2 shared GPU-h); the user decides how to continue.
Lock-after: if a job's task lock exists, a not-done production job is REFUSED (never re-run); lock -> score continue.
Admission (GPU jobs): free memory of the card (nvidia-smi, PCI bus order) >= job estimate + margin; the job's PyTorch
allocator is capped at estimate + margin (MLB_MEM_CAP_GIB). GPU 5 of nodeB is refused.
"""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
FORBIDDEN = {'nodeB': {'5'}}
PRODUCTION = {'select', 'build', 'i5roll', 'i9roll'}
RECHECK_KINDS = {'lock', 'score', 'decide'}
EXIT_FENCED = 76
S5_FILE = HERE / 'S5_STOP_LIMIT.json'
S5_LIMIT_GPU_H = 5209.2            # = 1.5 x 3472.8 (cost_ledger.json base, sha 91226e87...); frozen, see S5_STOP_LIMIT.json
S5_LEDGER_SHA = '91226e87dde043eabe44384d5290738238cd99888e7d30c6de00b7fdd535651f'
S5_LEDGER_FILE = 'studies/ml_baselines/cost_ledger_r1_20261019.json'   # the preserved ledger whose sha is recorded
PR_SET_PDEATHSIG = 1
try:
    _LIBC = ctypes.CDLL('libc.so.6', use_errno=True)   # loaded in the parent: the child's preexec only calls prctl
except OSError:   # pragma: no cover
    _LIBC = None


def utc():
    return time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())


def wjson(path, obj):
    path = Path(path); tmp = path.with_name(f'.{path.name}.{socket.gethostname()}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=1)); os.replace(tmp, path)


def rjson(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:   # noqa: BLE001
        return None


class Q:
    def __init__(s, out):
        s.out = Path(out).resolve(); s.q = s.out / 'queue'; s.claims = s.q / 'claims'; s.hist = s.q / 'history'

    def plan(s):
        return json.loads((s.q / 'plan.json').read_text())

    def event(s, **kw):
        s.q.mkdir(parents=True, exist_ok=True)
        with open(s.q / 'events.jsonl', 'a') as f:
            f.write(json.dumps(dict(utc=utc(), host=socket.gethostname(), pid=os.getpid(), **kw)) + '\n')

    def state(s, jid):
        return rjson(s.claims / jid / 'state.json')

    def last_archived(s, jid):
        """State of the most recent archived claim of jid (queue/history/<jid>.<stamp>...), or None."""
        best = None
        if s.hist.exists():
            for d in s.hist.iterdir():
                if d.name.startswith(jid + '.') and d.name[len(jid) + 1:len(jid) + 2].isdigit():
                    st = rjson(d / 'state.json')
                    if st and st.get('job', jid) == jid and (best is None or st.get('started_epoch', 0) >= best.get('started_epoch', 0)):
                        best = st
        return best

    def archive(s, jid, reason):
        s.hist.mkdir(parents=True, exist_ok=True)
        dst = s.hist / f'{jid}.{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}.{os.getpid()}.{time.time_ns() % 10 ** 6}'
        try:
            os.rename(s.claims / jid, dst)
        except FileNotFoundError:
            return False
        s.event(job=jid, event='archived', reason=reason, to=dst.name); return True


def lock_files(cfg, out, a):
    """Task locks that freeze a job's outputs (lock-after rule)."""
    st = a[0]; k = a[a.index('--k') + 1] if '--k' in a else None; out = Path(out)
    if st in ('select', 'build'):
        r = [out / f's{k}' / 'LOCK.json']
        return r + ([out / 'i9' / 'LOCK.json'] if int(k) == int(cfg['i9_contract_seed']) else [])
    if st == 'i5roll':
        return [out / f's{k}' / 'LOCK.json']
    if st == 'i9roll':
        return [out / 'i9' / 'LOCK.json']
    return []


def cmd_plan(cfg_path, out):
    sys.path.insert(0, str(HERE)); import mlb
    out = Path(out).resolve(); cfg, cp = mlb.load_cfg(cfg_path, out); q = Q(out); q.q.mkdir(parents=True, exist_ok=True)
    jobs = mlb.plan_jobs(cfg)
    for j in jobs:
        j['lock_files'] = [str(p) for p in lock_files(cfg, out, j['args'])]
        if j['kind'] == 'score':   # wait (not fail) until the external truth manifest exists
            task = j['args'][j['args'].index('--task') + 1]
            ext = mlb.i5_dir(cfg, int(j['args'][j['args'].index('--k') + 1])) if task == 'i5' else mlb.rpath(cfg['i9_run'])
            j['needs'] = [str(ext / 'truth' / 'TRUTH_MANIFEST.json')]
    plan = dict(cfg=str(Path(cfg_path).resolve()), cfg_effective=str(cp), out=str(out), jobs=jobs)
    p = q.q / 'plan.json'
    if p.exists():
        old = json.loads(p.read_text())
        if old['jobs'] != plan['jobs'] or old['cfg'] != plan['cfg']:
            raise RuntimeError(f'{p} exists with a different plan; refusing to re-plan')
        print('plan unchanged', len(jobs), 'jobs'); return
    wjson(p, plan); q.event(event='plan', n_jobs=len(jobs)); print('planned', len(jobs), 'jobs')


def gpu_free_mib(gpu):
    r = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', str(gpu)],
                       capture_output=True, text=True, env=dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID'), timeout=60)
    return float(r.stdout.strip().splitlines()[0])


def gpu_uuid(gpu):
    """GPU UUID of card index `gpu` (nvidia-smi, PCI bus order = the CUDA_DEVICE_ORDER the jobs use)."""
    r = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader', '-i', str(gpu)],
                       capture_output=True, text=True, env=dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID'), timeout=60)
    u = r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else ''
    if not u.startswith('GPU-'):
        raise RuntimeError(f'no GPU UUID for card {gpu}: {r.stderr.strip()[:200]}')
    return u


def own_cached_gib():
    """reserved - allocated CUDA memory of THIS process (the runner itself normally has no CUDA context: 0)."""
    t = sys.modules.get('torch')
    if t is None or not t.cuda.is_available() or not t.cuda.is_initialized():
        return 0.
    return (t.cuda.memory_reserved() - t.cuda.memory_allocated()) / 2 ** 30


def free_own_cuda_cache():
    t = sys.modules.get('torch')
    if t is not None and t.cuda.is_available() and t.cuda.is_initialized():
        t.cuda.empty_cache()


class CardLock:
    """Exclusive per-host per-card lock (R-OPS-01, defence in depth): OUT/queue/cardlocks/<host>_<GPU UUID>.lock, flock
    held from before the claim until the job process ends. The job process inherits the locked descriptor (pass_fds),
    so the card stays locked while an orphaned job process is still alive. Non-blocking: a busy card is skipped (no
    claim, no attempt used). flock works across processes on this host (and on NFSv4, server-side)."""

    def __init__(s, d, key):
        s.path = Path(d) / f'{key}.lock'; s.fd = None

    def acquire(s, info=None):
        s.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(s.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd); return False
        os.ftruncate(fd, 0); os.write(fd, json.dumps(dict(info or {}, pid=os.getpid(), host=socket.gethostname(), utc=utc())).encode())
        s.fd = fd; return True

    def release(s):
        if s.fd is not None:
            try:
                fcntl.flock(s.fd, fcntl.LOCK_UN)
            finally:
                os.close(s.fd); s.fd = None


def alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except (OSError, ValueError, TypeError):
        return False


def proc_info(pid):
    """(start time in clock ticks since boot, state letter) of a local pid from /proc, or None if it does not exist."""
    try:
        t = Path(f'/proc/{int(pid)}/stat').read_text()
    except (OSError, ValueError, TypeError):
        return None
    f = t[t.rindex(')') + 2:].split()   # fields after "pid (comm)": f[0] = state (field 3), f[19] = starttime (field 22)
    return f[19], f[0]


def pid_alive(pid, start=None):
    """Local pid alive and (if start is known) the SAME process (start time), not a zombie."""
    if pid is None:
        return False
    i = proc_info(pid)
    if i is None or i[1] == 'Z':
        return False
    return start is None or str(start) == i[0]


def _child_preexec(parent_pid):
    """preexec_fn of a job process: die with SIGKILL when the worker dies (PR_SET_PDEATHSIG, survives exec of `nice`
    and python); if the worker already died before prctl took effect, exit at once."""
    def f():
        if _LIBC is not None:
            _LIBC.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        if os.getppid() != parent_pid:
            os._exit(1)
    return f


def s5_limit():
    """The frozen S5 stop limit; refuses a file that disagrees with the constant (a forecast update cannot raise it), and
    checks the sha of the preserved ledger file the S5 file names (internal audit N-4)."""
    d = json.loads(S5_FILE.read_text())
    if float(d['limit_shared_gpu_h']) != S5_LIMIT_GPU_H or d['ledger_sha256'] != S5_LEDGER_SHA or d.get('ledger_file') != S5_LEDGER_FILE:
        raise RuntimeError(f'{S5_FILE} differs from the frozen S5 limit {S5_LIMIT_GPU_H} / ledger {S5_LEDGER_FILE} {S5_LEDGER_SHA[:12]}')
    led = HERE.parents[1] / S5_LEDGER_FILE
    if not led.exists() or hashlib.sha256(led.read_bytes()).hexdigest() != S5_LEDGER_SHA:
        raise RuntimeError(f'S5 basis ledger {led} missing or its sha256 differs from {S5_LEDGER_SHA[:12]}')
    return S5_LIMIT_GPU_H


def usage(out, quiet=False):
    """Cumulative GPU wall time of every attempt (current claims + archived history): running = now - start, others =
    end (or last heartbeat) - start. Failed, retried, OOM, lost and compile / selection time are all included."""
    q = Q(out); plan = {j['id']: j for j in q.plan()['jobs']}; rows = []; now = time.time()
    dirs = [d for base in (q.claims, q.hist) if base.exists() for d in base.iterdir() if d.is_dir()]
    for d in dirs:
        st = rjson(d / 'state.json')
        if not st or not plan.get(st.get('job'), {}).get('gpu') or st.get('gpu') in (None, 'cpu'):
            continue
        t0 = st.get('started_epoch')
        if t0 is None:
            continue
        t1 = now if (st.get('state') == 'running' and d.parent == q.claims) else (st.get('ended_epoch') or st.get('heartbeat_epoch') or t0)
        rows.append(dict(job=st['job'], state=st.get('state'), attempt=st.get('attempts'), h=max(0., t1 - t0) / 3600.))
    tot = sum(r['h'] for r in rows); lim = s5_limit()
    r = dict(gpu_h=tot, n_attempts=len(rows), limit_gpu_h=lim, fraction=tot / lim, stop=tot >= lim,
             by_state={k: sum(x['h'] for x in rows if x['state'] == k) for k in sorted({x['state'] for x in rows})})
    if not quiet:
        print(json.dumps(r, indent=1))
    return r


class Worker:
    def __init__(s, out, gpu, max_attempts=3, max_oom=3, stale_s=900., hb_s=60., poll=30., margin_gib=2., backoff_s=60., idle_exit=False,
                 max_jobs=None, extra_env=None, recheck_s=600., headroom_gib=4.):
        s.q = Q(out); s.gpu = str(gpu); s.max_attempts, s.max_oom = max_attempts, max_oom; s.stale_s, s.hb_s, s.poll = stale_s, hb_s, poll
        s.margin, s.backoff, s.idle_exit, s.max_jobs = margin_gib, backoff_s, idle_exit, max_jobs; s.host = socket.gethostname()
        s.extra_env = dict(extra_env or {}); s.n_run = 0; s.recheck_s = recheck_s; s.last_check = {}; s.noted = set()
        s.start = proc_info(os.getpid())[0]; s.headroom = headroom_gib; s.card = None
        if s.gpu in FORBIDDEN.get(s.host, set()):
            raise RuntimeError(f'GPU {s.gpu} on {s.host} is forbidden')

    # -------------------------------------------------------------------------------------------- job execution
    def env(s, job):
        e = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                 CUDA_DEVICE_ORDER='PCI_BUS_ID', **s.extra_env)
        if s.gpu == 'cpu' or not job['gpu']:
            e.update(CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu'); e.pop('MLB_MEM_CAP_GIB', None)
        else:
            e.update(CUDA_VISIBLE_DEVICES=s.gpu, MLB_MEM_CAP_GIB=str(job['mem_GiB'] + s.margin)); e.pop('H2H_DEVICE', None)
        return e

    def argv(s, job, check=False):
        plan = s.q.plan()
        return [PY, '-B', str(HERE / 'mlb.py')] + job['args'] + ['--cfg', plan['cfg'], '--out', plan['out']] + (['--check'] if check else [])

    def check(s, job):
        """Read-only `mlb.py <stage> ... --check` for every kind, decide included (semantic decision check, R3-01).
        A check that cannot even be run (no plan, malformed job) means NOT done."""
        try:
            argv = s.argv(job, True); env = s.env(job)
        except (OSError, KeyError, TypeError, ValueError):
            return False
        env.update(CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu')   # checks never need a GPU
        for k in ('MLB_CLAIM_STATE', 'MLB_CLAIM_TOKEN'):
            env.pop(k, None)
        r = subprocess.run(argv, env=env, capture_output=True, text=True)
        return r.returncode == 0

    def retire_decision(s):
        """Move a stale decision.json to decision_history/ (mlb.py decide --retire re-verifies before moving)."""
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu', PYTHONDONTWRITEBYTECODE='1')
        for k in ('MLB_CLAIM_STATE', 'MLB_CLAIM_TOKEN'):
            env.pop(k, None)
        plan = s.q.plan()
        r = subprocess.run([PY, '-B', str(HERE / 'mlb.py'), 'decide', '--retire', '--cfg', plan['cfg'], '--out', plan['out']], env=env,
                           capture_output=True, text=True)
        s.q.event(job='decide', event='decision_retire', rc=r.returncode, out=r.stdout.strip()[-300:])

    # -------------------------------------------------------------------------------------------- fenced claim state
    def spath(s, job):
        return s.q.claims / job['id'] / 'state.json'

    def owns(s, job, st):
        """False only on positive evidence of lost ownership (claim gone, other token, not running); a transiently
        unreadable state file (NFS) is retried and, if still unreadable but present, does not kill a long job."""
        for _ in range(3):
            cur = rjson(s.spath(job))
            if cur is not None:
                return cur.get('token') == st.get('token') and cur.get('state') == 'running'
            if not s.spath(job).exists():
                return False
            time.sleep(0.2)
        return True

    def commit(s, job, st):
        """Write our claim state only while the claim is still ours (fencing of the worker's own writes). A failed
        heartbeat write (OSError) is not a loss of ownership."""
        if not s.owns(job, st):
            return False
        try:
            wjson(s.spath(job), st)
        except OSError:
            pass
        return True

    def run(s, job, st):
        """Run the job process; returns its exit code, or None if this worker lost the claim (its child is killed)."""
        logs = s.q.out / 'logs'; logs.mkdir(parents=True, exist_ok=True)
        env = s.env(job); env.update(MLB_CLAIM_STATE=str(s.spath(job)), MLB_CLAIM_TOKEN=st['token'])
        with open(logs / f"{job['id']}.log", 'a') as lf:
            lf.write(f"\n===== {utc()} attempt {st['attempts']} token {st['token']} host {s.host} gpu {s.gpu}\n"); lf.flush()
            p = subprocess.Popen(['nice', '-n', '10'] + s.argv(job), env=env, stdout=lf, stderr=subprocess.STDOUT,
                                 preexec_fn=_child_preexec(os.getpid()), pass_fds=(s.card.fd,) if (s.card and s.card.fd is not None) else ())
            i = proc_info(p.pid); st.update(child_pid=p.pid, child_start=i[0] if i else None)
            stop, lost = threading.Event(), threading.Event()
            if not s.commit(job, st):
                lost.set()

            def hb():
                while not lost.is_set() and not stop.wait(s.hb_s):
                    st['heartbeat_epoch'] = time.time(); st['heartbeat_utc'] = utc()
                    if not s.commit(job, st):
                        lost.set()
            t = threading.Thread(target=hb, daemon=True); t.start()
            while True:
                try:
                    rc = p.wait(timeout=0.5); break
                except subprocess.TimeoutExpired:
                    if lost.is_set():
                        p.kill()   # our own child only (exact Popen pid)
            stop.set(); t.join()
        if lost.is_set() or not s.owns(job, st):
            s.q.event(job=job['id'], event='lost_ownership', token=st['token'], child_pid=p.pid, rc=rc); return None
        return rc

    # -------------------------------------------------------------------------------------------- scheduling
    def runnable(s, job, plan_states):
        if any(plan_states.get(d) != 'done' for d in job['deps']):
            return False
        return all(Path(n).exists() for n in job.get('needs', []))

    def try_take(s, job):
        """Claim job (returns state dict) or None. Handles done / refused / stale running / retryable failed claims."""
        jid = job['id']; st = s.q.state(jid)
        if st is not None:
            if st['state'] in ('done', 'refused'):
                return None
            if st.get('host') and st['host'] != s.host and st['state'] in ('running', 'failed'):
                if jid not in s.noted:   # host pinning: never reclaimed from another host (operator: release)
                    s.noted.add(jid); s.q.event(job=jid, event='pinned_to_other_host', owner_host=st['host'], state=st['state'])
                return None
            if st['state'] == 'running':
                age = time.time() - st.get('heartbeat_epoch', 0)
                if st.get('host'):   # same host: the processes decide, never the heartbeat
                    w = pid_alive(st.get('worker_pid'), st.get('worker_start')); c = pid_alive(st.get('child_pid'), st.get('child_start'))
                    if w or c:
                        return None
                    why = (f"stale running claim (same host; worker pid {st.get('worker_pid')} and child pid {st.get('child_pid')} gone; "
                           f"heartbeat age {age:.0f}s)")
                else:   # legacy claim without host: heartbeat timeout only
                    if age < s.stale_s:
                        return None
                    why = f'stale running claim without host (heartbeat age {age:.0f}s)'
                if not s.q.archive(jid, why):
                    return None
                prev = dict(attempts=st.get('attempts', 0), oom=st.get('oom', 0))
            elif st['state'] == 'failed':
                if st.get('oom_class'):
                    if st.get('oom', 0) >= s.max_oom:
                        return None
                elif st.get('attempts', 0) - st.get('oom', 0) >= s.max_attempts:
                    return None
                if time.time() - st.get('ended_epoch', 0) < s.backoff:
                    return None
                if not s.q.archive(jid, f"retry after failure rc={st.get('rc')} ({st.get('reason')})"):
                    return None
                prev = dict(attempts=st.get('attempts', 0), oom=st.get('oom', 0))
            else:
                return None
        else:
            if (s.q.claims / jid).exists():   # claim directory without state (claimer died at once): stale after stale_s
                if time.time() - (s.q.claims / jid).stat().st_mtime < s.stale_s or not s.q.archive(jid, 'claim without state'):
                    return None
            st = s.q.last_archived(jid)   # released / reconciled claim: attempts and history continue
            prev = dict(attempts=(st or {}).get('attempts', 0), oom=(st or {}).get('oom', 0))
        hist = ((st or {}).get('history') or []) + ([{k: st.get(k) for k in ('state', 'attempts', 'token', 'host', 'worker_pid', 'child_pid',
                                                                           'rc', 'reason', 'started_utc', 'ended_utc')}] if st else [])
        try:
            s.q.claims.mkdir(parents=True, exist_ok=True); os.mkdir(s.q.claims / jid)
        except FileExistsError:
            return None
        now = time.time()
        st = dict(job=jid, state='running', token=uuid.uuid4().hex, host=s.host, worker_pid=os.getpid(), worker_start=s.start, gpu=s.gpu,
                  started_utc=utc(), started_epoch=now, heartbeat_epoch=now, attempts=prev['attempts'] + 1, oom=prev['oom'], history=hist)
        wjson(s.q.claims / jid / 'state.json', st); s.q.event(job=jid, event='claimed', attempt=st['attempts'], gpu=s.gpu, token=st['token'])
        return st

    def finish(s, job, st, state, **kw):
        if not s.owns(job, st):   # fenced: never overwrite another attempt's claim
            s.q.event(job=job['id'], event='lost_ownership', token=st.get('token'), wanted=state); return False
        st.update(state=state, ended_utc=utc(), ended_epoch=time.time(), **kw); wjson(s.spath(job), st)
        s.q.event(job=job['id'], event=state, **{k: v for k, v in kw.items() if k in ('rc', 'reason')}); return True

    # -------------------------------------------------------------------------------------------- freshness of done jobs
    def revalidate(s, plan, states, force=False):
        """Done jobs whose dependency is no longer done, and done lock / score / decide jobs whose read-only check
        fails now, are archived -> pending (R3-01; history kept). Returns the number archived."""
        n = 0; now = time.time()
        for job in plan['jobs']:
            jid = job['id']
            if states.get(jid) != 'done':
                continue
            why = None
            bad_deps = [d for d in job['deps'] if states.get(d) != 'done']
            if bad_deps:
                why = f'dependency no longer done: {bad_deps[:4]}'
            elif job['kind'] in RECHECK_KINDS and (force or now - s.last_check.get(jid, 0) >= s.recheck_s):
                s.last_check[jid] = now
                if not s.check(job):
                    why = 'done outputs no longer verify (read-only --check failed: stale final)'
            if why:
                if job['kind'] == 'decide':
                    s.retire_decision()
                if s.q.archive(jid, f'revalidate: {why}'):
                    states[jid] = None; n += 1
        return n

    def admit(s, job):
        """Free-memory admission, checked while holding the card lock and BEFORE the claim (waiting uses no attempt):
        device free + this process's reserved-but-unallocated cache >= stage estimate + headroom (default 4 GiB)."""
        if s.gpu == 'cpu' or not job['gpu']:
            return True
        try:
            free = gpu_free_mib(s.gpu) / 1024. + own_cached_gib()
        except Exception as e:   # noqa: BLE001
            s.q.event(job=job['id'], event='admission_error', error=str(e)); return False
        need = job['mem_GiB'] + s.headroom; ok = free >= need
        if not ok:
            s.q.event(job=job['id'], event='not_admitted', free_GiB=round(free, 2), need_GiB=need)
        return ok

    def card_lock(s):
        """The per-host per-card lock of this worker's GPU (key = hostname + GPU UUID); None if the UUID is unknown."""
        try:
            key = f'{s.host}_{gpu_uuid(s.gpu)}'
        except Exception as e:   # noqa: BLE001
            s.q.event(event='card_lock_error', gpu=s.gpu, error=str(e)[:300]); return None
        return CardLock(s.q.q / 'cardlocks', key)

    def one_pass(s, force_recheck=False):
        plan = s.q.plan(); states = {}
        for j in plan['jobs']:
            st = s.q.state(j['id']); states[j['id']] = st['state'] if st else None
        s.revalidate(plan, states, force_recheck)
        launched = False
        for job in plan['jobs']:
            if s.max_jobs is not None and s.n_run >= s.max_jobs:
                break
            if states.get(job['id']) in ('done', 'refused') or not s.runnable(job, states):
                continue
            if job['gpu'] and s.gpu == 'cpu':   # a CPU worker never runs a job planned for the GPU
                continue
            gpu_job = bool(job['gpu'] and s.gpu != 'cpu')
            if gpu_job:   # S5: frozen cumulative GPU-h limit, recomputed before EVERY GPU claim (internal audit N-1)
                s5 = usage(s.q.out, quiet=True)
                if s5['stop']:
                    if 's5' not in s.noted:
                        s.noted.add('s5'); s.q.event(event='s5_stop', gpu_h=s5['gpu_h'], limit=s5['limit_gpu_h'])
                    continue
                s.card = s.card_lock()   # R-OPS-01: one N3 GPU job per card and host, held until the job process ends
                if s.card is None or not s.card.acquire(dict(job=job['id'], gpu=s.gpu)):
                    if s.card is not None:
                        s.q.event(job=job['id'], event='card_busy', gpu=s.gpu)
                    s.card = None; continue
            try:
                if s._take_and_run(job, states):
                    launched = True
            finally:
                if gpu_job and s.card is not None:
                    s.card.release(); s.card = None; free_own_cuda_cache()
        return launched

    def _take_and_run(s, job, states):
        """Admission (memory) -> claim -> run one job. False if nothing was claimed (no attempt used)."""
        if not s.admit(job):
            return False
        st = s.try_take(job)
        if st is None:
            return False
        s.n_run += 1
        locked = [p for p in job.get('lock_files', []) if Path(p).exists()]
        if s.check(job):   # completed outputs are never recomputed
            s.finish(job, st, 'done', reason='outputs already valid (no recomputation)'); states[job['id']] = 'done'; return True
        if job['kind'] in PRODUCTION and locked:
            s.finish(job, st, 'refused', reason=f'task locked ({locked}); production stages refused, only verify -> score'); return True
        rc = s.run(job, st)
        if rc is None or rc == EXIT_FENCED:   # claim lost: the new owner's state is never touched
            if rc == EXIT_FENCED:
                s.q.event(job=job['id'], event='fenced_exit', token=st['token'])
                # still ours (e.g. state file was unreadable for the child): an ordinary, retryable failure
                s.finish(job, st, 'failed', rc=rc, reason='job process fenced itself (claim state unreadable or changed)', oom_class=False)
            states[job['id']] = (s.q.state(job['id']) or {}).get('state'); return True
        if rc == 0 and s.check(job):
            s.finish(job, st, 'done', rc=0); states[job['id']] = 'done'
        elif rc == 75:
            s.finish(job, st, 'failed', rc=rc, reason='OOM (allocator cap / card memory)', oom_class=True, oom=st.get('oom', 0) + 1)
        else:
            s.finish(job, st, 'failed', rc=rc, reason='exit code' if rc else 'post-check failed', oom_class=False)
        states[job['id']] = (s.q.state(job['id']) or {}).get('state')
        return True

    def loop(s):
        while True:
            launched = s.one_pass()
            if s.max_jobs is not None and s.n_run >= s.max_jobs:
                return
            if not launched:
                st = status(s.q.out, quiet=True)
                if st['n_done'] + st['n_refused'] == st['n_jobs'] or s.idle_exit:
                    plan = s.q.plan(); states = {j['id']: (s.q.state(j['id']) or {}).get('state') for j in plan['jobs']}
                    if s.revalidate(plan, states, force=True):   # never exit on a stale final
                        continue
                    return
                time.sleep(s.poll)


def status(out, quiet=False):
    q = Q(out); plan = q.plan(); c = {}; fails = []
    for j in plan['jobs']:
        st = q.state(j['id']); k = st['state'] if st else 'pending'; c[k] = c.get(k, 0) + 1
        if st and st['state'] in ('failed', 'refused'):
            fails.append((j['id'], st['state'], st.get('rc'), st.get('reason'), st.get('attempts')))
    r = dict(n_jobs=len(plan['jobs']), counts=c, n_done=c.get('done', 0), n_refused=c.get('refused', 0), failed=fails)
    try:
        r['s5'] = {k: v for k, v in usage(out, quiet=True).items() if k in ('gpu_h', 'limit_gpu_h', 'fraction', 'stop')}
    except Exception as e:   # noqa: BLE001
        r['s5'] = f'unavailable: {e}'

    if not quiet:
        print(json.dumps(r, indent=1))
    return r


def reconcile(out):
    """Re-verify every DONE job against the current identity (e.g. after a parent was invalidated, a file was damaged,
    a score was re-made or deleted); a job whose check fails - decide included (semantic check) - or whose dependency is
    no longer done is archived (history kept) and becomes pending again (plan order = topological, so invalidation
    propagates). A stale decision.json is moved to decision_history/."""
    q = Q(out); w = Worker(out, 'cpu', idle_exit=True); n = 0; plan = q.plan()
    states = {j['id']: (q.state(j['id']) or {}).get('state') for j in plan['jobs']}
    for j in plan['jobs']:
        if states[j['id']] != 'done':
            continue
        bad = [d for d in j['deps'] if states.get(d) != 'done']
        if bad or not w.check(j):
            if j['kind'] == 'decide':
                w.retire_decision()
            q.archive(j['id'], 'reconcile: ' + (f'dependency no longer done {bad[:4]}' if bad else 'outputs no longer verify against the current identity'))
            states[j['id']] = None; n += 1
    print('reconciled', n, 'jobs back to pending'); return n


def release(out, jid, reason, owner_host_dead=False):
    """Operator release of one claim (archived, history kept). A same-host running claim is released only if its worker
    and child are gone; another host's running claim only with owner_host_dead=True (the operator asserts that host is
    down). Fencing still stops the old attempt's commits if that assertion was wrong."""
    q = Q(out); st = q.state(jid); host = socket.gethostname()
    if st is None:
        print('no claim', jid); return False
    if st['state'] == 'running':
        if st.get('host') == host:
            if pid_alive(st.get('worker_pid'), st.get('worker_start')) or pid_alive(st.get('child_pid'), st.get('child_start')):
                raise RuntimeError(f'{jid}: owner processes are alive on this host; not released')
        elif not owner_host_dead:
            raise RuntimeError(f"{jid}: running on host {st.get('host')}; release only with --owner-host-dead")
    ok = q.archive(jid, f"operator release ({st['state']} on {st.get('host')}): {reason}"); print('released' if ok else 'not released', jid)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['plan', 'worker', 'status', 'reconcile', 'release', 'usage']); ap.add_argument('--out', required=True); ap.add_argument('--cfg')
    ap.add_argument('--job'); ap.add_argument('--reason', default=''); ap.add_argument('--owner-host-dead', action='store_true')
    ap.add_argument('--recheck-s', type=float, default=600.)
    ap.add_argument('--headroom-gib', type=float, default=4., help='free-memory admission headroom over the stage estimate')
    ap.add_argument('--gpu', default='cpu'); ap.add_argument('--max-attempts', type=int, default=3); ap.add_argument('--max-oom', type=int, default=3)
    ap.add_argument('--stale-s', type=float, default=900.); ap.add_argument('--hb-s', type=float, default=60.); ap.add_argument('--poll', type=float, default=30.)
    ap.add_argument('--margin-gib', type=float, default=2.); ap.add_argument('--backoff-s', type=float, default=60.)
    ap.add_argument('--idle-exit', action='store_true'); ap.add_argument('--max-jobs', type=int)
    a = ap.parse_args(argv)
    if a.cmd == 'plan':
        cmd_plan(a.cfg, a.out)
    elif a.cmd == 'worker':
        Worker(a.out, a.gpu, a.max_attempts, a.max_oom, a.stale_s, a.hb_s, a.poll, a.margin_gib, a.backoff_s, a.idle_exit, a.max_jobs,
               recheck_s=a.recheck_s, headroom_gib=a.headroom_gib).loop()
    elif a.cmd == 'status':
        status(a.out)
    elif a.cmd == 'release':
        release(a.out, a.job, a.reason, a.owner_host_dead)
    elif a.cmd == 'usage':
        usage(a.out)
    else:
        reconcile(a.out)


if __name__ == '__main__':
    main()
