"""Job worker for dynamics_z (replaces worker.sh; Audit audit N5-03). NOT LAUNCHED before re-audit.

  worker.py WID GPU [--jobs jobs_main.txt] [--root .] [--max-attempts 3] [--stale-s 900] [--heartbeat-s 30] [--poll-s 60]
            [--runner dz.py] [--python PY]

Claim state per job in <root>/claims/<key>/state.json, written atomically by the owning worker:
  running (owner host/pid/wid, attempt, heartbeat) -> done | failed (rc, retryable?) ; blocked (a parent failed permanently).
Ownership of attempt k is taken by an atomic mkdir of <root>/claims/<key>/attempt.<k>; only the winner runs attempt k.
  * first claim: attempt 1.
  * failed + retryable + attempts < max-attempts: the next attempt is claimed (eq jobs resume from their identity-checked .ckpt).
  * running whose heartbeat is older than --stale-s, or whose owner pid is gone on this host: stale -> next attempt is claimed.
    The child gets PR_SET_PDEATHSIG(SIGTERM), so a killed worker does not leave an orphan writing the same files.
  * done: skipped by the loop (the runner is NOT called again for a done job). Completed outputs are re-verified only by the
    check-only reconcile (re-audit 2026-10-19 §7): `worker.py WID GPU --reconcile` runs `dz.py verify <job>` (CPU, nothing written
    to raw/) for every done job; a missing/corrupt output of an UNLOCKED job sets that job alone to 'requeued' (fresh attempt budget,
    history kept); an output of another job / unverifiable model -> 'failed' (not retryable); LOCKED jobs are only reported.
    Locked = <root>/RESULTS_LOCKED exists (analysis results frozen), <root>/claims/<key>/LOCKED exists, or a train job one of whose
    dependants is done or running (retraining would change the model identity those outputs declare). Report -> <root>/reconcile_<utc>.json.
    Run it before analysis; the analysis itself independently re-checks every file against the registered identity.
Exit codes of the runner: 0 done; 3 identity mismatch and 4 training failed after seed+10 are permanent (no retry); others retry.
Dependencies: 'eq C4r5h2 S ...' and 'quench C4r5h2 S ...' with S in {2, 3} need 'train S' done. A parent that failed permanently
(or exhausted its attempts) marks the child 'blocked' (terminal, reported as NOT_ASSESSABLE). The worker never waits on a parent
that cannot finish; it exits when every job is terminal (done/failed-final/blocked) or running under a live owner it cannot take.
"""
import argparse, ctypes, datetime, json, os, signal, socket, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PERMANENT_RC = {3, 4}


def now(): return time.time()
def iso(t=None): return datetime.datetime.fromtimestamp(t or now(), datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def key_of(job): return job.replace(' ', '_')


def deps_of(job):
    a = job.split()
    if a[0] in ('eq', 'quench') and a[1] == 'C4r5h2' and a[2] in ('2', '3'): return [f'train {a[2]}']
    return []


def read_state(cdir):
    try: return json.load(open(os.path.join(cdir, 'state.json')))
    except (FileNotFoundError, json.JSONDecodeError): return None


def write_state(cdir, st):
    p = os.path.join(cdir, 'state.json'); tmp = f'{p}.tmp.{socket.gethostname()}.{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(st, fh, indent=1); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, p)


def pid_alive(pid):
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True


def terminal(st, max_attempts):
    if st is None: return False
    if st['state'] in ('done', 'blocked'): return True
    return st['state'] == 'failed' and (not st.get('retryable', True) or st['attempt'] - st.get('attempt_base', 0) >= max_attempts)


def is_stale(st, stale_s):
    if st['state'] != 'running': return False
    if now() - st.get('heartbeat', 0) > stale_s: return True
    return st.get('host') == socket.gethostname() and not pid_alive(st.get('pid', -1))


def _pdeathsig():
    try: ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception: pass


class Worker:
    def __init__(s, a):
        s.a = a; s.root = os.path.abspath(a.root); s.claims = os.path.join(s.root, 'claims'); s.logs = os.path.join(s.root, 'logs')
        os.makedirs(s.claims, exist_ok=True); os.makedirs(s.logs, exist_ok=True)
        s.jobs = [l.strip() for l in open(a.jobs) if l.strip() and not l.startswith('#')]

    def log(s, msg):
        with open(os.path.join(s.logs, 'queue.log'), 'a') as fh: fh.write(f'[{iso()}] w{s.a.wid}@{socket.gethostname()} {msg}\n')

    def state(s, job): return read_state(os.path.join(s.claims, key_of(job)))

    def try_claim(s, job):
        """Returns the attempt number won, or None."""
        cdir = os.path.join(s.claims, key_of(job)); st = read_state(cdir)
        if st is None:
            try: os.mkdir(cdir)
            except FileExistsError:
                # claimed by someone who has not written state yet (or crashed right after mkdir): treat as stale after stale_s
                if now() - os.stat(cdir).st_mtime <= s.a.stale_s: return None
            nxt = 1 + max([int(d.split('.')[1]) for d in os.listdir(cdir) if d.startswith('attempt.')] or [0])
        elif st['state'] == 'failed' and st.get('retryable', True) and st['attempt'] - st.get('attempt_base', 0) < s.a.max_attempts: nxt = st['attempt'] + 1
        elif st['state'] == 'requeued': nxt = st['attempt'] + 1
        elif is_stale(st, s.a.stale_s): nxt = st['attempt'] + 1; s.log(f'STALE {job} attempt {st["attempt"]} (owner {st.get("host")}:{st.get("pid")})')
        else: return None
        base = (st or {}).get('attempt_base', 0)
        if nxt - base > s.a.max_attempts:
            write_state(cdir, dict(st or {}, state='failed', retryable=False, attempt=nxt - 1, reason='attempts exhausted', updated=iso())); return None
        try: os.mkdir(os.path.join(cdir, f'attempt.{nxt}'))
        except FileExistsError: return None
        hist = (st or {}).get('history', []) + ([{k: st.get(k) for k in ('state', 'attempt', 'rc', 'host', 'pid', 'updated')}] if st else [])
        write_state(cdir, dict(job=job, state='running', attempt=nxt, attempt_base=base, host=socket.gethostname(), pid=os.getpid(), wid=s.a.wid,
                               started=iso(), heartbeat=now(), updated=iso(), history=hist))
        return nxt

    def block(s, job, why):
        cdir = os.path.join(s.claims, key_of(job))
        try: os.mkdir(cdir)
        except FileExistsError: pass
        st = read_state(cdir)
        if st is None or st['state'] not in ('done', 'running'):
            write_state(cdir, dict(job=job, state='blocked', attempt=(st or {}).get('attempt', 0), reason=why, updated=iso(), history=(st or {}).get('history', [])))
            s.log(f'BLOCKED {job}: {why}')

    def run(s, job, attempt):
        cdir = os.path.join(s.claims, key_of(job)); lf = os.path.join(s.logs, f'{key_of(job)}.a{attempt}.log')
        s.log(f'START {job} attempt {attempt}')
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(s.a.gpu), OMP_NUM_THREADS='1')
        with open(lf, 'w') as fh:
            p = subprocess.Popen(['nice', '-n', '10', s.a.python, s.a.runner] + job.split(), cwd=HERE, stdout=fh, stderr=subprocess.STDOUT,
                                 env=env, preexec_fn=_pdeathsig)
            st = read_state(cdir); st['child_pid'] = p.pid; write_state(cdir, st)
            while True:
                try: rc = p.wait(timeout=s.a.heartbeat_s); break
                except subprocess.TimeoutExpired:
                    st = read_state(cdir)
                    if st is None or st.get('attempt') != attempt or st.get('pid') != os.getpid():  # ownership lost (taken over as stale)
                        p.terminate(); p.wait(); s.log(f'LOST {job} attempt {attempt}: ownership taken'); return
                    st['heartbeat'] = now(); st['updated'] = iso(); write_state(cdir, st)
        st = read_state(cdir)
        st.update(state='done' if rc == 0 else 'failed', rc=rc, retryable=rc not in PERMANENT_RC, ended=iso(), updated=iso(), log=lf)
        write_state(cdir, st); s.log(f'END rc={rc} {job} attempt {attempt}')

    def locked(s, job):
        if os.path.exists(os.path.join(s.root, 'RESULTS_LOCKED')): return 'RESULTS_LOCKED'
        if os.path.exists(os.path.join(s.claims, key_of(job), 'LOCKED')): return 'job LOCKED file'
        kids = [j for j in s.jobs if job in deps_of(j) and (s.state(j) or {}).get('state') in ('done', 'running')]
        return f'dependants done/running: {kids}' if kids else None

    def reconcile(s):
        """Check-only verification of every done job's output; requeues only affected unlocked jobs. Returns the report dict."""
        env = dict(os.environ, DZ_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
        rep = dict(started=iso(), host=socket.gethostname(), jobs={})
        for job in s.jobs:
            cdir = os.path.join(s.claims, key_of(job)); st = read_state(cdir)
            if st is None or st['state'] != 'done': rep['jobs'][job] = dict(state=(st or {}).get('state'), action='not checked (not done)'); continue
            p = subprocess.run([s.a.python, s.a.runner, 'verify'] + job.split(), cwd=HERE, env=env, capture_output=True, text=True)
            status = {0: 'valid', 10: 'missing', 11: 'corrupt', 3: 'mismatch', 12: 'model_error'}.get(p.returncode, f'verify_error_rc{p.returncode}')
            r = dict(state='done', verify=status, detail=(p.stdout + p.stderr).strip()[-2000:])
            if status != 'valid':
                lk = s.locked(job); st2 = read_state(cdir)
                if st2 is None or st2.get('state') != 'done' or st2.get('attempt') != st.get('attempt'): r['action'] = 'state changed during check: untouched'
                elif lk: r['action'] = f'LOCKED ({lk}): reported only, not requeued'
                else:
                    hist = st.get('history', []) + [{k: st.get(k) for k in ('state', 'attempt', 'rc', 'host', 'pid', 'updated')}]
                    n_prev = sum(1 for h in st.get('history', []) if str(h.get('reason', '')).startswith('reconcile: output'))
                    if status in ('missing', 'corrupt') and n_prev < 1:
                        # stop rule (audit 2026-10-20 F-1): a job is requeued by reconcile at most once; a second missing/corrupt
                        # verdict after a rerun means the runner and the verifier disagree (or something keeps rewriting the file)
                        hist[-1]['reason'] = f'reconcile: output {status}'
                        write_state(cdir, dict(st, state='requeued', attempt_base=st['attempt'], reason=f'reconcile: output {status}', updated=iso(), history=hist))
                        r['action'] = 'requeued'
                    elif status in ('missing', 'corrupt'):
                        write_state(cdir, dict(st, state='failed', retryable=False, reason=f'reconcile: {status} again after a reconcile requeue (stop rule)', updated=iso(), history=hist))
                        r['action'] = 'failed (not retryable: corrupt again after requeue)'
                    else:
                        write_state(cdir, dict(st, state='failed', retryable=False, reason=f'reconcile: {status}', updated=iso(), history=hist))
                        r['action'] = 'failed (not retryable)'
                s.log(f'RECONCILE {job}: {status} -> {r["action"]}')
            else: r['action'] = 'none'
            rep['jobs'][job] = r
        rep['ended'] = iso(); rep['summary'] = {a: sum(1 for v in rep['jobs'].values() if v.get('action', '').startswith(a)) for a in ('none', 'requeued', 'failed', 'LOCKED', 'not checked')}
        f = os.path.join(s.root, f'reconcile_{datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}.json')
        with open(f, 'w') as fh: json.dump(rep, fh, indent=1)
        print(json.dumps(rep['summary'])); return rep

    def loop(s):
        while True:
            progressed = False; waiting = False
            for job in s.jobs:
                st = s.state(job)
                if terminal(st, s.a.max_attempts): continue
                ds = [s.state(d) for d in deps_of(job)]
                bad = [d for d, x in zip(deps_of(job), ds) if terminal(x, s.a.max_attempts) and x['state'] != 'done']
                if bad: s.block(job, f'parent failed: {bad}'); progressed = True; continue
                if any(x is None or x['state'] != 'done' for x in ds): waiting = True; continue
                att = s.try_claim(job)
                if att is None:
                    if not terminal(s.state(job), s.a.max_attempts): waiting = True
                    continue
                s.run(job, att); progressed = True; break  # rescan from the top (dependency order)
            if progressed: continue
            if not waiting: s.log('EXIT all jobs terminal'); return 0
            if s.a.exit_when_idle: s.log('EXIT idle (others running / parents pending)'); return 0
            time.sleep(s.a.poll_s)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('wid'); ap.add_argument('gpu')
    ap.add_argument('--jobs', default=os.path.join(HERE, 'jobs_main.txt')); ap.add_argument('--root', default=HERE)
    ap.add_argument('--max-attempts', type=int, default=3); ap.add_argument('--stale-s', type=float, default=900)
    ap.add_argument('--heartbeat-s', type=float, default=30); ap.add_argument('--poll-s', type=float, default=60)
    ap.add_argument('--runner', default=os.path.join(HERE, 'dz.py')); ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--exit-when-idle', action='store_true')
    ap.add_argument('--reconcile', action='store_true', help='check-only verification of done outputs, requeue affected unlocked jobs, exit')
    a_ = ap.parse_args(); w_ = Worker(a_)
    if a_.reconcile: w_.reconcile(); sys.exit(0)
    sys.exit(w_.loop())
