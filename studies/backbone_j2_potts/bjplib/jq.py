"""Small file-system job queue for G1 (NOT numerical; scheduling only). Safe on NFS shared by hosts whose clocks differ
and whose hostnames may repeat across sites (PLAN.md section 14).

A plan is a list of jobs: dict(id, kind, argv, check, deps, gpu, mem_GiB, est_s, progress). `argv` is the command of
the stage, `check` the read-only command that exits 0 iff the job's outputs exist and verify against the current
identities (the stages re-verify their parents; the queue never decides correctness). Commands are stored RELATIVE to
the repository root: '{PY}' is replaced by the worker's interpreter and the command runs with cwd = REPO, so the same
plan.json is valid in every copy of the repository (production copy and NAS).
  <out>/queue/plan.json                 the plan (written once; a different plan is refused)
  <out>/queue/plan_env.json             torch version the plan was made with; every worker refuses another one
  <out>/queue/claims/<id>/state.json    atomic mkdir claim + owner record {token, state 'running', site, host, boot, pid,
                                        card}; the job process gets its path and token (MLB_CLAIM_STATE / MLB_CLAIM_TOKEN
                                        for mlb.py, BJP_CLAIM_STATE / BJP_CLAIM_TOKEN for pbb.py) and refuses every commit
                                        once the record is not its own any more (fencing)
  <out>/queue/claims/<id>/hb            heartbeat, REWRITTEN by tmp + rename every hb_s while the job runs
  <out>/queue/done/<id>.json            the job exited 0 (or 78 = completed with a declared divergence) AND its check passed
  <out>/queue/failed/<id>.json          given up (rule inside; operator: fix the cause, remove this file, restart a worker)
  <out>/queue/mem_override/<id>.json    raised memory plan of a job that ran out of memory on a card (re-routing)
  <out>/queue/events/<writer>.jsonl     one line per attempt (wall seconds, site, host, card, rc, cause); one file per
                                        worker process, so no two hosts append to the same file
  <out>/queue/STOP                      workers exit after their current job
TIME: only STORAGE clocks are compared. now() = mtime of a probe file this worker has just written by tmp + rename (a
new file with new content, so the file server stamps it). A claim is STALE when now() - mtime(hb) > stale_s (default
1800 s; hb_s 60 s). An age that is negative (< -60 s) or > 1 day is implausible: the claim is NOT taken over (logged).
launch.py checks before production that every node sees the same storage clock (pre-flight). Host clocks are used for
log text only.
IDENTITY: owner = (site, host, boot id, pid). site = $REPO/G1_SITE.json 'site' ('nas' if absent).
Rules
  * one job at a time per worker; one worker per card;
  * a claim is taken over when it is stale, or when it belongs to this site + host + boot and its pid is gone. The
    takeover is serialised per claim GENERATION (queue/takeover/<job>.<generation>, O_EXCL, outside the claim) and
    re-checked inside, so a worker paused after judging an old generation stale can never move a newer live claim; the
    old claim directory is moved to claims_dead/ (never deleted) and a still-running old job is fenced out. Done /
    attempt / card records are written only while the worker still owns the claim (checked after the child exits and
    after the check; otherwise the attempt is a 'lost' event only);
  * a worker whose own claim has been replaced, or that cannot write its heartbeat for 10 min, kills ITS OWN child
    (exact pid) and records the attempt as lost;
  * a GPU worker skips a card that has compute processes of anyone (nvidia-smi), and jobs whose memory plan + margin
    exceeds its card (card_gib);
  * no new GPU job is claimed once the summed wall time of all GPU attempts reaches max_gpu_h (PLAN.md stop rule).
GPU FAULTS (docs/GPU_FAULT_POLICY.md; PLAN.md section 14):
  * card = (site, node IP, GPU index, card UUID from nvidia-smi); never the hostname. Every attempt, done record and
    event carries the card;
  * causes (exit code + log tail): nonfinite (exit 77), cuda (CUDA error / illegal memory access / Xid / ECC / cuDNN /
    unspecified launch failure), hang (stall watchdog), oom, check_failed, other (any other error: a job problem);
  * a failed GPU job is never retried on a card where it failed (except oom, which re-routes); it is given up after
    non-oom failures on 3 DISTINCT cards;
  * oom: the job's memory plan is raised above this card (mem_override), so it waits for a larger card; on a card of
    max_card_gib or more it counts as a job failure;
  * card quarantine: a card gets a STRIKE for every distinct job that failed on it with cause cuda or hang, or with
    cause nonfinite that was NOT reproduced (the job later completed with finite values on another card; a reproduced
    non-finite value is a genuine divergence, exit 78, and gives no strike). Two strikes since the last release ->
    <cards>/QUARANTINE_<card>.json, the worker exits 6 and is not restarted; every worker refuses a quarantined card.
    A person checks the card and releases it: bq.py release-card --card KEY --reason TEXT;
  * stall watchdog: a roll job (progress 'files') whose log and rollout checkpoints (progress_globs) show no new mtime
    (storage clock) for stall_roll_s (default 2 h; checkpoints are written every 15-20 min), and a select / build job
    (no progress files) running longer than max(stall_train_s (default 48 h), 3 x est_s, 3 x median of the same job
    shape on other cards) is killed (own child, exact pid), cause hang;
  * slow-job warning: a finished job slower than 3 x the median of the same job shape on other cards (warning only).
  <cards>/ = studies/backbone_j2_potts/cards/ of this repository copy (shared by all tasks).
Worker.loop return codes: 0 every job done; 2 jobs left but failed / blocked / not of this worker's kinds; 4 GPU-hour
limit; 6 card quarantined; 7 torch version differs from the plan; 3 (idle_exit, tests) / 5 (no_wait) nothing claimable.
"""
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import HERE as G1, REPO, site

HOST = socket.gethostname()
FORBIDDEN_CARDS = {('nas', 'nodeB'): {'5'}}
MEM_MARGIN_GIB = 1.5
EXIT_NONFINITE, EXIT_DIVERGED = 77, 78
EXIT_QUARANTINED, EXIT_TORCH = 6, 7
GIVE_UP_CARDS = 3
QUARANTINE_STRIKES = 2
AGE_MIN, AGE_MAX = -60., 86400.
CAUSES = [('nonfinite', re.compile(r'NONFINITE|non-finite|\bnan\b', re.I)),
          ('cuda', re.compile(r'CUDA error|illegal memory access|Xid|ECC|cuDNN error|CUBLAS_STATUS|device-side assert|unspecified launch failure', re.I)),
          ('oom', re.compile(r'out of memory|OutOfMemoryError', re.I))]
STRIKE_CAUSES = ('cuda', 'hang')


def boot_id():
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        return 'unknown'


BOOT = boot_id()


def utc():
    return time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())


def _wjson(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_name(f'.{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp')
    tmp.write_text(json.dumps(obj, indent=1)); os.replace(tmp, p)


def _rjson(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def _append(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'a') as f:
        f.write(json.dumps(obj) + '\n')


def touch_new(p, content):
    """Write NON-EMPTY content to a new file and rename it over p: the file server stamps the mtime (storage clock)."""
    _wjson(p, dict(c=content, n=time.time_ns()))


def storage_now(q):
    """Current time on the STORAGE clock: mtime of a probe file just written by this process."""
    p = Path(q) / 'clock' / f'{site()}_{HOST}_{os.getpid()}'
    touch_new(p, 'probe'); return p.stat().st_mtime


def node_ip():
    """Primary IP of this node (the source address of an outgoing route; no packet is sent)."""
    try:
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sk.connect(('198.51.100.254', 9)); ip = sk.getsockname()[0]; sk.close(); return ip
    except OSError:
        try:
            return subprocess.run(['hostname', '-I'], capture_output=True, text=True, timeout=10).stdout.split()[0]
        except (OSError, IndexError, subprocess.TimeoutExpired):
            return 'unknown-ip'


def card_uuid(gpu):
    try:
        r = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else 'unknown-uuid'
    except (OSError, subprocess.TimeoutExpired):
        return 'unknown-uuid'


def safe(k):
    return re.sub(r'[^A-Za-z0-9._-]', '_', k)


def classify(rc, log_tail):
    if rc == EXIT_NONFINITE:
        return 'nonfinite'
    for name, rx in CAUSES:
        if rx.search(log_tail or ''):
            return name
    return 'other'


def release_card(cards_dir, key, reason):
    """Operator release of a quarantined card: release line in its card log (counting restarts), QUARANTINE file archived."""
    cards_dir = Path(cards_dir); qf = cards_dir / f'QUARANTINE_{safe(key)}.json'
    _append(cards_dir / f'cardlog_{safe(key)}.jsonl', dict(released=True, reason=reason, utc_host=utc()))
    if qf.exists():
        os.replace(qf, cards_dir / f'released_{safe(key)}_{uuid.uuid4().hex[:8]}.json')


def write_plan(out, jobs, env=None):
    q = Path(out) / 'queue'; p = q / 'plan.json'
    ids = [j['id'] for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate job ids')
    known = set(ids)
    for j in jobs:
        if not set(j['deps']) <= known:
            raise ValueError(f"{j['id']}: unknown deps {sorted(set(j['deps']) - known)}")
    if p.exists():
        if _rjson(p) != json.loads(json.dumps(jobs)):
            raise RuntimeError(f'{p} exists and differs from the requested plan (one output folder = one plan)')
        return p
    _wjson(p, jobs)
    if env is not None:
        _wjson(q / 'plan_env.json', env)
    return p


def load_plan(out):
    jobs = _rjson(Path(out) / 'queue' / 'plan.json')
    if jobs is None:
        raise RuntimeError(f'no plan in {out}/queue (run the plan step first)')
    return jobs


def events(out):
    q = Path(out) / 'queue'; ev = []
    for p in sorted((q / 'events').glob('*.jsonl')) if (q / 'events').exists() else []:
        for line in p.read_text().splitlines():
            try:
                ev.append(json.loads(line))
            except ValueError:
                pass
    return ev


def gpu_hours(out):
    return sum(float(e.get('seconds', 0.)) for e in events(out) if e.get('gpu') not in (None, 'cpu') and e.get('kind') != 'slow_warning') / 3600


def status(out):
    out = Path(out); q = out / 'queue'; jobs = load_plan(out); st = {}
    for j in jobs:
        s = 'done' if (q / 'done' / f"{j['id']}.json").exists() else 'failed' if (q / 'failed' / f"{j['id']}.json").exists() else \
            'running' if (q / 'claims' / j['id']).exists() else 'pending'
        st[j['id']] = s
    cnt = {s: sum(1 for v in st.values() if v == s) for s in ('done', 'running', 'pending', 'failed')}
    div = [j['id'] for j in jobs if (_rjson(q / 'done' / f"{j['id']}.json") or {}).get('diverged')]
    return dict(n_jobs=len(jobs), counts=cnt, failed=[i for i, s in st.items() if s == 'failed'], diverged=div,
                running={i: _rjson(q / 'claims' / i / 'state.json') for i, s in st.items() if s == 'running'},
                mem_override={p.stem: _rjson(p) for p in sorted((q / 'mem_override').glob('*.json'))} if (q / 'mem_override').exists() else {},
                gpu_h=round(gpu_hours(out), 2), stop=(q / 'STOP').exists(), states=st)


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except (OSError, ValueError, TypeError):
        return False


def card_busy(gpu):
    """True if the card has compute processes (anyone's). Unknown (nvidia-smi fails) counts as busy."""
    try:
        r = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return r.returncode != 0 or bool(r.stdout.strip())


def shape_of(jid):
    return re.sub(r'_s\d+', '', jid)


class Worker:
    def __init__(s, out, gpu='cpu', max_attempts=3, max_gpu_h=None, poll_s=30., idle_exit=False, kinds=None, env=None, log=print,
                 busy_check=True, no_wait=False, card_gib=None, max_card_gib=48., hb_s=60., stale_s=1800., stall_roll_s=7200.,
                 stall_train_s=172800., cards_dir=None, card_override=None, hb_fail_s=600.):
        s.out = Path(out); s.q = s.out / 'queue'; s.gpu = str(gpu); s.max_attempts = int(max_attempts); s.max_gpu_h = max_gpu_h
        s.poll_s = float(poll_s); s.idle_exit = idle_exit; s.kinds = set(kinds) if kinds else None; s.env = dict(env or os.environ)
        s.log = log; s.busy_check = busy_check; s.no_wait = no_wait; s.card_gib = card_gib; s.max_card_gib = float(max_card_gib)
        s.hb_s = float(hb_s); s.stale_s = float(stale_s); s.stall_roll_s = float(stall_roll_s); s.stall_train_s = float(stall_train_s)
        s.hb_fail_s = float(hb_fail_s)
        s.site = site(); s.writer = f'{s.site}_{HOST}_{os.getpid()}_{uuid.uuid4().hex[:6]}'
        if s.gpu != 'cpu' and s.gpu in FORBIDDEN_CARDS.get((s.site, HOST), set()):
            raise RuntimeError(f'card {s.gpu} of {HOST} ({s.site}) is excluded')
        for d in ('claims', 'done', 'failed', 'logs', 'events'):
            (s.q / d).mkdir(parents=True, exist_ok=True)
        s.cards = Path(cards_dir) if cards_dir else G1 / 'cards'; s.cards.mkdir(parents=True, exist_ok=True)
        if s.gpu == 'cpu':
            s.card = dict(site=s.site, ip=None, gpu='cpu', uuid=None, key=f'cpu:{s.site}:{HOST}:{BOOT}')
        else:   # tests pass card_override = dict(ip=..., uuid=...) to simulate distinct cards on one machine
            o = card_override or {}; ip = o.get('ip') or node_ip(); u = o.get('uuid') or card_uuid(s.gpu)
            s.card = dict(site=s.site, ip=ip, gpu=s.gpu, uuid=u, key=f'{s.site}:{ip}:gpu{s.gpu}:{u}')
        s.qfile = s.cards / f'QUARANTINE_{safe(s.card["key"])}.json'

    # ---------------------------------------------------------------- state
    def is_done(s, jid):
        return (s.q / 'done' / f'{jid}.json').exists()

    def is_failed(s, jid):
        return (s.q / 'failed' / f'{jid}.json').exists()

    def attempts(s, jid):
        return _rjson(s.q / 'attempts' / f'{jid}.json', []) or []

    def torch_ok(s):
        want = (_rjson(s.q / 'plan_env.json') or {}).get('torch')
        if not want:
            return True
        import torch
        return torch.__version__ == want

    # ---------------------------------------------------------------- GPU fault policy
    def quarantined(s):
        return s.gpu != 'cpu' and s.qfile.exists()

    def failed_cards(s, jid):
        return {a.get('card') for a in s.attempts(jid) if a.get('gpu') not in (None, 'cpu') and a.get('cause') != 'oom'}

    def mem_of(s, job):
        o = _rjson(s.q / 'mem_override' / f"{job['id']}.json")
        return max(float(job.get('mem_GiB') or 0), float((o or {}).get('mem_GiB') or 0)) or None

    def strikes(s):
        """Distinct jobs that struck this card since its last release (rules in the module docstring)."""
        lg = s.cards / f'cardlog_{safe(s.card["key"])}.jsonl'
        if not lg.exists():
            return set()
        ents = [json.loads(x) for x in lg.read_text().splitlines() if x.strip()]
        last = max([i for i, e in enumerate(ents) if e.get('released')], default=-1); st = set()
        for e in ents[last + 1:]:
            if e.get('released'):
                continue
            key = (e.get('out'), e.get('job'))
            if e.get('cause') in STRIKE_CAUSES:
                st.add(key)
            elif e.get('cause') == 'nonfinite':   # counts only if the job later completed with finite values elsewhere
                d = _rjson(REPO / str(e.get('out')) / 'queue' / 'done' / f"{e.get('job')}.json")
                if d is not None and not d.get('diverged'):
                    st.add(key)
        return st

    def check_quarantine(s):
        if s.gpu == 'cpu' or s.qfile.exists():
            return
        st = s.strikes()
        if len(st) >= QUARANTINE_STRIKES:
            _wjson(s.qfile, dict(card=s.card, strike_jobs=sorted(map(list, st)), utc_host=utc(),
                                 note='worker stopped; a person checks the card and releases it (bq.py release-card; GPU_FAULT_POLICY.md 2)'))
            s.log(f'{utc()} card {s.card["key"]} QUARANTINED after strikes from {len(st)} distinct jobs')

    def card_failure(s, job, cause, rc):
        _append(s.cards / f'cardlog_{safe(s.card["key"])}.jsonl', dict(card=s.card, job=job['id'], out=os.path.relpath(s.out, REPO), cause=cause, rc=rc,
                                                                        utc_host=utc()))

    def median_other(s, job):
        prev = [e['seconds'] for e in events(s.out) if e.get('rc') in (0, EXIT_DIVERGED) and e.get('check') and e.get('card') != s.card['key']
                and shape_of(e.get('job', '')) == shape_of(job['id'])]
        return statistics.median(prev) if prev else None

    def slow_check(s, job, dt):
        med = s.median_other(job)
        if med is not None and dt > 3 * med:
            _append(s.q / 'events' / f'{s.writer}.jsonl', dict(job=job['id'], kind='slow_warning', card=s.card['key'], seconds=dt, median_other_cards=med,
                                                               utc_host=utc()))
            s.log(f'{utc()} WARNING {job["id"]}: {dt:.0f} s > 3 x median {med:.0f} s of the same job shape on other cards')

    def stall_limit(s, job):
        if job.get('progress') == 'files':
            return s.stall_roll_s                                # no progress (checkpoint / log) for this long
        est = float(job.get('est_s') or 0); med = s.median_other(job) or 0
        return max(s.stall_train_s, 3 * est, 3 * med)

    def progress_mtime(s, job, lg):
        ms = [lg.stat().st_mtime] if lg.exists() else []
        for pat in job.get('progress_globs') or []:
            for f in REPO.glob(pat):
                try:
                    ms.append(f.stat().st_mtime)
                except OSError:
                    pass
        return max(ms) if ms else None

    # ---------------------------------------------------------------- claims
    def _env(s, job, state, token):
        e = dict(s.env); e['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        if job['gpu'] and s.gpu != 'cpu':
            e['CUDA_VISIBLE_DEVICES'] = s.gpu; e.pop('H2H_DEVICE', None)
        else:
            e['CUDA_VISIBLE_DEVICES'] = ''; e['H2H_DEVICE'] = 'cpu'
        e.update(MLB_CLAIM_STATE=str(state), MLB_CLAIM_TOKEN=token, BJP_CLAIM_STATE=str(state), BJP_CLAIM_TOKEN=token, BJP_CARD=s.card['key'])
        return e

    @staticmethod
    def cmd(argv):
        return [sys.executable if a == '{PY}' else a for a in argv]

    def check(s, job):
        e = dict(s.env); e['CUDA_VISIBLE_DEVICES'] = ''; e['H2H_DEVICE'] = 'cpu'
        for k in ('MLB_CLAIM_STATE', 'MLB_CLAIM_TOKEN', 'BJP_CLAIM_STATE', 'BJP_CLAIM_TOKEN', 'BJP_CARD'):
            e.pop(k, None)
        return subprocess.run(s.cmd(job['check']), env=e, cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

    @staticmethod
    def generation(c):
        """Identity of one claim GENERATION: its token, or (no owner record yet) the directory inode + mtime."""
        st = _rjson(c / 'state.json')
        if st and st.get('token'):
            return 't-' + str(st['token'])
        try:
            x = c.stat(); return f'd-{x.st_ino}-{x.st_mtime_ns}'
        except OSError:
            return None

    def stale(s, c):
        """(why, generation) if the existing claim directory c may be taken over, else (None, generation)."""
        gen = s.generation(c); st = _rjson(c / 'state.json'); hb = c / 'hb'
        try:
            ref = hb.stat().st_mtime if hb.exists() else (c / 'state.json').stat().st_mtime if st else c.stat().st_mtime
        except OSError:
            return None, gen                                     # vanished meanwhile: the next pass sees the new state
        age = storage_now(s.q) - ref
        if age < AGE_MIN or age > AGE_MAX:
            s.log(f'{utc()} claim {c.name}: implausible heartbeat age {age:.0f} s (storage clock): not taken over')
            return None, gen
        if age > s.stale_s:
            return f'stale: no heartbeat for {age:.0f} s (storage clock)', gen
        if st and (st.get('site'), st.get('host'), st.get('boot')) == (s.site, HOST, BOOT) and not _pid_alive(st.get('pid')):
            return f'owner pid {st.get("pid")} of this host is gone', gen
        return None, gen

    def claim(s, jid):
        """Token of a new claim, or None.
        TAKEOVER (Audit r2-A G1-B01): serialised per claim GENERATION by an exclusive marker OUTSIDE the claim directory,
        queue/takeover/<job>.<generation> (O_EXCL). Only the worker that creates the marker for generation g may take that
        generation over; inside that serialised section the claim is re-read and must still be generation g and still be
        stale. A worker that judged g stale and was paused while another worker took g over (new generation g') finds
        the marker of g taken and gives up; it can never move g'. After the old directory is renamed away, the new
        claim is an ordinary mkdir (a third worker may win that mkdir; then this worker simply has no claim)."""
        c = s.q / 'claims' / jid
        try:
            c.mkdir()
        except FileExistsError:
            why, gen = s.stale(c)
            if not why or gen is None:
                return None
            mk = s.q / 'takeover' / f'{jid}.{safe(gen)}'; mk.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(str(mk), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                os.write(fd, json.dumps(dict(by=s.writer, reason=why, generation=gen, utc_host=utc())).encode()); os.close(fd)
            except OSError:
                return None                                      # another worker owns the takeover of this generation
            why2, gen2 = s.stale(c)                              # re-check inside the serialised section
            if gen2 != gen or not why2:
                s.log(f'{utc()} claim {jid}: changed or no longer stale during takeover: left alone'); return None
            dead = s.q / 'claims_dead' / f'{jid}.{uuid.uuid4().hex[:12]}'; dead.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(c, dead)
            except OSError:
                return None
            _wjson(dead / 'TAKEOVER.json', dict(by=s.writer, reason=why, generation=gen, utc_host=utc()))
            try:
                c.mkdir()
            except FileExistsError:
                return None
            s.log(f'{utc()} took over claim {jid}: {why}')
        token = uuid.uuid4().hex
        _wjson(c / 'state.json', dict(token=token, state='running', site=s.site, host=HOST, boot=BOOT, pid=os.getpid(), gpu=s.gpu, card=s.card['key'],
                                      writer=s.writer, utc_host=utc()))
        touch_new(c / 'hb', token)
        return token

    def owns(s, jid, token):
        return (_rjson(s.q / 'claims' / jid / 'state.json') or {}).get('token') == token

    def release(s, jid, token):
        c = s.q / 'claims' / jid
        if not s.owns(jid, token):
            return
        try:
            for f in c.iterdir():
                f.unlink()
            c.rmdir()
        except OSError as e:
            s.log(f'{utc()} release of claim {jid} failed: {e} (a later takeover handles it)')

    # ---------------------------------------------------------------- run
    def run_job(s, job, token):
        """Run one claimed job with heartbeats and the stall watchdog. Returns True if done, False if failed, None if the
        claim was lost (attempt recorded as lost, nothing else)."""
        jid = job['id']; lg = s.q / 'logs' / f'{jid}.log'; t0 = time.time(); state = s.q / 'claims' / jid / 'state.json'; lost = None; hang = None
        limit = s.stall_limit(job); hb_ok = time.time()
        with open(lg, 'a') as f:
            f.write(f'\n===== {utc()} attempt {len(s.attempts(jid)) + 1} on {s.site}:{HOST} card {s.card["key"]}: {" ".join(job["argv"])}\n'); f.flush()
            p = subprocess.Popen(s.cmd(job['argv']), env=s._env(job, state, token), cwd=str(REPO), stdout=f, stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        rc = p.wait(timeout=s.hb_s); break
                    except subprocess.TimeoutExpired:
                        pass
                    try:
                        if not s.owns(jid, token):
                            lost = 'claim taken over'
                        else:
                            touch_new(s.q / 'claims' / jid / 'hb', token); hb_ok = time.time()
                            if job.get('progress') == 'files':
                                pm = s.progress_mtime(job, lg)
                                if pm is not None and storage_now(s.q) - pm > limit:
                                    hang = f'no progress for more than {limit:.0f} s'
                            elif time.time() - t0 > limit:
                                hang = f'running for more than {limit:.0f} s'
                    except OSError as e:
                        if time.time() - hb_ok > s.hb_fail_s:
                            lost = f'heartbeat could not be written for {s.hb_fail_s:.0f} s ({e})'
                    if lost or hang:
                        p.kill(); p.wait(); rc = None; break
            finally:
                if p.poll() is None:   # worker leaving abnormally: never leave our own child running unowned
                    p.kill(); p.wait()
        if not lost and not hang and not s.owns(jid, token):   # Audit r2-A G1-B01: the claim was replaced while the child ran
            lost = 'claim replaced before the attempt could be recorded'
        dt = time.time() - t0; gpu_job = job['gpu'] and s.gpu != 'cpu'
        base = dict(job=jid, kind=job['kind'], site=s.site, host=HOST, gpu=s.gpu if gpu_job else 'cpu', card=s.card['key'], uuid=s.card['uuid'] if gpu_job else None,
                    seconds=dt, utc_host=utc())
        if lost:
            _append(s.q / 'events' / f'{s.writer}.jsonl', dict(base, rc=None, check=False, cause='lost', note=lost))
            s.log(f'{utc()} {jid}: {lost}; own child killed, attempt recorded as lost'); return None
        ok = rc in (0, EXIT_DIVERGED) and not hang and s.check(job); cause = None
        if not s.owns(jid, token):                               # ownership lost during the check: no done / attempt / card record
            _append(s.q / 'events' / f'{s.writer}.jsonl', dict(base, rc=rc, check=ok, cause='lost', note='claim replaced during the check'))
            s.log(f'{utc()} {jid}: claim replaced during the check: attempt recorded as lost'); return None
        if not ok:
            try:
                tail = lg.read_text(errors='replace')[-6000:]
            except OSError:
                tail = ''
            cause = 'hang' if hang else (classify(rc, tail) if rc not in (0, EXIT_DIVERGED) else 'check_failed')
        _append(s.q / 'events' / f'{s.writer}.jsonl', dict(base, rc=rc, check=ok, cause=cause, note=hang))
        if ok:
            _wjson(s.q / 'done' / f'{jid}.json', dict(utc_host=utc(), site=s.site, host=HOST, gpu=s.gpu, card=s.card if gpu_job else None, seconds=dt,
                                                     diverged=rc == EXIT_DIVERGED))
            if gpu_job:
                s.slow_check(job, dt)
        else:
            a = s.attempts(jid) + [dict(base, rc=rc, cause=cause, note=hang)]
            _wjson(s.q / 'attempts' / f'{jid}.json', a)
            if gpu_job and cause == 'oom':
                big = s.card_gib is not None and float(s.card_gib) >= s.max_card_gib
                if not big:
                    _wjson(s.q / 'mem_override' / f'{jid}.json', dict(mem_GiB=float(s.card_gib or 0) + 0.5, after_oom_on=s.card['key'], utc_host=utc(),
                                                                       note='re-routed to a larger card (PLAN.md 14)'))
                    s.log(f'{utc()} {jid}: out of memory on a {s.card_gib} GiB card: memory plan raised, left for a larger card')
                else:
                    _wjson(s.q / 'failed' / f'{jid}.json', dict(utc_host=utc(), attempts=a, log=str(lg), rule=f'out of memory on a {s.card_gib} GiB card (largest)'))
            ncards = len({x['card'] for x in a if x.get('gpu') not in (None, 'cpu') and x.get('cause') != 'oom'})
            if (gpu_job and ncards >= GIVE_UP_CARDS) or (not gpu_job and len(a) >= s.max_attempts):
                _wjson(s.q / 'failed' / f'{jid}.json', dict(utc_host=utc(), attempts=a, log=str(lg),
                                                           rule=f'failed on {ncards} distinct cards' if gpu_job else f'{len(a)} attempts'))
            if gpu_job and cause in STRIKE_CAUSES + ('nonfinite',):
                s.card_failure(job, cause, rc)
        if gpu_job:
            s.check_quarantine()                                 # also re-evaluates earlier non-finite entries now resolved
        s.log(f'{utc()} {jid} rc {rc} check {ok} cause {cause} {dt:.0f}s card {s.card["key"]}')
        return ok

    def fits(s, job):
        m = s.mem_of(job)
        return not (job['gpu'] and s.gpu != 'cpu' and s.card_gib and m and m + MEM_MARGIN_GIB > float(s.card_gib))

    def loop(s):
        jobs = load_plan(s.out)
        if not s.torch_ok():
            s.log(f'{utc()} torch version differs from the plan (queue/plan_env.json): worker refuses'); return EXIT_TORCH
        while True:
            s.check_quarantine()
            if s.quarantined():
                s.log(f'{utc()} card {s.card["key"]} is quarantined ({s.qfile.name}): worker stops'); return EXIT_QUARANTINED
            if (s.q / 'STOP').exists():
                s.log('STOP file: exiting'); return 0
            ran = False; waiting = False; blocked = set()
            for job in jobs:                                     # plan order is topological (deps listed first)
                if s.is_failed(job['id']) or any(d in blocked for d in job['deps']):
                    blocked.add(job['id'])
            for job in jobs:
                jid = job['id']
                if s.is_done(jid) or jid in blocked or (s.kinds and job['kind'] not in s.kinds):
                    continue
                if job['gpu'] and s.gpu == 'cpu' and s.env.get('BJP_ALLOW_CPU') != '1':
                    waiting = True; continue                     # a GPU job is never run by a CPU worker (tests set BJP_ALLOW_CPU)
                if not s.fits(job):
                    waiting = True; continue                     # left for a worker on a larger card
                if job['gpu'] and s.gpu != 'cpu' and s.card['key'] in s.failed_cards(jid):
                    waiting = True; continue                     # failed on this card before: left for another card
                if any(not s.is_done(d) for d in job['deps']):
                    waiting = True; continue
                if job['gpu'] and s.gpu != 'cpu':
                    if s.max_gpu_h is not None and gpu_hours(s.out) >= s.max_gpu_h:
                        s.log(f'{utc()} GPU-hour limit {s.max_gpu_h} reached: no new GPU job is claimed (PLAN.md stop rule)'); return 4
                    if s.busy_check and card_busy(s.gpu):
                        s.log(f'{utc()} GPU {s.gpu} has compute processes: not used now'); waiting = True
                        if not s.no_wait:
                            time.sleep(600)
                        break
                token = s.claim(jid)
                if token is None:
                    waiting = True; continue
                try:
                    if s.is_done(jid):
                        continue
                    if s.check(job) and s.owns(jid, token):      # outputs already complete (e.g. queue folder recreated); only while still the owner
                        _wjson(s.q / 'done' / f'{jid}.json', dict(utc_host=utc(), site=s.site, host=HOST, note='already complete')); ran = True; continue
                    s.run_job(job, token); ran = True
                finally:
                    s.release(jid, token)
                break                                            # re-read the state from the top after every job
            if ran:
                continue
            if not waiting:
                st = status(s.out)
                return 0 if st['counts']['done'] == st['n_jobs'] else 2
            if s.idle_exit:
                return 3                                         # tests: a pass that ran nothing ends the worker
            if s.no_wait:
                return 5                                         # launcher loop: nothing claimable now, try the next task
            time.sleep(s.poll_s)
