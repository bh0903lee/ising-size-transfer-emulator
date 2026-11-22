"""Resumable job runner for the factorial.

  python run.py CONFIG list                                  # status of every job
  python run.py CONFIG run [--only P,..] [--exclude S,..] [--max-jobs N] [--no-wait] [--retry-failed] [--max-attempts K]
                           [--root DIR] [--exact] [--no-claim]
  python run.py CONFIG info                                  # information-contract / budget table per arm (read-only)
  python run.py CONFIG clean-staging                         # remove .staging.<token>/ dirs of tokens without a live lock
`list`, `info` and `clean-staging` are read-only with respect to MANIFEST / store directories. Rollout checkpoints of a
running eval live in the owner's staging path, so a killed worker's partial rollout is not resumed by another worker
(its staging dir is removed by `clean-staging`); resumability within one worker's token is kept.
The store root is <config dir>/<cfg['out']> unless --root is given. --exact matches --only names exactly (default: prefix).
--no-claim runs without lock files (one sequential process per store only).

Job graph (outputs under <out>/<job>/, completion marker <out>/done/<job>.json written last, atomically):
  data                               pilot NLL pool (L16, train + held-out val)
  ref_train_L{8,16}                  r1 training reference pool (stats + stored frames for the matched NLL arms)
  ref_val_L24                        validation reference pool (L24, own generator role)
  truth_L{L}                         same-size microscopic truth (extended; equality with the pilot file checked if present)
  pre_{struct}_s{seed}               NLL phase on the pilot pool (shared by all arms)
  fine_{struct}_{arm}_s{seed}        fine phase of one arm
  val_{struct}_{arm}_s{seed}         L24 validation statistic (never opens L >= 32 data)
  select                             selection manifest (analysis.select) from ALL stage-A val jobs; every eval depends on it
  eval_{struct}_{arm}_s{seed}_L{L}   stage A: every model at eval.sizes; stage B: prespecified models at stageB.sizes
  evalsel_s{seed}_L{L}               stage B for the selected cell (pointer if that model is already in stage B)

Validity of a completed job: the marker must parse, its `spec_hash` must equal the hash of (job spec, run code hash,
parents' output hashes), and every listed output must exist with the recorded size and, if its mtime changed, the recorded
sha256. Anything else (empty / corrupt marker, changed config section, re-run parent, missing file) is NOT done and the job
is re-run; children are invalidated through the parent hashes. The run manifest <out>/MANIFEST.json fixes the config hash
and code hash at creation; a different config or code is refused (exit 4) unless --accept-config-change /
--accept-code-change is given (then the per-job hashes decide).

States: done | running (live lock) | stale (dead lock, reclaimed atomically) | failed (attempts recorded) | blocked (a parent
failed permanently or is blocked) | pending (parents not done) | runnable.
Exit codes: 0 all requested jobs done (prints ALL_DONE) | 2 incomplete: failures or blocked jobs and nothing else to do
(prints INCOMPLETE) | 3 --no-wait and other workers still hold jobs (prints NOTHING_RUNNABLE) | 4 manifest mismatch |
5 --max-jobs reached with work left (prints MAX_JOBS_REACHED) | 1 crash.
Dependencies: 'deps' enter the hash through the parents' CONTENT hash (timing / host fields excluded, torch files by tensor
content), 'key_deps' through a decision hash (evalsel uses only the chosen cell of select), 'after' are ordering-only
(stage-A evals wait for select but do not depend on its content), 'soft' deps (select over all vals) may be failed/blocked:
select is then RUNNABLE but REFUSES (fails) unless --accept-failed-vals is given, in which case it records the failed vals
as excluded cells. Operational rule: retry failed vals (--retry-failed) until none is left or their failure is understood;
only then run select, with the flag if cells are deliberately dropped.
Locks: O_EXCL file with host, pid, process start time, random token; a heartbeat thread refreshes its mtime. Stale = same host
and (pid gone or start time differs: pid reuse), or another host and heartbeat older than --stale-s. Stale reclaim is
serialised through an intent sequencer and removes only the record that was observed as stale; the heartbeat stops and
marks ownership lost if the lock's token is not its own; a job whose ownership was lost is not marked done by the loser.
Test hook (CLI regression tests only): env FACTORIAL_TEST_HOOK='sleep:<prefix>:<sec>' | 'fail:<prefix>' |
'failonce:<prefix>' and FACTORIAL_TEST_COUNT=<file> (appends the job name at start).
"""
import os, sys, json, time, traceback, argparse, itertools, hashlib, threading, secrets, glob, shutil, tempfile
import numpy as np
import torch

import isingemu
isingemu.use('structure_objective_factorial')
HERE = os.path.dirname(os.path.abspath(__file__))
import fcore, train, evaluate, analysis  # noqa: E402
from fmodel import build, struct_name  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() and os.environ.get('ISEMU_DEVICE', 'cuda') != 'cpu' else 'cpu'
EXIT_OK, EXIT_CRASH, EXIT_INCOMPLETE, EXIT_BUSY, EXIT_MANIFEST, EXIT_MAXJOBS = 0, 1, 2, 3, 4, 5
GUARD_S = 120           # age limit kept for foreign-host intents; same-host liveness is pid + start time


# ------------------------------------------------------------------ hashing
def canon(x):
    return json.dumps(x, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


def h(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()


def code_hash():
    files = sorted(glob.glob(os.path.join(HERE, '*.py'))) + [fcore.P2_PY]
    d = {os.path.relpath(f, HERE): evaluate.sha256(f) for f in files}
    return h(d), d


# ------------------------------------------------------------------ config
def structures(cfg):
    s = cfg['structures']
    base = dict(hidden=s.get('hidden', 64), rf_mode=s.get('rf_mode', 'depth'), depth=s.get('depth', 4))
    out = [dict(base, rf=rf, ar=ar, hist=hh, _grid=True) for rf, ar, hh in itertools.product(s['rf'], s['ar'], s['hist'])]
    for e in cfg.get('extra_structures', []):
        e = dict(e)
        a = e.pop('arms', None)
        out.append(dict(base, **e, _grid=False, **({'_arms': a} if a else {})))
    return out


def spec_of(sp):
    return {k: v for k, v in sp.items() if not k.startswith('_')}


def sname(sp):
    return struct_name(sp['hist'], sp['rf'], sp['ar'], sp.get('rf_mode', 'depth'), sp.get('hidden', 64), sp.get('depth', 4))


def vrole(cfg):
    """validation reference role: 'val' (main selection) or 'valrho' (rho pilot, separate pool)"""
    return cfg['val'].get('ref_role', 'val')


def arms(cfg):
    return cfg['arms']


def validate_config(cfg):
    """Pre-run sanity checks (boundary conditions). Raises ValueError with all problems."""
    p = []
    tc, rc, ec = cfg['train'], cfg['train']['r1'], cfg['eval']
    for sp in structures(cfg):
        if sp['hist'] > tc['order_min']:
            p.append(f'{sname(sp)}: hist > order_min')
        if sp['ar'] not in (1, 2, 4, 16):
            p.append(f'{sname(sp)}: ar')
    sizes = list(rc['sizes']) + list(cfg['val']['sizes']) + list(ec['sizes']) + list(cfg.get('stageB', {}).get('sizes', []))
    for L in sizes:
        if L <= 0 or L % 2:
            p.append(f'L={L} must be positive and even')
        for sp in structures(cfg):
            if sp['ar'] == 16 and (L // 2) % 4:
                p.append(f'L={L}: ar=16 needs coarse side % 4 == 0')
            if sp['ar'] in (2, 4) and (L // 2) % 2:
                p.append(f'L={L}: ar={sp["ar"]} needs even coarse side')
    for L in rc['sizes']:
        if L > fcore.L_TRAIN_MAX:
            p.append(f'r1 training size {L} > {fcore.L_TRAIN_MAX}')
        if str(L) not in rc['K'] or int(rc['K'][str(L)]) < max(rc['lags']):
            p.append(f'K[{L}] < max lag')
    for L in cfg['val']['sizes']:
        if L not in fcore.L_VAL:
            p.append(f'validation size {L} not in {fcore.L_VAL}')
    if int(rc['chains']) < 24:
        p.append('r1.chains < 24')
    if int(rc['W']) <= 0:
        p.append('W <= 0')
    for role in ('train', vrole(cfg)):
        r = cfg['ref'][role]
        for L, n in r['nrec'].items():
            if int(n) <= max(rc['lags']):
                p.append(f'ref {role} L{L}: nrec <= max lag')
    for k, v in rc['stat_scales'].items():
        if float(v) <= 0:
            p.append(f'scale {k} <= 0')
    for L in ec['sizes'] + cfg.get('stageB', {}).get('sizes', []):
        if len(ec['Ts']) % int(ec['chunks'][str(L)]):
            p.append(f'eval chunks[{L}] must divide nT')
    for name, a in arms(cfg).items():
        if a['pool'] not in ('l16', 'matched'):
            p.append(f'arm {name}: pool')
        if a.get('r1') and a.get('balance', rc.get('balance', 'calibrated')) not in ('calibrated', 'per_step', 'none'):
            p.append(f'arm {name}: balance')
    if p:
        raise ValueError('config problems:\n  ' + '\n  '.join(p))


def eval_subcfg(ec, L):
    return dict(Ts=ec['Ts'], chains=ec['chains'], burn=ec['burn'][str(L)], nrec=ec['nrec'][str(L)], lags=ec.get('lags'),
                extended=ec.get('extended', True), nblocks=ec.get('nblocks', 8), chunks=ec['chunks'][str(L)], nboot=ec.get('nboot'))


def jobs(cfg):
    """name -> dict(kind, deps, spec (hashed), ...)"""
    J = {}
    rc = cfg['train']['r1']
    J['data'] = dict(kind='data', deps=[], spec=dict(data=cfg['data']))
    for L in rc['sizes']:
        J[f'ref_train_L{L}'] = dict(kind='ref', role='train', L=L, deps=[],
                                    spec=dict(ref=cfg['ref']['train'], L=L, lags=rc['lags'], temps=rc['temps']))
    vr = vrole(cfg)
    for L in cfg['val']['sizes']:
        J[f'ref_{vr}_L{L}'] = dict(kind='ref', role=vr, L=L, deps=[],
                                   spec=dict(ref=cfg['ref'][vr], L=L, lags=rc['lags'], temps=rc['temps']))
    ec = cfg['eval']
    allL = sorted(set(ec['sizes']) | set(cfg.get('stageB', {}).get('sizes', [])))
    for L in allL:
        J[f'truth_L{L}'] = dict(kind='truth', L=L, deps=[], spec=dict(eval=eval_subcfg(ec, L), extended_truth=ec.get('extended_truth', True)))
    refdeps = [f'ref_train_L{L}' for L in rc['sizes']]
    valdeps = [f'ref_{vr}_L{L}' for L in cfg['val']['sizes']]
    vals = []
    B = cfg.get('stageB', {})
    sb = cfg['structures']
    base = dict(hidden=sb.get('hidden', 64), rf_mode=sb.get('rf_mode', 'depth'), depth=sb.get('depth', 4))
    Bset = {(sname(dict(base, **s)), a) for s in B.get('structures', []) for a in B.get('arms', [])}
    for sp in structures(cfg):
        sn = sname(sp)
        for seed in cfg['seeds']:
            pre = f'pre_{sn}_s{seed}'
            J[pre] = dict(kind='pre', sp=sp, seed=seed, deps=['data'], spec=dict(sp=spec_of(sp), seed=seed, train={k: v for k, v in cfg['train'].items() if k != 'r1' and 'fine' not in k}))
            for an, arm in arms(cfg).items():
                if sp.get('_arms') is not None and an not in sp['_arms']:
                    continue
                fine = f'fine_{sn}_{an}_s{seed}'
                deps = [pre, 'data'] + (refdeps if (arm.get('r1') or arm['pool'] == 'matched') else [])
                J[fine] = dict(kind='fine', sp=sp, seed=seed, arm=an, deps=deps, spec=dict(sp=spec_of(sp), seed=seed, arm=arm, train=cfg['train']))
                v = f'val_{sn}_{an}_s{seed}'
                J[v] = dict(kind='val', sp=sp, seed=seed, arm=an, deps=[fine] + valdeps, spec=dict(val=cfg['val'], r1=rc))
                if sp['_grid']:
                    vals.append(v)          # the selector sees the main grid only (control structures are not candidates)
                for L in ec['sizes']:
                    J[f'eval_{sn}_{an}_s{seed}_L{L}'] = dict(kind='eval', sp=sp, seed=seed, arm=an, L=L, deps=[fine, f'truth_L{L}'],
                                                             after=['select'], spec=dict(eval=eval_subcfg(ec, L)))
                if (sn, an) in Bset:
                    for L in B.get('sizes', []):
                        J[f'eval_{sn}_{an}_s{seed}_L{L}'] = dict(kind='eval', sp=sp, seed=seed, arm=an, L=L, stage='B',
                                                                 deps=[fine, f'truth_L{L}'], after=['select'], spec=dict(eval=eval_subcfg(ec, L)))
    # select runs when every val is done OR permanently failed / blocked; failed cells are excluded explicitly
    J['select'] = dict(kind='select', deps=[], soft=list(vals), spec=dict(select=cfg['select']))
    for seed in cfg['seeds']:
        for L in B.get('sizes', []) if B.get('selected', True) else []:
            J[f'evalsel_s{seed}_L{L}'] = dict(kind='evalsel', seed=seed, L=L, deps=['select', f'truth_L{L}'], key_deps=['select'],
                                             spec=dict(eval=eval_subcfg(ec, L)))
    return J


# ------------------------------------------------------------------ bookkeeping
def _proc_start(pid):
    try:
        with open(f'/proc/{pid}/stat') as fh:
            return fh.read().rsplit(')', 1)[1].split()[19]
    except Exception:
        return None


class Store:
    def __init__(s, root, stale_s=1800, create=True, claiming=True):
        s.root, s.stale_s, s.claiming = root, stale_s, claiming
        if create:
            for d in ('done', 'locks', 'failed'):
                os.makedirs(os.path.join(root, d), exist_ok=True)
        s.host = 'node'                  # single-host liveness (pid + process start time)
        s.token = secrets.token_hex(8)
        s._hb = {}
        s._seen = {}
        s._lost = set()

    def jdir(s, name):
        d = os.path.join(s.root, name)
        os.makedirs(d, exist_ok=True)
        return d

    def marker(s, name):
        p = os.path.join(s.root, 'done', name + '.json')
        try:
            with open(p) as fh:
                m = json.load(fh)
            return m if isinstance(m, dict) else None
        except Exception:
            return None

    def valid(s, name, expected_hash):
        m = s.marker(name)
        if m is None or m.get('spec_hash') != expected_hash:
            return False
        for rel, meta in m.get('outputs', {}).items():
            p = os.path.join(s.root, rel)
            if not os.path.exists(p) or os.path.getsize(p) != meta['size']:
                return False
            if abs(os.path.getmtime(p) - meta.get('mtime', -1)) > 1e-3 and evaluate.sha256(p) != meta['sha256']:
                return False          # touched since completion and content differs (replaced checkpoint etc.)
        return True

    def mark_done(s, name, info):
        p = os.path.join(s.root, 'done', name + '.json')
        with open(p + '.tmp', 'w') as fh:
            json.dump(info, fh, indent=1, default=float)
        os.replace(p + '.tmp', p)

    # failures
    def fail_info(s, name):
        try:
            return json.load(open(os.path.join(s.root, 'failed', name + '.json')))
        except Exception:
            return None

    def record_failure(s, name, tb, spec_hash):
        fi = s.fail_info(name) or dict(attempts=0)
        if fi.get('spec_hash') != spec_hash:
            fi = dict(attempts=0)
        fi.update(attempts=fi['attempts'] + 1, last_traceback=tb, spec_hash=spec_hash, t=time.time())
        p = os.path.join(s.root, 'failed', name + '.json')
        with open(p + '.tmp', 'w') as fh:
            json.dump(fi, fh, indent=1)
        os.replace(p + '.tmp', p)

    def clear_failure(s, name):
        try:
            os.remove(os.path.join(s.root, 'failed', name + '.json'))
        except FileNotFoundError:
            pass

    # locks
    def _lp(s, name):
        return os.path.join(s.root, 'locks', name + '.lock')

    def _read_lock(s, name):
        """(record or None, age seconds or None). record None with age -> unreadable (half-written) file."""
        p = s._lp(name)
        try:
            age = time.time() - os.path.getmtime(p)
        except FileNotFoundError:
            return None, None
        try:
            return json.load(open(p)), age
        except Exception:
            return None, age

    def _state_of(s, info, age):
        if age is None:
            return 'free'
        if info is None:
            return 'stale' if age > 60 else 'live'       # half-written lock: give its writer a minute
        if info.get('host') == s.host:
            st = _proc_start(info.get('pid', -1))
            return 'live' if (st is not None and st == info.get('pstart')) else 'stale'
        return 'stale' if age > s.stale_s else 'live'

    def lock_state(s, name):
        """'free' | 'live' | 'stale'. The record that was judged is stashed in s._seen[name] (a reclaim may only
        remove the record that was actually observed as stale, never a newer one)."""
        if not s.claiming:
            s._seen[name] = None
            return 'free'
        info, age = s._read_lock(name)
        s._seen[name] = info if age is not None else None
        return s._state_of(info, age)

    # ------------------------------------------------------------------ ownership protocol
    # INVARIANT: a worker only ever removes or renames (i) a file it created itself under a UNIQUE name that contains its own
    # token, or (ii) a file it has just acquired atomically (O_EXCL create of that exact name). It never removes, renames or
    # refreshes a shared name after a separate check (no check -> act on a shared path). Mutual exclusion of the stale-lock
    # reclaim uses an INTENT SEQUENCER instead of a removable guard: every candidate creates its own unique intent file
    # `<lock>.intent.<time_ns>.<pid>.<token>` (O_EXCL), lists the intents of this lock and proceeds only if its own intent is
    # the smallest LIVE one (same host: pid + process start time alive; other hosts: age < stale_s). Dead / expired intents are
    # IGNORED, never removed by others (their creator removes them if it ever returns). A loser removes only its own intent.
    # The job lock itself is moved away by rename to a unique name owned by the renamer and the moved file is then re-read:
    # only if it is exactly the stale record observed before entering the sequencer did the reclaim succeed. Fresh locks are
    # only ever created by O_EXCL, so two workers can never both own a lock. Requires O_EXCL create and rename to be atomic
    # on the store's filesystem (local fs, NFSv4; checked by TestOwnershipProtocol in
    # tests/structure_objective_factorial/test_runner.py).
    # Cross-host use is tolerated but not relied upon (liveness of foreign intents is age-based only).
    def _intent_name(s, name):
        return s._lp(name) + f'.intent.{time.time_ns():020d}.{os.getpid()}.{s.token}'

    def _intents(s, name):
        """[(sortkey, path, pid, token)] of all intent files of this lock, sorted by creation time then pid, token."""
        base = os.path.basename(s._lp(name)) + '.intent.'
        d = os.path.dirname(s._lp(name))
        out = []
        for f in (os.listdir(d) if os.path.isdir(d) else []):
            if f.startswith(base):
                parts = f[len(base):].split('.')
                if len(parts) == 3 and parts[1].isdigit():
                    out.append((f, os.path.join(d, f), int(parts[1]), parts[2]))
        return sorted(out)

    def _intent_live(s, path, pid, token):
        if token == s.token:
            return True
        try:
            info = json.load(open(path))
            host, pstart = info.get('host'), info.get('pstart')
        except Exception:                                   # not yet written: give the creator a few seconds
            try:
                return time.time() - os.path.getmtime(path) < 5
            except FileNotFoundError:
                return False
        if host == s.host:
            st = _proc_start(pid)
            return st is not None and st == pstart
        try:
            return time.time() - os.path.getmtime(path) < s.stale_s
        except FileNotFoundError:
            return False

    def _pause(s, where, name):
        """test hook for deterministic interleavings; no-op in production"""
        pass

    def _enter(s, name, wait=False, timeout=None):
        """Create my intent; return its path if I am the smallest live intent (critical section acquired), else None
        (my intent removed). wait=True polls until acquired or timeout."""
        ip = s._intent_name(name)
        fd = os.open(ip, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, json.dumps(dict(host=s.host, pid=os.getpid(), pstart=_proc_start(os.getpid()), token=s.token, t=time.time())).encode())
        os.close(fd)
        s._pause('after_intent', name)
        t0 = time.time()
        while True:
            live = [x for x in s._intents(name) if s._intent_live(x[1], x[2], x[3])]
            if live and live[0][1] == ip:
                return ip
            if not wait or (timeout is not None and time.time() - t0 > timeout):
                os.remove(ip)                                   # my own unique file
                return None
            time.sleep(0.2)

    def _leave(s, ip):
        try:
            os.remove(ip)                                        # my own unique file
        except FileNotFoundError:
            pass

    def _reclaim(s, name, observed):
        """Sequenced stale-lock removal. True iff the observed stale record was moved away (the lock name is now free)."""
        p = s._lp(name)
        ip = s._enter(name)
        if ip is None:
            return False
        try:
            s._pause('in_critical', name)
            cur, age = s._read_lock(name)
            same = (age is not None and ((cur is None and observed is None) or
                    (cur is not None and observed is not None and
                     all(cur.get(k) == observed.get(k) for k in ('host', 'pid', 'token')))))
            if not same or s._state_of(cur, age) != 'stale':
                return False
            moved = p + f'.stale.{s.token}.{time.time_ns()}'   # unique name owned by me
            try:
                os.rename(p, moved)
            except FileNotFoundError:
                return False
            try:
                rec = json.load(open(moved))
            except Exception:
                rec = None
            ok = (rec is None and observed is None) or (rec is not None and observed is not None and
                                                        all(rec.get(k) == observed.get(k) for k in ('host', 'pid', 'token')))
            if not ok:
                # unreachable under the sequencer (only the sequencer winner renames; a fresh lock cannot be created while p
                # exists). Defensive: restore the record under the lock name if that name is still free (link fails if taken).
                try:
                    os.link(moved, p)
                except OSError:
                    pass
                os.remove(moved)
                return False
            os.remove(moved)                                    # my own unique file: the stale record is not kept
            return True
        finally:
            s._leave(ip)

    def critical(s, name, timeout=600):
        """Context manager: mutual exclusion on `name` through the intent sequencer (MANIFEST publication)."""
        store = s

        class _C:
            def __enter__(self):
                self.ip = store._enter(name, wait=True, timeout=timeout)
                if self.ip is None:
                    raise TimeoutError(f'could not acquire critical section {name}')
                return self

            def __exit__(self, *a):
                store._leave(self.ip)
        return _C()

    def claim(s, name):
        """Claim a job: O_EXCL lock creation, preceded by a sequenced reclaim if the lock observed is stale. The heartbeat
        re-reads the lock every beat; if the token is not its own, ownership is marked lost and the heartbeat stops."""
        if not s.claiming:
            return True
        p = s._lp(name)
        if s.lock_state(name) == 'stale':
            s._reclaim(name, s._seen.get(name))
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, json.dumps(dict(host=s.host, pid=os.getpid(), pstart=_proc_start(os.getpid()), token=s.token, t=time.time())).encode())
        os.close(fd)
        ev = threading.Event()
        s._lost.discard(name)

        def beat():
            while not ev.wait(30):
                info, age = s._read_lock(name)
                if age is None or info is None or info.get('token') != s.token:
                    s._lost.add(name)
                    return
                try:
                    os.utime(p)                                  # refresh my own lock (token verified above; defensive)
                except FileNotFoundError:
                    s._lost.add(name)
                    return
        th = threading.Thread(target=beat, daemon=True)
        th.start()
        s._hb[name] = ev
        return True

    def owner(s, name):
        """True iff the lock file exists, carries my token and the heartbeat has not flagged a loss (re-read, not cached)."""
        if not s.claiming:
            return True
        info, age = s._read_lock(name)
        return age is not None and info is not None and info.get('token') == s.token and name not in s._lost

    def lost(s, name):
        return not s.owner(name)

    def staging(s, name):
        """Per-token staging directory for a job's outputs: everything is written here and moved into the job
        directory by atomic rename only after the final ownership check in the main loop."""
        d = os.path.join(s.root, name, f'.staging.{s.token}')
        os.makedirs(d, exist_ok=True)
        return d

    def live_tokens(s):
        """tokens of all live locks in this store"""
        out = set()
        ld = os.path.join(s.root, 'locks')
        for f in (os.listdir(ld) if os.path.isdir(ld) else []):
            if f.endswith('.lock'):
                info, age = s._read_lock(f[:-5])
                if info is not None and s._state_of(info, age) == 'live':
                    out.add(info.get('token'))
        return out

    def clean_staging(s, dry=False):
        """Remove `.staging.<token>/` directories (left by killed workers) whose token holds no live lock. A staging
        directory of a live worker is never touched. Returns the removed paths."""
        live = s.live_tokens()
        removed = []
        for job in (os.listdir(s.root) if os.path.isdir(s.root) else []):
            jd = os.path.join(s.root, job)
            if not os.path.isdir(jd) or job in ('done', 'locks', 'failed'):
                continue
            for f in os.listdir(jd):
                if f.startswith('.staging.') and f[len('.staging.'):] not in live:
                    path = os.path.join(jd, f)
                    removed.append(path)
                    if not dry:
                        shutil.rmtree(path, ignore_errors=True)
        return removed

    def publish(s, name, files):
        """Move staged outputs into the job directory (os.replace, atomic per file). Returns the final paths."""
        stg = s.staging(name)
        out = []
        for f in files:
            dst = os.path.join(s.root, name, os.path.relpath(f, stg))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(f, dst)
            out.append(dst)
        try:
            os.rmdir(stg)
        except OSError:
            pass
        return out

    def release(s, name):
        """Release my lock: rename it to a unique name I own, verify the token, then remove that unique file. If the moved
        file is not mine (the name was re-used after a loss), link it back under the lock name (fails harmlessly if the name is
        taken again) and remove my unique copy -- the invariant holds either way."""
        if not s.claiming:
            return
        ev = s._hb.pop(name, None)
        if ev is not None:
            ev.set()
        p = s._lp(name)
        if name in s._lost:
            return
        gone = p + f'.released.{s.token}.{time.time_ns()}'
        try:
            os.rename(p, gone)
        except FileNotFoundError:
            return
        try:
            mine = json.load(open(gone)).get('token') == s.token
        except Exception:
            mine = False
        if not mine:
            try:
                os.link(gone, p)
            except OSError:
                pass
        os.remove(gone)


# ------------------------------------------------------------------ manifests and hashes
MANIFEST_PAUSE_HOOK = None      # tests: callable() invoked between the unique tmp write and the atomic replace


def check_manifest(root, cfg, accept_cfg, accept_code, store=None):
    """First publication AND the config/code consistency check run inside one critical section (store.critical('MANIFEST'),
    intent sequencer): two workers starting on a fresh directory cannot both publish; a worker whose config/code differs
    fails cleanly (EXIT_MANIFEST) and never overwrites. The tmp file is unique per token."""
    store = store or Store(root)
    p = os.path.join(root, 'MANIFEST.json')
    ch, files = code_hash()
    cur = dict(config_hash=h(cfg), code_hash=ch)

    def write(man):
        tmp = p + f'.tmp.{store.token}'
        with open(tmp, 'w') as fh:
            json.dump(man, fh, indent=1)
        if MANIFEST_PAUSE_HOOK is not None:
            MANIFEST_PAUSE_HOOK()
        os.replace(tmp, p)
    with store.critical('MANIFEST'):
        if not os.path.exists(p):
            man = dict(cur, created=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), config=cfg, code_files=files, history=[])
            write(man)
            return man, ch
        man = json.load(open(p))
        msgs = []
        if man['config_hash'] != cur['config_hash'] and not accept_cfg:
            msgs.append('config differs from MANIFEST (use a new out dir or --accept-config-change)')
        if man['code_hash'] != cur['code_hash'] and not accept_code:
            changed = [f for f in set(files) | set(man.get('code_files', {})) if files.get(f) != man.get('code_files', {}).get(f)]
            msgs.append(f'code differs from MANIFEST: {sorted(changed)} (use a new out dir or --accept-code-change)')
        if msgs:
            raise SystemExit((EXIT_MANIFEST, msgs))
        if man['config_hash'] != cur['config_hash'] or man['code_hash'] != cur['code_hash']:
            man['history'].append(dict(t=time.time(), **cur))
            man.update(cur, config=cfg, code_files=files)
            write(man)
        return man, ch


def parent_hash(store, d, key):
    m = store.marker(d)
    if m is None:
        return None
    return m.get('key_hash') if key else m.get('outputs_hash')


def expected_hash(name, J, store, chash, cache):
    """Hash of (job, spec, code, parents). Content deps contribute their outputs' CONTENT hash (timing fields excluded),
    key deps their decision hash (select: the chosen cell only), soft deps their content hash or None if they failed.
    Ordering-only deps ('after') do not enter the hash."""
    if name in cache:
        return cache[name]
    j = J[name]
    parents = {d: parent_hash(store, d, d in j.get('key_deps', ())) for d in j['deps']}
    soft = {d: parent_hash(store, d, False) for d in j.get('soft', ())}
    v = h(dict(job=name, spec=j['spec'], code=chash, parents=parents, soft=soft))
    cache[name] = v
    return v


VOLATILE = {'written', 'val_s', 's', 'seconds', 'fine_s', 'r1_s', 'train_s', 'wall_s', 'R_final_s', 'rollout_s', 's_per_step',
            'host', 'gpu', 'device', 't', 'calib_s'}


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _hash_obj(hh, x):
    if torch.is_tensor(x):
        a = x.detach().cpu().contiguous()
        hh.update(f'T{a.dtype}{tuple(a.shape)}'.encode())
        hh.update(a.view(torch.uint8).numpy().tobytes() if a.dtype != torch.bool else a.numpy().tobytes())
    elif isinstance(x, np.ndarray):
        hh.update(f'A{x.dtype}{x.shape}'.encode())
        hh.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, dict):
        for k in sorted(x):
            hh.update(f'K{k}'.encode())
            _hash_obj(hh, x[k])
    elif isinstance(x, (list, tuple)):
        hh.update(f'L{len(x)}'.encode())
        for v in x:
            _hash_obj(hh, v)
    else:
        hh.update(repr(x).encode())


def content_hash(path):
    """Deterministic content of an output: JSON without timing / host fields, npz arrays except timing keys,
    torch files by tensor contents, anything else by its bytes."""
    if path.endswith('.json'):
        return h(_strip(json.load(open(path))))
    hh = hashlib.sha256()
    if path.endswith('.npz'):
        a = np.load(path)
        _hash_obj(hh, {k: a[k] for k in a.files if k not in VOLATILE})
        return hh.hexdigest()
    if path.endswith('.pt'):
        _hash_obj(hh, torch.load(path, map_location='cpu'))
        return hh.hexdigest()
    return evaluate.sha256(path)


DIAGNOSTIC = ('trainlog.json',)    # recorded and size/sha-checked, but not part of the identity passed to children: the logged
                                   # NLL values come from CUDA mean-reduced cross_entropy, non-deterministic in the last ulp


def record_outputs(store, name, files):
    out = {}
    for f in files:
        rel = os.path.relpath(f, store.root)
        out[rel] = dict(size=os.path.getsize(f), sha256=evaluate.sha256(f), mtime=os.path.getmtime(f), content=content_hash(f),
                        diagnostic=os.path.basename(f) in DIAGNOSTIC)
    return out, h({k: v['content'] for k, v in out.items() if not v['diagnostic']})


# ------------------------------------------------------------------ job bodies
def load_data(cfg, store):
    d = os.path.join(store.root, 'data')
    dc = cfg['data']
    tr = fcore.make_data(os.path.join(d, 'data_train.pt'), 'train', dc['L'], dc['train_chains'], dc['train_frames'], burn=dc['burn'])
    va = fcore.make_data(os.path.join(d, 'data_val.pt'), 'val', dc['L'], dc['val_chains'], dc['val_frames'], burn=dc['burn'])
    return tr, va


def ref_meta(cfg, role, L):
    r = cfg['ref'][role]
    rc = cfg['train']['r1']
    return fcore.ref_meta(role, L, rc['temps'], r['chains'], r['burn'][str(L)], r['nrec'][str(L)], rc['lags'],
                          role == 'train' and r.get('store_frames', True))


def load_refs(cfg, store, role):
    out = {}
    sizes = cfg['train']['r1']['sizes'] if role == 'train' else cfg['val']['sizes']
    for L in sizes:
        out[L] = fcore.load_ref(os.path.join(store.root, f'ref_{role}_L{L}', 'ref.npz'), ref_meta(cfg, role, L))
    return out


def ref_pools(cfg, store):
    pools = []
    for L in cfg['train']['r1']['sizes']:
        fr = np.load(os.path.join(store.root, f'ref_train_L{L}', 'ref.npz.frames.npy'), mmap_mode='r')
        r = cfg['ref']['train']
        T = np.repeat(cfg['train']['r1']['temps'], r['chains'])
        if fr.shape[1] != len(T):
            raise fcore.MetadataMismatch('reference frames do not match the reference metadata')
        pools.append(train.Pool(f'ref{L}', fr, T))
    return pools


def info_contract(cfg):
    """Trajectory access and microscopic budget per arm."""
    dc, rc = cfg['data'], cfg['train']['r1']
    nT = len(fcore.TG)
    pilot = dict(chain_frames=dc['train_chains'] * nT * dc['train_frames'],
                 spin_updates=fcore.micro_budget(dc['L'], dc['train_chains'] * nT, dc['burn'] + dc['train_frames'] * fcore.TAU))
    ref = {}
    for L in rc['sizes']:
        r = cfg['ref']['train']
        ref[L] = dict(chain_frames=r['chains'] * len(rc['temps']) * r['nrec'][str(L)],
                      spin_updates=fcore.micro_budget(L, r['chains'] * len(rc['temps']), (r['burn'][str(L)] + r['nrec'][str(L)]) * fcore.TAU))
    out = {}
    for an, a in arms(cfg).items():
        acc = dict(pilot=pilot)
        if a['pool'] == 'matched' or a.get('r1'):
            acc.update({f'ref_L{L}': v for L, v in ref.items()})
        out[an] = dict(trajectory_access=acc, nll_pool=a['pool'], r1=bool(a.get('r1')),
                       nll_updates=cfg['train']['iters_pre'] + cfg['train']['iters_fine'],
                       chain_frames_total=sum(v['chain_frames'] for v in acc.values()),
                       spin_updates_total=sum(v['spin_updates'] for v in acc.values()))
    return out


def _hook(name, phase='start', store=None):
    c = os.environ.get('FACTORIAL_TEST_COUNT')
    if c and phase == 'start':
        with open(c, 'a') as fh:
            fh.write(name + '\n')
    hk = os.environ.get('FACTORIAL_TEST_HOOK', '')
    for part in [x for x in hk.split(';') if x]:
        f = part.split(':')
        if f[0] == 'steal' and phase == 'end' and name.startswith(f[1]) and store is not None:
            # test only: simulate loss of ownership while the outputs are being written (another worker's token appears)
            with open(store._lp(name), 'w') as fh:
                json.dump(dict(host=store.host, pid=os.getpid(), pstart=_proc_start(os.getpid()), token='thief', t=time.time()), fh)
            continue
        if phase != 'start':
            continue
        if f[0] == 'sleep' and name.startswith(f[1]):
            time.sleep(float(f[2]))
        if f[0] == 'fail' and name.startswith(f[1]):
            raise RuntimeError(f'test hook failure for {name}')
        if f[0] == 'failonce' and name.startswith(f[1]):
            flag = os.path.join(os.environ.get('FACTORIAL_TEST_DIR', tempfile.gettempdir()), f'failonce_{name}')
            if not os.path.exists(flag):
                open(flag, 'w').close()
                raise RuntimeError(f'test hook one-time failure for {name}')


def eval_label(sn, seed, L):
    """Common random numbers per (structure, seed): shared by the ARMS of one structure (paired arm contrasts), independent
    across structures and across seeds (a seed-wide label would correlate different structures: chain-level <m2>
    correlation up to 0.55)."""
    return ('roll', f'crn_{sn}_s{seed}', L)


def run_eval(cfg, store, d, sp, arm, seed, L, log, dsh=None):
    ec = cfg['eval']
    dsh = dsh or d
    net = build(sp, DEV)
    net.load_state_dict(torch.load(os.path.join(store.root, f'fine_{sname(sp)}_{arm}_s{seed}', 'net.pt'), map_location=DEV))
    net.eval()
    ckd = os.path.join(d, 'ckpt')          # checkpoints live in the token staging path (never in the shared job dir)
    os.makedirs(ckd, exist_ok=True)
    c = evaluate.curve('emu', net, L, ec['Ts'], ec['chains'], ec['burn'][str(L)], ec['nrec'][str(L)], f'{sname(sp)}_{arm}_s{seed}',
                       extended=ec.get('extended', True), lags=ec.get('lags', (4, 16, 64)), log=log, device=DEV,
                       label=eval_label(sname(sp), seed, L), chunks=int(ec['chunks'][str(L)]), nblocks=ec.get('nblocks', 8),
                       ckpt_dir=ckd, ckpt_every=int(ec.get('ckpt_every', 0)))
    f = os.path.join(d, 'curve.npz')
    np.savez(f + '.tmp.npz', **c)
    os.replace(f + '.tmp.npz', f)
    for x in glob.glob(os.path.join(ckd, '*')):
        os.remove(x)
    os.rmdir(ckd)
    t = np.load(os.path.join(store.root, f'truth_L{L}', f'curve_truth_L{L}.npz'))
    steps = ec['burn'][str(L)] + ec['nrec'][str(L)]
    info = dict(rollout_s=c['seconds'], steps=steps, s_per_step=c['seconds'] / steps,
                metrics=evaluate.metrics(c, t, ec['Ts'], nboot=ec.get('nboot', 2000)))
    return info, [f]


def run_job(name, J, cfg, store, log):
    """Runs a job and returns (info, STAGED output paths). All outputs go to store.staging(name) (per-token directory);
    the main loop publishes them into the job directory only after the final ownership check. Resumable scratch
    (rollout checkpoints) lives in the shared job directory, which only the lock owner writes."""
    t0 = time.time()
    if not store.owner(name):
        raise RuntimeError(f'{name}: not the lock owner at job start')
    d = store.staging(name)
    dsh = store.jdir(name)
    k = J['kind']
    _hook(name)
    info = dict(job=name, kind=k, host='node', gpu=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
                device=torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu')
    outs = []
    if k == 'data':
        dc = cfg['data']
        tr = fcore.make_data(os.path.join(d, 'data_train.pt'), 'train', dc['L'], dc['train_chains'], dc['train_frames'], burn=dc['burn'])
        va = fcore.make_data(os.path.join(d, 'data_val.pt'), 'val', dc['L'], dc['val_chains'], dc['val_frames'], burn=dc['burn'])
        info.update(train_shape=list(tr[0].shape), val_shape=list(va[0].shape))
        outs = [os.path.join(d, x) for x in ('data_train.pt', 'data_val.pt', 'data_train.pt.meta.json', 'data_val.pt.meta.json')]
    elif k == 'ref':
        role, L = J['role'], J['L']
        r = cfg['ref'][role]
        rc = cfg['train']['r1']
        meta = ref_meta(cfg, role, L)
        p = os.path.join(d, 'ref.npz')
        res = fcore.make_refstats(p, L, rc['temps'], r['chains'], r['burn'][str(L)], r['nrec'][str(L)], rc['lags'],
                                  chunk=r.get('chunk', 1000), role=role, store_frames=meta['store_frames'])
        info.update(stats=np.asarray(res['stats']).tolist(), stats_se=np.asarray(res['stats_se']).tolist(),
                    stat_names=[str(x) for x in res['stat_names']], temps=list(rc['temps']))
        outs = [p] + ([p + '.frames.npy'] if meta['store_frames'] else [])
    elif k == 'truth':
        ec, L = cfg['eval'], J['L']
        out = os.path.join(d, f'curve_truth_L{L}.npz')
        src = evaluate.pilot_truth_match(L, ec)
        if not ec.get('extended_truth', True) and src is not None:
            info.update(imported=evaluate.import_truth(src, out))
        else:
            # the truth is always one unchunked stream ('roll','truth',L) so that it can be compared to the pilot file
            c = evaluate.curve('truth', None, L, ec['Ts'], ec['chains'], ec['burn'][str(L)], ec['nrec'][str(L)], 'truth',
                               extended=True, lags=ec.get('lags', (4, 16, 64)), log=log, device=DEV, nblocks=ec.get('nblocks', 8),
                               ckpt_dir=d, ckpt_every=int(ec.get('ckpt_every', 0)))
            np.savez(out + '.tmp.npz', **c)
            os.replace(out + '.tmp.npz', out)
            for x in glob.glob(os.path.join(d, '*chunk*.pt')):
                os.remove(x)
            info.update(seconds=c['seconds'])
            if src is not None:
                a = np.load(src)
                info['pilot_equal'] = bool(all(np.array_equal(a[q], c[q]) for q in ('m2', 'm4', 'half')))
                info['pilot_source'] = '${DATA}/' + os.path.relpath(src, isingemu.data_root())
                if not info['pilot_equal']:
                    raise RuntimeError('extended truth differs from the pilot truth with the same settings')
        outs = [out]
    elif k == 'pre':
        tr, va = load_data(cfg, store)
        net, ti = train.pretrain(J['sp'], J['seed'], tr, va, cfg['train'], DEV, log)
        f = os.path.join(d, 'net.pt')
        torch.save(net.state_dict(), f)
        info.update(ti, n_params=net.n_params())
        outs = [f]
    elif k == 'fine':
        tr, va = load_data(cfg, store)
        arm = dict(arms(cfg)[J['arm']])
        net = build(J['sp'], DEV)
        net.load_state_dict(torch.load(os.path.join(store.root, f'pre_{sname(J["sp"])}_s{J["seed"]}', 'net.pt'), map_location=DEV))
        pools = [train.Pool('pilot', tr[0], tr[1].numpy())]
        if arm['pool'] == 'matched':
            pools += ref_pools(cfg, store)
        refs = load_refs(cfg, store, 'train') if arm.get('r1') else None
        ti = train.finetune(net, arm, J['seed'], pools, va, refs, cfg['train'], name, DEV, log)
        f = os.path.join(d, 'net.pt')
        torch.save(net.state_dict(), f)
        lg = os.path.join(d, 'trainlog.json')
        json.dump(ti.pop('log'), open(lg, 'w'), default=float)
        info.update(ti, info_contract=info_contract(cfg)[J['arm']])
        outs = [f, lg]
    elif k == 'val':
        net = build(J['sp'], DEV)
        net.load_state_dict(torch.load(os.path.join(store.root, f'fine_{sname(J["sp"])}_{J["arm"]}_s{J["seed"]}', 'net.pt'), map_location=DEV))
        vr = load_refs(cfg, store, vrole(cfg))
        res = train.validate(net, sname(J['sp']), J['seed'], vr, cfg['train']['r1'], cfg['val'], DEV, role=vrole(cfg))
        fm = store.marker(f'fine_{sname(J["sp"])}_{J["arm"]}_s{J["seed"]}') or {}
        res.update(val_nll=fm.get('val_nll'), val_nll_Tc=fm.get('val_nll_Tc'), struct=sname(J['sp']), arm=J['arm'], seed=J['seed'])
        f = os.path.join(d, 'val.json')
        json.dump(res, open(f, 'w'), default=float)
        info.update(res)
        outs = [f]
    elif k == 'select':
        okv = list(J['_soft_done'])                    # set by the main loop from the current status
        missing = [v for v in J['soft'] if v not in okv]
        if missing and not J.get('_accept_failed_vals'):
            raise RuntimeError(f'select refused: {len(missing)} val job(s) failed/blocked ({missing[:3]}...). Retry them '
                               '(--retry-failed) first; to select anyway pass --accept-failed-vals (cells excluded explicitly).')
        rows = [json.load(open(os.path.join(store.root, v, 'val.json'))) for v in okv]
        sel = analysis.select(rows, cfg['select'])
        f = os.path.join(d, 'selection.json')
        json.dump(dict(sel, inputs={v: store.marker(v)['outputs_hash'] for v in okv}, excluded_failed_vals=missing,
                       written=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())), open(f, 'w'), indent=1, default=float)
        info.update(selection=sel['chosen'], excluded_failed_vals=missing)
        info['key_hash'] = h(sel['chosen'])
        outs = [f]
    elif k in ('eval', 'evalsel'):
        selm = store.marker('select')
        info['selection_outputs_hash'] = selm['outputs_hash']      # ordering record (not part of a stage-A eval's hash)
        if k == 'evalsel':
            sel = json.load(open(os.path.join(store.root, 'select', 'selection.json')))
            sn, an = sel['chosen']['struct'], sel['chosen']['arm']
            sp = next(s for s in structures(cfg) if sname(s) == sn)
            target = f'eval_{sn}_{an}_s{J["seed"]}_L{J["L"]}'
            info.update(chosen=sel['chosen'], target=target)
            if target in jobs(cfg):
                info['pointer'] = target
                f = os.path.join(d, 'pointer.json')
                json.dump(dict(pointer=target), open(f, 'w'))
                outs = [f]
            else:
                ri, outs = run_eval(cfg, store, d, sp, an, J['seed'], J['L'], log, dsh)
                info.update(ri)
        else:
            ri, outs = run_eval(cfg, store, d, J['sp'], J['arm'], J['seed'], J['L'], log, dsh)
            info.update(ri)
    _hook(name, 'end', store)
    info['wall_s'] = time.time() - t0
    return info, outs


# ------------------------------------------------------------------ status and main loop
def status(names, J, store, chash, retry_failed, max_attempts, failed_here=()):
    """State of every job in the dependency closure of `names` (parents first). A job that failed in THIS invocation is not
    retried again by the same invocation (bounded retry = at most one attempt per invocation and --max-attempts in total)."""
    cache, st = {}, {}
    for n in topo(J, names):
        eh = expected_hash(n, J, store, chash, cache)
        if store.valid(n, eh):
            st[n] = 'done'
            continue
        ls = store.lock_state(n)
        if ls == 'live':
            st[n] = 'running'
            continue
        fi = store.fail_info(n)
        if fi is not None and fi.get('spec_hash') == eh and (n in failed_here or not (retry_failed and fi['attempts'] < max_attempts)):
            st[n] = 'failed'
            continue
        dep = [st[d] for d in J[n]['deps'] + J[n].get('after', [])]
        soft = [st[d] for d in J[n].get('soft', [])]
        if any(x in ('failed', 'blocked') for x in dep):
            st[n] = 'blocked'
        elif all(x == 'done' for x in dep) and all(x in ('done', 'failed', 'blocked') for x in soft):
            st[n] = 'stale' if ls == 'stale' else 'runnable'
        else:
            st[n] = 'pending'
    return st, cache


def topo(J, names):
    seen, out = set(), []

    def visit(n):
        if n in seen:
            return
        seen.add(n)
        for d in J[n]['deps'] + J[n].get('after', []) + J[n].get('soft', []):
            visit(d)
        out.append(n)
    for n in names:
        visit(n)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('cmd', choices=['list', 'run', 'info', 'clean-staging'])
    ap.add_argument('--only', default='')
    ap.add_argument('--exclude', default='')
    ap.add_argument('--max-jobs', type=int, default=0)
    ap.add_argument('--no-wait', action='store_true')
    ap.add_argument('--retry-failed', action='store_true')
    ap.add_argument('--max-attempts', type=int, default=3)
    ap.add_argument('--poll', type=float, default=30)
    ap.add_argument('--stale-s', type=float, default=1800)
    ap.add_argument('--accept-config-change', action='store_true')
    ap.add_argument('--accept-code-change', action='store_true')
    ap.add_argument('--accept-failed-vals', action='store_true',
                    help='let select run with failed/blocked val jobs excluded (default: select refuses)')
    ap.add_argument('--root', default=None, help='store root (default: <config dir>/<cfg out>)')
    ap.add_argument('--exact', action='store_true', help='--only lists exact job names instead of prefixes')
    ap.add_argument('--no-claim', action='store_true', help='no lock files (one sequential process per store only)')
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    validate_config(cfg)
    if a.cmd == 'info':
        print(json.dumps(info_contract(cfg), indent=1))
        return EXIT_OK
    root = os.path.abspath(a.root) if a.root else os.path.join(os.path.dirname(os.path.abspath(a.config)), cfg['out'])
    J = jobs(cfg)
    pref = [p for p in a.only.split(',') if p]
    excl = [p for p in a.exclude.split(',') if p]
    match = (lambda n, p: n == p) if a.exact else (lambda n, p: n.startswith(p))
    names = [n for n in J if (not pref or any(match(n, p) for p in pref)) and not any(e in n for e in excl)]
    if a.cmd in ('list', 'clean-staging'):
        # read-only: no directories, no manifest; validity is judged against the MANIFEST code hash if one exists
        store = Store(root, a.stale_s, create=False)
        mp = os.path.join(root, 'MANIFEST.json')
        chash = json.load(open(mp))['code_hash'] if os.path.exists(mp) else code_hash()[0]
        if a.cmd == 'clean-staging':
            for x in store.clean_staging():
                print('REMOVED', x, flush=True)
            return EXIT_OK
        st, _ = status(names, J, store, chash, a.retry_failed, a.max_attempts)
        st = {n: st[n] for n in names}
        for n in names:
            print(f'{st[n]:9s} {n}')
        cnt = {k: sum(v == k for v in st.values()) for k in sorted(set(st.values()))}
        print(f'{len(names)} jobs; {cnt}')
        return EXIT_OK
    store = Store(root, a.stale_s, claiming=not a.no_claim)
    try:
        man, chash = check_manifest(root, cfg, a.accept_config_change, a.accept_code_change, store)
    except SystemExit as e:
        code, msgs = e.code
        for m in msgs:
            print('MANIFEST_MISMATCH', m, flush=True)
        return code
    if DEV != 'cuda':
        print('CUDA is required (p2.Micro and the data generators are CUDA-only); ISEMU_DEVICE=cpu is not supported', flush=True)
        return EXIT_CRASH
    train.setup_determinism()
    log = sys.stdout
    ran = 0
    failed_here = set()
    while True:
        st, cache = status(names, J, store, chash, a.retry_failed, a.max_attempts, failed_here)
        todo = [n for n in names if st[n] != 'done']
        if not todo:
            print('ALL_DONE', flush=True)
            return EXIT_OK
        runnable = [n for n in names if st[n] in ('runnable', 'stale')]
        claimed = None
        for n in runnable:
            if store.claim(n):
                # re-check after claiming (another worker may have finished it meanwhile)
                eh = expected_hash(n, J, store, chash, {})
                if store.valid(n, eh):
                    store.release(n)
                    continue
                claimed = n
                break
        if claimed is None:
            if not any(v == 'running' for v in st.values()):
                # nothing is running anywhere and nothing is runnable for this worker: the state cannot change
                bad = {n: st[n] for n in todo}
                print('INCOMPLETE', json.dumps({k: sum(v == k for v in bad.values()) for k in sorted(set(bad.values()))}), flush=True)
                for state in ('failed', 'stale', 'blocked', 'pending', 'runnable'):
                    ns = [n for n, v in bad.items() if v == state]
                    for n in ns[:30]:
                        print(f'  {state}:', n, flush=True)
                    if len(ns) > 30:
                        print(f'  {state}: ... {len(ns) - 30} more', flush=True)
                for n in [n for n, v in bad.items() if v in ('stale', 'runnable')]:          # what blocks a claim
                    for _, ipath, pid, tok in store._intents(n):
                        print(f'  intent on {n}: {os.path.basename(ipath)} live={store._intent_live(ipath, pid, tok)}', flush=True)
                return EXIT_INCOMPLETE
            if a.no_wait:
                print('NOTHING_RUNNABLE', len(todo), 'not done', flush=True)
                return EXIT_BUSY
            time.sleep(a.poll)
            continue
        print('START', claimed, time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
        if J[claimed].get('soft'):
            J[claimed]['_soft_done'] = [v for v in J[claimed]['soft'] if st.get(v) == 'done']
            J[claimed]['_accept_failed_vals'] = a.accept_failed_vals
        eh = expected_hash(claimed, J, store, chash, {})
        try:
            info, staged = run_job(claimed, J[claimed], cfg, store, log)
            if not store.owner(claimed):                      # final ownership check BEFORE anything reaches the job directory
                shutil.rmtree(store.staging(claimed), ignore_errors=True)
                print('OWNERSHIP_LOST', claimed, '(another worker holds the lock; staged outputs discarded, nothing recorded)', flush=True)
            else:
                outs = store.publish(claimed, staged)
                info['outputs'], info['outputs_hash'] = record_outputs(store, claimed, outs)
                info['spec_hash'] = eh
                info['parents'] = {d: parent_hash(store, d, d in J[claimed].get('key_deps', ())) for d in J[claimed]['deps']}
                info['code_hash'] = chash
                store.mark_done(claimed, info)
                store.clear_failure(claimed)
                print('DONE', claimed, f"{info['wall_s']:.1f}s", flush=True)
        except Exception:
            tb = traceback.format_exc()
            store.record_failure(claimed, tb, eh)
            failed_here.add(claimed)
            print('FAILED', claimed, tb, flush=True)
        finally:
            store.release(claimed)
        ran += 1
        if a.max_jobs and ran >= a.max_jobs:
            st, _ = status(names, J, store, chash, a.retry_failed, a.max_attempts, failed_here)
            if all(st[n] == 'done' for n in names):
                print('ALL_DONE', flush=True)
                return EXIT_OK
            print('MAX_JOBS_REACHED', sum(st[n] != 'done' for n in names), 'not done', flush=True)
            return EXIT_MAXJOBS


if __name__ == '__main__':
    sys.exit(main())
