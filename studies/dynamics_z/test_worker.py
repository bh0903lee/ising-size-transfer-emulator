"""Worker tests (N5-03), CPU only: DZ_DEVICE=cpu python test_worker.py. Scratch: $DZ_SCRATCH (default ./_test_worker_tmp).
  1 failed claim is retried (old worker.sh: skipped forever)        2 permanent rc (3/4) not retried
  3 parent training failure -> dependants blocked, worker exits    4 two concurrent workers run each job exactly once
  5 worker SIGKILL mid-job: child dies (PDEATHSIG), claim goes stale, a restarted worker takes over attempt 2, resumes the
    identity-checked checkpoint, and the final equals an uninterrupted run bitwise
  6 attempts are bounded (max-attempts) -> terminal 'failed', worker exits
  8 (re-audit 2026-10-19 §7) check-only reconcile with the real dz.py verify: intact outputs untouched; a deleted and a corrupted
    completed output -> only those jobs requeued, re-run (attempt 2), bitwise equal; another job's file -> failed; LOCKED -> report only;
    train job with a done dependant is locked"""
import os, sys, json, time, shutil, signal, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
TMP = os.environ.get('DZ_SCRATCH', os.path.join(HERE, '_test_worker_tmp')); shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)
fails = []
def check(name, cond, info=''):
    print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)
    if not cond: fails.append(name)


def setup(name, jobs, plan=None):
    root = os.path.join(TMP, name); os.makedirs(os.path.join(root, 'stub')); jf = os.path.join(root, 'jobs.txt')
    open(jf, 'w').write('\n'.join(jobs) + '\n')
    env = dict(os.environ, STUB_DIR=os.path.join(root, 'stub'), STUB_SLEEP='0.2')
    if plan: pf = os.path.join(root, 'plan.json'); json.dump(plan, open(pf, 'w')); env['STUB_PLAN'] = pf
    return root, jf, env


def worker(root, jf, env, *extra, runner=None, timeout=120, wid='t', bg=False):
    cmd = [PY, os.path.join(HERE, 'worker.py'), wid, '', '--jobs', jf, '--root', root, '--runner', runner or os.path.join(HERE, 'test_worker_stub.py'),
           '--python', PY, '--heartbeat-s', '0.5', '--poll-s', '0.5'] + list(extra)
    if bg: return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return subprocess.run(cmd, env=env, timeout=timeout, capture_output=True, text=True)


def st(root, job): return json.load(open(os.path.join(root, 'claims', job.replace(' ', '_'), 'state.json')))
def calls(root, job):
    f = os.path.join(root, 'stub', job.replace(' ', '_') + '.calls'); return int(open(f).read()) if os.path.exists(f) else 0


# 1 failed claim retried
J = ['eq truth 0 32 192 6000 72000']; root, jf, env = setup('retry', J, {'eq_truth_0_32_192_6000_72000': [1, 0]})
r = worker(root, jf, env); s = st(root, J[0])
check('failed job retried and done', s['state'] == 'done' and s['attempt'] == 2 and calls(root, J[0]) == 2, f"{s['state']} attempt {s['attempt']}")
r = worker(root, jf, env); check('done job not rerun on restart', calls(root, J[0]) == 2)

# 2 permanent rc not retried
J = ['eq C4r5 1 32 192 6000 72000']; root, jf, env = setup('perm', J, {'eq_C4r5_1_32_192_6000_72000': [3, 0]})
worker(root, jf, env); s = st(root, J[0])
check('identity mismatch (rc 3) not retried', s['state'] == 'failed' and not s['retryable'] and calls(root, J[0]) == 1)

# 3 parent failure propagation, bounded exit
J = ['train 2', 'train 3', 'eq C4r5h2 2 32 192 6000 72000', 'eq C4r5h2 3 32 192 6000 72000', 'eq C4r5h2 1 32 192 6000 72000']
root, jf, env = setup('parent', J, {'train_2': [4]})
t0 = time.time(); r = worker(root, jf, env, timeout=60); dt = time.time() - t0
check('parent train failed (rc 4, permanent)', st(root, 'train 2')['state'] == 'failed' and calls(root, 'train 2') == 1)
check('child of failed parent blocked, never run', st(root, J[2])['state'] == 'blocked' and calls(root, J[2]) == 0, st(root, J[2]).get('reason'))
check('independent jobs still done', st(root, 'train 3')['state'] == 'done' and st(root, J[3])['state'] == 'done' and st(root, J[4])['state'] == 'done')
check('worker exits (no infinite wait)', r.returncode == 0 and dt < 60, f'{dt:.1f}s')

# 4 concurrent workers: each job once
J = [f'eq truth 0 {L} 192 6000 {n}' for L in (32, 64) for n in (72000, 74000, 76000)]
root, jf, env = setup('concurrent', J); env['STUB_SLEEP'] = '1'
ps = [worker(root, jf, env, wid=f'c{i}', bg=True) for i in range(3)]
for p_ in ps: p_.wait(timeout=120)
check('3 concurrent workers: each job exactly once, all done', all(calls(root, j) == 1 and st(root, j)['state'] == 'done' for j in J),
      str([calls(root, j) for j in J]))

# 6 bounded attempts
J = ['quench truth 0 32 6144 1024']; root, jf, env = setup('bounded', J, {'quench_truth_0_32_6144_1024': [1, 1, 1, 1, 1]})
worker(root, jf, env, '--max-attempts', '3'); s = st(root, J[0])
check('attempts bounded -> terminal failed', s['state'] == 'failed' and calls(root, J[0]) == 3 and s['attempt'] == 3)

# 7 cross-host claims: old heartbeat -> taken over; fresh heartbeat of a live foreign owner -> left alone
for nm, age, expect in (('foreign_stale', 10 ** 4, 'done'), ('foreign_live', 0, 'running')):
    J = ['eq truth 0 64 192 24000 120000']; root, jf, env = setup(nm, J); cd_ = os.path.join(root, 'claims', J[0].replace(' ', '_'))
    os.makedirs(os.path.join(cd_, 'attempt.1'))
    json.dump(dict(job=J[0], state='running', attempt=1, host='node-other', pid=1, heartbeat=time.time() - age), open(os.path.join(cd_, 'state.json'), 'w'))
    worker(root, jf, env, '--exit-when-idle', '--stale-s', '60')
    check(f'cross-host claim {nm} -> {expect}', st(root, J[0])['state'] == expect and calls(root, J[0]) == (1 if expect == 'done' else 0))

# 5 kill -9 the worker mid-job with the REAL runner (dz.py, CPU), restart, compare with an uninterrupted run
raw = os.path.join(TMP, 'raw_restart'); os.makedirs(raw)
J = ['eq truth 0 32 32 0 30000']; root, jf, env = setup('restart', J)
env.update(DZ_RAW=raw, DZ_DEVICE='cpu', DZ_CKPT_EVERY='1000', CUDA_VISIBLE_DEVICES='')
out = os.path.join(raw, 'dz-eq_truth_L32.npz')
w = worker(root, jf, env, '--stale-s', '3', runner=os.path.join(HERE, 'dz.py'), bg=True)
t0 = time.time()
while not os.path.exists(out + '.ckpt') and time.time() - t0 < 120: time.sleep(0.2)
time.sleep(1.0); s0 = st(root, J[0]); child = s0.get('child_pid'); w.send_signal(signal.SIGKILL); w.wait()
time.sleep(1.5)
alive = True
try: os.kill(child, 0)
except ProcessLookupError: alive = False
check('child terminated with killed worker (PDEATHSIG)', child is not None and not alive and not os.path.exists(out))
check('claim left running (stale) after kill', st(root, J[0])['state'] == 'running')
time.sleep(3.5)
r = worker(root, jf, env, '--stale-s', '3', runner=os.path.join(HERE, 'dz.py'), timeout=600); s = st(root, J[0])
check('restarted worker took over stale claim (attempt 2) and finished', s['state'] == 'done' and s['attempt'] == 2, f"{s['state']} {s['attempt']}")
log2 = open(s['log']).read()
check('attempt 2 resumed from checkpoint (not from scratch)', '/15000' in log2 and not log2.splitlines()[0].startswith('dz-eq_truth_L32.npz 1000/'), log2.splitlines()[0])
env_ref = dict(env, DZ_RAW=os.path.join(TMP, 'raw_ref')); os.makedirs(env_ref['DZ_RAW'])
subprocess.run([PY, os.path.join(HERE, 'dz.py')] + J[0].split(), env=env_ref, cwd=HERE, check=True, capture_output=True)
a = np.load(out)['A']; b = np.load(os.path.join(env_ref['DZ_RAW'], 'dz-eq_truth_L32.npz'))['A']
check('killed+resumed final == uninterrupted final (bitwise)', np.array_equal(a, b), f'shape {a.shape}')

# 8 (re-audit 2026-10-19 §7) check-only reconcile of done jobs with the REAL runner (dz.py verify, CPU)
def rec(root, jf, env, runner=None):
    r = worker(root, jf, env, '--reconcile', runner=runner or os.path.join(HERE, 'dz.py'), timeout=600)
    fs = sorted(f for f in os.listdir(root) if f.startswith('reconcile_')); return json.load(open(os.path.join(root, fs[-1]))), r
raw = os.path.join(TMP, 'raw_rec'); os.makedirs(raw)
J = ['eq truth 0 16 8 0 400', 'eq truth 0 32 8 0 400', 'quench truth 0 16 256 16', 'eq I5H1 1 16 8 0 200']   # emulator job: a released net (variant C4r5)
root, jf, env = setup('reconcile', J); env.update(DZ_RAW=raw, DZ_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', DZ_RUN_DEVICE_TYPE='cpu')
outs = [os.path.join(raw, f) for f in ('dz-eq_truth_L16.npz', 'dz-eq_truth_L32.npz', 'dz-q_truth_L16.npz', 'dz-eq_I5H1_s1_L16.npz')]
worker(root, jf, env, runner=os.path.join(HERE, 'dz.py'), timeout=900)
check('reconcile setup: 4 real jobs done', all(st(root, j)['state'] == 'done' for j in J), [st(root, j)['state'] for j in J])
ref = [np.load(o)['A'].copy() for o in outs]; mt = [os.path.getmtime(o) for o in outs]
rep, _ = rec(root, jf, env)
check('reconcile on intact outputs: all valid, nothing requeued, no file touched', all(rep['jobs'][j]['verify'] == 'valid' and rep['jobs'][j]['action'] == 'none' for j in J)
      and [os.path.getmtime(o) for o in outs] == mt and all(st(root, j)['state'] == 'done' for j in J), rep['summary'])
os.remove(outs[0]); os.remove(outs[0] + '.meta.json')                           # delete a completed output
with open(outs[1], 'r+b') as fh: fh.seek(300); fh.write(b'\xff' * 32)            # corrupt a completed output
rep, _ = rec(root, jf, env)
check('reconcile: deleted output -> that job requeued', rep['jobs'][J[0]]['verify'] == 'missing' and st(root, J[0])['state'] == 'requeued')
check('reconcile: corrupted output -> that job requeued', rep['jobs'][J[1]]['verify'] == 'corrupt' and st(root, J[1])['state'] == 'requeued')
check('reconcile: intact jobs untouched (state done, same attempt)', all(st(root, j)['state'] == 'done' and st(root, j)['attempt'] == 1 for j in J[2:]))
check('reconcile is check-only: no quarantine/recompute by itself', not os.path.exists(outs[0]) and not any('.invalid-' in f for f in os.listdir(raw)))
worker(root, jf, env, runner=os.path.join(HERE, 'dz.py'), timeout=900)
check('after reconcile the worker re-ran only the requeued jobs (attempt 2)', [st(root, j)['attempt'] for j in J] == [2, 2, 1, 1]
      and all(st(root, j)['state'] == 'done' for j in J) and [os.path.getmtime(o) for o in outs[2:]] == mt[2:])
check('recomputed outputs equal the originals bitwise; corrupt file quarantined', all(np.array_equal(np.load(o)['A'], r_) for o, r_ in zip(outs, ref))
      and any(f.startswith('dz-eq_truth_L32.npz.invalid-') for f in os.listdir(raw)))
rep, _ = rec(root, jf, env); check('reconcile after repair: all valid', all(rep['jobs'][j]['verify'] == 'valid' for j in J))
# a valid output of ANOTHER job at this job's path -> failed (not retryable), not requeued
shutil.copy(outs[0], outs[3]); shutil.copy(outs[0] + '.meta.json', outs[3] + '.meta.json')
rep, _ = rec(root, jf, env); s = st(root, J[3])
check('reconcile: other job\'s file at the path -> failed, not retryable', rep['jobs'][J[3]]['verify'] == 'mismatch' and s['state'] == 'failed' and not s['retryable'])
# locked: RESULTS_LOCKED -> report only
open(os.path.join(root, 'RESULTS_LOCKED'), 'w').write('analysis frozen\n'); os.remove(outs[2])
rep, _ = rec(root, jf, env)
check('reconcile: damaged output of a LOCKED job reported, not requeued', rep['jobs'][J[2]]['verify'] == 'missing' and
      rep['jobs'][J[2]]['action'].startswith('LOCKED') and st(root, J[2])['state'] == 'done')
# train job with a done dependant is locked (retraining would change the model identity); stub runner for verify
J2 = ['train 2', 'eq C4r5h2 2 32 192 6000 72000', 'train 3']; root2, jf2, env2 = setup('reconcile_train', J2, {'verify_train_2': [10], 'verify_train_3': [10]})
worker(root2, jf2, env2); rep, _ = rec(root2, jf2, env2, runner=os.path.join(HERE, 'test_worker_stub.py'))
check('reconcile: train with done dependant LOCKED; train without dependant requeued',
      rep['jobs']['train 2']['action'].startswith('LOCKED') and st(root2, 'train 2')['state'] == 'done' and st(root2, 'train 3')['state'] == 'requeued')

shutil.rmtree(TMP, ignore_errors=True)
print('ALL PASS' if not fails else f'FAILED: {fails}'); sys.exit(1 if fails else 0)
