"""N3-04 fault injection THROUGH THE REAL RUNNER (runner.py worker -> mlb.py subprocesses, CPU, tiny fixture):
the job processes are killed (os._exit(137), like SIGKILL) during burn, during record, before the final tensor save,
before the sidecar and right after the lock, and hit by a simulated allocator OOM; the runner retries, the jobs resume
from their checkpoints, and every output is bitwise equal (arrays) to an uninterrupted in-process run with the same
device / RNG / code. Also: dead worker (stale claim) recovery, completed jobs not recomputed, corrupted output
detected by reconcile and recomputed, lock-after refusal of production jobs, score waits for the external truth."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent; MLB = HERE.parent
sys.path.insert(0, str(MLB)); sys.path.insert(0, str(HERE))
import fixtures  # noqa: E402
import mlb  # noqa: E402
import runner  # noqa: E402
from h2hlib import lock  # noqa: E402

PY = sys.executable
FAULTS = 'burn_mid,record_mid,before_final_save,before_sidecar,after_lock,oom_roll'


def npz_arrays(base):
    return {str(p.relative_to(base)): {k: v for k, v in np.load(p).items()} for p in sorted((base).rglob('pred/*.npz')) if 'invalidated' not in p.parts}


def same_arrays(a, b):
    return set(a) == set(b) and all(set(a[f]) == set(b[f]) and all(np.array_equal(a[f][k], b[f][k]) for k in a[f]) for f in a)


def worker(out, env=None, **kw):
    """One real runner worker process (CPU), until idle."""
    args = [PY, '-B', str(MLB / 'runner.py'), 'worker', '--out', str(out), '--gpu', 'cpu', '--idle-exit', '--poll', '0.2', '--hb-s', '0.5',
            '--backoff-s', '0', '--max-attempts', str(kw.get('max_attempts', 6)), '--stale-s', str(kw.get('stale_s', 900))]
    if kw.get('max_jobs') is not None:
        args += ['--max-jobs', str(kw['max_jobs'])]
    e = dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', **(env or {}))
    return subprocess.run(args, env=e, capture_output=True, text=True, timeout=3600)


def events(out):
    p = Path(out) / 'queue' / 'events.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


@unittest.skipUnless(fixtures.ON_CPU, fixtures.CPU_ONLY)
@unittest.skipUnless(fixtures.LONG, fixtures.LONG_ONLY)   # real worker / job processes: minutes on CPU
class TestRunnerFaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = Path(cls.tmp.name)
        cls.cfg = fixtures.tiny_cfg(cls.root, families=('dilres',), seeds=(1,)); cls.cp = fixtures.write_cfg(cls.root, cls.cfg)
        # uninterrupted reference: the same stages in-process, no checkpoint interruptions
        ref = cls.root / 'ref'; c, _ = mlb.load_cfg(cls.cp, ref)
        for p in c['noise_grid']:
            mlb.stage_select(c, ref, 0, 'dilres_s1', f'0.002,2,{p:g}')
        mlb.stage_build(c, ref, 0, 'dilres_s1')
        for part in mlb.i5_parts(c, 0):
            mlb.stage_i5roll(c, ref, 0, 'dilres_s1', part)
        mlb.stage_i9roll(c, ref, 'dilres_s1')
        cls.ref = npz_arrays(ref)
        # faulted run through the runner
        cls.out = cls.root / 'faulted'
        subprocess.run([PY, '-B', str(MLB / 'runner.py'), 'plan', '--cfg', str(cls.cp), '--out', str(cls.out)], check=True,
                       env=dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES=''))
        t0 = time.time()
        cls.r = worker(cls.out, dict(MLB_FAULT=FAULTS, MLB_FAULT_DIR=str(cls.root / 'faults'), MLB_CKPT_EVERY_STEPS='3'))
        cls.wall = time.time() - t0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_1_all_faults_fired_and_outputs_equal_uninterrupted(self):
        fired = sorted(p.name for p in (self.root / 'faults').iterdir())
        self.assertEqual(fired, sorted(f'fired_{x}' for x in FAULTS.split(',')), self.r.stderr[-3000:])
        st = runner.status(self.out, quiet=True)
        self.assertEqual(st['counts'].get('done'), st['n_jobs'] - 3, st)   # all but s0_score, i9_score, decide
        self.assertEqual(sorted(j['id'] for j in runner.Q(self.out).plan()['jobs'] if (runner.Q(self.out).state(j['id']) or {}).get('state') != 'done'),
                         ['decide', 'i9_score', 's0_score'])                # waiting for the external truth (needs)
        got = npz_arrays(self.out); self.assertTrue(same_arrays(got, self.ref), (sorted(got), sorted(self.ref)))
        ev = events(self.out); rcs = sorted({e.get('rc') for e in ev if e['event'] == 'failed'})
        self.assertEqual(rcs, [75, 137])
        resumed = []
        for sc in (self.out / 's0' / 'pred').glob('*.sidecar.json'):
            run = json.loads(sc.read_text())['run']
            if run['resumed_from'] > 0:
                resumed.append((sc.name, run['resumed_from'], len(run['segments'])))
        self.assertTrue(resumed, 'no job resumed from a checkpoint')
        print('\nfaulted runner wall', round(self.wall, 1), 's; failures', [(e['job'], e.get('rc')) for e in ev if e['event'] == 'failed'], '; resumed', resumed)

    def test_2_lock_once_after_kill(self):
        for t in ('s0', 'i9'):
            self.assertTrue((self.out / t / 'LOCK.json').exists())
            d = lock.sha256(self.out / t / 'LOCK.json'); led = (self.out / t / 'LOCK_LEDGER.txt').read_text().split()
            self.assertEqual(led.count(d), 1)
        self.assertTrue(mlb.our_integrity(self.out / 's0')['ok'])

    def test_3_completed_not_recomputed_and_lost_state(self):
        before = {p: lock.sha256(p) for p in (self.out / 's0' / 'pred').glob('*')if p.is_file()}
        n_ev = len(events(self.out)); worker(self.out)
        self.assertFalse([e for e in events(self.out)[n_ev:] if e['event'] == 'claimed'])   # nothing launched
        q = runner.Q(self.out); q.archive('s0_i5_dilres_s1_eq16', 'test: claim state lost')   # lost state of a done job
        n_ev = len(events(self.out)); worker(self.out)
        ev = [e for e in events(self.out)[n_ev:] if e.get('job') == 's0_i5_dilres_s1_eq16']
        self.assertEqual([e['event'] for e in ev], ['claimed', 'done'])
        self.assertEqual(json.loads((q.claims / 's0_i5_dilres_s1_eq16' / 'state.json').read_text())['reason'], 'outputs already valid (no recomputation)')
        self.assertEqual(before, {p: lock.sha256(p) for p in (self.out / 's0' / 'pred').glob('*') if p.is_file()})

    def test_4_lock_after_refuses_production(self):
        q = runner.Q(self.out); f = self.out / 's0' / 'pred' / 'dilres_s1_eq_L24.npz'; good = f.read_bytes()
        b = bytearray(good); b[len(b) // 2] ^= 0xFF; f.write_bytes(bytes(b))   # damage a LOCKED output
        try:
            q.archive('s0_i5_dilres_s1_eq24', 'test: force re-run attempt after lock')
            worker(self.out); st = q.state('s0_i5_dilres_s1_eq24')
            self.assertEqual(st['state'], 'refused'); self.assertIn('production stages refused', st['reason'])
            self.assertEqual(f.read_bytes(), bytes(b))                # never overwritten by a production stage
            self.assertFalse(mlb.our_integrity(self.out / 's0')['ok'])  # and the lock reports the damage
        finally:
            f.write_bytes(good)


class TestRunnerRecovery(unittest.TestCase):
    """Dead worker, corrupted output before the lock, OOM-only retry budget."""

    @unittest.skipUnless(fixtures.ON_CPU, fixtures.CPU_ONLY)
    @unittest.skipUnless(fixtures.LONG, fixtures.LONG_ONLY)   # real worker / job processes: minutes on CPU
    def test_dead_worker_then_corruption_before_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); cfg = fixtures.tiny_cfg(root, families=('dilres',), seeds=(1,)); cp = fixtures.write_cfg(root, cfg); out = root / 'o'
            env = dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='')
            subprocess.run([PY, '-B', str(MLB / 'runner.py'), 'plan', '--cfg', str(cp), '--out', str(out)], check=True, env=env)
            q = runner.Q(out); q.claims.mkdir(parents=True); jid = 's0_select_dilres_s1_n0_lr0.002_it2'
            os.mkdir(q.claims / jid)   # a worker that died while holding a claim (pid gone, same host)
            runner.wjson(q.claims / jid / 'state.json', dict(job=jid, state='running', host=os.uname().nodename, worker_pid=999999,
                                                              heartbeat_epoch=time.time() - 5, attempts=1, oom=0))
            n_prod = sum(1 for j in q.plan()['jobs'] if j['kind'] in runner.PRODUCTION)
            r = worker(out, max_jobs=n_prod)   # all production jobs, stop before the locks
            self.assertTrue(any(e['event'] == 'archived' and 'stale running claim' in e['reason'] for e in events(out)), r.stderr[-2000:])
            self.assertEqual(q.state(jid)['state'], 'done'); self.assertEqual(q.state(jid)['attempts'], 2)
            self.assertFalse((out / 's0' / 'LOCK.json').exists())
            good = npz_arrays(out)
            f = out / 'i9' / 'pred' / 'dilres_s1_cyc_L16.npz'; b = bytearray(f.read_bytes()); b[len(b) // 2] ^= 0xFF; f.write_bytes(bytes(b))
            rr = subprocess.run([PY, '-B', str(MLB / 'runner.py'), 'reconcile', '--out', str(out)], env=env, capture_output=True, text=True)
            self.assertIn('reconciled 1 jobs', rr.stdout, rr.stderr[-2000:])
            self.assertEqual(q.state('i9_dilres_s1_cyc'), None)        # back to pending (claim archived, history kept)
            worker(out, max_jobs=1)                                     # damaged file moved to invalidated/, job recomputed
            self.assertEqual(q.state('i9_dilres_s1_cyc')['state'], 'done')
            self.assertTrue(same_arrays(npz_arrays(out), good))
            self.assertIn('file sha differs', (out / 'i9' / 'invalidated' / 'INVALIDATED.jsonl').read_text())

    def test_oom_retry_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); cfg = fixtures.tiny_cfg(root, families=('dilres',), seeds=(1,)); cp = fixtures.write_cfg(root, cfg); out = root / 'o'
            env = dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='')
            subprocess.run([PY, '-B', str(MLB / 'runner.py'), 'plan', '--cfg', str(cp), '--out', str(out)], check=True, env=env)
            w = runner.Worker(out, 'cpu', max_attempts=1, max_oom=2)
            st = dict(state='failed', oom_class=True, oom=2, attempts=2, ended_epoch=0)
            q = runner.Q(out); q.claims.mkdir(parents=True); os.mkdir(q.claims / 'x'); runner.wjson(q.claims / 'x' / 'state.json', st)
            self.assertIsNone(w.try_take(dict(id='x')))                     # OOM budget exhausted -> stays failed (visible)
            runner.wjson(q.claims / 'x' / 'state.json', dict(st, oom=1))
            self.assertIsNotNone(w.try_take(dict(id='x')))                  # retried, previous claim archived
            self.assertEqual(len(list(q.hist.iterdir())), 1)

    def test_forbidden_gpu(self):
        if os.uname().nodename != 'nodeB':
            self.assertEqual(runner.FORBIDDEN['nodeB'], {'5'})
        else:
            with self.assertRaises(RuntimeError):
                runner.Worker('/nonexistent', '5')


if __name__ == '__main__':
    unittest.main()
