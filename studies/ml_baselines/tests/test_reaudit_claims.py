"""Audit re-audit R3-02 (2026-10-19): REAL processes, CPU, tiny fixture.

1. A real runner worker is SIGKILLed while its real job process (child) is computing a rollout: the child disappears
   (PR_SET_PDEATHSIG), a second worker reclaims at once (both pids gone, same host), resumes from the checkpoint, and
   the output arrays are bitwise equal to an uninterrupted in-process run; the old claim is archived and the new claim
   carries the attempt history; exactly two attempts, two distinct tokens, one writer at a time.
2. A real worker is SIGSTOPped while its child keeps computing (heartbeat stops): no other worker reclaims the job
   (in-process try_take with an expired heartbeat, and a real second worker process); after SIGCONT the original
   attempt finishes, attempt count 1, arrays bitwise equal. Audit's counterexample (dead worker pid + live child) is
   also refused, and a reused pid (same pid, other start time) is not mistaken for the owner.
3. Fencing: a worker whose claim is taken over kills its own child (exact pid) and never writes the new owner's state;
   a job process whose token is no longer the claim's exits 76 at its next checkpoint without writing; ops.fence
   blocks checkpoint / final / json writes and invalidation in-process.
4. Host pinning: another host's running or failed claim is never reclaimed (heartbeat age irrelevant); release needs
   --owner-host-dead; a checkpoint written under another host is refused (cross-host resume refused, recorded).
"""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent; MLB = HERE.parent
sys.path.insert(0, str(MLB)); sys.path.insert(0, str(HERE))
import fixtures  # noqa: E402
import mlb  # noqa: E402
import runner  # noqa: E402
from mlblib import ckstate, numerics, ops  # noqa: E402

PY = sys.executable
ENV = dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
for _k in ('MLB_CLAIM_STATE', 'MLB_CLAIM_TOKEN', 'MLB_FAULT', 'MLB_PAUSE'):
    ENV.pop(_k, None)
SLOW = dict(MLB_PAUSE='step:0.6', MLB_CKPT_EVERY_STEPS='2')


def wargs(out, *extra):
    return [PY, '-B', str(MLB / 'runner.py'), 'worker', '--out', str(out), '--gpu', 'cpu', '--idle-exit', '--poll', '0.2', '--hb-s', '0.3',
            '--backoff-s', '0'] + list(extra)


def events(out):
    p = Path(out) / 'queue' / 'events.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def wait_for(cond, timeout=180., dt=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = cond()
        if v:
            return v
        time.sleep(dt)
    raise AssertionError('timeout waiting for condition')


def ck_k(out, rel_stem, base='s0'):
    """Step index of the newest checkpoint generation. Checkpoint.save briefly moves latest -> prev before writing the
    new latest, so a reader can see no latest meta for a moment: then the prev meta is used (test harness only)."""
    w = Path(out) / base / 'work'
    for _ in range(20):
        for m in (w / f'{rel_stem}.ckpt.pt.meta.json', w / f'{rel_stem}.ckpt.prev.pt.meta.json'):
            try:
                return json.loads(m.read_text())['k']
            except Exception:   # noqa: BLE001
                pass
        time.sleep(0.05)
    return None


def arrays(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def same(a, b):
    return set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = Path(cls.tmp.name)
        cls.cfg = fixtures.tiny_cfg(cls.root, families=('dilres',), seeds=(1,)); cls.cp = fixtures.write_cfg(cls.root, cls.cfg)
        ref = cls.root / 'ref'; c, _ = mlb.load_cfg(cls.cp, ref)   # uninterrupted in-process reference
        for p in c['noise_grid']:
            mlb.stage_select(c, ref, 0, 'dilres_s1', f'0.002,2,{p:g}')
        mlb.stage_build(c, ref, 0, 'dilres_s1')
        for part in mlb.i5_parts(c, 0):
            mlb.stage_i5roll(c, ref, 0, 'dilres_s1', part)
        cls.ref = ref

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fresh(self, name):
        out = self.root / name
        subprocess.run([PY, '-B', str(MLB / 'runner.py'), 'plan', '--cfg', str(self.cp), '--out', str(out)], check=True, env=ENV,
                       capture_output=True)
        n = sum(1 for j in runner.Q(out).plan()['jobs'] if j['kind'] in ('select', 'build'))
        r = subprocess.run(wargs(out, '--max-jobs', str(n)), env=ENV, capture_output=True, text=True, timeout=900)
        self.assertEqual(runner.Q(out).state('s0_build_dilres_s1')['state'], 'done', r.stderr[-2000:])
        return out


@unittest.skipUnless(fixtures.ON_CPU, fixtures.CPU_ONLY)
@unittest.skipUnless(fixtures.LONG, fixtures.LONG_ONLY)   # real worker / job processes: minutes on CPU
class TestSigkillWorkerWithLiveChild(Base):
    def test_sigkill_child_dies_second_worker_resumes_bitwise(self):
        out = self.fresh('kill'); q = runner.Q(out); jid = 's0_i5_dilres_s1_eq16'
        wb = subprocess.Popen(wargs(out, '--max-jobs', '1'), env=dict(ENV, **SLOW), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            st = wait_for(lambda: (q.state(jid) or {}).get('child_pid') and q.state(jid))
            self.assertEqual(st['worker_pid'], wb.pid)
            child = st['child_pid']; cstart = st['child_start']
            self.assertTrue(runner.pid_alive(child, cstart))
            wait_for(lambda: (ck_k(out, 'dilres_s1_eq_L16') or 0) >= 4)
            os.kill(wb.pid, signal.SIGKILL); wb.wait(timeout=30)            # the WORKER only, exact pid
        finally:
            if wb.poll() is None:
                wb.kill(); wb.wait()
        t_kill = time.time()
        wait_for(lambda: not runner.pid_alive(child, cstart), timeout=20)    # PR_SET_PDEATHSIG: the child died with it
        t_child_gone = time.time(); k_at_kill = ck_k(out, 'dilres_s1_eq_L16')
        time.sleep(2.0)
        self.assertEqual(ck_k(out, 'dilres_s1_eq_L16'), k_at_kill)          # nobody is writing any more
        self.assertEqual(q.state(jid)['state'], 'running')                    # stale claim left behind by the SIGKILL
        r = subprocess.run(wargs(out, '--max-jobs', '1'), env=ENV, capture_output=True, text=True, timeout=900)
        st2 = q.state(jid)
        self.assertEqual(st2['state'], 'done', r.stderr[-2000:]); self.assertEqual(st2['attempts'], 2)
        self.assertNotEqual(st2['token'], st['token'])
        self.assertEqual([h['token'] for h in st2['history']], [st['token']])   # attempt history carried
        hist = [d for d in q.hist.iterdir() if d.name.startswith(jid + '.')]
        self.assertEqual(len(hist), 1); self.assertEqual(json.loads((hist[0] / 'state.json').read_text())['token'], st['token'])
        ev = [e for e in events(out) if e.get('job') == jid]
        self.assertEqual([e['event'] for e in ev], ['claimed', 'archived', 'claimed', 'done'])
        self.assertIn('worker pid', ev[1]['reason']); self.assertIn('gone', ev[1]['reason'])
        sc = json.loads((out / 's0' / 'pred' / 'dilres_s1_eq_L16.npz.sidecar.json').read_text())
        self.assertGreater(sc['run']['resumed_from'], 0); self.assertEqual(len(sc['run']['segments']), 2)
        self.assertIn(sc['run']['resumed_from'], (k_at_kill, (k_at_kill or 0) - 2) if k_at_kill else (sc['run']['resumed_from'],))
        self.assertTrue(same(arrays(out / 's0' / 'pred' / 'dilres_s1_eq_L16.npz'), arrays(self.ref / 's0' / 'pred' / 'dilres_s1_eq_L16.npz')))
        log = (out / 'logs' / f'{jid}.log').read_text()
        self.assertEqual(log.count('===== '), 2)                             # exactly two runs of the job, never concurrent
        print(f'\nSIGKILL: child gone {t_child_gone - t_kill:.2f}s after the worker kill; resumed from k={k_at_kill}; bitwise equal')


@unittest.skipUnless(fixtures.ON_CPU, fixtures.CPU_ONLY)
@unittest.skipUnless(fixtures.LONG, fixtures.LONG_ONLY)   # real worker / job processes: minutes on CPU
class TestStoppedWorkerNotReclaimed(Base):
    def test_sigstop_worker_live_child_no_reclaim(self):
        out = self.fresh('stop'); q = runner.Q(out); jid = 's0_i5_dilres_s1_eq16'
        wd = subprocess.Popen(wargs(out, '--max-jobs', '1'), env=dict(ENV, **SLOW), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            st = wait_for(lambda: (q.state(jid) or {}).get('child_pid') and q.state(jid))
            wait_for(lambda: (ck_k(out, 'dilres_s1_eq_L16') or 0) >= 2)
            os.kill(wd.pid, signal.SIGSTOP)
            k0 = ck_k(out, 'dilres_s1_eq_L16'); time.sleep(2.5)
            hb_age = time.time() - q.state(jid)['heartbeat_epoch']
            self.assertGreater(hb_age, 2.0)                                       # heartbeat is stale ...
            self.assertTrue(runner.pid_alive(st['child_pid'], st['child_start']))  # ... the child is alive and computing
            wait_for(lambda: (ck_k(out, 'dilres_s1_eq_L16') or 0) > k0, timeout=20)   # the child keeps computing
            w = runner.Worker(out, 'cpu', stale_s=1., idle_exit=True)
            job = next(j for j in q.plan()['jobs'] if j['id'] == jid)
            self.assertIsNone(w.try_take(job))                                    # expired heartbeat alone never frees it
            r = subprocess.run(wargs(out, '--stale-s', '1', '--max-jobs', '1'), env=ENV, capture_output=True, text=True, timeout=900)
            self.assertFalse([e for e in events(out) if e.get('job') == jid and e['event'] in ('archived', 'claimed') and e.get('pid') != wd.pid],
                             r.stderr[-1500:])
            self.assertEqual(q.state(jid)['token'], st['token'])
        finally:
            os.kill(wd.pid, signal.SIGCONT)
        wd.wait(timeout=600)
        st2 = q.state(jid); self.assertEqual(st2['state'], 'done'); self.assertEqual(st2['attempts'], 1); self.assertEqual(st2['token'], st['token'])
        self.assertTrue(same(arrays(out / 's0' / 'pred' / 'dilres_s1_eq_L16.npz'), arrays(self.ref / 's0' / 'pred' / 'dilres_s1_eq_L16.npz')))

    def test_audit_counterexample_dead_worker_live_child_and_pid_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d); q = runner.Q(out); q.claims.mkdir(parents=True); w = runner.Worker(out, 'cpu', idle_exit=True)
            child = subprocess.Popen([PY, '-c', 'import time; time.sleep(60)'])
            try:
                os.mkdir(q.claims / 'a')   # Audit: dead worker pid, live child, fresh heartbeat
                runner.wjson(q.claims / 'a' / 'state.json', dict(state='running', host=socket.gethostname(), worker_pid=99999999,
                                                                  child_pid=child.pid, heartbeat_epoch=time.time(), attempts=1, oom=0))
                self.assertIsNone(w.try_take(dict(id='a'))); self.assertIsNone(child.poll())
                runner.wjson(q.claims / 'a' / 'state.json', dict(state='running', host=socket.gethostname(), worker_pid=99999999,   # and an
                                                                  child_pid=child.pid, child_start=runner.proc_info(child.pid)[0],   # old heartbeat
                                                                  heartbeat_epoch=0, attempts=1, oom=0))
                self.assertIsNone(w.try_take(dict(id='a')))
                os.mkdir(q.claims / 'b')   # a live pid with ANOTHER start time is a reused pid, not the owner
                runner.wjson(q.claims / 'b' / 'state.json', dict(state='running', host=socket.gethostname(), worker_pid=child.pid, worker_start='1',
                                                                  child_pid=99999998, heartbeat_epoch=time.time(), attempts=1, oom=0))
                got = w.try_take(dict(id='b')); self.assertIsNotNone(got); self.assertEqual(got['attempts'], 2)
                self.assertIsNone(child.poll())   # nothing was killed
            finally:
                child.terminate(); child.wait()


@unittest.skipUnless(fixtures.ON_CPU, fixtures.CPU_ONLY)
@unittest.skipUnless(fixtures.LONG, fixtures.LONG_ONLY)   # real worker / job processes: minutes on CPU
class TestFencing(Base):
    def test_worker_that_lost_its_claim_kills_own_child_and_writes_nothing(self):
        out = self.fresh('fence'); q = runner.Q(out); jid = 's0_i5_dilres_s1_eq16'
        wf = subprocess.Popen(wargs(out, '--max-jobs', '1'), env=dict(ENV, **SLOW), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            st = wait_for(lambda: (q.state(jid) or {}).get('child_pid') and q.state(jid))
            wait_for(lambda: (ck_k(out, 'dilres_s1_eq_L16') or 0) >= 2)
            fake = dict(st, token='0' * 32, worker_pid=99999999, note='TEST: another attempt owns this claim now')
            runner.wjson(q.claims / jid / 'state.json', fake)                    # simulated split-brain takeover
            wait_for(lambda: not runner.pid_alive(st['child_pid'], st['child_start']), timeout=30)
            k1 = ck_k(out, 'dilres_s1_eq_L16'); wf.wait(timeout=60)
        finally:
            if wf.poll() is None:
                wf.kill(); wf.wait()
        time.sleep(1.0)
        self.assertEqual(json.loads((q.claims / jid / 'state.json').read_text()), json.loads(json.dumps(fake)))   # never overwritten
        self.assertEqual(ck_k(out, 'dilres_s1_eq_L16'), k1)
        self.assertFalse((out / 's0' / 'pred' / 'dilres_s1_eq_L16.npz').exists())
        self.assertTrue(any(e['event'] == 'lost_ownership' and e.get('job') == jid for e in events(out)))

    def test_job_process_fenced_exit_76(self):
        out = self.fresh('fence2'); sp = self.root / 'fence2_state.json'
        runner.wjson(sp, dict(state='running', token='A' * 32))
        env = dict(ENV, **SLOW, MLB_CLAIM_STATE=str(sp), MLB_CLAIM_TOKEN='A' * 32)
        p = subprocess.Popen([PY, '-B', str(MLB / 'mlb.py'), 'i5roll', '--k', '0', '--method', 'dilres_s1', '--part', 'eq16', '--cfg',
                              str(self.cp), '--out', str(out)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wait_for(lambda: (ck_k(out, 'dilres_s1_eq_L16') or 0) >= 2)
        runner.wjson(sp, dict(state='running', token='B' * 32)); k1 = ck_k(out, 'dilres_s1_eq_L16')
        o, _ = p.communicate(timeout=120)
        self.assertEqual(p.returncode, ops.EXIT_FENCED, o[-1500:]); self.assertIn('FENCED', o)
        self.assertEqual(ck_k(out, 'dilres_s1_eq_L16'), k1); self.assertFalse((out / 's0' / 'pred' / 'dilres_s1_eq_L16.npz').exists())

    def test_fence_blocks_every_commit_in_process(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); sp = d / 'state.json'; sp.write_text(json.dumps(dict(state='running', token='X')))
            with patch.dict(os.environ, {'MLB_CLAIM_STATE': str(sp), 'MLB_CLAIM_TOKEN': 'Y'}):
                ck = ckstate.Checkpoint(d / 'w' / 'j.ckpt.pt', dict(j=1), d)
                for f in (lambda: ck.save(dict(k=1)), lambda: ops.write_final_npz(d / 'f.npz', dict(a=np.zeros(2)), dict(j=1)),
                          lambda: ops.atomic_write_json(d / 'x.json', {}), lambda: ops.invalidate([sp], 'x', d)):
                    with self.assertRaises(ops.FencedError):
                        f()
                self.assertEqual(sorted(p.name for p in d.rglob('*')), ['state.json'])
            with patch.dict(os.environ, {'MLB_CLAIM_STATE': str(sp), 'MLB_CLAIM_TOKEN': 'X'}):
                ops.atomic_write_json(d / 'x.json', {}); self.assertTrue((d / 'x.json').exists())   # owner may write
            sp.write_text(json.dumps(dict(state='done', token='X')))
            with patch.dict(os.environ, {'MLB_CLAIM_STATE': str(sp), 'MLB_CLAIM_TOKEN': 'X'}):
                with self.assertRaises(ops.FencedError):   # a finished claim no longer authorises commits
                    ops.atomic_write_json(d / 'y.json', {})


class TestHostPinning(unittest.TestCase):
    def test_other_host_claims_never_reclaimed_release_and_checkpoint_refused(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d); q = runner.Q(out); q.claims.mkdir(parents=True); w = runner.Worker(out, 'cpu', stale_s=1., backoff_s=0.)
            for jid, st in (('r', dict(state='running', host='otherhost', worker_pid=1, heartbeat_epoch=0, attempts=1, oom=0)),
                            ('f', dict(state='failed', host='otherhost', rc=1, oom_class=False, attempts=1, oom=0, ended_epoch=0))):
                os.mkdir(q.claims / jid); runner.wjson(q.claims / jid / 'state.json', st)
                self.assertIsNone(w.try_take(dict(id=jid)), jid)
            self.assertTrue(any(e['event'] == 'pinned_to_other_host' for e in events(out)))
            with self.assertRaises(RuntimeError):
                runner.release(out, 'r', 'test')
            self.assertTrue(runner.release(out, 'r', 'test: owner host decommissioned', owner_host_dead=True))
            got = w.try_take(dict(id='r')); self.assertEqual(got['attempts'], 2); self.assertEqual(got['history'][0]['host'], 'otherhost')
            # checkpoint of another host: refused (identity differs), moved to invalidated/ with a record
            ident = dict(job=1, env=numerics.env_ident()); ck = ckstate.Checkpoint(out / 'w' / 'j.ckpt.pt', ident, out); ck.save(dict(k=3))
            with patch.object(numerics.socket, 'gethostname', return_value='otherhost'):
                ident2 = dict(job=1, env=numerics.env_ident())
            self.assertNotEqual(ident, ident2)
            self.assertIsNone(ckstate.Checkpoint(out / 'w' / 'j.ckpt.pt', ident2, out).load())
            self.assertIn('identity differs', (out / 'invalidated' / 'INVALIDATED.jsonl').read_text())


if __name__ == '__main__':
    unittest.main()
