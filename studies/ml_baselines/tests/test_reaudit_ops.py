"""Internal audit 2026-10-20 (audit/reaudit2_20261020/N3_independent_audit.md): N-1 S5 per claim, N-3 run
provenance in every output, N-4 S5 basis ledger file, N-5 net == selected candidate weights, R-OPS-01 per-card flock +
free-memory admission before the claim (CPU: memory queries monkeypatched, flock races between real processes)."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent; MLB = HERE.parent
sys.path.insert(0, str(MLB)); sys.path.insert(0, str(HERE))
import fixtures  # noqa: E402
import mlb  # noqa: E402
import runner  # noqa: E402
from h2hlib import lock  # noqa: E402

PY = sys.executable
T0 = 1e9


def gpu_plan(d, n=3, mem=2.):
    q = runner.Q(d); q.q.mkdir(parents=True); q.hist.mkdir(); q.claims.mkdir()
    jobs = [dict(id=f'g{i}', args=['i5roll'], deps=[], kind='i5roll', gpu=True, mem_GiB=mem) for i in range(n)]
    (q.q / 'plan.json').write_text(json.dumps(dict(cfg='x', out=str(d), jobs=jobs)))
    return q


def add_hist(q, jid, h, tag):
    p = q.hist / f'{jid}.{tag}.1.1'; p.mkdir()
    (p / 'state.json').write_text(json.dumps(dict(job=jid, state='failed', gpu='0', started_epoch=T0, ended_epoch=T0 + h * 3600, attempts=1)))


def events(q):
    p = q.q / 'events.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


HOLD = '''import sys, time, json, os
sys.path.insert(0, %r); import runner
lk = runner.CardLock(sys.argv[1], sys.argv[5] if len(sys.argv) > 5 else 'host_GPU-test'); t_go = float(sys.argv[2])
while time.time() < t_go: time.sleep(0.001)
ok = lk.acquire(dict(who=sys.argv[3])); print(json.dumps(dict(who=sys.argv[3], ok=ok, t=time.time())), flush=True)
if ok: time.sleep(float(sys.argv[4]))
''' % str(MLB)


@unittest.skipUnless(runner.S5_FILE.exists(), 'cluster operations code not released (GPU-hour budget record S5_STOP_LIMIT.json and its ledger)')
class TestS5PerClaim(unittest.TestCase):
    def test_auditor_case_three_jobs_now_two(self):
        """Start 5000 h (limit 5209.2), each job adds 150 h: g0 (5000), g1 (5150) claimed, g2 (5300) refused."""
        with tempfile.TemporaryDirectory() as d:
            q = gpu_plan(d); add_hist(q, 'g0', 5000., 'old'); ran = set(); seen = []

            def fake_run(s, job, st):
                add_hist(q, job['id'], 150., f'r{len(ran)}'); ran.add(job['id']); return 0
            orig = runner.usage

            def spy(out, quiet=False):
                u = orig(out, quiet=True); seen.append(round(u['gpu_h'], 1)); return u
            w = runner.Worker(d, '0', idle_exit=True)
            with patch.object(runner, 'gpu_uuid', lambda g: 'GPU-test'), patch.object(runner.Worker, 'admit', lambda s, j: True), \
                    patch.object(runner.Worker, 'revalidate', lambda *a, **k: 0), patch.object(runner.Worker, 'check', lambda s, j: j['id'] in ran), \
                    patch.object(runner.Worker, 'run', fake_run), patch.object(runner, 'usage', spy):
                w.one_pass()
            claimed = [e['job'] for e in events(q) if e['event'] == 'claimed']
            self.assertEqual(claimed, ['g0', 'g1'], (claimed, seen)); self.assertEqual(seen, [5000., 5150., 5300.])
            self.assertTrue(any(e['event'] == 's5_stop' for e in events(q)))
            self.assertAlmostEqual(orig(d, quiet=True)['gpu_h'], 5300., 6)   # at most one job past the limit, never a pass

    def test_ledger_file_named_and_checked(self):
        d = json.loads(runner.S5_FILE.read_text())
        self.assertEqual(d['ledger_file'], 'studies/ml_baselines/cost_ledger_r1_20261019.json'); self.assertEqual(runner.s5_limit(), 5209.2)
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / 'S5.json'
            f.write_text(json.dumps(dict(d, ledger_file='studies/ml_baselines/cost_ledger.json')))   # the old, wrong reference
            with patch.object(runner, 'S5_FILE', f), self.assertRaises(RuntimeError):
                runner.s5_limit()
            with patch.object(runner, 'S5_LEDGER_SHA', '0' * 64):   # the named file must have the recorded sha
                with self.assertRaises(RuntimeError):
                    runner.s5_limit()


class TestAdmissionAndCardLock(unittest.TestCase):
    def worker(self, d, **kw):
        return runner.Worker(d, '0', idle_exit=True, **kw)

    def ctx(self, free_mib, cached=0.):
        return [patch.object(runner, 'gpu_uuid', lambda g: 'GPU-test'), patch.object(runner, 'gpu_free_mib', lambda g: free_mib),
                patch.object(runner, 'own_cached_gib', lambda: cached), patch.object(runner.Worker, 'revalidate', lambda *a, **k: 0),
                patch.object(runner, 'usage', lambda out, quiet=False: dict(stop=False, gpu_h=0., limit_gpu_h=5209.2)),
                patch.object(runner.Worker, 'check', lambda s, j: True)]   # a claimed job is immediately 'already valid'

    def run_pass(self, d, free_mib, cached=0.):
        cs = self.ctx(free_mib, cached)
        for c in cs:
            c.start()
        try:
            return self.worker(d).one_pass()
        finally:
            for c in reversed(cs):
                c.stop()

    def test_memory_wait_uses_no_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            q = gpu_plan(d, n=1, mem=2.)
            self.assertFalse(self.run_pass(d, free_mib=5.9 * 1024))          # 5.9 < 2 + 4 GiB headroom: wait, no claim
            self.assertIsNone(q.state('g0')); ev = events(q)
            self.assertTrue(any(e['event'] == 'not_admitted' and e['need_GiB'] == 6. for e in ev)); self.assertFalse(any(e['event'] == 'claimed' for e in ev))
            self.assertTrue(self.run_pass(d, free_mib=4. * 1024, cached=2.))  # device free + own reserved-unallocated cache
            st = q.state('g0'); self.assertEqual(st['state'], 'done'); self.assertEqual(st['attempts'], 1)

    def test_busy_card_skipped_without_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            q = gpu_plan(d, n=1); go = time.time() + 1.5
            key = f'{os.uname().nodename}_GPU-test'   # the key this host's worker uses for the (patched) card UUID
            holder = subprocess.Popen([PY, '-c', HOLD, str(q.q / 'cardlocks'), str(go), 'other_worker', '6', key], stdout=subprocess.PIPE, text=True)
            try:
                time.sleep(2.5)                                                # the holder has the card now
                self.assertFalse(self.run_pass(d, free_mib=40 * 1024))
                self.assertIsNone(q.state('g0')); self.assertTrue(any(e['event'] == 'card_busy' for e in events(q)))
            finally:
                holder.wait(timeout=30)
            self.assertTrue(json.loads(holder.stdout.readline())['ok'])
            self.assertTrue(self.run_pass(d, free_mib=40 * 1024)); self.assertEqual(q.state('g0')['attempts'], 1)
            lk = runner.CardLock(q.q / 'cardlocks', key); self.assertTrue(lk.acquire()); lk.release()   # released after the job

    def test_two_process_flock_race(self):
        with tempfile.TemporaryDirectory() as d:
            for rnd in range(3):
                go = time.time() + 1.5
                ps = [subprocess.Popen([PY, '-c', HOLD, d, str(go), f'w{i}', '1.5'], stdout=subprocess.PIPE, text=True) for i in range(2)]
                res = [json.loads(p.communicate(timeout=60)[0].strip()) for p in ps]
                self.assertEqual(sum(r['ok'] for r in res), 1, (rnd, res))       # exactly one holder at a time
            lk = runner.CardLock(d, 'host_GPU-test'); self.assertTrue(lk.acquire()); lk.release()

    def test_lock_inherited_by_job_process(self):
        """The job process inherits the locked descriptor: the card stays locked while an orphaned job is alive."""
        with tempfile.TemporaryDirectory() as d:
            code = ('import sys, subprocess, os, time; sys.path.insert(0, %r); import runner\n'
                    'lk = runner.CardLock(sys.argv[1], "host_GPU-test"); assert lk.acquire()\n'
                    'c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(6)"], pass_fds=(lk.fd,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n'
                    'print(c.pid, flush=True); os._exit(0)\n') % str(MLB)
            p = subprocess.run([PY, '-c', code, d], capture_output=True, text=True, timeout=60); child = int(p.stdout.split()[0])
            self.assertTrue(runner.pid_alive(child))
            self.assertFalse(runner.CardLock(d, 'host_GPU-test').acquire())   # parent gone, child alive -> still locked
            t0 = time.time()
            while runner.pid_alive(child) and time.time() - t0 < 20:
                time.sleep(0.1)
            time.sleep(0.2); lk = runner.CardLock(d, 'host_GPU-test'); self.assertTrue(lk.acquire()); lk.release()

    def test_worker_passes_lock_fd_to_job(self):
        w = runner.Worker('/nonexistent', 'cpu'); src = Path(runner.__file__).read_text()
        self.assertIn('pass_fds=(s.card.fd,)', src); self.assertIsNone(w.card)


@unittest.skipUnless(fixtures.ON_CPU, fixtures.CPU_ONLY)
class TestProvenanceAndNetWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = Path(cls.tmp.name)
        cls.cfg = fixtures.tiny_cfg(cls.root, families=('dilres',), seeds=(1,)); cp = fixtures.write_cfg(cls.root, cls.cfg)
        cls.out = cls.root / 'o'; c, _ = mlb.load_cfg(cp, cls.out); cls.c = c
        with patch.dict(os.environ, {'H2H_DEVICE': 'cpu'}):
            for p in c['noise_grid']:
                mlb.stage_select(c, cls.out, 0, 'dilres_s1', f'0.002,2,{p:g}')
            mlb.stage_build(c, cls.out, 0, 'dilres_s1'); mlb.stage_i5roll(c, cls.out, 0, 'dilres_s1', 'eq16')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_env_recorded_in_every_output(self):
        pred = self.out / 's0' / 'pred'; host = os.uname().nodename
        sc = json.loads((pred / 'dilres_s1_eq_L16.npz.sidecar.json').read_text())
        for e in [sc['env']] + [g['env'] for g in sc['run']['segments']]:
            self.assertEqual(e['host'], host); self.assertIn('torch', e); self.assertIn('runtime', e); self.assertIn('dev', e)
        self.assertEqual(sc['runtime_declared'], mlb.NUM.RUNTIME)
        man = json.loads((pred / 'net_dilres_s1.manifest.json').read_text()); self.assertEqual(man['env']['host'], host)
        self.assertEqual(man['runtime_declared'], mlb.NUM.RUNTIME)
        for mk in (pred / 'sel_dilres_s1').rglob('*.identity.json'):
            self.assertEqual(json.loads(mk.read_text())['trained']['env']['host'], host, mk)

    def test_net_must_equal_selected_candidate(self):
        pred = self.out / 's0' / 'pred'; net = pred / 'net_dilres_s1.pt'; mp = pred / 'net_dilres_s1.manifest.json'
        self.assertEqual(mlb.net_problems(self.c, self.out, 0, 'dilres_s1'), [])
        man = json.loads(mp.read_text()); good_net, good_man = net.read_bytes(), mp.read_text()
        other = next(f for f in (pred / 'sel_dilres_s1').rglob('cand_*.pt') if str(f.relative_to(pred)) != man['chosen_candidate'])
        import torch
        sd = torch.load(net, map_location='cpu'); k0 = sorted(sd)[0]; sd[k0] = sd[k0] + 1e-3
        try:   # (a) other weights with a consistent net hash in the manifest: the hash check alone would pass
            torch.save(sd, net); mp.write_text(json.dumps(dict(man, net_sha256=lock.sha256(net))))
            bad = mlb.net_problems(self.c, self.out, 0, 'dilres_s1')
            self.assertTrue(any('net weights differ from the selected candidate' in b for b in bad), bad)
            self.assertFalse(any('net hash differs' in b for b in bad), bad)
            net.write_bytes(good_net)   # (b) manifest names another candidate file
            mp.write_text(json.dumps(dict(man, chosen_candidate=str(other.relative_to(pred)))))
            self.assertTrue(any('does not name the chosen candidate' in b for b in mlb.net_problems(self.c, self.out, 0, 'dilres_s1')))
        finally:
            net.write_bytes(good_net); mp.write_text(good_man)
        self.assertEqual(mlb.net_problems(self.c, self.out, 0, 'dilres_s1'), [])


if __name__ == '__main__':
    unittest.main()
