"""CLI-level runner regression tests (F02/M4, F03/M5): real `python run.py` processes on a tiny config in a temp dir.

Covers: full run + idempotent resume, SIGKILL mid-job and stale-lock reclaim, upstream failure -> blocked + exit 2 (no
ALL_DONE), leaf failure, bounded retry, concurrent workers (each job exactly once), empty / corrupt done marker, config change
refused (exit 4) and accepted with selective invalidation, replaced checkpoint detected.
"""
import os, sys, json, time, signal, shutil, subprocess, tempfile, unittest, threading
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
CUDA = torch.cuda.is_available()


SMOKE = os.path.join(HERE, 'configs', 'smoke.json')      # the smoke configuration is not released (configs/full.json is)
needs_smoke = unittest.skipUnless(os.path.exists(SMOKE), 'smoke configuration not released')


def tiny_cfg(base=SMOKE):
    cfg = json.load(open(base))
    cfg.update(out='out', structures={'rf': [3], 'ar': [1], 'hist': [1], 'hidden': 16, 'rf_mode': 'depth'}, extra_structures=[],
               arms={'nll': {'pool': 'l16'}, 'nllm': {'pool': 'matched'}})
    cfg['select'].update(candidate_arms=['nll', 'nllm'], nll_control={})
    cfg['stageB'] = {'sizes': [32], 'structures': [{'rf': 3, 'ar': 1, 'hist': 1}], 'arms': ['nllm'], 'selected': True}
    cfg['train'].update(iters_pre=5, iters_fine=3)
    return cfg


@needs_smoke
@unittest.skipUnless(CUDA, 'needs a CUDA GPU (runner jobs)')
class TestRunnerCLI(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='fact_runner_')
        self.cfgp = os.path.join(self.d, 'cfg.json')
        json.dump(tiny_cfg(), open(self.cfgp, 'w'))
        self.count = os.path.join(self.d, 'count.txt')

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def env(self, hook=''):
        e = dict(os.environ, FACTORIAL_TEST_COUNT=self.count, FACTORIAL_TEST_HOOK=hook, FACTORIAL_TEST_DIR=self.d)
        return e

    def run_cli(self, *args, hook='', wait=True):
        cmd = [PY, os.path.join(HERE, 'run.py'), self.cfgp, *args]
        if not wait:
            return subprocess.Popen(cmd, env=self.env(hook), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p = subprocess.run(cmd, env=self.env(hook), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        return p.returncode, p.stdout

    def counts(self):
        if not os.path.exists(self.count):
            return {}
        out = {}
        for l in open(self.count).read().split():
            out[l] = out.get(l, 0) + 1
        return out

    def test_full_resume_corrupt_and_replaced(self):
        rc, out = self.run_cli('run', '--no-wait')
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn('ALL_DONE', out)
        n1 = self.counts()
        self.assertTrue(all(v == 1 for v in n1.values()))
        rc, out = self.run_cli('run', '--no-wait')                    # idempotent resume
        self.assertEqual((rc, self.counts()), (0, n1))
        # empty and corrupt markers are not done -> exactly those jobs rerun (outputs identical -> children stay valid)
        ev = [k for k in n1 if k.startswith('eval_') and k.endswith('_L16')][0]
        open(os.path.join(self.d, 'out', 'done', ev + '.json'), 'w').close()
        open(os.path.join(self.d, 'out', 'done', 'ref_val_L24.json'), 'w').write('{not json')
        rc, out = self.run_cli('run', '--no-wait')
        self.assertEqual(rc, 0, out[-2000:])
        n2 = self.counts()
        rerun = {k for k in n2 if n2[k] > n1.get(k, 0)}
        self.assertTrue({ev, 'ref_val_L24'} <= rerun, rerun)
        # replaced checkpoint (same size, other content) -> the fine job is invalid and reruns, restoring the recorded weights
        fine = [k for k in n1 if k.startswith('fine_') and k.endswith('nll_s1')][0]
        f = os.path.join(self.d, 'out', fine, 'net.pt')
        sd = torch.load(f)
        k0 = next(iter(sd))
        sd[k0] = sd[k0] + 1.0
        torch.save(sd, f)
        rc, out = self.run_cli('run', '--no-wait')
        self.assertEqual(rc, 0, out[-2000:])
        self.assertEqual(self.counts()[fine], n2[fine] + 1)
        self.assertFalse(torch.equal(torch.load(f)[k0], sd[k0]))

    def test_sigkill_and_stale_lock_reclaim(self):
        p = self.run_cli('run', '--no-wait', hook='sleep:pre_:120', wait=False)
        t0 = time.time()
        while 'pre_rf3_ar1_h1_w16_s1' not in self.counts() and time.time() - t0 < 300:
            time.sleep(1)
        time.sleep(1)
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        lock = os.path.join(self.d, 'out', 'locks', 'pre_rf3_ar1_h1_w16_s1.lock')
        self.assertTrue(os.path.exists(lock))
        rc, out = self.run_cli('run', '--no-wait')
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn('ALL_DONE', out)
        self.assertEqual(self.counts()['pre_rf3_ar1_h1_w16_s1'], 2)

    def test_upstream_and_leaf_failure_and_bounded_retry(self):
        rc, out = self.run_cli('run', '--no-wait', hook='fail:pre_')
        self.assertEqual(rc, 2, out[-2000:])
        self.assertIn('INCOMPLETE', out)
        self.assertNotIn('ALL_DONE', out)
        rc, out = self.run_cli('list')
        self.assertIn('blocked', out)
        self.assertIn('failed', out)
        # bounded retry: attempts 1 -> 2 with --retry-failed --max-attempts 2, then no further attempt
        self.run_cli('run', '--no-wait', '--retry-failed', '--max-attempts', '2', hook='fail:pre_')
        rc, out = self.run_cli('run', '--no-wait', '--retry-failed', '--max-attempts', '2', hook='fail:pre_')
        self.assertEqual(rc, 2)
        self.assertEqual(self.counts()['pre_rf3_ar1_h1_w16_s1'], 2)
        fi = json.load(open(os.path.join(self.d, 'out', 'failed', 'pre_rf3_ar1_h1_w16_s1.json')))
        self.assertEqual(fi['attempts'], 2)
        # retry that succeeds; then a leaf failure gives exit 2 as well
        rc, out = self.run_cli('run', '--no-wait', '--retry-failed', '--max-attempts', '3', hook='fail:evalsel')
        self.assertEqual(rc, 2, out[-2000:])
        self.assertIn('failed: evalsel_s1_L32', out)
        rc, out = self.run_cli('run', '--no-wait', '--retry-failed', hook='failonce:nothing')
        self.assertEqual(rc, 0, out[-2000:])

    def test_concurrent_workers_and_manifest(self):
        ps = [self.run_cli('run', '--poll', '2', hook='sleep:ref_:3;sleep:fine_:2', wait=False) for _ in range(2)]
        for p in ps:
            p.wait(timeout=900)
            self.assertIn(p.returncode, (0,), p.stdout.read()[-2000:])
        c = self.counts()
        self.assertTrue(all(v == 1 for v in c.values()), c)
        # config change is refused; accepted -> only fine and downstream jobs rerun
        cfg = json.load(open(self.cfgp))
        cfg['train']['iters_fine'] = 4
        json.dump(cfg, open(self.cfgp, 'w'))
        rc, out = self.run_cli('run', '--no-wait')
        self.assertEqual(rc, 4)
        self.assertIn('MANIFEST_MISMATCH', out)
        rc, out = self.run_cli('run', '--no-wait', '--accept-config-change')
        self.assertEqual(rc, 0, out[-2000:])
        c2 = self.counts()
        rerun = {k for k in c2 if c2[k] > c.get(k, 0)}
        self.assertTrue(all(k.startswith(('fine_', 'val_', 'select', 'eval')) for k in rerun), rerun)
        self.assertTrue(any(k.startswith('fine_') for k in rerun))
        self.assertFalse(any(k.startswith(('pre_', 'data', 'ref_', 'truth_')) for k in rerun))


@needs_smoke
@unittest.skipUnless(CUDA, 'needs a CUDA GPU (runner jobs)')
class TestRunnerRound2(TestRunnerCLI):
    """N1 / N7 regressions (round-2 verification)."""

    def test_full_resume_corrupt_and_replaced(self):      # inherited tests are not repeated here
        pass

    def test_sigkill_and_stale_lock_reclaim(self):
        pass

    def test_upstream_and_leaf_failure_and_bounded_retry(self):
        pass

    def test_concurrent_workers_and_manifest(self):
        pass

    def test_invalidate_fine_reruns_nothing_downstream(self):
        rc, out = self.run_cli('run', '--no-wait')
        self.assertEqual(rc, 0, out[-2000:])
        n1 = self.counts()
        fine = [k for k in n1 if k.startswith('fine_') and k.endswith('nll_s1')][0]
        open(os.path.join(self.d, 'out', 'done', fine + '.json'), 'w').close()
        rc, out = self.run_cli('run', '--no-wait')
        self.assertEqual(rc, 0, out[-2000:])
        n2 = self.counts()
        rerun = {k for k in n2 if n2[k] > n1.get(k, 0)}
        # the fine job is deterministic -> same content hash -> its val, select and all evals stay valid (N1)
        self.assertEqual(rerun, {fine}, rerun)
        # a val-config change re-runs every val and select; stage-A evals (ordering-only dependence) never re-run, evalsel
        # re-runs only if the chosen cell changed
        sel0 = json.load(open(os.path.join(self.d, 'out', 'select', 'selection.json')))['chosen']
        cfg = json.load(open(self.cfgp))
        cfg['val']['windows'] = cfg['val']['windows'] + 1
        json.dump(cfg, open(self.cfgp, 'w'))
        rc, out = self.run_cli('run', '--no-wait', '--accept-config-change')
        self.assertEqual(rc, 0, out[-2000:])
        n3 = self.counts()
        rerun = {k for k in n3 if n3[k] > n2.get(k, 0)}
        sel1 = json.load(open(os.path.join(self.d, 'out', 'select', 'selection.json')))['chosen']
        self.assertIn('select', rerun)
        self.assertFalse(any(k.startswith('eval_') for k in rerun), rerun)
        self.assertEqual(any(k.startswith('evalsel') for k in rerun), sel0 != sel1, (sel0, sel1, rerun))

    def test_failed_val_does_not_block_evals_and_maxjobs_code(self):
        rc, out = self.run_cli('run', '--no-wait', '--max-jobs', '2')
        self.assertEqual(rc, 5, out[-1000:])
        self.assertIn('MAX_JOBS_REACHED', out)
        rc, out = self.run_cli('run', '--no-wait', hook='fail:val_rf3_ar1_h1_w16_nllm_s1')
        self.assertEqual(rc, 2, out[-2000:])                          # a failure remains -> INCOMPLETE ...
        st = self.run_cli('list')[1]
        self.assertIn('failed    select', st)                        # P4/A03: select REFUSES while a val is failed
        self.assertIn('select refused', out)
        rc, out = self.run_cli('run', '--no-wait', '--retry-failed', hook='fail:val_rf3_ar1_h1_w16_nllm_s1')
        self.assertEqual(rc, 2, out[-2000:])
        # explicit acceptance: select runs, failed cell excluded, evals not blocked (the val failure itself remains -> 2)
        rc, out = self.run_cli('run', '--no-wait', '--retry-failed', '--accept-failed-vals', hook='fail:val_rf3_ar1_h1_w16_nllm_s1')
        self.assertEqual(rc, 2, out[-2000:])
        st = self.run_cli('list')[1]
        self.assertIn('done      select', st)
        self.assertNotIn('blocked', st)
        sel = json.load(open(os.path.join(self.d, 'out', 'select', 'selection.json')))
        self.assertIn('val_rf3_ar1_h1_w16_nllm_s1', sel['excluded_failed_vals'])
        self.assertTrue(all(l.startswith('done') for l in st.splitlines() if ' eval' in l), st)


NAS_TMP = os.path.join(HERE, 'smoke_out', '.race_tmp')      # lock tests run on the real store filesystem (NAS), not /tmp


def nas_tmpdir():
    os.makedirs(NAS_TMP, exist_ok=True)
    return tempfile.mkdtemp(prefix='race_', dir=NAS_TMP)


def dead_lock(store, name='job'):
    p = store._lp(name)
    with open(p, 'w') as fh:
        json.dump(dict(host=store.host, pid=999999999, pstart='dead', token='dead'), fh)
    return p


class TestOwnershipProtocol(unittest.TestCase):
    """R03 (round 5). Invariant: a worker only removes/renames a file it created under a unique name or acquired atomically.
    Deterministic interleavings copied from the Audit probes (runner_race.py: observe-stale then other worker claims;
    guard_race.py: two workers recovering an expired guard -> here two workers racing through the intent sequencer), plus
    ownership lost during output write, plus O_EXCL / rename atomicity on the NAS path."""

    def setUp(self):
        sys.path.insert(0, HERE)
        import run
        self.run = run
        self.d = nas_tmpdir()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_audit_runner_race(self):
        run = self.run
        a, b = run.Store(self.d), run.Store(self.d)
        p = dead_lock(a)
        events, original = [], a.lock_state

        def observe_then_switch(name):
            state = original(name)
            events.append(['A_observed', state])
            events.append(['B_claimed', b.claim(name)])
            events.append(['B_live_before_A_reclaim', b.lock_state(name)])
            return state
        a.lock_state = observe_then_switch
        agot = a.claim('job')
        self.assertFalse(agot, events)
        self.assertEqual(json.load(open(p))['token'], b.token, events)
        self.assertTrue(b.owner('job') and not a.owner('job'))
        self.assertEqual([x for x in os.listdir(os.path.dirname(p)) if '.stale.' in x], [])   # F5: own stale file removed
        self.assertEqual([x for x in os.listdir(os.path.dirname(p)) if '.intent.' in x], [])     # no intent left behind
        b.release('job')
        self.assertFalse(os.path.exists(p))

    def test_audit_guard_race_equivalent(self):
        """Two workers both observe the stale lock and both enter the sequencer; A is paused after creating its intent until
        B has created its intent and finished (B defers because A's intent is older) -- then A proceeds. Also the reverse
        pause point (A paused inside its critical section while B tries). Exactly one owner in both orders."""
        run = self.run
        for where in ('after_intent', 'in_critical'):
            a, b = run.Store(self.d), run.Store(self.d)
            p = dead_lock(a)
            b_done = threading.Event()
            a_paused = threading.Event()
            res = {}

            def pause(w, name, _where=where):
                if w == _where and threading.current_thread().name == 'A':
                    a_paused.set()
                    b_done.wait(20)
            a._pause = pause

            def wa():
                res['A'] = a.claim('job')

            def wb():
                a_paused.wait(20)
                res['B'] = b.claim('job')
                b_done.set()
            ta, tb = threading.Thread(target=wa, name='A'), threading.Thread(target=wb, name='B')
            ta.start()
            tb.start()
            ta.join(30)
            tb.join(30)
            self.assertEqual(sorted(res.values()), [False, True], (where, res))
            winner = a if res['A'] else b
            loser = b if res['A'] else a
            self.assertEqual(json.load(open(p))['token'], winner.token, where)
            self.assertTrue(winner.owner('job') and not loser.owner('job'), where)
            self.assertEqual([x for x in os.listdir(os.path.dirname(p)) if '.intent.' in x], [], where)
            winner.release('job')
            loser.release('job')
            self.assertFalse(os.path.exists(p), where)
            for x in os.listdir(os.path.dirname(p)):
                os.remove(os.path.join(os.path.dirname(p), x))

    def test_dead_intent_ignored_not_removed(self):
        run = self.run
        a = run.Store(self.d)
        p = dead_lock(a)
        dead = a._lp('job') + f'.intent.{0:020d}.999999999.deadtoken'
        with open(dead, 'w') as fh:
            json.dump(dict(host=a.host, pid=999999999, pstart='dead', token='deadtoken'), fh)
        self.assertTrue(a.claim('job'))                            # the dead intent does not block
        self.assertTrue(os.path.exists(dead))                      # ... and is never removed by someone else
        a.release('job')

    def test_release_only_own_lock(self):
        run = self.run
        a = run.Store(self.d)
        self.assertTrue(a.claim('job'))
        p = a._lp('job')
        with open(p, 'w') as fh:                                   # ownership stolen (test only)
            json.dump(dict(host=a.host, pid=os.getpid(), pstart=run._proc_start(os.getpid()), token='other'), fh)
        self.assertFalse(a.owner('job'))
        a.release('job')
        self.assertTrue(os.path.exists(p))
        self.assertEqual(json.load(open(p))['token'], 'other')

    def test_reclaim_removes_own_stale_file_and_clean_staging(self):
        """F5: after a successful reclaim no `.stale.<token>` file remains; clean_staging removes only staging dirs of
        tokens without a live lock."""
        run = self.run
        a, b = run.Store(self.d), run.Store(self.d)
        dead_lock(a)
        self.assertTrue(a.claim('job'))
        self.assertEqual([x for x in os.listdir(os.path.join(self.d, 'locks')) if '.stale.' in x], [])
        sa, sb = a.staging('job'), b.staging('other')
        open(os.path.join(sa, 'x'), 'w').close()
        open(os.path.join(sb, 'y'), 'w').close()
        removed = a.clean_staging()
        self.assertEqual(removed, [sb])                           # b holds no live lock -> its staging is removed
        self.assertTrue(os.path.isdir(sa) and not os.path.exists(sb))
        a.release('job')

    def test_list_and_info_are_read_only(self):
        """F4: `list` / `info` / `clean-staging` create neither the out directory nor MANIFEST.json."""
        run = self.run
        cfgp = os.path.join(self.d, 'cfg.json')
        cfg = tiny_cfg(SMOKE if os.path.exists(SMOKE) else os.path.join(HERE, 'configs', 'full.json'))   # no job is run
        cfg['out'] = 'ro_out'
        json.dump(cfg, open(cfgp, 'w'))
        for cmd in ('list', 'info', 'clean-staging'):
            p = subprocess.run([PY, os.path.join(HERE, 'run.py'), cfgp, cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
            self.assertEqual(p.returncode, 0, p.stdout[-1000:])
        self.assertFalse(os.path.exists(os.path.join(self.d, 'ro_out')))

    def test_atomic_primitives_on_nas(self):
        """16 threads race O_EXCL creation of one name and renames of one source: exactly one success each."""
        tgt = os.path.join(self.d, 'excl')
        wins = []

        def w():
            try:
                fd = os.open(tgt, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                wins.append(1)
            except FileExistsError:
                pass
        ts = [threading.Thread(target=w) for _ in range(16)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(wins), 1)
        src = os.path.join(self.d, 'src')
        open(src, 'w').close()
        rwins = []

        def r(i):
            try:
                os.rename(src, src + f'.moved.{i}')
                rwins.append(i)
            except FileNotFoundError:
                pass
        ts = [threading.Thread(target=r, args=(i,)) for i in range(16)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(rwins), 1)

    def test_manifest_same_and_different_config(self):
        """R04: two workers start on a fresh directory; A pauses between its unique tmp write and the replace while B calls
        check_manifest -> B waits in the sequencer; same config: both ok and one manifest; different config: B fails with
        EXIT_MANIFEST and does not overwrite."""
        run = self.run
        for same in (True, False):
            d = nas_tmpdir()
            a, b = run.Store(d), run.Store(d)
            a_in = threading.Event()
            go = threading.Event()
            res = {}

            def hook():
                if threading.current_thread().name == 'A':
                    a_in.set()
                    go.wait(20)
            run.MANIFEST_PAUSE_HOOK = hook
            try:
                def wa():
                    res['A'] = run.check_manifest(d, {'c': 1}, False, False, a)[0]['config_hash']

                def wb():
                    a_in.wait(20)
                    tb0 = time.time()
                    go.set()
                    try:
                        res['B'] = run.check_manifest(d, {'c': 1 if same else 2}, False, False, b)[0]['config_hash']
                    except SystemExit as e:
                        res['B'] = e.code[0]
                    res['B_wait'] = time.time() - tb0
                ta, tb = threading.Thread(target=wa, name='A'), threading.Thread(target=wb, name='B')
                ta.start()
                tb.start()
                ta.join(30)
                tb.join(30)
            finally:
                run.MANIFEST_PAUSE_HOOK = None
            man = json.load(open(os.path.join(d, 'MANIFEST.json')))
            self.assertEqual(man['config'], {'c': 1}, same)
            if same:
                self.assertEqual(res['A'], res['B'])
            else:
                self.assertEqual(res['B'], run.EXIT_MANIFEST, res)
            self.assertEqual([x for x in os.listdir(d) if '.tmp.' in x or '.intent.' in x], [], same)
            shutil.rmtree(d, ignore_errors=True)


@needs_smoke
@unittest.skipUnless(CUDA, 'needs a CUDA GPU (runner jobs)')
class TestOwnershipLostDuringWrite(TestRunnerCLI):
    """R03: a job whose lock is taken over while it writes its outputs must publish nothing and record nothing."""

    def test_full_resume_corrupt_and_replaced(self):
        pass

    def test_sigkill_and_stale_lock_reclaim(self):
        pass

    def test_upstream_and_leaf_failure_and_bounded_retry(self):
        pass

    def test_concurrent_workers_and_manifest(self):
        pass

    def test_lost_ownership_discards_outputs(self):
        rc, out = self.run_cli('run', '--no-wait', '--max-jobs', '1', hook='steal:data')
        self.assertIn('OWNERSHIP_LOST data', out)
        self.assertEqual(rc, 5, out[-1000:])
        dd = os.path.join(self.d, 'out', 'data')
        self.assertFalse(os.path.exists(os.path.join(dd, 'data_train.pt')))
        self.assertFalse(any(x.startswith('.staging.') for x in os.listdir(dd)) if os.path.exists(dd) else False)
        self.assertFalse(os.path.exists(os.path.join(self.d, 'out', 'done', 'data.json')))
        os.remove(os.path.join(self.d, 'out', 'locks', 'job.lock')) if os.path.exists(os.path.join(self.d, 'out', 'locks', 'job.lock')) else None
        # the thief's lock is dead (its pid record is this finished process) -> next worker reclaims and finishes everything
        rc, out = self.run_cli('run', '--no-wait')
        self.assertEqual(rc, 0, out[-2000:])
        self.assertTrue(os.path.exists(os.path.join(dd, 'data_train.pt')))


if __name__ == '__main__':
    unittest.main()
