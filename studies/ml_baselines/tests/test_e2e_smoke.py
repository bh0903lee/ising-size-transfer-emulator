"""End-to-end through the REAL runner on the frozen SMOKE externals (headtohead/smoke_r4, protocol/smoke_r5; smoke
truth only, read-only), CPU, tiny models and budgets: select -> build -> I5/I9 rollouts -> lock -> score (killed once
right before scoring) -> decide. Then the decision's re-verification of the score binding (N3-03) is exercised on the
real files: a changed locked prediction and a stale score each make the affected task invalid (p = 1, PARTIAL); a
changed scorer is reported as a warning (public release: code hashes are not enforced). Slow (~30 min on CPU).

Audit re-audit R3-01 (2026-10-19), tests 4-8, THROUGH THE REAL RUNNER (worker / reconcile, read-only decide --check):
a stale final decision is rejected and replaced (old one archived in decision_history/), and a valid final is
rejected after each of: a changed score, a deleted score, a changed locked prediction, a changed external truth
binding; after the change is undone or the score re-made, a new valid decision is produced. The smoke externals are
COPIED (byte-identical) into the temp dir so that the external truth manifest can be changed without touching the
frozen smoke runs."""
import shutil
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

PY = sys.executable


class TestE2ESmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (fixtures.SMOKE_I5 / 'contract' / 'contract.json').exists():
            raise unittest.SkipTest('NN smoke runs (headtohead/smoke_r4, protocol/smoke_r5) not released')
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = Path(cls.tmp.name)
        e5, e9 = cls.root / 'ext_i5', cls.root / 'ext_i9'
        shutil.copytree(fixtures.SMOKE_I5, e5, symlinks=True); shutil.copytree(fixtures.SMOKE_I9, e9, symlinks=True)
        cls.cfg = fixtures.smoke_cfg(cls.root, i5_runs={'0': str(e5)}, i9_run=str(e9)); cls.cp = fixtures.write_cfg(cls.root, cls.cfg); cls.out = cls.root / 'out'
        env = dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4'); cls.env = env
        subprocess.run([PY, '-B', str(MLB / 'runner.py'), 'plan', '--cfg', str(cls.cp), '--out', str(cls.out)], check=True, env=env)
        t0 = time.time()
        cls.r = subprocess.run([PY, '-B', str(MLB / 'runner.py'), 'worker', '--out', str(cls.out), '--gpu', 'cpu', '--idle-exit', '--poll', '0.2',
                                '--hb-s', '1', '--backoff-s', '0'], capture_output=True, text=True,
                               env=dict(env, MLB_FAULT='before_score', MLB_FAULT_DIR=str(cls.root / 'faults')))
        cls.wall = time.time() - t0
        cls.cfg_eff = json.loads((cls.out / 'cfg_effective.json').read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_1_runner_completes_with_final_decision(self):
        st = runner.status(self.out, quiet=True)
        self.assertEqual(st['n_done'], st['n_jobs'], (st, self.r.stderr[-3000:]))
        self.assertTrue((self.root / 'faults' / 'fired_before_score').exists())
        dec = json.loads((self.out / 'decision.json').read_text())
        self.assertEqual(dec['_status'], 'final', dec['_validity'])
        self.assertEqual(dec['_holm_family']['size'], 4)
        for t in ('i5', 'i9'):
            sc = json.loads((self.out / ('s0/score_i5.json' if t == 'i5' else 'i9/score_i9.json')).read_text())
            self.assertTrue(sc['frozen_point_reproduction']['passed'], sc['frozen_point_reproduction'])
            self.assertEqual(sc['frozen_point_reproduction']['max_abs_diff'], 0.)
        print('\ne2e smoke runner wall', round(self.wall, 1), 's; verdicts', {k: v.get('verdict') for k, v in dec.items() if isinstance(v, dict) and 'verdict' in v})

    def test_2_changed_locked_prediction_invalidates_task(self):
        f = self.out / 's0' / 'pred' / 'dilres_s1_eq_L48.npz'; good = f.read_bytes()
        try:
            f.write_bytes(good + b'\0')
            dec = mlb.stage_decide(self.cfg_eff, self.out)
            self.assertTrue(dec['_status'].startswith('PARTIAL'))
            self.assertTrue(any('our lock does not verify now' in x for x in dec['_validity']['i5_s0']), dec['_validity'])
            for f_ in ('dilres', 'mpnn'):
                self.assertEqual(dec[f'I5_{f_}_vs_emu']['p_raw'], 1.)
            self.assertEqual(dec['_validity']['i9'], [])
        finally:
            f.write_bytes(good)
        self.assertEqual(mlb.stage_decide(self.cfg_eff, self.out)['_status'], 'final')

    def test_3_changed_scorer_warns_and_stale_score_invalidates(self):
        import warnings
        with patch.object(mlb, 'SCORER_CODE', mlb.SCORER_CODE[1:]), warnings.catch_warnings(record=True) as w:   # different scorer code set -> different hash
            warnings.simplefilter('always'); dec = mlb.stage_decide(self.cfg_eff, self.out)
            self.assertFalse(any('scorer_sha' in x for v in dec['_validity'].values() for x in v), dec['_validity'])   # public release: not enforced
            self.assertTrue(any('scorer_sha' in str(x.message) for x in w))
        p = self.out / 'i9' / 'score_i9.json'; good = p.read_text()
        try:
            o = json.loads(good); o['binding']['our_lock_sha'] = '0' * 64; p.write_text(json.dumps(o))   # score of another lock
            dec = mlb.stage_decide(self.cfg_eff, self.out)
            self.assertTrue(any('our_lock_sha' in x for x in dec['_validity']['i9']))
            self.assertEqual(dec['I9_dilres_vs_emu']['p_raw'], 1.)
        finally:
            p.write_text(good)


    # ---------------------------------------------------------------------------------------- R3-01 through the runner
    def worker(self):
        return subprocess.run([PY, '-B', str(MLB / 'runner.py'), 'worker', '--out', str(self.out), '--gpu', 'cpu', '--idle-exit', '--poll', '0.2',
                               '--hb-s', '1', '--backoff-s', '0', '--max-attempts', '2'], capture_output=True, text=True, env=self.env)

    def job(self, jid):
        return next(j for j in runner.Q(self.out).plan()['jobs'] if j['id'] == jid)

    def check(self, jid):
        return runner.Worker(self.out, 'cpu').check(self.job(jid))

    def hist(self):
        p = self.out / 'decision_history' / 'HISTORY.jsonl'
        return p.read_text().splitlines() if p.exists() else []

    def dtext(self):
        return mlb._decision_text(json.loads((self.out / 'decision.json').read_text()))

    def reconcile(self):
        with patch.dict(os.environ, {'H2H_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': ''}):
            return runner.reconcile(self.out)

    def test_4_runner_replaces_stale_final(self):
        """After tests 2/3 decision.json is a stale PARTIAL; the done decide job is re-checked, archived and re-run."""
        self.assertFalse(self.check('decide')); n0 = len(self.hist())
        r = self.worker(); dec = json.loads((self.out / 'decision.json').read_text())
        self.assertEqual(dec['_status'], 'final', r.stderr[-2000:]); self.assertTrue(self.check('decide'))
        self.assertTrue(any(e.get('job') == 'decide' and e['event'] == 'archived' and 'revalidate' in e['reason'] for e in
                            map(json.loads, (self.out / 'queue' / 'events.jsonl').read_text().splitlines())))
        self.assertGreater(len(self.hist()), n0); self.assertEqual(self.reconcile(), 0)
        self.assertEqual(dec['_holm_family']['size'], 4); self.assertEqual(dec['_binding']['schema'], 'mlb_decision_v2')
        type(self).final_text = self.dtext()

    def test_5_changed_score_rejects_final_and_propagates(self):
        p = self.out / 's0' / 'score_i5.json'; good = p.read_bytes(); o = json.loads(good); stat = self.cfg_eff['decision']['i5_stat']
        key = next(k for k, v in o['equilibrium']['pair_contrasts'].items() if k.startswith('dilres_s1__vs__emu') and (v or {}).get(stat))
        o['equilibrium']['pair_contrasts'][key][stat]['delta'] += 1.0      # a re-score with other numbers (binding unchanged)
        try:
            p.write_text(json.dumps(o)); self.assertTrue(self.check('s0_score')); self.assertFalse(self.check('decide'))
            n0 = len(self.hist()); self.assertEqual(self.reconcile(), 1); self.assertFalse((self.out / 'decision.json').exists())
            self.assertEqual(len(self.hist()), n0 + 1)                       # stale final archived, not deleted
            self.worker(); dec = json.loads((self.out / 'decision.json').read_text())
            self.assertEqual(dec['_status'], 'final'); self.assertEqual(dec['_binding']['inputs']['i5_s0']['sha256'], mlb.lock.sha256(p))
            self.assertNotEqual(self.dtext(), self.final_text); self.assertTrue(self.check('decide'))
        finally:
            p.write_bytes(good)
        self.assertFalse(self.check('decide')); self.worker()
        self.assertEqual(self.dtext(), self.final_text); self.assertTrue(self.check('decide'))

    def test_6_deleted_score_rejects_final_and_is_remade(self):
        p = self.out / 'i9' / 'score_i9.json'; bak = self.root / 'score_i9.bak'; shutil.move(str(p), str(bak))
        try:
            self.assertFalse(self.check('i9_score')); self.assertFalse(self.check('decide'))
            r = self.worker(); st = runner.Q(self.out).state('i9_score')
            self.assertEqual(st['state'], 'done', r.stderr[-2000:]); self.assertGreaterEqual(st['attempts'], 2); self.assertTrue(st['history'])
            self.assertTrue(p.exists()); dec = json.loads((self.out / 'decision.json').read_text())
            self.assertEqual(dec['_status'], 'final'); self.assertEqual(dec['_binding']['inputs']['i9']['sha256'], mlb.lock.sha256(p))
            self.assertTrue(self.check('decide'))
        finally:
            bak.unlink(missing_ok=True)

    def test_7_changed_locked_prediction_rejects_final(self):
        f = self.out / 's0' / 'pred' / 'dilres_s1_eq_L48.npz'; good = f.read_bytes(); q = runner.Q(self.out); n0 = len(self.hist())
        try:
            f.write_bytes(good + b'\0')
            self.assertGreaterEqual(self.reconcile(), 4)                      # i5 job, s0_lock, s0_score, decide
            self.assertFalse((self.out / 'decision.json').exists()); self.assertEqual(len(self.hist()), n0 + 1)
            self.worker()
            self.assertEqual(q.state('s0_i5_dilres_s1_eq48')['state'], 'refused'); self.assertIsNone(q.state('s0_lock'))   # waits: its input is refused
            self.assertIsNone(q.state('decide')); self.assertFalse((self.out / 'decision.json').exists()); self.assertFalse(self.check('decide'))
        finally:
            f.write_bytes(good)
        runner.release(self.out, 's0_i5_dilres_s1_eq48', 'test: locked prediction restored')   # operator: the cause was fixed
        self.worker(); self.assertEqual(json.loads((self.out / 'decision.json').read_text())['_status'], 'final')
        self.assertEqual(self.dtext(), self.final_text); self.assertTrue(self.check('decide'))

    def test_8_changed_external_truth_binding_rejects_final(self):
        tm = self.root / 'ext_i5' / 'truth' / 'TRUTH_MANIFEST.json'; good = tm.read_bytes(); o = json.loads(good)
        o['audit_test_note'] = 'R3-01 test: external truth manifest changed'
        try:
            tm.write_text(json.dumps(o)); self.assertFalse(self.check('s0_score')); self.assertFalse(self.check('decide'))
            r = self.worker(); dec = json.loads((self.out / 'decision.json').read_text())
            self.assertEqual(dec['_status'], 'final', r.stderr[-2000:])        # smoke: external failure allowed, NEW binding
            self.assertNotEqual(self.dtext(), self.final_text); self.assertTrue(self.check('decide'))
        finally:
            tm.write_bytes(good)
        self.assertFalse(self.check('decide')); self.worker()
        self.assertEqual(json.loads((self.out / 'decision.json').read_text())['_status'], 'final'); self.assertTrue(self.check('decide'))


if __name__ == '__main__':
    unittest.main()
