"""Audit re-audit section 8 (S5): the frozen stop limit, the cumulative accounting of ALL attempts, and the stop."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner  # noqa: E402


def setup(d, hours):
    """Plan with one GPU job 'g' (and a CPU job 'c'); archived attempts of g lasting `hours` (failed, OOM, lost ...)."""
    q = runner.Q(d); q.q.mkdir(parents=True); q.hist.mkdir(); q.claims.mkdir()
    jobs = [dict(id='g', args=['i5roll'], deps=[], kind='i5roll', gpu=True, mem_GiB=1.), dict(id='c', args=['lock'], deps=['g'], kind='lock', gpu=False, mem_GiB=0.)]
    (q.q / 'plan.json').write_text(json.dumps(dict(cfg='x', out=str(d), jobs=jobs)))
    t = 1e9
    for i, (h, state) in enumerate(hours):
        p = q.hist / f'g.2026101{i}T000000Z.1.{i}'; p.mkdir()
        (p / 'state.json').write_text(json.dumps(dict(job='g', state=state, gpu='0', started_epoch=t, ended_epoch=t + h * 3600, attempts=i + 1)))
    p = q.hist / 'c.20261010T000000Z.1.9'; p.mkdir()   # CPU attempts are not counted
    (p / 'state.json').write_text(json.dumps(dict(job='c', state='done', gpu='cpu', started_epoch=t, ended_epoch=t + 1e6)))
    return q


@unittest.skipUnless(runner.S5_FILE.exists(), 'cluster operations code not released (GPU-hour budget record S5_STOP_LIMIT.json and its ledger)')
class TestS5(unittest.TestCase):
    def test_frozen_limit(self):
        d = json.loads(runner.S5_FILE.read_text())
        self.assertEqual(runner.s5_limit(), 5209.2); self.assertAlmostEqual(1.5 * d['basis_ledger_base_gpu_h'], 5209.2, 6)
        import hashlib
        self.assertEqual(hashlib.sha256((runner.HERE / 'cost_ledger_r1_20261019.json').read_bytes()).hexdigest(), runner.S5_LEDGER_SHA)
        with tempfile.TemporaryDirectory() as t:   # a "forecast update" that raises the limit in the file is refused
            f = Path(t) / 'S5.json'; f.write_text(json.dumps(dict(d, limit_shared_gpu_h=7000.)))
            with patch.object(runner, 'S5_FILE', f):
                with self.assertRaises(RuntimeError):
                    runner.s5_limit()

    def test_accounting_and_stop(self):
        with tempfile.TemporaryDirectory() as d:
            setup(d, [(3000., 'failed'), (1000., 'failed'), (500., 'running')])   # a lost running attempt (archived)
            u = runner.usage(d, quiet=True)
            self.assertAlmostEqual(u['gpu_h'], 4500., 6); self.assertEqual(u['n_attempts'], 3); self.assertFalse(u['stop'])
        with tempfile.TemporaryDirectory() as d:
            q = setup(d, [(4000., 'failed'), (1300., 'done')])
            u = runner.usage(d, quiet=True); self.assertTrue(u['stop']); self.assertAlmostEqual(u['gpu_h'], 5300., 6)
            w = runner.Worker(d, '0', idle_exit=True)
            with patch.object(runner.Worker, 'admit', lambda s, j: True), patch.object(runner.Worker, 'revalidate', lambda *a, **k: 0):
                self.assertFalse(w.one_pass())                                  # no GPU claim at / over the limit
            self.assertIsNone(q.state('g'))
            ev = [json.loads(x) for x in (q.q / 'events.jsonl').read_text().splitlines()]
            self.assertTrue(any(e['event'] == 's5_stop' for e in ev))


if __name__ == '__main__':
    unittest.main()
