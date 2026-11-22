"""Engine-level tests: the resumable rollout engines are BITWISE equal to the frozen engines, an interrupted and
resumed rollout is bitwise equal to the uninterrupted one, checkpoints of another identity / corrupted checkpoints are
rejected (and recorded), and final files are only accepted with a matching sidecar. CPU (ISEMU_DEVICE=cpu) or GPU.
The tests that take more than about a minute on CPU are skipped unless ISEMU_SLOW_TESTS=1."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import isingemu  # noqa: E402
SLOW = unittest.skipUnless(os.environ.get('ISEMU_SLOW_TESTS') == '1', 'slow on CPU (1-4 min); set ISEMU_SLOW_TESTS=1 to run')

isingemu.use('learned_backbones')
import mlblib  # noqa: E402,F401
from mlblib import ops  # noqa: E402
from mlblib.models import build  # noqa: E402
from mlblib.resumable import eq_curve_resumable, quench_curve_resumable, run_protocol_resumable  # noqa: E402
from h2hlib.rollout import eq_curve, quench_curve  # noqa: E402
import proto  # noqa: E402

torch.backends.cudnn.deterministic = True
ARCH = {'dilres': dict(family='dilres', width=8, dilations=(1, 2, 1)), 'mpnn': dict(family='mpnn', width=8, steps=2)}
PROT = dict(name='hyst_t', kind='periodic', period=8, n_periods=3, rec_every=1, T_mid=2.27, amp=.25)


class Killed(Exception):
    pass


def kern(fam, seed=0, chunk=0):
    torch.manual_seed(seed); k = build(ARCH[fam]).eval(); k.fwd_chunk = chunk
    with torch.no_grad():
        for p in k.parameters():
            p.mul_(1.5)
    return k


def same(a, b):
    return set(a) == set(b) and all(np.array_equal(np.asarray(a[x]), np.asarray(b[x])) for x in a)


def kill_at(point):
    """ops.fault replacement that raises (instead of os._exit) the first time `point` is reached."""
    fired = []

    def f(p):
        if p == point and not fired:
            fired.append(p); raise Killed(p)
    return f


class TestFrozenEquality(unittest.TestCase):
    @SLOW
    def test_eq_quench_protocol_bitwise_equal_to_frozen(self):
        for fam in ARCH:
            k = kern(fam)
            with tempfile.TemporaryDirectory() as d:
                for use_ck in (False, True):
                    with patch.dict('os.environ', {'MLB_CKPT_EVERY_STEPS': '3'}):
                        ck = ops.Checkpoint(Path(d) / 'a.ckpt.pt', dict(x=1, fam=fam), d) if use_ck else None
                        c, st = eq_curve_resumable(k, 8, [2.2, 2.5], 3, 4, 6, 'tagA', ck=ck)
                    self.assertTrue(same(c, eq_curve('emu', k, 8, [2.2, 2.5], 3, 4, 6, 'tagA')), fam)
                    if ck is not None:
                        ck.remove()
                q, _ = quench_curve_resumable(k, 8, 2.27, 3, [2, 4, 6, 10], 'tagQ')
                self.assertTrue(same(q, quench_curve('emu', k, 8, 2.27, 3, [2, 4, 6, 10], 'tagQ')), fam)
                r, _ = run_protocol_resumable(proto, k, 8, PROT, 3, 4, 'tagP')
                self.assertTrue(same(r, proto.run_protocol('emu', k, 8, PROT, 3, 4, 'tagP')), fam)


class TestInterruptResume(unittest.TestCase):
    def _interrupted(self, run, point, d, ident=None):
        ident = ident or dict(job='x')
        with patch.dict('os.environ', {'MLB_CKPT_EVERY_STEPS': '3'}), patch.object(ops, 'fault', kill_at(point)):
            with self.assertRaises(Killed):
                run(ops.Checkpoint(Path(d) / 'j.ckpt.pt', ident, d))
        with patch.dict('os.environ', {'MLB_CKPT_EVERY_STEPS': '3'}):
            ck = ops.Checkpoint(Path(d) / 'j.ckpt.pt', ident, d); out, st = run(ck)
        return out, st, ck

    @SLOW
    def test_kill_in_burn_and_record_resume_bitwise(self):
        for fam in ARCH:
            k = kern(fam)
            ref = eq_curve('emu', k, 8, [2.2, 2.5], 3, 7, 9, 'tagA')
            for point in ('burn_mid', 'record_mid'):
                with tempfile.TemporaryDirectory() as d:
                    out, st, ck = self._interrupted(lambda ck: eq_curve_resumable(k, 8, [2.2, 2.5], 3, 7, 9, 'tagA', ck=ck), point, d)
                    self.assertTrue(same(out, ref), (fam, point))
                    self.assertGreater(st['resumed_from'], 0, (fam, point))   # really resumed from a checkpoint
                    self.assertEqual(len(st['segments']), 2)
            q_ref = quench_curve('emu', k, 8, 2.27, 3, [2, 4, 6, 10, 14], 'tagQ')
            with tempfile.TemporaryDirectory() as d:
                out, st, _ = self._interrupted(lambda ck: quench_curve_resumable(k, 8, 2.27, 3, [2, 4, 6, 10, 14], 'tagQ', ck=ck), 'record_mid', d)
                self.assertTrue(same(out, q_ref)); self.assertGreater(st['resumed_from'], 0)
            p_ref = proto.run_protocol('emu', k, 8, PROT, 3, 5, 'tagP')
            for point in ('burn_mid', 'record_mid'):
                with tempfile.TemporaryDirectory() as d:
                    out, st, _ = self._interrupted(lambda ck: run_protocol_resumable(proto, k, 8, PROT, 3, 5, 'tagP', ck=ck), point, d)
                    self.assertTrue(same(out, p_ref), (fam, point)); self.assertGreater(st['resumed_from'], 0)

    def test_final_checkpoint_means_no_recompute(self):
        k = kern('dilres')
        with tempfile.TemporaryDirectory() as d, patch.dict('os.environ', {'MLB_CKPT_EVERY_STEPS': '3'}):
            ck = ops.Checkpoint(Path(d) / 'j.ckpt.pt', dict(job=1), d); a, st = eq_curve_resumable(k, 8, [2.3], 2, 3, 5, 't', ck=ck)
            ck = ops.Checkpoint(Path(d) / 'j.ckpt.pt', dict(job=1), d); b, st2 = eq_curve_resumable(k, 8, [2.3], 2, 3, 5, 't', ck=ck)
            self.assertTrue(same(a, b)); self.assertEqual(st2['resumed_from'], 8); self.assertEqual(st2['steps_run_this_segment'], 0)


class TestRejection(unittest.TestCase):
    def _ck_then(self, ident_a, ident_b, k_a, k_b, args_a, args_b):
        with tempfile.TemporaryDirectory() as d, patch.dict('os.environ', {'MLB_CKPT_EVERY_STEPS': '3'}):
            with patch.object(ops, 'fault', kill_at('record_mid')):
                with self.assertRaises(Killed):
                    eq_curve_resumable(k_a, *args_a, ck=ops.Checkpoint(Path(d) / 'j.ckpt.pt', ident_a, d))
            ck = ops.Checkpoint(Path(d) / 'j.ckpt.pt', ident_b, d)
            out, st = eq_curve_resumable(k_b, *args_b, ck=ck)
            rec = [json.loads(x) for x in (Path(d) / 'invalidated' / 'INVALIDATED.jsonl').read_text().splitlines()]
            return out, st, rec

    def test_changed_net_config_seed_shape_code_rejects_checkpoint(self):
        args = (8, [2.2, 2.5], 3, 4, 6, 'tagA')
        base = dict(net='A', cfg=1, seed=1, shape=[8, 3], code='c1')
        for key, val in (('net', 'B'), ('cfg', 2), ('seed', 2), ('shape', [8, 4]), ('code', 'c2')):
            kb = kern('dilres', seed=1 if key == 'net' else 0)
            out, st, rec = self._ck_then(base, dict(base, **{key: val}), kern('dilres'), kb, args, args)
            self.assertEqual(st['resumed_from'], 0, key)            # started from scratch
            self.assertTrue(same(out, eq_curve('emu', kb, *args)), key)
            self.assertTrue(any('identity differs' in r['reason'] for r in rec), key)   # old checkpoint preserved + recorded

    def test_corrupted_latest_checkpoint_falls_back_to_previous(self):
        k = kern('mpnn'); args = (8, [2.2, 2.5], 3, 7, 9, 'tagA'); ref = eq_curve('emu', k, *args)
        with tempfile.TemporaryDirectory() as d, patch.dict('os.environ', {'MLB_CKPT_EVERY_STEPS': '3'}):
            with patch.object(ops, 'fault', kill_at('record_mid')):
                with self.assertRaises(Killed):
                    eq_curve_resumable(k, *args, ck=ops.Checkpoint(Path(d) / 'j.ckpt.pt', dict(j=1), d))
            p = Path(d) / 'j.ckpt.pt'; b = bytearray(p.read_bytes()); b[len(b) // 2] ^= 0xFF; p.write_bytes(bytes(b))
            ck = ops.Checkpoint(p, dict(j=1), d); out, st = eq_curve_resumable(k, *args, ck=ck)
            self.assertTrue(same(out, ref)); self.assertGreater(st['resumed_from'], 0)
            self.assertTrue(any(e.get('which') == 'latest' for e in ck.events))


class TestFinalCommit(unittest.TestCase):
    def test_sidecar_required_and_checked(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'x.npz'; ident = dict(a=1); arr = dict(m=np.arange(6.).reshape(2, 3))
            ops.write_final_npz(p, arr, ident)
            self.assertEqual(ops.verify_final(p, ident), (True, 'ok'))
            self.assertFalse(ops.verify_final(p, dict(a=2))[0])                 # other identity
            b = bytearray(p.read_bytes()); b[-5] ^= 1; p.write_bytes(bytes(b))
            self.assertFalse(ops.verify_final(p, ident)[0])                     # corrupted
            ops.write_final_npz(p, arr, ident); ops.sidecar_path(p).unlink()
            self.assertEqual(ops.verify_final(p, ident)[1], 'no sidecar (incomplete commit)')

    def test_atomic_write_leaves_no_partial_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'y.json'; ops.atomic_write_json(p, dict(a=1))
            self.assertEqual(json.loads(p.read_text()), dict(a=1)); self.assertEqual(sorted(x.name for x in Path(d).iterdir()), ['y.json'])

    def test_duplicate_keys_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'z.json'; p.write_text('{"a": 1, "a": 2}')
            with self.assertRaises(ValueError):
                ops.read_json_strict(p)


if __name__ == '__main__':
    unittest.main()
