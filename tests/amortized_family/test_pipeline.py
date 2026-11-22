"""Splits / leakage, determinism, prediction format and GP-FSS bridge tests."""
import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import isingemu  # noqa: E402

isingemu.use('amortized_family')
HERE = isingemu.path('studies/amortized_family')
MAIN_CFG = isingemu.path('../experiments/amortized_family/configs/main.json')
from fam import data, evaluate, fss_bridge, systems, train as trainmod  # noqa: E402
from fam.model import FamilyModel  # noqa: E402
from fam.systems import System, block_id, check_manifest, code_true, family_design  # noqa: E402
from fam.util import DEV, atomic_savez, atomic_torch_save, set_determinism, sha_tensor  # noqa: E402


class Splits(unittest.TestCase):
    def setUp(self):
        self.sy, self.meta = family_design(return_meta=True)

    def test_disjoint_and_ranges(self):
        names = [s.name for s in self.sy]
        self.assertEqual(len(names), len(set(names)))
        tr, it, ex = (systems.by_split(self.sy, k) for k in ('train', 'interp', 'extrap'))
        self.assertEqual(len(tr), 24)
        inbox = lambda s: systems.JY_TRAIN[0] <= s.Jy <= systems.JY_TRAIN[1] and systems.J2_TRAIN[0] <= s.J2 <= systems.J2_TRAIN[1]
        self.assertTrue(all(inbox(s) for s in tr + it))
        self.assertTrue(not any(inbox(s) for s in ex))
        hc = np.array([code_true(s) for s in it + ex])
        for s in tr:
            self.assertGreaterEqual(np.linalg.norm(hc - code_true(s), axis=1).min(), systems.MIN_SEP - 2e-3)  # rounding
        self.assertTrue({'J015', 'J025', 'J050'} <= {s.name for s in it})
        self.assertIn('J075', {s.name for s in ex})

    def test_interp_holdouts_strictly_inside(self):
        """Interpolation holdouts are not on the box boundary."""
        for s in systems.by_split(self.sy, 'interp'):
            c = code_true(s)
            self.assertTrue(np.all(np.abs(c) < 1 - 1e-6), s.name)

    def test_true_lhs(self):
        u = np.array(self.meta['lhs_unit'])
        n = len(u)
        for k in range(2):
            self.assertEqual(sorted(np.floor(u[:, k] * n).astype(int).tolist()), list(range(n)))
        rs = np.random.RandomState(1)
        v = systems.lhs(7, rs)
        for k in range(2):
            self.assertEqual(sorted(np.floor(v[:, k] * 7).astype(int).tolist()), list(range(7)))

    def test_design_deterministic(self):
        self.assertEqual(family_design(), family_design())

    def test_manifest_violations_caught(self):
        sy = self.sy
        h = systems.by_split(sy, 'interp')[0]
        t = systems.by_split(sy, 'train')[0]
        ok = [dict(system=t.name, role='fit', L=16, id=list(block_id(t.name, 'fit', 16, '0'))),
              dict(system=h.name, role='ctx', L=24, id=list(block_id(h.name, 'ctx', 24, '0')))]
        check_manifest(ok, sy)
        bad_cases = [
            ok + [dict(system=h.name, role='fit', L=16, id=list(block_id(h.name, 'fit', 16, '0')))],   # holdout in training
            ok + [dict(system=h.name, role='ctx', L=32, id=list(block_id(h.name, 'ctx', 32, '0')))],   # large context
            ok + [copy.deepcopy(ok[0])],                                                              # shared stream
            ok + [dict(system=t.name, role='truth', L=64, id=list(block_id(t.name, 'truth', 64, '0')))],  # eval role on train
            ok + [dict(system=t.name, role='ctx', L=16, id=list(block_id(h.name, 'ctx', 16, 'x')))],  # id/system mismatch
        ]
        for bad in bad_cases:
            with self.assertRaises(AssertionError):
                check_manifest(bad, sy)

    def test_train_refuses_holdout(self):
        with self.assertRaises(AssertionError):
            trainmod.train({'X': dict(split='interp')}, dict(mode='oracle', iters=1, systems_per_iter=1, chains_per_iter=1), 0)


def tiny_sets(sysm, reps=2):
    d = dict(split='train', code=code_true(sysm), Tref=2.7)
    d['fit'] = data.coarse_block(sysm, 'fit', 8, [2.5, 3.], 9, 20, 12)
    d['fitval'] = data.coarse_block(sysm, 'fitval', 8, [2.5, 3.], 3, 20, 6)
    d['ctx_reps'] = [[data.coarse_block(sysm, 'ctx', 8, [2.5, 3.], 3, 20, 6, tag=f'r{k}')] for k in range(reps)]
    return {sysm.name: d}


class Determinism(unittest.TestCase):
    def setUp(self):
        set_determinism()
        self.s = System('Y070J030', 'train', Jy=.7, J2=.3)

    def test_trajectory_streams(self):
        a = data.coarse_block(self.s, 'fit', 8, [2.5, 3.], 3, 20, 5)
        b = data.coarse_block(self.s, 'fit', 8, [2.5, 3.], 3, 20, 5)
        c = data.coarse_block(self.s, 'ctx', 8, [2.5, 3.], 3, 20, 5)
        self.assertEqual(sha_tensor(a['frames']), sha_tensor(b['frames']))
        self.assertNotEqual(sha_tensor(a['frames']), sha_tensor(c['frames']))

    def test_training_bitwise(self):
        sets = tiny_sets(self.s)
        for mode in ('oracle', 'oracle_tref', 'amortised', 'amortised_tonly', 'amortised_framesonly'):
            cfg = dict(mode=mode, iters=5, systems_per_iter=1, chains_per_iter=9, hidden=8, enc_width=8, ctx_min=4,
                       ctx_max=8, ctx_eval=8)
            m1, i1 = trainmod.train(sets, cfg, 3, log=lambda *a: None)
            m2, i2 = trainmod.train(sets, cfg, 3, log=lambda *a: None)
            for (k, v), (_, w) in zip(m1.state_dict().items(), m2.state_dict().items()):
                self.assertTrue(torch.equal(v, w), f'{mode} {k}')
            self.assertEqual(i1['val'], i2['val'])
            m3, _ = trainmod.train(sets, cfg, 4, log=lambda *a: None)
            self.assertFalse(all(torch.equal(v, w) for v, w in zip(m1.state_dict().values(), m3.state_dict().values())))

    def test_ctx_eval_must_be_in_training_range(self):
        with self.assertRaises(ValueError):
            trainmod.check_cfg(dict(ctx_min=4, ctx_max=8, ctx_eval=16), tiny_sets(self.s))

    def test_rollout_deterministic(self):
        torch.manual_seed(0)
        m = FamilyModel('oracle', hidden=8).to(DEV).eval()
        z = torch.zeros(2, device=DEV)
        bid = block_id('J025', 'roll', 8, 'test')
        a = evaluate.emu_moments(m, z, 8, [2.3, 2.6], 6, 5, 10, bid)
        b = evaluate.emu_moments(m, z, 8, [2.3, 2.6], 6, 5, 10, bid)
        self.assertTrue(np.array_equal(a['m2'], b['m2']) and np.array_equal(a['m4_h2'], b['m4_h2']))
        self.assertTrue(np.allclose(a['m2'], .5 * (a['m2_h1'] + a['m2_h2'])))
        with self.assertRaises(ValueError):
            evaluate.emu_moments(m, z, 8, [float('nan')], 6, 5, 10, bid)  # non-finite T refused

    def test_eval_context_depends_on_seed_and_rep(self):
        """Evaluation contexts differ across (seed, realisation) and are reproducible."""
        d = tiny_sets(self.s)[self.s.name]
        g = lambda lab: trainmod.eval_context(d, 8, 'amortised', lab)
        a, a2, b, c = g(('T', 1, 0)), g(('T', 1, 0)), g(('T', 2, 0)), g(('T', 1, 1))
        cat = lambda x: torch.cat([p.flatten() for p, _ in x])
        self.assertTrue(torch.equal(cat(a), cat(a2)))
        self.assertFalse(torch.equal(cat(a), cat(b)))
        self.assertFalse(torch.equal(cat(a), cat(c)))

    def test_context_without_replacement(self):
        d = tiny_sets(self.s)[self.s.name]
        pool = trainmod.pool_size(d['ctx_reps'][0])
        with self.assertRaises(ValueError):
            trainmod.eval_context(d, pool + 1, 'amortised', ('T', 1, 0))
        g = trainmod.eval_context(d, pool, 'amortised', ('T', 1, 0))
        self.assertEqual(sum(len(p) for p, _ in g), pool)


class Formats(unittest.TestCase):
    def test_prediction_roundtrip(self):
        s = System('J025', 'interp', J2=.25)
        rs = np.random.RandomState(0)
        m = rs.uniform(-1, 1, (3, 12, 50))
        q = lambda x: (x ** 2).mean(-1)
        per = {16: dict(m2=q(m), m4=(m ** 4).mean(-1), m2_h1=q(m[..., :25]), m2_h2=q(m[..., 25:]),
                        m4_h1=(m[..., :25] ** 4).mean(-1), m4_h2=(m[..., 25:] ** 4).mean(-1), T=np.array([2.9, 3., 3.1]))}
        with tempfile.TemporaryDirectory() as d:
            o = evaluate.write_prediction(Path(d) / 'p', 'family_oracle', s, evaluate.records_from_moments(per), 'x', per)
            self.assertTrue(evaluate.check_prediction(o))
            with np.load(Path(d) / 'p.npz') as z:
                self.assertTrue(np.allclose(z['m2h1_L16'], per[16]['m2_h1']))
            self.assertEqual(sorted(os.listdir(d)), ['p.json', 'p.npz'])  # no temporary files left

    def test_duplicate_records_refused(self):
        rec = [dict(L=16, T=3., status='abstain', reason='r')] * 2
        with self.assertRaises(AssertionError):
            evaluate.check_prediction(dict(schema=evaluate.SCHEMA, method='m', target='t', information='', records=rec))

    def test_fss_records_consistent(self):
        res = dict(predictions=[dict(L=32, T=3., status='ok', U4=.5, logm2=-2.), dict(L=64, T=3., status='abstain', reason='r')])
        rec = fss_bridge.fss_records(res)
        o = dict(schema=evaluate.SCHEMA, method='gp_fss', target='x', information='', records=rec)
        self.assertTrue(evaluate.check_prediction(o))
        self.assertAlmostEqual(rec[0]['U4'], 1 - rec[0]['m4'] / (3 * rec[0]['m2'] ** 2))

    def test_fss_guard(self):
        fss = fss_bridge.fss_module()
        with tempfile.TemporaryDirectory() as d:
            old = fss_bridge.OUT_ROOT
            fss_bridge.OUT_ROOT = Path(d) / 'run'
            try:
                (Path(d) / 'run').mkdir()
                (Path(d) / 'run' / 'exists.json').write_text('{}')
                with self.assertRaises(ValueError):
                    fss.safe_output(Path(d) / 'x.json')  # outside the run output directory
                with self.assertRaises(FileExistsError):
                    fss.safe_output(Path(d) / 'run' / 'exists.json')  # existing file refused
                p = Path(d) / 'run' / 'new.json'
                self.assertEqual(fss.safe_output(p), p.resolve())
            finally:
                fss_bridge.OUT_ROOT = old

    def test_start_type_reordering(self):
        """Chains are reordered into contiguous start-type thirds before fss.split_chains."""
        x = np.arange(12)[None, :] * np.ones((2, 1))
        y = data.order_by_start_type(x, axis=1)
        self.assertEqual(y[0].tolist(), [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11])
        with self.assertRaises(ValueError):
            data.order_by_start_type(np.zeros((1, 10)), axis=1)

    def test_matched_budget(self):
        nr = fss_bridge.matched_nrec(1e9, [8, 16, 24], 12, 15, 100)
        used = sum(12 * 15 * (100 + 2 * nr[L]) * L * L for L in nr)
        self.assertLessEqual(used, 1e9)
        self.assertGreater(used, .95e9)
        self.assertIsNone(fss_bridge.matched_nrec(1e3, [8, 16, 24], 12, 15, 100))

    def test_planned_budget_matches_independent_count(self):
        """With a fixed reference config the target-specific budgets are tcscan 6.42e9, one context realisation 5.07e7,
        fsssmall 1.29e10 site updates (independent count) -> GP-FSS / amortised ~ 3.0x."""
        import json
        import run
        old = dict(tref=dict(sizes=[8, 16], chains=66, burn=2000, nrec=3000, n1=25, n2=13),
                   data=dict(ctx_sizes=[16, 24], ctx_offsets=[0] * 5, ctx_chains=3, ctx_burn=4000, ctx_frames=32),
                   fss=dict(sizes=[8, 16, 24], chains=48, burn=4000, nrec=8000))
        b = run.planned_budget(old)
        self.assertAlmostEqual(b['tcscan'] / 6.42e9, 1, places=2)
        self.assertAlmostEqual(b['ctx_one_realisation'] / 5.07e7, 1, places=2)
        self.assertAlmostEqual(b['fsssmall_fine'] / 1.29e10, 1, places=2)
        self.assertAlmostEqual(b['ratio_gp_fss_over_amortised'], 2.99, places=2)
        cur = run.planned_budget(run.load_json(MAIN_CFG))
        self.assertLess(cur['ratio_gp_fss_over_amortised'], 4)

    def test_crossing_ignores_noise_and_picks_nearest(self):
        """A low-T noise sign change (|d| below 2 SE) must not be taken; the established crossing closest
        to the guess is returned."""
        T = np.linspace(1.0, 2.0, 11)
        d = np.r_[.001, -.001, .002, .02, .03, .02, .01, -.01, -.02, -.03, -.04]  # noise flip at T[0..1], real at T[6..7]
        se = np.full(11, .002)
        c = data.crossing(T, np.zeros(11), d, se=se, guess=1.6)
        self.assertTrue(1.6 < c < 1.7, c)
        self.assertTrue(data.crossing(T, np.zeros(11), d) < 1.2)  # without se: first flip
        self.assertTrue(np.isnan(data.crossing(T, np.zeros(11), np.full(11, .001) * (-1) ** np.arange(11), se=se)))
        self.assertEqual(data.TREF_SANITY, .3)

    def test_ctxcurve_default_amortised_only(self):
        import run
        self.assertEqual(run.load_json(MAIN_CFG)['ctxcurve']['modes'], ['amortised'])
        self.assertIn("cc.get('modes', ['amortised'])", open(HERE / 'run.py').read())

    def test_shard_assignment_partitions_items(self):
        """Main-run workers: assign() splits the full item list into disjoint shards whose union is everything, with
        balanced cost, independent of which items are already done."""
        import os
        import run
        items = [f'u{i}' for i in range(37)]
        costs = [float((i % 5) ** 3 + 1) for i in range(37)]
        owned = []
        for k in range(3):
            os.environ['FAMILY_SHARD'] = f'{k}/3'
            owned.append(run.assign(items, costs))
        os.environ.pop('FAMILY_SHARD')
        self.assertEqual(set().union(*owned), set(range(37)))
        self.assertEqual(sum(len(o) for o in owned), 37)
        loads = [sum(costs[i] for i in o) for o in owned]
        self.assertLess(max(loads) - min(loads), max(costs) + 1e-9)
        self.assertEqual(run.assign(items, costs), set(range(37)))  # default 0/1 owns everything

    def test_atomic_saves(self):
        with tempfile.TemporaryDirectory() as d:
            atomic_savez(Path(d) / 'a.npz', x=np.arange(3))
            atomic_torch_save({'a': 1}, Path(d) / 'b.pt')
            self.assertEqual(sorted(os.listdir(d)), ['a.npz', 'b.pt'])
            with self.assertRaises(ValueError):
                atomic_savez(Path(d) / 'c', x=np.arange(3))


if __name__ == '__main__':
    unittest.main()
