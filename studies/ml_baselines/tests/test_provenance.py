"""N3-02: candidate -> selected net -> rollout -> lock provenance. Each injected change (candidate re-trained, net
replaced, contract changed, split changed, eval grid changed, numerics code changed) must make the affected
descendants (and only those) fail verification, be refused by lock, and be moved - never silently deleted - by the
invalidate stage. Locked outputs are never overwritten. Real stages on a generated tiny contract (CPU)."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixtures  # noqa: E402
import mlb  # noqa: E402
from mlblib import ops  # noqa: E402
from h2hlib import lock  # noqa: E402

M = ('dilres_s1', 'mpnn_s1')


def full_run(cfg, out):
    for m in M:
        for p in cfg['noise_grid']:
            mlb.stage_select(cfg, out, 0, m, f'0.002,2,{p:g}')
        mlb.stage_build(cfg, out, 0, m)
        for part in mlb.i5_parts(cfg, 0):
            mlb.stage_i5roll(cfg, out, 0, m, part)
        mlb.stage_i9roll(cfg, out, m)


def shas(d):
    return {str(p.relative_to(d)): lock.sha256(p) for p in sorted(Path(d).rglob('*')) if p.is_file() and '/invalidated/' not in str(p)}


@unittest.skipUnless(fixtures.ON_CPU, fixtures.CPU_ONLY)
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.T = Path(cls.tmp.name) / 'template'
        cfg = fixtures.tiny_cfg(cls.T, seeds=(1,)); full_run(cfg, cls.T / 'out')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fresh(self):
        D = Path(self.tmp.name) / f'case_{self.id().split(".")[-1]}'
        shutil.copytree(self.T, D)
        ic = json.loads((D / 'ext_i9' / 'cfg_effective.json').read_text()); ic['contract'] = str(D / 'ext_i5' / 'contract')
        (D / 'ext_i9' / 'cfg_effective.json').write_text(json.dumps(ic))
        return D, fixtures.tiny_cfg(D, seeds=(1,)), D / 'out'


class TestProvenance(Base):
    def test_consistent_state_has_no_problems_and_nothing_recomputed(self):
        D, cfg, out = self.fresh(); before = shas(out)
        self.assertEqual(mlb.provenance_problems(cfg, out, 'i5', 0), []); self.assertEqual(mlb.provenance_problems(cfg, out, 'i9'), [])
        full_run(cfg, out)   # every stage again: all outputs valid -> nothing recomputed, nothing rewritten
        self.assertEqual({k: v for k, v in shas(out).items() if not k.startswith('timing')}, {k: v for k, v in before.items() if not k.startswith('timing')})

    def test_audit_counterexample_net_replaced_after_rollout(self):
        """Audit N3-02: rollout made with checkpoint A, current net/manifest = B (manifest self-consistent)."""
        D, cfg, out = self.fresh(); pred = out / 's0' / 'pred'; net = pred / 'net_dilres_s1.pt'
        sd = torch.load(net); sd = {k: v + 0.01 for k, v in sd.items()}; torch.save(sd, net)
        man = json.loads((pred / 'net_dilres_s1.manifest.json').read_text()); man['net_sha256'] = lock.sha256(net)
        (pred / 'net_dilres_s1.manifest.json').write_text(json.dumps(man))
        bad = mlb.provenance_problems(cfg, out, 'i5', 0)
        self.assertTrue(bad and all('dilres_s1' in b for b in bad), bad)
        # since the internal audit N-5 the forged net itself is rejected (weights != selected candidate) before its
        # descendants are compared; before N-5 only the descendants' 'identity differs' caught it
        self.assertTrue(any('net weights differ from the selected candidate' in b for b in bad), bad)
        with self.assertRaises(mlb.ProvenanceError):
            mlb.stage_lock(cfg, out, D / 'cfg.json', 'i5', 0)
        self.assertFalse((out / 's0' / 'LOCK.json').exists())
        self.assertTrue(mlb.provenance_problems(cfg, out, 'i9'))   # the I9 rollouts descend from the same net
        mpnn_before = {k: v for k, v in shas(out).items() if 'mpnn' in k}
        mlb.stage_invalidate(cfg, out, 'i5', 0); mlb.stage_invalidate(cfg, out, 'i9')
        self.assertEqual({k: v for k, v in shas(out).items() if 'mpnn' in k}, mpnn_before)        # untouched
        rec = (out / 's0' / 'invalidated' / 'INVALIDATED.jsonl').read_text()
        self.assertIn('net_dilres_s1.pt', rec); self.assertNotIn('mpnn', rec)   # the forged net is moved away (recorded)
        mlb.stage_build(cfg, out, 0, 'dilres_s1')            # rebuilt from the (valid) candidate cache
        mlb.stage_invalidate(cfg, out, 'i5', 0)              # descendants of a different net (if any) are moved
        mlb.stage_i5roll(cfg, out, 0, 'dilres_s1', 'eq16')   # recomputed / verified with the current net -> consistent
        self.assertEqual(mlb.outputs_problems(out / 's0', *mlb.i5_outputs(cfg, out, 0, 'dilres_s1', 'eq16')), [])

    def test_candidate_retrained_after_build(self):
        D, cfg, out = self.fresh(); nd = mlb.noise_dir(out / 's0' / 'pred', 'mpnn_s1', 0.0); f = nd / 'cand_lr0.002_it2.pt'
        sd = torch.load(f); torch.save({k: v * 1.01 for k, v in sd.items()}, f)
        bad = mlb.provenance_problems(cfg, out, 'i5', 0)
        self.assertTrue(any('parent candidate file' in b and 'mpnn_s1' in b for b in bad), bad)
        self.assertFalse(any('dilres' in b for b in bad))
        with self.assertRaises(mlb.ProvenanceError):
            mlb.stage_lock(cfg, out, D / 'cfg.json', 'i5', 0)
        mlb.stage_build(cfg, out, 0, 'mpnn_s1')   # changed candidate invalidated + re-trained, net rebuilt
        rec = [json.loads(x) for x in (out / 's0' / 'invalidated' / 'INVALIDATED.jsonl').read_text().splitlines()]
        self.assertTrue(any('changed after it was recorded' in r['reason'] for r in rec))
        self.assertEqual(mlb.net_problems(cfg, out, 0, 'mpnn_s1'), [])

    def test_contract_changed(self):
        D, cfg, out = self.fresh(); c = D / 'ext_i5' / 'contract'
        (c / 'extra.pt').write_bytes(b'x')   # file set differs from the manifest
        with self.assertRaises(mlb.ProvenanceError):
            mlb.contract_ident(c)
        (c / 'extra.pt').unlink()
        meta = json.loads((c / 'contract.json').read_text()); meta['note'] = 'regenerated'; (c / 'contract.json').write_text(json.dumps(meta))
        bad = mlb.provenance_problems(cfg, out, 'i5', 0)
        self.assertTrue(all(any(m in b for b in bad) for m in M) and all('build identity changed' in b for b in bad if 'net' not in b), bad)
        with self.assertRaises(mlb.ProvenanceError):
            mlb.stage_lock(cfg, out, D / 'cfg.json', 'i5', 0)

    def test_split_changed(self):
        D, cfg, out = self.fresh(); p = D / 'ext_i5' / 'cfg_effective.json'; ec = json.loads(p.read_text())
        ec['methods']['emu']['selection']['split_seed'] = 7; p.write_text(json.dumps(ec))
        bad = mlb.provenance_problems(cfg, out, 'i5', 0)
        self.assertEqual(sorted({b.split(':')[0] for b in bad}), sorted(M))
        self.assertTrue(mlb.cand_problems(cfg, out, 0, 'dilres_s1', 0.0, 0.002, 2))   # candidate cache no longer reusable
        mk, _ = mlb.prepare_cand(cfg, out, 0, 'dilres_s1', 0.0, 0.002, 2)
        self.assertFalse((mk.parent / 'cand_lr0.002_it2.pt').exists())   # moved, not deleted:
        self.assertIn('candidate identity changed', (out / 's0' / 'invalidated' / 'INVALIDATED.jsonl').read_text())

    def test_eval_grid_changed_only_eq_descendants(self):
        D, cfg, out = self.fresh(); p = D / 'ext_i5' / 'pred' / 'eval_grid.json'; g = json.loads(p.read_text())
        g['grid']['24'] = [2.2, 2.3]; p.write_text(json.dumps(g))
        bad = mlb.provenance_problems(cfg, out, 'i5', 0)
        self.assertTrue(bad and all(' eq' in b for b in bad), bad)                       # eq24 AND eq16 (grid sha) only
        self.assertFalse(any('quench' in b or 'net' in b for b in bad))
        self.assertEqual(mlb.provenance_problems(cfg, out, 'i9'), [])                    # I9 untouched
        q_before = {k: v for k, v in shas(out).items() if 'quench' in k or 'i9/' in k or 'net_' in k}
        mlb.stage_invalidate(cfg, out, 'i5', 0)
        self.assertEqual({k: v for k, v in shas(out).items() if 'quench' in k or 'i9/' in k or 'net_' in k}, q_before)

    def test_numerics_code_change_rejects_rollouts_not_nets(self):
        D, cfg, out = self.fresh(); extra = D / 'fake_numerics.py'; extra.write_text('# v1\n')
        with patch.object(mlb, 'ROLL_CODE', mlb.ROLL_CODE + [extra]):
            bad = mlb.provenance_problems(cfg, out, 'i5', 0) + mlb.provenance_problems(cfg, out, 'i9')
            self.assertEqual(len(bad), 2 * 2 * 5, bad)   # both methods x (final + info) x 5 jobs (eq16, eq24, quench, ramp, cyc)
            self.assertTrue(all('identity differs' in b for b in bad))
            for m in M:
                self.assertEqual(mlb.net_problems(cfg, out, 0, m), [])   # nets / candidates are not descendants of rollout code


class TestLockAfter(Base):
    def test_lock_then_production_refused_and_lock_idempotent(self):
        D, cfg, out = self.fresh(); _, cp = mlb.load_cfg(fixtures.write_cfg(D, cfg), out)
        mlb.stage_lock(cfg, out, cp, 'i5', 0); d0 = lock.sha256(out / 's0' / 'LOCK.json'); before = shas(out / 's0')
        self.assertTrue(mlb.stage_lock(cfg, out, cp, 'i5', 0))   # second call: verifies, never re-creates
        self.assertEqual(lock.sha256(out / 's0' / 'LOCK.json'), d0)
        for call in (lambda: mlb.stage_i5roll(cfg, out, 0, 'dilres_s1', 'eq16'), lambda: mlb.stage_build(cfg, out, 0, 'dilres_s1'),
                     lambda: mlb.stage_select(cfg, out, 0, 'dilres_s1', '0.002,2,0'), lambda: mlb.stage_invalidate(cfg, out, 'i5', 0)):
            with self.assertRaises(mlb.LockedError):
                call()
        self.assertEqual(shas(out / 's0'), before)
        self.assertTrue(mlb.stage_i5roll(cfg, out, 0, 'dilres_s1', 'eq16', check=True))   # verify still allowed


if __name__ == '__main__':
    unittest.main()
