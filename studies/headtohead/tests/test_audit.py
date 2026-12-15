"""Regression tests for the Audit audit AUDIT_I5_I8_I9_2026-10-14.md (A03-A08, A11-A13). Each Audit counterexample
(audit/i5_i8_i9_20261014/probes.py) is re-implemented here as a test against the CURRENT code."""
import copy
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import h2h  # noqa: E402
from h2hlib import lock, score  # noqa: E402
from h2hlib.kernels import FieldEmu, ParamKernel, chain_split, new_p2_emu, select_and_train, temperature_variant  # noqa: E402
from h2hlib.rollout import eq_curve  # noqa: E402
from h2hlib.sim import DEV  # noqa: E402
from h2hlib.stationarity import eq_diagnostics, pos_status, signed_status  # noqa: E402


# ------------------------------------------------------------------------------------------------ A03

class TestA03TemperatureVariants(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(817); ck = HERE / 'smoke' / 'pred' / 'net_emu.pt'
        e = new_p2_emu('C4r5')
        if ck.exists():
            e.load_state_dict(torch.load(ck, map_location=DEV))
        self.base = FieldEmu(e).double().eval(); l = 24; B = 3
        self.ys = (torch.randint(0, 5, (B, 1, l, l), device=DEV).double() - 2) / 2
        self.tgt = torch.randint(0, 5, (B, l, l), device=DEV)
        self.uni = torch.tensor([1.8, 2.27, 2.8], dtype=torch.float64, device=DEV)
        col = torch.linspace(1.8, 2.8, l, dtype=torch.float64, device=DEV)
        self.field = col[None, None, :].expand(B, l, l).contiguous()

    def logits(self, k, T):
        out = []
        for m, known, oh in k.stages(24):
            vis = ((self.tgt.double() - 2) / 2) * known.double()
            out.append(k(self.ys, T, vis, known.double(), oh.double()))
        return torch.stack(out)

    def test_audit_nullspace_counterexample(self):
        """Audit probe: a +eps/-eps change of two temperature taps is invisible for homogeneous T, visible for a field."""
        alt = copy.deepcopy(self.base)
        with torch.no_grad():
            alt.emu.net[0].weight[:, 1, 1, 0] += .1; alt.emu.net[0].weight[:, 1, 1, 2] -= .1
        self.assertLess(float((self.logits(alt, self.uni) - self.logits(self.base, self.uni)).abs().max()), 1e-10)
        self.assertGreater(float((self.logits(alt, self.field) - self.logits(self.base, self.field)).abs().max()), 1e-3)

    def test_variants_preserve_homogeneous_exactly(self):
        for kind, seed in (('centred', 0), ('uniform', 0), ('null', 1), ('null', 2)):
            v = temperature_variant(self.base, kind, seed, .5)
            w0, w1 = self.base.emu.net[0].weight[:, 1], v.emu.net[0].weight[:, 1]
            self.assertTrue(torch.allclose(w0.sum((1, 2)), w1.sum((1, 2)), atol=1e-10), kind)
            self.assertLess(float((self.logits(v, self.uni) - self.logits(self.base, self.uni)).abs().max()), 1e-9, kind)
            self.assertLess(abs(float(v.nll(self.ys, self.uni, self.tgt) - self.base.nll(self.ys, self.uni, self.tgt))), 1e-10, kind)
        c = temperature_variant(self.base, 'centred')
        W = c.emu.net[0].weight[:, 1]; self.assertEqual(float(W.abs().sum() - W[:, 1, 1].abs().sum()), 0.)   # pointwise
        self.assertGreater(float((self.logits(c, self.field) - self.logits(self.base, self.field)).abs().max()), 1e-4)
        self.assertTrue(torch.equal(self.base.emu.net[0].weight, copy.deepcopy(self.base).emu.net[0].weight))  # base untouched


# ------------------------------------------------------------------------------------------------ A04

class TestA04Selection(unittest.TestCase):
    def data(self):
        g = torch.Generator(); g.manual_seed(3)
        T = torch.tensor(np.repeat([2.0, 2.5, 3.0], 12), dtype=torch.float32)
        fr = torch.randint(1, 4, (14, 36, 4, 4), generator=g).to(torch.int8); fr[:, :12] = 4
        q = (torch.randint(0, 5, (14, 9, 4, 4), generator=g).to(torch.int8), torch.full((9,), 2.27), 'quench')
        return [(fr, T, 'eq'), q]

    def test_split_no_overlap_strata(self):
        tr, va, man = chain_split(self.data(), .25, 5)
        self.assertTrue(all(m['overlap'] == 0 for m in man))
        self.assertEqual(man[0]['n_train'] + man[0]['n_val'], 36)
        Tv = va[0][1].numpy(); self.assertEqual(sorted(set(np.round(Tv, 3))), [2.0, 2.5, 3.0])   # every T in validation
        self.assertEqual(man, chain_split(self.data(), .25, 5)[2])                               # deterministic
        self.assertEqual(int(va[0][0].shape[1]), 9)   # 1 per (T, init group) = 3 x 3

    def test_select_picks_min_validation_nll(self):
        _, rec = select_and_train(lambda: ParamKernel(1).to(DEV), self.data(),
                                  dict(lr=[1e-4, .05], iters=[30, 60], eval_every=30), 1)
        vals = [(np.mean(c['val_nll_per_chain']), c['lr'], c['iters']) for c in rec['candidates']]   # chain-level mean (paired table)
        self.assertEqual((rec['chosen']['lr'], rec['chosen']['iters']), min(vals)[1:])
        self.assertTrue(all(len(c['val_curve']) >= 1 for c in rec['candidates']))
        self.assertTrue(all(s['overlap'] == 0 for s in rec['split']))


# ------------------------------------------------------------------------------------------------ A05

class TestA05Aggregate(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp()); self.ledger = self.td / 'GL.txt'

    def tearDown(self):
        shutil.rmtree(self.td)

    def run_dir(self, name, seed, val, J2=0., contract_text=None):
        o = self.td / name; (o / 'pred').mkdir(parents=True); (o / 'contract').mkdir()
        (o / 'contract' / 'contract.json').write_text(contract_text or json.dumps(dict(seed=seed, x=name)))
        (o / 'pred' / 'p.npz').write_bytes(b'p' + name.encode())
        cfg = dict(contract=dict(J2=J2, seed=seed), methods=dict(emu={}), targets={}); (o / 'cfg_effective.json').write_text(json.dumps(cfg))
        lock.create(o / 'LOCK.json', o, ['pred/**'], [str(HERE / 'h2hlib' / 'score.py')], o / 'cfg_effective.json', ['truth/**'],
                    task_ledger=self.ledger, artifact_dirs=[o / 'contract'])
        d = lock.current_sha(o / 'LOCK.json'); time.sleep(.02); (o / 'truth').mkdir()
        np.savez(o / 'truth' / 'eq.npz', x=np.ones(2), lock_sha=d); ms = lock.write_truth_manifest(o, ['truth/eq.npz'], d)
        sc = dict(binding=dict(lock_sha256=d, truth_manifest_sha256=ms, scorer_sha256=h2h.scorer_sha(), cfg_sha256=lock.sha256(o / 'cfg_effective.json')),
                  equilibrium=dict(summary=dict(emu=dict(E_m2_L32=dict(point=val, se=.01))), deltas_vs_ref={}, insufficient_support={}))
        (o / 'score.json').write_text(json.dumps(sc)); return o

    def test_independent_ok(self):
        r = [self.run_dir(f's{k}', k, .1 + .01 * k) for k in range(3)]
        a = h2h.aggregate(r, self.td / 'agg')
        self.assertEqual(a['n_ok'], 3); self.assertGreater(a['equilibrium']['emu']['E_m2_L32']['sd'], 0); self.assertTrue(a['complete'])

    def test_audit_duplicate_path_rejected(self):
        r = self.run_dir('s0', 0, .1)
        with self.assertRaises(ValueError):
            h2h.aggregate([r, r, r], self.td / 'agg')

    def test_audit_score_only_folder_fails(self):
        r = [self.run_dir('s0', 0, .1), self.run_dir('s1', 1, .2)]
        so = self.td / 'scoreonly'; so.mkdir(); shutil.copy(r[0] / 'score.json', so / 'score.json')
        a = h2h.aggregate(r + [so], self.td / 'agg')
        self.assertEqual(a['n_planned'], 3); self.assertEqual(a['n_ok'], 2); self.assertFalse(a['complete'])

    def test_stale_score_fails(self):
        r = [self.run_dir('s0', 0, .1), self.run_dir('s1', 1, .2)]
        sc = json.loads((r[1] / 'score.json').read_text()); sc['binding']['scorer_sha256'] = '0' * 64   # code hash: warning only
        (r[1] / 'score.json').write_text(json.dumps(sc))
        with self.assertWarns(UserWarning):
            a = h2h.aggregate(r, self.td / 'agg')
        self.assertEqual(a['n_ok'], 2)
        sc['binding']['lock_sha256'] = '0' * 64; (r[1] / 'score.json').write_text(json.dumps(sc))   # stale data binding: fails
        a = h2h.aggregate(r, self.td / 'agg2'); self.assertEqual(a['n_ok'], 1); self.assertIn('binding_lock', a['failed'][0]['reasons'])

    def test_mismatch_and_same_contract_rejected(self):
        with self.assertRaises(ValueError):
            h2h.aggregate([self.run_dir('s0', 0, .1), self.run_dir('s1', 1, .2, J2=.5)], self.td / 'agg')
        same = json.dumps(dict(same=True))
        with self.assertRaises(ValueError):
            h2h.aggregate([self.run_dir('a0', 3, .1, contract_text=same), self.run_dir('a1', 4, .2, contract_text=same)], self.td / 'agg2')
        with self.assertRaises(ValueError):
            h2h.aggregate([self.run_dir('b0', 7, .1), self.run_dir('b1', 7, .2)], self.td / 'agg3')

    def test_truth_change_after_score_fails(self):
        r = [self.run_dir('s0', 0, .1), self.run_dir('s1', 1, .2)]
        np.savez(r[1] / 'truth' / 'eq.npz', x=np.zeros(2), lock_sha=lock.current_sha(r[1] / 'LOCK.json'))
        a = h2h.aggregate(r, self.td / 'agg'); self.assertEqual(a['n_ok'], 1)


# ------------------------------------------------------------------------------------------------ A06

class TestA06Masks(unittest.TestCase):
    def test_audit_unrelated_failure_does_not_change_emu(self):
        Ts = {32: [2., 2.2, 2.4]}
        tru = {32: dict(m2=np.full((3, 6), .2), m4=np.full((3, 6), .08), mabs=np.full((3, 6), .3))}
        methods = dict(emu={32: dict(m2=np.array([.2, .2, .8]), U4=np.full(3, 1 / 3))})
        before = score.score_eq(Ts, tru, methods, nb=5)
        methods['failedother'] = {32: dict(m2=np.array([.2, .2, np.nan]), U4=np.array([1 / 3, 1 / 3, np.nan]))}
        prom = {'failedother': {32: np.ones(3, bool)}}   # it PROMISED the cell and failed there
        after = score.score_eq(Ts, tru, methods, nb=5, promised=prom)
        self.assertAlmostEqual(before['summary']['emu']['E_m2_L32']['point'], 1.0)
        self.assertAlmostEqual(after['summary']['emu']['E_m2_L32']['point'], 1.0)
        f = after['summary']['failedother']; self.assertEqual(f['n_fail_L32']['point'], 1)
        self.assertAlmostEqual(f['E_m2_L32']['point'], 1 / 3)   # failure penalised (relative error 1.0), not dropped

    def test_pair_delta_independent_of_third_method(self):
        rs = np.random.RandomState(0); Ts = {32: [2.1, 2.2, 2.3, 2.4]}
        m2 = np.abs(.2 + .01 * rs.randn(4, 30)); tru = {32: dict(m2=m2, m4=m2 ** 2 * 1.3, mabs=np.sqrt(m2))}
        emu = {32: dict(m2=m2 * 1.1, m4=m2 ** 2 * 1.4, mabs=np.sqrt(m2))}
        gp = {32: dict(m2=m2.mean(1) * .97, U4=np.full(4, .5))}
        prom = {'gpfss': {32: np.array([True, True, True, False])}}
        a = score.score_eq(Ts, tru, dict(emu=emu, gpfss=gp), nb=20, promised=prom, seed=1)
        m3 = {32: dict(m2=np.full(4, np.nan), U4=np.full(4, np.nan))}
        b = score.score_eq(Ts, tru, dict(emu=emu, gpfss=gp, m3x=m3), nb=20, promised=dict(prom, m3x={32: np.ones(4, bool)}), seed=1)
        self.assertEqual(a['deltas_vs_ref']['gpfss']['E_m2_L32']['delta'], b['deltas_vs_ref']['gpfss']['E_m2_L32']['delta'])
        self.assertEqual(a['summary']['emu']['E_m2_L32']['point'], b['summary']['emu']['E_m2_L32']['point'])


# ------------------------------------------------------------------------------------------------ A07

class TestA07Stationarity(unittest.TestCase):
    def test_status_rules(self):
        self.assertEqual(signed_status((-.01, .02), .05), 'stationary')
        self.assertEqual(signed_status((.06, .2), .05), 'nonstationary')
        self.assertEqual(signed_status((-.1, .2), .05), 'undetermined')
        self.assertEqual(pos_status((.0, .04), .05), 'stationary')

    def test_stationary_and_transient_controls(self):
        stat = eq_curve('truth', None, 8, [3.0], 96, 200, 2000, 'stat_control')
        tran = eq_curve('truth', None, 8, [3.0], 96, 0, 6, 'transient_control')    # ordered starts, no burn
        self.assertEqual(eq_diagnostics(stat)['status'], ['stationary'])
        self.assertEqual(eq_diagnostics(tran)['status'], ['nonstationary'])
        self.assertFalse(eq_diagnostics({'m2': np.ones((1, 3))})['available'])

    def test_truth_nonstationary_excluded(self):
        st = eq_curve('truth', None, 8, [3.0, 3.1], 48, 200, 400, 'a'); tr = eq_curve('truth', None, 8, [3.0, 3.1], 48, 0, 6, 'b')
        truth = {8: {k: np.concatenate([tr[k][:1], st[k][1:]]) for k in ('m2', 'm4', 'mabs', 'm2_h1', 'm2_h2', 'm4_h1', 'm4_h2')}}
        r = score.score_eq({8: [3.0, 3.1]}, truth, dict(emu={8: st}), nb=5)
        self.assertEqual(r['truth_excluded_nonstationary']['L8'], [3.0]); self.assertTrue(r['extension_required'])
        self.assertEqual(r['summary']['emu']['n_cells_L8']['point'], 1)


# ------------------------------------------------------------------------------------------------ A08

class FakeC:
    def __init__(self, d, J2=0., sizes=(8, 16, 24), text='c'):
        self.dir = Path(d); self.dir.mkdir(parents=True, exist_ok=True); (self.dir / 'contract.json').write_text(text)
        self.cfg = dict(J2=J2, seed=0); self.sizes = list(sizes)


class TestA08Provenance(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp()); self.C = FakeC(self.td / 'c1'); self.mc = dict(type='param', ar=1, seed=1)
        k = ParamKernel(1).to(DEV); self.net = self.td / 'net_m3.pt'; torch.save(k.state_dict(), self.net)
        info = dict(train_sizes=[16, 24], train_on_quench=True, quench_fraction=.25, lr=.05, iters=10)
        (self.td / 'net_m3.manifest.json').write_text(json.dumps(h2h.provenance_manifest('m3', self.mc, self.C, info, self.net)))

    def tearDown(self):
        shutil.rmtree(self.td)

    def test_matching_contract_loads_with_headline(self):
        k, p = h2h.load_trained(self.mc, self.net, self.C); self.assertTrue(p['headline']); self.assertTrue(p['train_on_quench'])

    def test_other_contract_or_J2_or_sizes_refused(self):
        for C in (FakeC(self.td / 'c2', text='other'), ):
            with self.assertRaises(h2h.ProvenanceError):
                h2h.load_trained(self.mc, self.net, C)
        C3 = FakeC(self.td / 'c3', text='c'); C3.cfg['J2'] = .5     # same id text would match; J2 differs
        man = json.loads((self.td / 'net_m3.manifest.json').read_text()); man['contract_id'] = lock.sha256(C3.dir / 'contract.json')
        (self.td / 'net_m3.manifest.json').write_text(json.dumps(man))
        with self.assertRaises(h2h.ProvenanceError):
            h2h.load_trained(self.mc, self.net, C3)
        with self.assertRaises(h2h.ProvenanceError):
            h2h.load_trained(dict(self.mc, ar=4), self.net, self.C)

    def test_missing_manifest_not_headline_and_tamper(self):
        torch.save(ParamKernel(1).state_dict(), self.td / 'net_x.pt')
        _, p = h2h.load_trained(self.mc, self.td / 'net_x.pt', self.C); self.assertFalse(p['headline'])
        k = ParamKernel(1)
        with torch.no_grad():
            k.alpha += 1
        torch.save(k.state_dict(), self.net)
        with self.assertRaises(h2h.ProvenanceError):
            h2h.load_trained(self.mc, self.net, self.C)


# ------------------------------------------------------------------------------------------------ A11 / A12 / A13

class TestA11LockOps(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp()); o = self.o = self.td / 'r'; (o / 'pred').mkdir(parents=True); (o / 'contract').mkdir()
        (o / 'pred' / 'a.npz').write_bytes(b'a'); (o / 'contract' / 'contract.json').write_text('{}'); (o / 'cfg.json').write_text('{}')

    def tearDown(self):
        shutil.rmtree(self.td)

    def mk(self, required=()):
        return lock.create(self.o / 'LOCK.json', self.o, ['pred/**'], [], self.o / 'cfg.json', ['truth/**'], task_ledger=self.td / 'g.txt',
                           artifact_dirs=[self.o / 'contract'], required=required)

    def test_required_set(self):
        with self.assertRaises(RuntimeError):
            self.mk(required=['pred/a.npz', 'pred/b.npz'])
        self.mk(required=['pred/a.npz'])

    def test_preflight_catches_contract_change(self):
        self.mk(); (self.o / 'contract' / 'extra.pt').write_bytes(b'x')
        with self.assertRaises(RuntimeError):
            lock.preflight(self.o / 'LOCK.json', self.o)

    def test_truth_manifest(self):
        d, _ = self.mk(); time.sleep(.02); (self.o / 'truth').mkdir(); np.savez(self.o / 'truth' / 't.npz', x=1, lock_sha=d)
        with self.assertRaises(RuntimeError):
            lock.write_truth_manifest(self.o, ['truth/t.npz', 'truth/u.npz'], d)       # incomplete
        lock.write_truth_manifest(self.o, ['truth/t.npz'], d)
        self.assertTrue(lock.verify_truth_manifest(self.o, d)['ok'])
        np.savez(self.o / 'truth' / 't.npz', x=2, lock_sha=d); self.assertFalse(lock.verify_truth_manifest(self.o, d)['ok'])
        np.savez(self.o / 'truth' / 't.npz', x=1, lock_sha=d)
        (self.o / 'truth' / 'late.npz').write_bytes(b'z'); self.assertFalse(lock.verify_truth_manifest(self.o, d)['ok'])


class TestA12Placeholder(unittest.TestCase):
    def test_placeholder_refused(self):
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / 'c.json'; c.write_text(json.dumps(dict(placeholder='Ts/Tq are NN values', methods={})))
            with self.assertRaises(RuntimeError):
                h2h.effective_cfg(c, Path(d))


class TestA13Sweep(unittest.TestCase):
    def test_sweep_stationary_not_detailed_balanced(self):
        """Audit probe: 2x2 NN, T = 2.3, fixed-order two-colour sweep (with the code's repeated periodic neighbours)."""
        states = (2 * ((np.arange(16)[:, None] >> np.arange(4)) & 1) - 1).reshape(16, 2, 2); beta = 1 / 2.3
        energy = np.array([-np.sum(s * (np.roll(s, 1, 0) + np.roll(s, 1, 1))) for s in states])
        pi = np.exp(-beta * energy); pi /= pi.sum(); colours = np.indices((2, 2)).sum(0) % 2; K = []
        for c in range(2):
            mat = np.zeros((16, 16)); mask = colours == c
            for i, s in enumerate(states):
                field = sum(np.roll(s, k, ax) for ax in (0, 1) for k in (-1, 1)); pu = 1 / (1 + np.exp(-2 * beta * field))
                for j, z in enumerate(states):
                    if np.all(s[~mask] == z[~mask]):
                        mat[i, j] = np.prod(np.where(z[mask] == 1, pu[mask], 1 - pu[mask]))
            K.append(mat)
        P = K[0] @ K[1]; flux = pi[:, None] * P
        self.assertLess(abs(pi @ P - pi).max(), 1e-12); self.assertGreater(abs(flux - flux.T).max(), 1e-3)
        for k in K:   # each colour update alone IS reversible
            f = pi[:, None] * k; self.assertLess(abs(f - f.T).max(), 1e-12)


if __name__ == '__main__':
    unittest.main()


# ------------------------------------------------------------------------------------------------ round 3

class TestRound3(unittest.TestCase):
    def test_N3_paired_ci_calibration_point_vs_rollout(self):
        """Exact null: a point prediction whose expected E_m2 equals that of a perfect rollout with as many chains as the
        truth. The point-centred interval must reject ~5% two-sided, ~2.5% per side (percentile intervals were shifted)."""
        from scipy.optimize import brentq
        from scipy.stats import norm
        C, sig, mu = 60, .4, .2; s = sig / np.sqrt(C)
        f = lambda c: s * np.sqrt(2 / np.pi) * np.exp(-c * c / (2 * s * s)) + c * (1 - 2 * norm.cdf(-c / s)) - 2 * s / np.sqrt(np.pi)
        c = brentq(f, 0, 10 * s); rs = np.random.RandomState(11); lo_rej = hi_rej = 0; R = 160
        for r in range(R):
            draw = lambda: (lambda m2: dict(m2=m2, m4=m2 ** 2, mabs=np.sqrt(m2)))(mu * (1 + sig * rs.randn(1, C)))
            res = score.score_eq({32: [2.3]}, {32: draw()}, dict(emu={32: draw()}, gpfss={32: dict(m2=np.array([mu * (1 + c)]), U4=np.array([.5]))}),
                                 nb=200, seed=r, ref='emu')
            lo, hi = res['deltas_vs_ref']['gpfss']['E_m2_L32']['ci95']
            lo_rej += hi < 0; hi_rej += lo > 0
        self.assertLess((lo_rej + hi_rej) / R, .1); self.assertLess(lo_rej / R, .065); self.assertLess(hi_rej / R, .065)

    def test_N2_group_spread_null_and_drift(self):
        from h2hlib.stationarity import group_theta
        rs = np.random.RandomState(4); n, nT = 24, 300
        m2a = .1 * (1 + .2 * rs.randn(nT, n)); m2b = .1 * (1 + .2 * rs.randn(nT, n))
        d = dict(m2=.5 * (m2a + m2b), m2_h1=m2a, m2_h2=m2b, m4_h1=m2a ** 2 * 1.2, m4_h2=m2b ** 2 * 1.2)
        st = eq_diagnostics(d, dict(nb=60))['status']
        self.assertLess(np.mean([x == 'nonstationary' for x in st]), .05)
        grp_false = np.mean([(lambda th, se: th - 1.96 * se > (.06 * d['m2'][i].mean()) ** 2)(*group_theta(d['m2'][i])) for i in range(nT)])
        self.assertLess(grp_false, .03)                                              # verifier: ~5% with the old range statistic
        d2 = dict(d, m2=d['m2'].copy()); d2['m2'][:, 0::3] *= 2.                  # one initial-condition group off by 2x
        st2 = eq_diagnostics(d2, dict(nb=30))['status']; self.assertGreater(np.mean([x == 'nonstationary' for x in st2]), .5)

    def test_N2_aggregate_partial(self):
        A = TestA05Aggregate(); A.setUp()
        try:
            r = [A.run_dir(f's{k}', k, .1 + .01 * k) for k in range(2)]
            sc = json.loads((r[1] / 'score.json').read_text())
            sc['equilibrium'].update(extension_required=True, truth_excluded_nonstationary={'L32': [2.42]})
            (r[1] / 'score.json').write_text(json.dumps(sc))
            a = h2h.aggregate(r, A.td / 'agg')
            self.assertEqual(a['status'], 'partial'); self.assertFalse(a['complete'])
            self.assertEqual(a['stationarity_per_contract'][1]['excluded_truth_cells'], {'L32': [2.42]})
        finally:
            A.tearDown()

    def test_N7_edge_policy(self):
        d = TestA04Selection().data()
        _, rec = select_and_train(lambda: ParamKernel(1).to(DEV), d, dict(lr=[1e-4, 1e-3], iters=[20, 40], eval_every=20), 1)
        self.assertIn('lr_max', rec['edge_flags_initial']); self.assertTrue(rec['expansion'])
        self.assertIn(.004, [e[0] for e in rec['expansion']])                      # lr x4 from the lr_max edge
        self.assertTrue(any(c.get('expansion') for c in rec['candidates']))

    def test_N7_load_without_contract_not_headline(self):
        P = TestA08Provenance(); P.setUp()
        try:
            _, p = h2h.load_trained(P.mc, P.net, None); self.assertFalse(p['headline'])
        finally:
            P.tearDown()

    def test_N6_candidate_cache_and_job(self):
        with tempfile.TemporaryDirectory() as td:
            d = TestA04Selection().data(); f = lambda: ParamKernel(1).to(DEV); sel = dict(lr=[1e-3, 1e-2], iters=[20], eval_every=20, expand_on_edge=False)
            _, r1 = select_and_train(f, d, sel, 1, cache=td, only=(1e-2, 20))
            self.assertTrue((Path(td) / 'cand_lr0.01_it20.pt').exists())
            _, rec = select_and_train(f, d, sel, 1, cache=td)
            c = [x for x in rec['candidates'] if x['lr'] == 1e-2][0]; self.assertEqual(c['val_nll'], r1['val_nll'])   # re-used


class TestRound3ReceptiveField(unittest.TestCase):
    def test_centred_temperature_receptive_field_radius_1(self):
        """Doc fix: 'centred' is pointwise only in the FIRST layer; a single-site T change moves logits up to Chebyshev
        distance 1 and no further."""
        base = TestA03TemperatureVariants(); base.setUp(); c = temperature_variant(base.base, 'centred'); l = 24
        T = torch.full((3, l, l), 2.27, dtype=torch.float64, device=DEV); T2 = T.clone(); T2[:, 12, 12] = 2.6
        diff = (base.logits(c, T2) - base.logits(c, T)).abs().amax((0, 2))[0]   # [l, l]
        ii, jj = torch.meshgrid(torch.arange(l), torch.arange(l), indexing='ij'); dist = torch.maximum((ii - 12).abs(), (jj - 12).abs()).to(DEV)
        self.assertGreater(float(diff[dist == 1].max()), 1e-6); self.assertEqual(float(diff[dist >= 2].max()), 0.)


class TestReviewA10Selection(unittest.TestCase):
    """Audit review A10 (M-A): paired validation-NLL table with SE, one-SE tie rule (deterministic 'simplest'), rollout
    criterion option, and the replication-contrast distribution."""

    def test_paired_table_and_tie_rule(self):
        from h2hlib.kernels import paired_nll_table, tie_rule_choice
        rs = np.random.RandomState(0); base = rs.randn(40)
        cands = [dict(name='a', lr=.01, iters=400), dict(name='b', lr=.001, iters=800), dict(name='c', lr=.01, iters=800)]
        nz = rs.randn(40); nz -= nz.mean()
        chain = dict(a=base + .5, b=base + .001 + .01 * nz, c=base)   # a clearly worse; b within 1 SE of c
        best, tab = paired_nll_table(cands, chain)
        self.assertEqual(best, 'c'); self.assertAlmostEqual(tab['c']['delta_vs_min'], 0.); self.assertGreater(tab['a']['z'], 10)
        self.assertEqual(tie_rule_choice(cands, tab, best, 'min')[0], 'c')
        ch, tied = tie_rule_choice(cands, tab, best, 'one_se', 1.0)
        self.assertEqual(sorted(tied), ['b', 'c']); self.assertEqual(ch, 'b')        # same iters: smaller lr is 'simplest'
        cands2 = [dict(name='a', lr=.01, iters=400), dict(name='b', lr=.001, iters=800), dict(name='c', lr=.01, iters=200)]
        self.assertEqual(tie_rule_choice(cands2, tab, best, 'one_se', 1.0)[0], 'c')   # fewest iters first

    def test_select_records_table_and_rules(self):
        d = TestA04Selection().data(); f = lambda: ParamKernel(1).to(DEV)
        _, r = select_and_train(f, d, dict(lr=[1e-3, 1e-2], iters=[20], eval_every=20, expand_on_edge=False), 1)
        self.assertIn('paired_val_nll_vs_min', r); self.assertEqual(r['criterion'], 'val_nll')
        t = r['paired_val_nll_vs_min'][r['min_val_nll_candidate']]; self.assertAlmostEqual(t['delta_vs_min'], 0.); self.assertEqual(t['n_chains'], 9 + 2)
        _, r2 = select_and_train(f, d, dict(lr=[1e-3, 1e-2], iters=[20], eval_every=20, expand_on_edge=False, criterion='val_nll_one_se', k_se=1.), 1)
        self.assertIn(r2['chosen']['name'], r2['tied_within_k_se'])
        _, r3 = select_and_train(f, d, dict(lr=[1e-2], iters=[20], eval_every=20, expand_on_edge=False, criterion='rollout_val',
                                            rollout=dict(chains=6, burn=5, nrec=10)), 1)
        self.assertEqual(r3['criterion'], 'rollout_val'); self.assertIn('score', r3['rollout_val'][r3['chosen']['name']])
        with self.assertRaises(ValueError):
            select_and_train(f, d, dict(lr=[1e-2], iters=[20], criterion='test_truth'), 1)

    def test_aggregate_replication_contrast(self):
        A = TestA05Aggregate(); A.setUp()
        try:
            r = [A.run_dir(f's{k}', k, .1 + .01 * k) for k in range(2)]
            for o in r:   # inject PAIRED contrasts (the only admissible source, R02) into the score
                sc = json.loads((o / 'score.json').read_text())
                sc['equilibrium']['pair_contrasts'] = {f'{m}__vs__gpfss': dict(E_m2_L32=dict(delta=d, n_common=5, se=.01)) for m, d in (('emu', .05), ('emu_s2', .15))}
                (o / 'score.json').write_text(json.dumps(sc))
            a = h2h.aggregate(r, A.td / 'agg', rc=dict(methods=['emu', 'emu_s2'], vs='gpfss', stats=['E_m2_L32', 'E_m2_broad_L32']))
            dist = a['replication_contrast']['distribution']['E_m2_L32']
            self.assertEqual((dist['n_planned'], dist['n_ok'], dist['n_failed']), (4, 4, 0)); self.assertEqual(dist['frac_variant_better'], 0.)
            self.assertEqual(a['replication_contrast']['rejected_stats'], ['E_m2_broad_L32'])      # broad: no GP support -> dropped
        finally:
            A.tearDown()


class TestAuditFollowup(unittest.TestCase):
    """AUDIT_FOLLOWUP_2026-10-15 R02 / R05, re-implemented from audit/review_followup_20261015/h2h_probe.py."""

    def test_R02_contrast_on_common_mask(self):
        Ts = np.linspace(2.1, 2.5, 9); C = 12; m2 = np.full((9, C), .25); m4 = np.full((9, C), .1)
        truth = dict(m2=m2, m4=m4, mabs=np.sqrt(m2) * .9); emu_m2 = m2.copy(); emu_m2[:5] *= 1.1
        emu = dict(m2=emu_m2, m4=m4, mabs=np.sqrt(emu_m2) * .9)
        gp_m2 = np.full(9, np.nan); gp_m2[:5] = .25 * 1.08; gp = dict(m2=gp_m2, U4=np.where(np.isfinite(gp_m2), 1 - .1 / (3 * .25 ** 2), np.nan))
        eq = score.score_eq({64: Ts}, {64: truth}, {'emu_s1': {64: emu}, 'gpfss': {64: gp}}, nb=10, ref='emu_s1', broad=Ts, extra_pairs=[('emu_s1', 'gpfss')])
        # separate summaries (9 T vs 5 T): emu .0556 < gp .08  -> the OLD aggregate gave emu - gp = -0.024 (wrong sign)
        self.assertAlmostEqual(eq['summary']['emu_s1']['E_m2_L64']['point'] - eq['summary']['gpfss']['E_m2_L64']['point'], -.0244, places=3)
        c = eq['pair_contrasts']['emu_s1__vs__gpfss']['E_m2_L64']
        self.assertAlmostEqual(c['delta'], +.02, places=6); self.assertEqual(c['n_common'], 5)        # common mask: emu .10 vs gp .08
        self.assertAlmostEqual(c['delta'], -eq['deltas_vs_ref']['gpfss']['E_m2_L64']['delta'], places=9)
        A = TestA05Aggregate(); A.setUp()
        try:
            o = A.run_dir('s0', 0, .1); sc = json.loads((o / 'score.json').read_text()); sc['equilibrium'] = eq; sc['equilibrium']['insufficient_support'] = {}
            (o / 'score.json').write_text(json.dumps(sc, default=score._f))
            a = h2h.aggregate([o], A.td / 'agg', min_ok=1, rc=dict(methods=['emu_s1'], vs='gpfss', stats=['E_m2_L64', 'E_m2_broad_L64']))
            d = a['replication_contrast']['distribution']
            self.assertAlmostEqual(d['E_m2_L64']['mean'], +.02, places=6); self.assertEqual(d['E_m2_L64']['units'][0]['n_common'], 5)
            self.assertNotIn('E_m2_broad_L64', d); self.assertIn('E_m2_broad_L64', a['replication_contrast']['rejected_stats'])
        finally:
            A.tearDown()

    def test_R05_edge_by_active_criterion(self):
        from unittest.mock import patch
        from h2hlib import kernels as K

        def fake_train(factory, tr, va, lr, iters, seed, q, ee, cache):   # NLL winner interior (.002, 200); rollout winner on the lr edge
            v = (lr - .002) ** 2 + (iters - 200) ** 2
            return (lr, iters), dict(name=K._cand_name(lr, iters), lr=lr, iters=iters, val_nll=v, val_nll_per_chain=[v, v + 1e-12])
        sel = dict(lr=[.001, .002, .004], iters=[100, 200, 400], criterion='rollout_val', rollout={}, expand_on_edge=True)
        with patch.object(K, 'chain_split', return_value=([], [], [])), patch.object(K, 'train_candidate', side_effect=fake_train), \
             patch.object(K, 'rollout_val_score', side_effect=lambda model, va, rcfg, seed: dict(score=-model[0] + abs(model[1] - 200))):
            _, rec = K.select_and_train(None, [], sel, 1)
        self.assertEqual(rec['initial_winner']['lr'], .004); self.assertIn('lr_max', rec['edge_flags_initial'])
        self.assertEqual(rec['expansion'], [[.016, 200]]); self.assertEqual(rec['chosen']['lr'], .016)   # expansion happened, re-selected by rollout
        with patch.object(K, 'chain_split', return_value=([], [], [])), patch.object(K, 'train_candidate', side_effect=fake_train):
            _, rec2 = K.select_and_train(None, [], dict(sel, criterion='val_nll'), 1)
        self.assertEqual(rec2['chosen']['lr'], .002); self.assertEqual(rec2['expansion'], [])              # NLL winner interior: no expansion
