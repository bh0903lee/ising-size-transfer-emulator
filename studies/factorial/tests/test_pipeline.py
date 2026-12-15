"""Data / reference / training / evaluation tests (GPU, small). Runner CLI tests: test_runner.py. Analysis: test_analysis.py."""
import os, sys, json, tempfile, unittest
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import fcore, evaluate, train, run  # noqa: E402
import p2  # noqa: E402
from fmodel import from_p2, build  # noqa: E402

CUDA = torch.cuda.is_available()
DEV = fcore.DEV   # CUDA when available, else CPU
PILOT_NET = os.path.join(fcore.P2DIR, 'net_C4r5_s1.pt')   # not released: a released net of the same variant (C4r5) stands in
if not os.path.exists(PILOT_NET):
    PILOT_NET = os.path.join(HERE, '..', 'headtohead', 'MAIN_OUT', 's0', 'pred', 'net_emu_s1.pt')


class TestData(unittest.TestCase):
    def test_val_data_equals_pilot2(self):
        """fcore.make_data reproduces pilot 2's held-out data file bit for bit (same label, layout, burn-in, frame loop)."""
        if not os.path.exists(os.path.join(fcore.P2DIR, 'data_val.pt')):
            self.skipTest('raw arrays not released (pilot-2 data_val.pt)')
        if not CUDA:
            self.skipTest('needs a CUDA GPU (the pilot-2 data were generated with CUDA random streams)')
        ref = torch.load(os.path.join(fcore.P2DIR, 'data_val.pt'))
        with tempfile.TemporaryDirectory() as d:
            new = fcore.make_data(os.path.join(d, 'v.pt'), 'val', 16, 64, 300)
        self.assertTrue(torch.equal(ref[0], new[0]) and torch.equal(ref[1], new[1]))

    def test_cached_data_metadata_checked(self):
        """F03 counterexample: a cached file made with other settings is refused, not silently returned."""
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.pt')
            fcore.make_data(p, 'train', 16, 3, 7, temps=[2.3], burn=5)
            self.assertEqual(tuple(fcore.make_data(p, 'train', 16, 3, 7, temps=[2.3], burn=5)[0].shape), (7, 3, 8, 8))
            with self.assertRaises(fcore.MetadataMismatch):
                fcore.make_data(p, 'train', 8, 2, 10, temps=[2.3], burn=5)
            with self.assertRaises(fcore.MetadataMismatch):
                fcore.make_data(p, 'train', 16, 3, 7, temps=[2.4], burn=5)
            os.remove(p + '.meta.json')
            with self.assertRaises(fcore.MetadataMismatch):
                fcore.make_data(p, 'train', 16, 3, 7, temps=[2.3], burn=5)

    def test_contract(self):
        with self.assertRaises(fcore.ContractError):
            fcore.make_data('/nonexistent/x.pt', 'train', 24, 2, 2)
        with self.assertRaises(fcore.ContractError):
            fcore.make_refstats('/nonexistent/x.npz', 24, [2.3], 2, 1, 20, (1,), role='train')
        with self.assertRaises(fcore.ContractError):
            fcore.make_refstats('/nonexistent/x.npz', 32, [2.3], 2, 1, 20, (1,), role='val')
        with tempfile.TemporaryDirectory() as d:
            r = fcore.make_refstats(os.path.join(d, 'v.npz'), 24, [2.3], 3, 2, 10, (1,), role='val')
            self.assertEqual(r['role'], 'val')

    def test_ref_roles_distinct_streams(self):
        with tempfile.TemporaryDirectory() as d:
            a = fcore.make_refstats(os.path.join(d, 'a.npz'), 8, [2.3], 4, 2, 10, (1,), role='train')
            fcore.L_VAL_SAVE = fcore.L_VAL
            fcore.L_VAL = (8,)
            try:
                b = fcore.make_refstats(os.path.join(d, 'b.npz'), 8, [2.3], 4, 2, 10, (1,), role='val')
            finally:
                fcore.L_VAL = fcore.L_VAL_SAVE
        self.assertFalse(np.allclose(a['fbar'], b['fbar']))

    def test_refstats_chunking_invariant(self):
        """F11: lag history across chunk boundaries for chunk = 1, maxlag-1, maxlag, maxlag+1 equals one big chunk."""
        with tempfile.TemporaryDirectory() as d:
            ref = fcore.make_refstats(os.path.join(d, 'r.npz'), 8, [2.3, 2.6], 6, 5, 40, (2, 5), chunk=1000, store_frames=True)
            frames = np.load(os.path.join(d, 'r.npz.frames.npy'))
            for ch in (1, 4, 5, 6):
                a = fcore.make_refstats(os.path.join(d, f'a{ch}.npz'), 8, [2.3, 2.6], 6, 5, 40, (2, 5), chunk=ch)
                self.assertTrue(np.allclose(a['fbar'], ref['fbar'], rtol=1e-6, atol=1e-7), ch)
                self.assertTrue(np.isfinite(a['fbar']).all())
        self.assertEqual(frames.shape, (40, 12, 4, 4))
        with self.assertRaises(ValueError):
            fcore.make_refstats('/nonexistent/x.npz', 8, [2.3], 2, 1, 5, (5,))

    def test_ref_metadata_checked(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'r.npz')
            fcore.make_refstats(p, 8, [2.3], 4, 2, 10, (1,))
            meta = fcore.ref_meta('train', 8, [2.3], 4, 2, 10, (1,), False)
            fcore.load_ref(p, meta)
            with self.assertRaises(fcore.MetadataMismatch):
                fcore.load_ref(p, dict(meta, L=16))
            with self.assertRaises(fcore.MetadataMismatch):
                fcore.load_ref(p, dict(meta, role='val'))

    def test_obs_against_direct(self):
        g = torch.Generator(device=DEV).manual_seed(0)
        y = (torch.randint(0, 5, (3, 6, 6), generator=g, device=DEV).float() - 2) / 2
        m, f = fcore.Obs.frame(y)
        yy = y[0].cpu().numpy()
        e = np.mean(yy * (np.roll(yy, 1, 0) + np.roll(yy, 1, 1))) / 2
        k = 2 * np.pi / 6
        r = np.arange(6)
        S10 = abs((yy * np.exp(-1j * k * r)[:, None]).sum()) ** 2 / 36
        S01 = abs((yy * np.exp(-1j * k * r)[None, :]).sum()) ** 2 / 36
        self.assertAlmostEqual(float(f[0, 2]), e, places=5)
        self.assertAlmostEqual(float(f[0, 3]), (S10 + S01) / 2, places=4)
        sy = fcore.Obs.frame_sym(y)
        self.assertAlmostEqual(float(sy[0, 0] + sy[0, 1]) / 2, e, places=5)
        ser = fcore.Obs((1, 2)).series(torch.stack([y, -y, y]))
        self.assertTrue(torch.isnan(ser[0, 0, 5]) and not torch.isnan(ser[1, 0, 5]))
        v = fcore.Obs((1, 2)).lag_valid(3)
        self.assertEqual(v[:, 5].tolist(), [False, True, True])
        self.assertEqual(v[:, 6].tolist(), [False, False, True])


class TestEval(unittest.TestCase):
    def test_curve_equals_p2(self):
        """evaluate.curve (unchunked, p2 label, extended + blocks) reproduces p2.curve's m2/m4/half (emulator and truth)."""
        if not os.path.exists(PILOT_NET):
            self.skipTest('checkpoint not found (run checkpoints/install.py)')
        net = from_p2('C4r5', torch.load(PILOT_NET, map_location=DEV), DEV).eval()
        ref = p2.Emu(**p2.VARS['C4r5']).to(DEV)
        ref.load_state_dict(torch.load(PILOT_NET, map_location=DEV))
        Ts = np.array([2.2, 2.6])
        a = p2.curve('emu', ref.eval(), 16, Ts, 6, 5, 12, 'C4r5_s1')
        b = evaluate.curve('emu', net, 16, Ts, 6, 5, 12, 'C4r5_s1', extended=True, lags=(1, 3), nblocks=3)
        for k in ('m2', 'm4', 'half'):
            self.assertTrue(np.array_equal(a[k], b[k]), k)
        self.assertTrue(np.allclose(b['blocks'][0].mean(-1), b['m2'], rtol=1e-5))
        a = p2.curve('truth', None, 16, Ts, 6, 5, 12, 'truth')
        b = evaluate.curve('truth', None, 16, Ts, 6, 5, 12, 'truth', extended=True, lags=(1, 3))
        for k in ('m2', 'm4', 'half'):
            self.assertTrue(np.array_equal(a[k], b[k]), k)

    def test_chunks_crn_and_checkpoint_resume(self):
        """Chunked CRN rollouts are deterministic and independent of the tag; a rollout resumed from a mid-run checkpoint
        (generator + accumulator state) equals the uninterrupted one bit for bit (m7)."""
        if not os.path.exists(PILOT_NET):
            self.skipTest('checkpoint not found (run checkpoints/install.py)')
        net = from_p2('C4r5', torch.load(PILOT_NET, map_location=DEV), DEV).eval()
        Ts = np.array([2.2, 2.3, 2.6])
        a = evaluate.curve('emu', net, 16, Ts, 4, 10, 30, 'x', label=('roll', 'crn_s1', 16), chunks=3)
        b = evaluate.curve('emu', net, 16, Ts, 4, 10, 30, 'y', label=('roll', 'crn_s1', 16), chunks=3)
        self.assertTrue(np.array_equal(a['m2'], b['m2']))           # tag does not matter with an explicit (CRN) label
        with tempfile.TemporaryDirectory() as d:
            # resume: run with checkpoints, delete the final chunk results, keep a mid-run checkpoint -> identical result
            c = evaluate.curve('emu', net, 16, Ts, 4, 10, 30, 'x', label=('roll', 'crn_s1', 16), chunks=3, ckpt_dir=d, ckpt_every=7)
            self.assertTrue(np.array_equal(a['m2'], c['m2']))
            os.remove(os.path.join(d, 'done_chunk2.pt'))
            g = fcore.gen('roll', 'crn_s1', 16, 2)
            # build a checkpoint at step 21 by running a partial chunk with ckpt_every=21 and total 40 -> ckpt left at 21
            ck = os.path.join(d, 'ckpt_chunk2.pt')
            evaluate._curve_chunk('emu', net, 16, np.repeat(Ts[2:], 4), 10, 30, g, False, (4,), 8, None, 'x', DEV, ckpt=ck,
                                  ckpt_every=21)
            self.assertTrue(os.path.exists(ck))
            e = evaluate.curve('emu', net, 16, Ts, 4, 10, 30, 'x', label=('roll', 'crn_s1', 16), chunks=3, ckpt_dir=d, ckpt_every=21)
            self.assertTrue(np.array_equal(a['m2'], e['m2']) and np.array_equal(a['m4'], e['m4']))

    def test_truth_reuse_rule(self):
        full = json.load(open(os.path.join(HERE, 'configs', 'full.json')))['eval']
        for L, (d, c) in evaluate.PILOT_TRUTH.items():
            if not os.path.exists(os.path.join(fcore.P2DIR if d == 'pilot2' else fcore.P2BDIR, f'curve_truth_L{L}.npz')):
                self.skipTest('raw arrays not released (pilot truth curves)')
        for L in (16, 32, 64, 128):
            self.assertIsNotNone(evaluate.pilot_truth_match(L, full), L)
        self.assertIsNone(evaluate.pilot_truth_match(64, dict(full, chains=96)))
        self.assertIsNone(evaluate.pilot_truth_match(64, dict(full, Ts=[2.2, 2.3])))          # F12: no exception

    def test_metrics_floor_crossings_stationarity(self):
        rs = np.random.RandomState(0)
        Ts = np.linspace(2.0, 2.6, 7)

        def fake(Lfac, C=400, drift=0.0):
            u = 0.6 - 0.3 * np.tanh(Lfac * (Ts - 2.3))
            m2 = np.ones((7, C)) * 0.2 * (1 + 0.01 * rs.randn(7, C))
            m4 = (1 - u)[:, None] * 3 * m2 ** 2
            blocks = np.stack([np.repeat(m2[..., None], 8, -1) * (1 + drift * np.linspace(-1, 1, 8)) + 0.002 * rs.randn(7, C, 8)] * 3)
            return dict(m2=m2, m4=m4, half=np.zeros(7), blocks=blocks)
        c1, c2 = fake(2.0), fake(4.0)
        met = evaluate.metrics(c1, c1, Ts, nboot=100, nfloor=50)
        self.assertAlmostEqual(met['D_U4'], 0.0)
        self.assertLess(met['floor_U4'], met['floor_half_U4'])          # equal-sample floor is the smaller one (~1/sqrt2)
        self.assertFalse(met['nonstationary_flag'])
        self.assertTrue(evaluate.metrics(fake(2.0, drift=0.2), c1, Ts, nboot=20, nfloor=10)['nonstationary_flag'])
        cr = evaluate.crossings(c1, c2, Ts, nboot=100)
        self.assertLess(abs(cr['point'] - 2.3), 0.02)
        self.assertEqual(cr['frac_none'], 0.0)
        # F13 counterexamples: an up crossing only, and +-+- with three crossings
        T4 = np.arange(4.)
        self.assertEqual(evaluate.crossings_down(T4, np.zeros(4), np.array([-1, 1, 1, 1.])), [])
        self.assertEqual([k for _, k in evaluate.crossings_any(T4, np.zeros(4), np.array([-1, 1, 1, 1.]))], ['up'])
        self.assertEqual(len(evaluate.crossings_any(T4, np.zeros(4), np.array([1, -1, 1, -1.]))), 3)
        self.assertEqual(len(evaluate.crossings_down(T4, np.zeros(4), np.array([1, -1, 1, -1.]))), 2)


class TestTrain(unittest.TestCase):
    @unittest.skipUnless(CUDA, 'GPU-sized test; runs on CUDA')
    def test_pretrain_reproduces_p2_train(self):
        """train.pretrain (order_min = 2, pilot data layout) equals p2.train bit for bit in the weights (20 iterations, tiny
        data, both under cudnn.deterministic); held-out NLL equal to 1e-6 (v2 averages per-temperature means)."""
        train.setup_determinism()
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                p2.NTR = 40
                ref, rinfo = p2.train('C4r5', 1, 20)
                data = torch.load('data_train.pt')
                val = torch.load('data_val.pt')
            finally:
                os.chdir(old)
        net, info = train.pretrain(dict(hist=1, rf=5, ar=4), 1, data, val, dict(order_min=2, iters_pre=20, lr_pre=2e-3), DEV)
        for (k, a), (_, b) in zip(ref.state_dict().items(), net.state_dict().items()):
            self.assertTrue(torch.equal(a, b), k)
        self.assertAlmostEqual(info['val_nll'], rinfo['val_nll'], delta=1e-6 * rinfo['val_nll'])

    def _fixture(self):
        rs = np.random.RandomState(0)
        fr = torch.as_tensor(rs.randint(0, 5, (30, len(fcore.TG) * 2, 4, 4)), dtype=torch.int8)
        T = torch.as_tensor(np.repeat(fcore.TG, 2), dtype=torch.float32)
        ref8 = rs.randint(0, 5, (25, 3 * 48, 4, 4)).astype(np.int8)
        return fr, T, ref8

    def test_finetune_deterministic_matched_minibatches_and_balance(self):
        """(i) nll arm deterministic; (ii) matched arms draw identical NLL minibatches; (iii) calibrated / per-step balancing
        give ||c g_R|| / ||g_NLL|| = rho exactly per step (per_step) or at calibration (calibrated); held-out SE per T."""
        fr, T, ref8 = self._fixture()
        temps = [2.2, 2.2691853, 2.5]
        pools = lambda: [train.Pool('pilot', fr, T.numpy()), train.Pool('ref8', ref8, np.repeat(temps, 48))]
        cfg = dict(order_min=4, iters_fine=4, lr_fine=3e-4, nll_mem_gb=1.0,
                   r1=dict(every=1, sizes=[8], temps=temps, chains=48, K={'8': 8}, W=8, burn={'8': 5}, lags=[2, 4],
                           stat_scales=dict(U4=0.01, logm2=0.02, e=0.005, logS1=0.03, logS11=0.03, rho=0.02), stat_weights={},
                           mem_gb=0.5, calib_updates=2))
        with tempfile.TemporaryDirectory() as d:
            r = fcore.make_refstats(os.path.join(d, 'r.npz'), 8, temps, 16, 5, 30, (2, 4))
        refs = {8: r}
        outs = []
        for _ in range(2):
            torch.manual_seed(0)
            net = build(dict(hist=2, rf=3, ar=2), DEV)
            info = train.finetune(net, dict(pool='l16'), 1, pools()[:1], (fr, T), None, cfg, 'x', DEV)
            outs.append(torch.cat([p.detach().reshape(-1) for p in net.parameters()]))
        self.assertTrue(torch.equal(outs[0], outs[1]))
        self.assertEqual(info['r1_s'], 0.0)
        self.assertEqual(len(info['val_nll_per_T']), len(fcore.TG))
        o1 = train.orders(pools(), 10, 4, 1, 'fine')
        o2 = train.orders(pools(), 10, 4, 1, 'fine')
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(o1, o2)))
        for bal in ('per_step', 'calibrated'):
            torch.manual_seed(0)
            net = build(dict(hist=2, rf=3, ar=2), DEV)
            info = train.finetune(net, dict(pool='matched', r1=True, rho=0.3, balance=bal), 1, pools(), (fr, T), refs, cfg, 'x', DEV)
            rat = [rec['ratio'] for rec in info['log'] if 'ratio' in rec]
            self.assertEqual(len(rat), 4)
            if bal == 'per_step':
                self.assertTrue(np.allclose(rat, 0.3, rtol=1e-5))
            else:
                self.assertAlmostEqual(info['calibration']['c'] * info['calibration']['gR_median'] / info['calibration']['gnll_median'], 0.3, places=6)
            self.assertTrue(all(np.isfinite([rec['cos'] for rec in info['log'] if 'cos' in rec])))

    def test_crn_label_per_structure(self):
        """N2: evaluation random numbers are shared across arms of one structure only."""
        self.assertEqual(run.eval_label('rf5_ar4_h1', 1, 64), run.eval_label('rf5_ar4_h1', 1, 64))
        self.assertNotEqual(run.eval_label('rf5_ar4_h1', 1, 64), run.eval_label('rf3_ar4_h1', 1, 64))
        self.assertNotEqual(run.eval_label('rf5_ar4_h1', 1, 64), run.eval_label('rf5_ar4_h1', 2, 64))

    def test_content_hash_ignores_timing(self):
        """N1: outputs that differ only in timing / host fields have the same content hash."""
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, 'a.json'), os.path.join(d, 'b.json')
            json.dump(dict(x=1, val_s=3.0, log=[dict(it=0, s=1.0)], written='now'), open(a, 'w'))
            json.dump(dict(x=1, val_s=9.0, log=[dict(it=0, s=7.0)], written='later'), open(b, 'w'))
            self.assertEqual(run.content_hash(a), run.content_hash(b))
            json.dump(dict(x=2, val_s=9.0, log=[dict(it=0, s=7.0)]), open(b, 'w'))
            self.assertNotEqual(run.content_hash(a), run.content_hash(b))
            np.savez(os.path.join(d, 'c.npz'), m2=np.ones(3), seconds=1.0)
            np.savez(os.path.join(d, 'e.npz'), m2=np.ones(3), seconds=2.0)
            self.assertEqual(run.content_hash(os.path.join(d, 'c.npz')), run.content_hash(os.path.join(d, 'e.npz')))
            torch.save({'w': torch.ones(2)}, os.path.join(d, 'n1.pt'))
            torch.save({'w': torch.ones(2)}, os.path.join(d, 'n2.pt'))
            self.assertEqual(run.content_hash(os.path.join(d, 'n1.pt')), run.content_hash(os.path.join(d, 'n2.pt')))

    def test_info_contract_table(self):
        cfg = json.load(open(os.path.join(HERE, 'configs', 'full.json')))
        ic = run.info_contract(cfg)
        self.assertEqual(ic['nllm']['chain_frames_total'], ic['nllm_r1']['chain_frames_total'])
        self.assertEqual(ic['nllm']['spin_updates_total'], ic['r1']['spin_updates_total'])
        self.assertLess(ic['nll']['chain_frames_total'], ic['nllm']['chain_frames_total'])
        run.validate_config(cfg)
        bad = json.loads(json.dumps(cfg))
        bad['train']['r1']['sizes'] = [8, 24]
        with self.assertRaises(ValueError):
            run.validate_config(bad)


if __name__ == '__main__':
    unittest.main()
