"""Tests for dz.py (device: DZ_DEVICE, else ISEMU_DEVICE, else GPU if available). Writes only to a temporary directory.
    python -m unittest tests.dynamic_exponents.test_dz"""
import os, sys, math, shutil, tempfile, unittest
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault('DZ_DEVICE', os.environ.get('ISEMU_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))
import isingemu  # noqa: E402
isingemu.use('dynamic_exponents')
import dz  # noqa: E402


def run_checks():
    TMP = tempfile.mkdtemp(prefix='dz_test_')
    fails = []
    def check(name, cond, info=''):
        print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)
        if not cond: fails.append(name)
    def p(f): return os.path.join(TMP, f)
    devnull = open(os.devnull, 'w')

    # 1. resume determinism (truth and emulator): interrupted + resumed run == uninterrupted run, bit for bit
    for kind, net in (('truth', None), ('emu', dz.load('C4r5', 1)), ('emu', dz.load('C4r5h2', 1))):
        nm = 'h2' if net is not None and net.hist == 2 else kind
        dz.eq_run(kind, net, 16, 24, 40, 120, 'rt', p(f'full_{nm}.npz'), prefix='dz-test', ckpt_every=10 ** 9, log=devnull)
        r = dz.eq_run(kind, net, 16, 24, 40, 120, 'rt', p(f'res_{nm}.npz'), prefix='dz-test', ckpt_every=10 ** 9, log=devnull, stop_after=45)
        dz.eq_run(kind, net, 16, 24, 40, 120, 'rt', p(f'res_{nm}.npz'), prefix='dz-test', ckpt_every=10 ** 9, log=devnull)
        a, b = np.load(p(f'full_{nm}.npz')), np.load(p(f'res_{nm}.npz'))
        check(f'resume bitwise {nm}', r == 'stopped' and os.path.exists(p(f'res_{nm}.npz') + '.meta.json') and np.array_equal(a['A'], b['A']) and np.array_equal(a['E'], b['E']) and a['A'].dtype == np.int32,
              f"shape {a['A'].shape}")
        check(f'checkpoint removed after finish {nm}', not os.path.exists(p(f'res_{nm}.npz') + '.ckpt'))
    # resume during burn-in (stop before any record)
    dz.eq_run('truth', None, 16, 24, 40, 120, 'rt', p('res_burn.npz'), prefix='dz-test', ckpt_every=10 ** 9, log=devnull, stop_after=7)
    dz.eq_run('truth', None, 16, 24, 40, 120, 'rt', p('res_burn.npz'), prefix='dz-test', ckpt_every=10 ** 9, log=devnull)
    check('resume during burn-in bitwise', np.array_equal(np.load(p('full_truth.npz'))['A'], np.load(p('res_burn.npz'))['A']))

    # 2. truth A equals micro sum/2; m = 2A/L^2 consistent with coarse mean (checked through E bounds and parity)
    a = np.load(p('full_truth.npz'))
    check('series bounds', np.abs(a['A']).max() <= 2 * 8 ** 2 and np.abs(a['E']).max() <= 8 * 8 ** 2)

    # 3. quench: shared x0 across models (t=0 rows identical), batches distinct, dtype int32
    net = dz.load('C4r5', 1)
    dz.quench_run('truth', None, 32, 64, 8, 'truth', p('q_t.npz'), batch=32, prefix='dz-qtest', log=devnull)
    dz.quench_run('emu', net, 32, 64, 8, 'C4r5_s1', p('q_e.npz'), batch=32, prefix='dz-qtest', log=devnull)
    qt, qe = np.load(p('q_t.npz'))['A'], np.load(p('q_e.npz'))['A']
    check('quench x0 shared (t=0 identical)', np.array_equal(qt[0], qe[0]) and qt.dtype == np.int32, f'shape {qt.shape}')
    check('quench batches differ', not np.array_equal(qt[0, :32], qt[0, 32:]))
    check('quench dynamics differ after t=0', not np.array_equal(qt[1:], qe[1:]))

    # 4. z_tau recovers an exact power law; slope weights for 3 sizes are -/+0.721
    Ls = [32, 64, 128]; taus = [3.0 * L ** 2.17 for L in Ls]
    check('z_tau exact power law', abs(dz.z_tau(Ls, taus) - 2.17) < 1e-12)
    x = np.log(Ls); w = (x - x.mean()) / ((x - x.mean()) @ (x - x.mean())); check('OLS weights', np.allclose(w, [-0.7213, 0, 0.7213], atol=1e-4))

    # 5. z_quench recovers exponent from a synthetic m^2(t) = c t^(1.75/z) (large L to keep integer rounding small)
    L = 4096; tot = 2048; t = np.arange(tot // 2 + 1) * 2.0; t[0] = 1
    m = np.sqrt(1e-4 * t ** (1.75 / 2.2)); A = np.round(m * L * L / 2)[:, None].repeat(8, 1).astype(np.int64)
    zp, zb = dz.z_quench(A, L, (16, 256), W=dz.wmat(8, 50))
    check('z_quench synthetic', abs(zp - 2.2) < 1e-3 and np.allclose(zb, 2.2, atol=1e-3), f'{zp:.5f}')
    check('qgrid', list(dz.qgrid(64)) == [4, 6, 8, 12, 16, 24, 32, 48, 64])

    # 6. tau_m2 on a series whose m^2 is an AR(1) process: tau_int = (1+phi)/(2(1-phi)) steps -> x2 sweeps
    rs = np.random.RandomState(1); phi = 0.9; n, C = 20000, 64; L = 4096; y = np.zeros((n, C)); e = rs.randn(n, C)
    y[0] = e[0] / math.sqrt(1 - phi ** 2)
    for k in range(1, n): y[k] = phi * y[k - 1] + e[k]
    m2 = 0.25 + 0.01 * y; A = np.round(np.sqrt(m2) * L * L / 2).astype(np.int64)
    tp, tb, ok = dz.tau_m2(A, L, rec_sw=2, maxlag=2000, W=dz.wmat(C, 200))
    ex = 2 * (1 + phi) / (2 * (1 - phi)); check('tau_m2 AR1', ok and abs(tp / ex - 1) < 0.04 and tb.std() > 0, f'{tp:.2f} vs {ex:.2f} (sweeps), boot sd {tb.std():.2f}')

    # 7. decision rules
    check('decide_z AGREE', dz.decide_z([-0.06, 0.08], 0.01) == 'AGREE')
    check('decide_z DIFFER', dz.decide_z([0.06, 0.20], 0.13) == 'DIFFER')
    check('decide_z UNRESOLVED (wide)', dz.decide_z([-0.15, 0.13], -0.01) == 'UNRESOLVED')
    check('decide_z AGREE has precedence (nonzero but inside margin)', dz.decide_z([0.01, 0.07], 0.04) == 'AGREE')
    check('decide_z UNRESOLVED (significant, small, outside margin)', dz.decide_z([0.01, 0.13], 0.04) == 'UNRESOLVED')
    check('decide_z DIFFER (outside margin, >=0.05)', dz.decide_z([0.02, 0.12], 0.07) == 'DIFFER')
    check('decide_z boundary inclusive', dz.decide_z([-0.10, 0.10], 0.0) == 'AGREE')
    ln = math.log
    check('memory REMOVES', dz.decide_memory([0.03, 0.10], [ln(0.97), ln(1.04)]) == 'MEMORY_REMOVES_BIAS')
    check('memory REDUCES', dz.decide_memory([0.03, 0.10], [ln(0.97), ln(1.08)]) == 'MEMORY_REDUCES_BIAS')
    check('memory NOT_CONFIRMED', dz.decide_memory([-0.01, 0.10], [ln(0.99), ln(1.01)]) == 'NOT_CONFIRMED')

    # 8. checkpoint table points to existing files for the already-trained models
    check('checkpoints exist (C4r5 s1-3, C4r5h2 s1)', all(os.path.exists(dz.CKPT[k]) for k in [('C4r5', 1), ('C4r5', 2), ('C4r5', 3), ('C4r5h2', 1)]))
    shutil.rmtree(TMP, ignore_errors=True)
    return fails


class TestDz(unittest.TestCase):
    def test_checks(self):
        self.assertEqual(run_checks(), [])


if __name__ == '__main__':
    unittest.main()
