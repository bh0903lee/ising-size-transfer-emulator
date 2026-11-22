"""Reference code: shared calibration core and diagnostics (relaxation modes, tc precision, single-size checks, phi6).

Every check runs in a fresh process with only the repository on PYTHONPATH and ISEMU_DEVICE=cpu. Checks that need the
released data skip when `$ISEMU_DATA` does not hold it; the phi6 check skips without g++.

    python -m unittest tests.reference.test_legacy_and_diag
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / 'isingemu'
DATA = Path(os.environ.get('ISEMU_DATA') or REPO / 'data' / 'store')

FOLDERS = {
    'diag_calibration': ['lib/legacy_core'],
    'diag_relaxation_modes': ['reference/diag_relaxation_modes'],
    'diag_tc_precision': ['reference/diag_tc_precision'],
    'diag_single': ['reference/diag_single'],
    'baseline_phi6': ['reference/baseline_phi6'],
}
SCRIPTS = {'item4_eext_diff', 'post_tc_supplement'}   # module-level argument parsing: compiled, not imported


def run(code, tmp, extra_env=None):
    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'PYTHONPATH': str(REPO), 'PYTHONNOUSERSITE': '1',
           'PYTHONDONTWRITEBYTECODE': '1', 'ISEMU_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': '', 'HOME': str(tmp),
           'ISEMU_WORK': str(Path(tmp) / 'work'), 'ISEMU_DATA': str(DATA), 'OMP_NUM_THREADS': '1'}
    env.update(extra_env or {})
    r = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=str(tmp), env=env, capture_output=True,
                       text=True, timeout=900)
    if r.returncode != 0:
        raise AssertionError(f'child failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}')
    return r.stdout


class RefTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='isemu_ref_'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestImports(RefTest):
    def test_every_module_imports(self):
        for study, folders in FOLDERS.items():
            mods = sorted(p.stem for f in folders for p in (PKG / f).glob('*.py'))
            with self.subTest(study=study):
                out = run(f'''
                    import importlib, json, py_compile, isingemu
                    from pathlib import Path
                    folders = isingemu.use({study!r})
                    res = {{}}
                    for m in {mods!r}:
                        if m in {sorted(SCRIPTS)!r}:
                            f = next(str(d / (m + '.py')) for d in folders if (d / (m + '.py')).exists())
                            py_compile.compile(f, doraise=True, cfile=str(Path.cwd() / 'c.pyc')); res[m] = f
                        else:
                            res[m] = importlib.import_module(m).__file__
                    print(json.dumps(res))''', self.tmp)
                files = json.loads(out.strip().splitlines()[-1])
                for m, f in files.items():
                    self.assertTrue(any(Path(f).resolve().parent == (PKG / d).resolve() for d in folders), (m, f))


class TestFunctions(RefTest):
    def test_sim_step(self):
        out = run('''
            import isingemu; isingemu.use('diag_calibration')
            import torch, sim as S
            g = S.make_gen(1, 'test', 8)
            m = S.IsingSim(8, torch.full((6,), 2.2), 0.0, g); s = m.init(6)
            for _ in range(3): s = m.step(s)
            m2 = S.IsingSim(8, torch.full((6,), 2.2), 0.5, S.make_gen(1, 'test', 8)); s2 = m2.step(m2.init(6))
            assert s.shape == (6, 8, 8) and set(s.unique().tolist()) <= {-1.0, 1.0}
            assert S.coarse(s).shape == (6, 4, 4)
            print(float(m.mag(s).abs().mean()), float(s2.abs().mean()))''', self.tmp)
        self.assertEqual(len(out.split()), 2)

    def test_calib_fit(self):
        out = run('''
            import isingemu; isingemu.use('diag_calibration')
            import numpy as np, calib as C
            T = np.linspace(2.0, 2.6, 61); dT = np.linspace(-0.05, 0.05, 7)
            cu = {L: C.Curve(T, np.tanh(-(T - 2.27) * 5 * L / 16)) for L in (8, 16)}
            cm = {L: C.Curve(T, -np.log1p(np.exp((T - 2.27) * L))) for L in (8, 16)}
            tU = {L: cu[L](2.30 + dT) for L in cu}; tM = {L: cm[L](2.30 + dT) for L in cm}
            se = {L: np.full(len(dT), 0.01) for L in cu}
            f = C.fit_affine(cu, cm, tU, tM, se, se, dT, [(2.2, 2.4), (0.2, 1.5), (-0.5, 0.5)])
            assert abs(f['a0'] - 2.30) < 2e-3 and abs(f['slope'] - 1.0) < 0.05 and abs(f['loga']) < 0.02, f
            x = C.crossing(T, cu[8](T), C.Curve(T, np.tanh(-(T - 2.27) * 5 * 32 / 16))(T))
            assert abs(x - 2.27) < 0.02, x
            print('ok')''', self.tmp)
        self.assertIn('ok', out)

    def test_dyn_mode_estimator(self):
        out = run('''
            import isingemu; isingemu.use('diag_relaxation_modes')
            import numpy as np, dyn
            rng = np.random.default_rng(0); phi = 0.8; n, B = 20000, 4
            x = np.zeros((n, B)); e = rng.normal(size=(n, B))
            for t in range(1, n): x[t] = phi * x[t - 1] + e[t]
            ac = dyn.acf_sum(x); tau, closed = dyn.tau_from_rho(ac / ac[0])
            exact = 0.5 * (1 + phi) / (1 - phi)
            assert closed and abs(tau / exact - 1) < 0.15, (tau, exact)
            print(tau)''', self.tmp)
        self.assertTrue(out.strip())

    def test_tc_fit(self):
        src = DATA / 'diag_tc_precision' / 'data'
        if not (src / 'ecal_emu101.json').exists() or not (DATA / 'diag_calibration' / 'data').exists():
            self.skipTest('tc precision data not available under ISEMU_DATA')
        work = self.tmp / 'tc'; work.mkdir()
        for p in src.glob('ecurve_emu101_L*.npz'):
            shutil.copy(p, work / p.name)
        out = run(f'''
            import json, isingemu; isingemu.use('diag_tc_precision')
            from pathlib import Path
            import tc
            cfg = json.loads(isingemu.path('reference/diag_tc_precision/configs/tc.json').read_text()); cfg['bootstrap'] = 3
            tc.job_ecal(cfg, Path({str(work)!r}), 101)
            new = json.loads((Path({str(work)!r}) / 'ecal_emu101.json').read_text())
            old = json.loads((isingemu.data_path('diag_tc_precision/data/ecal_emu101.json')).read_text())
            assert new['crossings_new'] == old['crossings_new'], (new['crossings_new'], old['crossings_new'])
            assert new['Tce'] == old['Tce']
            print('ok')''', self.tmp)
        self.assertIn('ok', out)

    def test_single_size_configs(self):
        out = run('''
            import isingemu
            import trust_size, two_size, interpolation_check   # noqa: F401  (use('diag_single') runs on import)
            for m in (trust_size, two_size, interpolation_check):
                cfg = m.load_cfg()
                assert cfg['_tc_cfg']['root_seed'] and str(cfg['_tc_data']).endswith('diag_tc_precision/data'), m
            print(trust_size.load_cfg()['name'], two_size.load_cfg()['name'], interpolation_check.load_cfg()['name'])
        ''', self.tmp, {'PYTHONPATH': f"{REPO}:{PKG / 'reference' / 'diag_single'}"})
        self.assertEqual(len(out.split()), 3)

    def test_phi6_pre_fit(self):
        gxx = shutil.which('g++')
        if gxx is None:
            self.skipTest('g++ not available')
        lib = self.tmp / 'work' / 'phi6' / 'libphi6.so'; lib.parent.mkdir(parents=True)
        subprocess.run([gxx, '-std=c++17', '-O3', '-fPIC', '-shared', str(PKG / 'reference/baseline_phi6/cpp_phi6.cpp'), '-o', str(lib)],
                       check=True)
        out = run('''
            import isingemu; isingemu.use('baseline_phi6')
            import numpy as np, pre_fit, phi6_fit
            from phi6_model import DEFAULT
            K = pre_fit.use_cpu(0)
            assert phi6_fit.Phi6Kernel is K
            f = dict(chains=6, Tc=2.269, h=0.03, max_substeps=4096, burn=2, records=8)
            r = phi6_fit.stationary(DEFAULT, 8, 2.5, f, ('fixture', 0))
            assert r['m'].shape == (8, 6) and np.isfinite(r['m']).all() and 0 < r['acceptance'] <= 1, r['acceptance']
            print('ok', r['acceptance'])''', self.tmp)
        self.assertIn('ok', out)


if __name__ == '__main__':
    unittest.main()
