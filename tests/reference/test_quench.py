"""Quench-study reference code: every module imports after isingemu.use('diag_quench'), and the fitting code recovers
known parameters from synthetic curves.

    python -m unittest tests.reference.test_quench
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODULES = ['quench_study.common', 'quench_study.analysis', 'quench_study.calib_b1', 'quench_study.decide', 'quench_study.fits',
           'quench_study.jobs', 'quench_study.kernels', 'quench_study.quench', 'quench_meter']

CHILD = r'''
import importlib, json, math, sys
import numpy as np
import isingemu
isingemu.use('diag_quench')
files = {m: importlib.import_module(m).__file__ for m in sys.argv[1:]}
from quench_study import fits as F, quench as Q
import quench_meter as QM
res = {'files': files}
t = np.array([0., 1., 2., 4., 8., 16., 32.])
Y = np.log(1 + t)
res['interp'] = F.interp_time([0., 0.5, 3., 32., 40.], t, Y).tolist()
tt = np.linspace(1., 200., 60)
fit = F.fit_R(tt, 1.7 * (tt + 3.0) ** 0.5)
res['fit_R'] = [fit['lnA'], fit['t0'], fit['n']]
fit2 = F.fit_R(tt, 0.8 * (tt + 1.0) ** 0.42, free_exponent=True)
res['fit_R_free'] = [fit2['lnA'], fit2['t0'], fit2['n']]
import torch
phi = torch.cos(2 * math.pi * torch.arange(8.) / 8).expand(2, 8, 8).clone()
a = QM.Q2Meter(16, 'cpu')(phi); b = Q.Q2Meter(16, 'cpu')(phi)
res['meter_equal'] = all(bool(torch.equal(x, y)) for x, y in zip(a, b))
res['R'] = float(QM.R_from_sums(a[1].numpy(), a[2].numpy()))
from quench_study import common as K
cfg = json.load(open(isingemu.path('reference/diag_quench/configs/main.json')))
res['main_cfg_keys'] = 'ch' in K.main_cfg(cfg)
print(json.dumps(res))
'''


def _env():
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'ISEMU_DATA', 'ISEMU_WORK')}
    env.update(PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', ISEMU_DEVICE='cpu')
    return env


class TestQuench(unittest.TestCase):
    def test_imports_and_fits(self):
        r = subprocess.run([sys.executable, '-c', CHILD, *MODULES], env=_env(), cwd=str(REPO), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        res = json.loads(r.stdout.strip().splitlines()[-1])
        root = (REPO / 'isingemu').resolve()
        for m, f in res['files'].items():
            self.assertTrue(Path(f).resolve().is_relative_to(root), (m, f))
        it = res['interp']
        self.assertAlmostEqual(it[0], 0.0, places=12)
        self.assertAlmostEqual(it[1], 0.5 * __import__('math').log(2), places=12)
        self.assertAlmostEqual(it[3], __import__('math').log(33), places=12)
        self.assertTrue(it[4] != it[4])
        lnA, t0, n = res['fit_R']
        self.assertAlmostEqual(lnA, __import__('math').log(1.7), places=5)
        self.assertAlmostEqual(t0, 3.0, places=4)
        self.assertEqual(n, 0.5)
        self.assertAlmostEqual(res['fit_R_free'][2], 0.42, places=4)
        self.assertTrue(res['meter_equal'])
        self.assertAlmostEqual(res['R'], 16.0, places=6)
        self.assertTrue(res['main_cfg_keys'])


if __name__ == '__main__':
    unittest.main()
