"""Model-zoo reference code: every module imports after isingemu.use('diag_model_zoo'), the score functions work on a
small synthetic fixture, the released configs resolve, and (when the data root holds the zoo data) the S2 score of a few
primary-zoo models is recomputed from the released rollouts and compared with results_NN.json.

    python -m unittest tests.reference.test_model_zoo
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODULES = ['zoo_primary.common', 'zoo_primary.jobs', 'zoo_primary.models', 'zoo_primary.scores', 'zoo_primary.train',
           'zoo_primary.analysis', 'zoo_heldout.common', 'zoo_heldout.jobs', 'zoo_heldout.models', 'zoo_heldout.scores',
           'zoo_heldout.train', 'zoo_heldout.analysis', 'zoo_heldout.pooled', 'zoo_recal.common', 'zoo_recal.jobs',
           'zoo_recal.scores', 'zoo_recal.analysis', 'zoo_natural.common', 'zoo_natural.jobs', 'zoo_natural.scores',
           'zoo_natural.analysis', 'g1lib']

CHILD = r'''
import importlib, json, sys
import isingemu
folders = isingemu.use('diag_model_zoo')
out = {}
for m in sys.argv[1:]:
    mod = importlib.import_module(m)
    out[m] = mod.__file__
print(json.dumps(out))
'''

CHILD_CALC = r'''
import json, math, sys
import numpy as np
import isingemu
isingemu.use('diag_model_zoo')
from zoo_primary import scores as S, jobs as J, common as K
from zoo_recal import jobs as RJ
res = {}
# synthetic fixture: perfect prediction gives S2 = 0; a constant offset gives the expected value
U = np.array([0.3, 0.4, 0.5, 0.6]); M = np.log(np.array([0.2, 0.1, 0.05, 0.02]))
res['s2_zero'] = S.score_S2(U, M, U, M)[0]
res['s2_offset'] = S.score_S2(U + 0.01, M + 0.05, U, M)[0]
res['s2_nan'] = S.score_S2([np.nan] * 4, M, U, M)[0]
res['s3'] = S.score_S3(2.30, 2.31)
P = np.array([[0., 1., 2.], [0., 1., 2.], [1., 1., 2.]])
res['s4'] = S.score_S4(P)[0].tolist()
res['s5'] = S.score_S5(1.0, 1.0, 128, 24)
# configs: the recalibration configs pin the digest of the released zoo configs and the frozen keys agree
cr = json.load(open(isingemu.path('reference/diag_model_zoo/configs/recalibration.json')))
for z in ('a3', 'a3b'):
    RJ.zoo_cfg(cr, z)
RJ.check_frozen(cr)
res['zoo_pkg'] = RJ.zoo_pkg(cr, 'a3').__name__
res['n_models_recal'] = len(RJ.models(cr))
cp = json.load(open(isingemu.path('reference/diag_model_zoo/configs/primary.json')))
res['tc_config_exists'] = K.p3path(cp['tc_config']).exists()
# released data (optional): recompute S2 of a few models
d = K.p3path('diag_model_zoo/primary/data'); rf = K.p3path('diag_model_zoo/primary/results_NN.json')
tsm_ok = (K.p3path(cp['tsm_dir']) / 'tsm_NN.npz').exists()
if d.is_dir() and rf.exists() and tsm_ok:
    ts, _ = J.tsm(cp, 'NN'); want = json.load(open(rf))['models']; got = {}
    for mid in ('m101', 'n201', 'n202'):
        fc, fs = d / f'cal_{mid}_NN.json', d / f's2roll_{mid}_NN.npz'
        if not (fc.exists() and fs.exists() and mid in want):
            continue
        cal = json.load(open(fc)); z = np.load(fs); idx = z['idx']
        Ut = K.C.cell_U(ts['fine_L24_m2c'][idx], ts['fine_L24_m4c'][idx]); Mt = np.log(ts['fine_L24_m2c'][idx].mean(-1))
        sc = cp['scores']
        got[mid] = [S.score_S2(S.pred_U(z), S.pred_logm2(z, cal['amp']), Ut, Mt, sc['su'], sc['sm'], sc['min_valid_frac'])[0], want[mid]['S2']]
    res['data'] = got
print(json.dumps(res))
'''


def _env():
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'ISEMU_DATA', 'ISEMU_WORK', 'ISEMU_DEVICE', 'SYSTEMROOT')}
    env.update(PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', ISEMU_DEVICE='cpu')
    return env


def _run(code, *args):
    r = subprocess.run([sys.executable, '-c', code, *args], env=_env(), cwd=str(REPO), capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


class TestModelZoo(unittest.TestCase):
    def test_imports(self):
        files = _run(CHILD, *MODULES)
        root = REPO / 'isingemu' / 'reference' / 'diag_model_zoo'
        for m, f in files.items():
            self.assertTrue(Path(f).resolve().is_relative_to(root.resolve()), (m, f))

    def test_scores_and_configs(self):
        r = _run(CHILD_CALC)
        self.assertEqual(r['s2_zero'], 0.0)
        self.assertAlmostEqual(r['s2_offset'], 2.0, places=9)
        self.assertTrue(r['s2_nan'] != r['s2_nan'])
        self.assertAlmostEqual(r['s3'], 0.01, places=12)
        self.assertEqual(r['s4'], [0.0, 0.0, 1 / 3])
        self.assertAlmostEqual(r['s5'], 128 / 24, places=12)
        self.assertEqual(r['zoo_pkg'], 'zoo_primary.models')
        self.assertEqual(r['n_models_recal'], 39)
        for mid, (got, want) in r.get('data', {}).items():
            self.assertAlmostEqual(got, want, delta=1e-9 * max(1., abs(want)), msg=mid)


if __name__ == '__main__':
    unittest.main()
