"""Audit re-audit R3-03 (2026-10-19): the numerical code identity covers the code that decides the numbers.

A private COPY of studies/ml_baselines (frozen headtohead / protocol / inhomog symlinked read-only) produces, on
CPU with the tiny fixture: two selection candidates, the built net, a finished I5 eq16 rollout and an INTERRUPTED eq24
rollout (killed after a checkpoint). For every mutation below a fresh copy of code + outputs is made, ONE source edit is
applied, and the real `mlb.py ... --check` / resume decide what may be reused:

  numerical (must refuse):  model factory (numerics.make_kernel), training noise (models.corrupt), declared backend /
                            runtime flag (numerics.RUNTIME), state restore (numerics.load_state), training adapter
                            (numerics.train_select), stored bytes (serial.npz_bytes), RNG restore (ckstate.set_rng_state),
                            rollout adapter (roll_adapter.i5_eq), engine loop (resumable._loop)
  not numerical (must reuse): a log line in mlb.py, the runner docstring, a comment in ops.py (IO only)

Training-side files refuse candidates, net, rollouts and the checkpoint; rollout-side files keep candidates and net
but refuse rollouts and the checkpoint (resume restarts at step 0, rejection recorded in invalidated/).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent; MLB = HERE.parent; NEXT = MLB.parent
sys.path.insert(0, str(MLB)); sys.path.insert(0, str(HERE))
import fixtures  # noqa: E402

PY = sys.executable
ENV = dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
for _k in ('MLB_CLAIM_STATE', 'MLB_CLAIM_TOKEN', 'MLB_FAULT', 'MLB_PAUSE', 'MLB_CKPT_EVERY_STEPS'):
    ENV.pop(_k, None)
M = 'dilres_s1'

# (name, file, anchor, replacement, kind)   kind: train = refuse everything, roll = refuse rollouts only, none = reuse all
MUTATIONS = [
    ('factory', 'mlblib/numerics.py', 'def make_kernel(arch, chunk):\n', 'def make_kernel(arch, chunk):\n    # R3-03 mutation\n', 'train'),
    ('noise', 'mlblib/models.py', '        m = torch.rand(ys.shape, device=ys.device) < s.noise\n',
     '        m = torch.rand(ys.shape, device=ys.device) <= s.noise\n', 'train'),
    ('backend_runtime_flag', 'mlblib/numerics.py', "cudnn_deterministic=False,\n               cudnn_benchmark=False,",
     "cudnn_deterministic=False,\n               cudnn_benchmark=True,", 'train'),
    ('state_restore', 'mlblib/numerics.py', '    k.load_state_dict(torch.load(net_path, map_location=DEV)); k.eval()\n',
     '    k.load_state_dict(torch.load(net_path, map_location=DEV), strict=True); k.eval()\n', 'train'),
    ('training_adapter', 'mlblib/numerics.py', '    kw = dict(only=only) if only is not None else {}\n',
     '    kw = dict(only=only) if only is not None else dict()\n', 'train'),
    ('serialisation', 'mlblib/serial.py', '    b = io.BytesIO(); np.savez(b, **arrays); return b.getvalue()\n',
     '    b = io.BytesIO(); np.savez(b, **dict(arrays)); return b.getvalue()\n', 'train'),
    ('rng_restore', 'mlblib/ckstate.py', "    torch.set_rng_state(st['torch_cpu']); np.random.set_state(st['numpy'])\n",
     "    np.random.set_state(st['numpy']); torch.set_rng_state(st['torch_cpu'])\n", 'roll'),
    ('rollout_adapter', 'mlblib/roll_adapter.py', "    return dict(Ts=np.asarray(ident['Ts'], dtype=float), **c), st\n",
     "    return dict(Ts=np.asarray(ident['Ts'], dtype=np.float64), **c), st\n", 'roll'),
    ('engine_loop', 'mlblib/resumable.py', '        ys = torch.cat([yn[:, None], ys[:, :-1]], 1)\n',
     '        ys = torch.cat([yn[:, None], ys[:, :-1]], dim=1)\n', 'roll'),
    ('log_line_mlb', 'mlb.py', "        print('i5roll', m, k, part, rel, how,", "        print('i5roll output', m, k, part, rel, how,", 'none'),
    ('runner_docstring', 'runner.py', 'Main runner for N3', 'Main runner (docstring edit) for N3', 'none'),
    ('ops_io_comment', 'mlblib/ops.py', 'def sidecar_path(p):\n', '# R3-03 mutation: IO-only comment\ndef sidecar_path(p):\n', 'none'),
]


def copy_code(dst):
    dst = Path(dst); (dst / 'ml_baselines' / 'mlblib').mkdir(parents=True)
    for f in list(MLB.glob('*.py')) + [f for f in [MLB / 'S5_STOP_LIMIT.json'] if f.exists()]:   # budget record: not released
        shutil.copy2(f, dst / 'ml_baselines' / f.name)
    for f in (MLB / 'mlblib').glob('*.py'):
        shutil.copy2(f, dst / 'ml_baselines' / 'mlblib' / f.name)
    for d in ('headtohead', 'protocol', 'inhomog'):
        os.symlink(NEXT / d, dst / d)
    return dst / 'ml_baselines'


def mlbrun(code, cfg, out, *args, env=None):
    return subprocess.run([PY, '-B', str(code / 'mlb.py')] + list(args) + ['--cfg', str(cfg), '--out', str(out)], env=dict(ENV, **(env or {})),
                          capture_output=True, text=True, timeout=900)


@unittest.skipUnless(fixtures.ON_CPU, fixtures.CPU_ONLY)
@unittest.skipUnless(fixtures.LONG, fixtures.LONG_ONLY)   # twelve mutated code copies, real stage processes: minutes on CPU
class TestNumericalIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = Path(cls.tmp.name)
        cls.cfg = fixtures.tiny_cfg(cls.root, families=('dilres',), seeds=(1,)); cls.cp = fixtures.write_cfg(cls.root, cls.cfg)
        cls.code0 = copy_code(cls.root / 'code0' / 'studies'); cls.out0 = cls.root / 'out0'
        for p in cls.cfg['noise_grid']:
            assert mlbrun(cls.code0, cls.cp, cls.out0, 'select', '--k', '0', '--method', M, '--cand', f'0.002,2,{p:g}').returncode == 0
        assert mlbrun(cls.code0, cls.cp, cls.out0, 'build', '--k', '0', '--method', M).returncode == 0
        assert mlbrun(cls.code0, cls.cp, cls.out0, 'i5roll', '--k', '0', '--method', M, '--part', 'eq16').returncode == 0
        r = mlbrun(cls.code0, cls.cp, cls.out0, 'i5roll', '--k', '0', '--method', M, '--part', 'eq24',
                   env=dict(MLB_FAULT='record_mid', MLB_FAULT_DIR=str(cls.root / 'faults'), MLB_CKPT_EVERY_STEPS='3'))
        assert r.returncode == 137, r.stdout[-2000:] + r.stderr[-2000:]
        cls.k_ckpt = json.loads((cls.out0 / 's0' / 'work' / f'{M}_eq_L24.ckpt.pt.meta.json').read_text())['k']
        assert cls.k_ckpt > 0
        cls.results = {}

    @classmethod
    def tearDownClass(cls):
        print('\nR3-03 mutation results:', json.dumps(cls.results, indent=1))
        log = os.environ.get('MLB_REAUDIT_LOG')
        if log:
            Path(log).write_text(json.dumps(dict(k_ckpt=cls.k_ckpt, results=cls.results), indent=1))
        cls.tmp.cleanup()

    def mutate(self, name, rel, anchor, repl):
        d = self.root / f'm_{name}'; code = copy_code(d / 'studies'); out = d / 'out'
        shutil.copytree(self.out0, out, symlinks=True)
        f = code / rel; t = f.read_text(); self.assertEqual(t.count(anchor), 1, (name, anchor)); f.write_text(t.replace(anchor, repl))
        return code, out

    def checks(self, code, out):
        r = {}
        for p in self.cfg['noise_grid']:
            r[f'select_n{p:g}'] = mlbrun(code, self.cp, out, 'select', '--k', '0', '--method', M, '--cand', f'0.002,2,{p:g}', '--check').returncode == 0
        r['build'] = mlbrun(code, self.cp, out, 'build', '--k', '0', '--method', M, '--check').returncode == 0
        r['i5_eq16'] = mlbrun(code, self.cp, out, 'i5roll', '--k', '0', '--method', M, '--part', 'eq16', '--check').returncode == 0
        res = mlbrun(code, self.cp, out, 'i5roll', '--k', '0', '--method', M, '--part', 'eq24')
        sc = out / 's0' / 'pred' / f'{M}_eq_L24.npz.sidecar.json'
        inv = out / 's0' / 'invalidated' / 'INVALIDATED.jsonl'
        r['eq24_rc'] = res.returncode
        r['eq24_resumed_from'] = json.loads(sc.read_text())['run']['resumed_from'] if sc.exists() else None
        r['checkpoint_rejected_recorded'] = inv.exists() and 'checkpoint latest rejected: identity differs' in inv.read_text()
        r['eq24_refused_parent'] = res.returncode != 0 and 'ProvenanceError' in res.stderr
        return r

    def test_baseline_copy_reuses_everything(self):
        d = self.root / 'm_none'; code = copy_code(d / 'studies'); out = d / 'out'; shutil.copytree(self.out0, out, symlinks=True)
        r = self.checks(code, out); self.results['unmodified_copy'] = r
        self.assertTrue(all(r[k] for k in ('select_n0', 'select_n0.02', 'build', 'i5_eq16')), r)
        self.assertEqual(r['eq24_resumed_from'], self.k_ckpt, r)

    def test_mutations(self):
        for name, rel, anchor, repl, kind in MUTATIONS:
            with self.subTest(name=name):
                code, out = self.mutate(name, rel, anchor, repl); r = self.checks(code, out); r['kind'] = kind; r['file'] = rel
                self.results[name] = r
                if kind == 'train':     # candidates, net, rollouts and the checkpoint are all refused
                    self.assertFalse(any(r[k] for k in ('select_n0', 'select_n0.02', 'build', 'i5_eq16')), r)
                    self.assertTrue(r['eq24_refused_parent'] or r['eq24_resumed_from'] == 0, r)
                elif kind == 'roll':    # candidates / net reused; rollouts refused; checkpoint rejected -> restart at 0
                    self.assertTrue(all(r[k] for k in ('select_n0', 'select_n0.02', 'build')), r)
                    self.assertFalse(r['i5_eq16'], r)
                    self.assertEqual(r['eq24_resumed_from'], 0, r); self.assertTrue(r['checkpoint_rejected_recorded'], r)
                else:                   # pure log / CLI / IO edit: everything reused, resume from the checkpoint
                    self.assertTrue(all(r[k] for k in ('select_n0', 'select_n0.02', 'build', 'i5_eq16')), r)
                    self.assertEqual(r['eq24_resumed_from'], self.k_ckpt, r); self.assertFalse(r['checkpoint_rejected_recorded'], r)


if __name__ == '__main__':
    unittest.main()
