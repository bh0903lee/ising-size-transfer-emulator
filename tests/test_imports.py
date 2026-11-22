"""Import resolution per study: after `isingemu.use(study)` every module name of the study's folders must resolve to the
file in the first folder that holds it, and every library module must import. Each study runs in a fresh process.

    python -m unittest tests.test_imports
"""
import ast
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import isingemu  # noqa: E402

CHILD = r'''
import ast, importlib, importlib.util, json, sys
from pathlib import Path
import isingemu
study = sys.argv[1]
folders = isingemu.use(study)
seen, bad, failed, n = {}, [], [], 0

def is_script(p):
    t = ast.parse(p.read_text())
    for s in t.body:
        if isinstance(s, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            continue
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
            continue
        if isinstance(s, ast.If) and 'name' in ast.dump(s.test) and '__main__' in ast.dump(s.test):
            continue
        if isinstance(s, (ast.If, ast.Try)):
            continue
        return True
    return False

for f in folders:
    for p in sorted(f.iterdir()):
        if p.suffix == '.py' and p.stem.isidentifier():
            name, file, mods = p.stem, p.resolve(), [p]
        elif p.is_dir() and (p / '__init__.py').exists():
            name, file = p.name, (p / '__init__.py').resolve()
            mods = [p / '__init__.py'] + sorted(q for q in p.glob('*.py') if q.name != '__init__.py')
        else:
            continue
        if name in seen:
            continue
        seen[name] = str(file)
        spec = importlib.util.find_spec(name)
        if spec is None or Path(spec.origin).resolve() != file:
            bad.append([name, str(file), getattr(spec, 'origin', None)])
            continue
        if p.is_dir():
            todo = [(name if q.name == '__init__.py' else f'{name}.{q.stem}', q) for q in mods]
        else:
            todo = [(name, p)]
        for modname, q in todo:
            if is_script(q):
                continue
            try:
                m = importlib.import_module(modname)
                n += 1
                if Path(m.__file__).resolve() != q.resolve():
                    bad.append([modname, str(q), m.__file__])
            except Exception as e:
                failed.append([modname, f'{type(e).__name__}: {e}'])
print(json.dumps(dict(bad=bad, failed=failed, n=n, names=len(seen))))
'''

def run_study(study):
    env = {'PATH': '/usr/bin:/bin', 'PYTHONPATH': str(REPO), 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
           'ISEMU_DEVICE': 'cpu', 'HOME': os.environ.get('TMPDIR', '/tmp')}
    for k in ('ISEMU_DATA', 'ISEMU_WORK'):
        if k in os.environ:
            env[k] = os.environ[k]
    r = subprocess.run([sys.executable, '-c', CHILD, study], env=env, cwd=str(REPO),
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise AssertionError(f'{study}: child failed\n{r.stderr[-3000:]}')
    return json.loads(r.stdout.strip().splitlines()[-1])


class TestImports(unittest.TestCase):
    def test_every_study(self):
        problems = {}
        for study in isingemu.STUDIES:
            res = run_study(study)
            if res['bad'] or res['failed']:
                problems[study] = dict(bad=res['bad'], failed=res['failed'])
        self.assertEqual(problems, {}, json.dumps(problems, indent=1))

    def test_collision_refused(self):
        code = ('import sys, types, isingemu; m = types.ModuleType("run"); m.__file__ = "/elsewhere/run.py"; '
                'sys.modules["run"] = m\ntry:\n    isingemu.use("structure_objective_factorial")\nexcept ImportError:\n'
                '    print("refused")')
        r = subprocess.run([sys.executable, '-c', code], env={'PYTHONPATH': str(REPO), 'PATH': '/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1'},
                           capture_output=True, text=True)
        self.assertIn('refused', r.stdout, r.stderr)


if __name__ == '__main__':
    unittest.main()
