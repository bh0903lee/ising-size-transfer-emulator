"""CPU tests of the additive G1 analysis freeze (freeze_analysis.py, ANALYSIS_MANIFEST.json) and the gate
phase_metrics_gated.py (Audit full-followups audit 2026-12-01, m01). Run:
    CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu M01_SCRATCH=<empty dir outside the repo code> python -B tests/test_analysis_gate.py

S  snapshot: the manifest's files copied to a fresh root; freeze there; unmodified -> the gate runs (real, read-only
   J2 cuda-check output; result written only under M01_SCRATCH) and records the shas; a modified copy of
   phase_metrics.py -> warning (public release: code hashes are not enforced), freeze_analysis.py --check lists it
U  unit (in process, stubbed compute / bases): score<->LOCK / truth binding mismatch -> refused; existing result -> refused;
   unlisted loaded module -> warning; normal -> provenance with truth-file shas, phase_metrics.compute() record unchanged
Nothing is written inside studies/ (G1 is running); the real OUT is only read.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

G1 = Path(__file__).resolve().parents[1]; NEXT = G1.parent; REPO = NEXT.parent
sys.path.insert(0, str(G1))
SCR = Path(os.environ.get('M01_SCRATCH') or tempfile.mkdtemp(prefix='m01_'))
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu')
REAL_OUT = G1 / 'SCRATCH_cudacheck' / 'OUT_j2'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree(d):
    d = Path(d); return {str(p.relative_to(d)): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(d.rglob('*')) if p.is_file()}


class TestSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (REAL_OUT / 'i9' / 'score_i9.json').exists():
            raise unittest.SkipTest('J2 cuda-check run output (SCRATCH_cudacheck) and its reference truth not released')
        cls.root = SCR / 'snap'; shutil.rmtree(cls.root, ignore_errors=True)
        files = json.loads((G1 / 'ANALYSIS_MANIFEST.json').read_text())['files']
        for f in files:
            (cls.root / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(REPO / f, cls.root / f)
        cls.g = cls.root / 'studies' / 'backbone_j2_potts'
        (cls.root / 'studies' / 'protocol_j2').symlink_to(NEXT / 'protocol_j2')   # external reference run: read only
        r = subprocess.run([sys.executable, '-B', str(cls.g / 'freeze_analysis.py')], capture_output=True, text=True, env=ENV)
        assert r.returncode == 0, r.stderr[-2000:]
        cls.before = tree(REAL_OUT)

    def gate(s, res_dir):
        return subprocess.run([sys.executable, '-B', str(s.g / 'phase_metrics_gated.py'), '--kind', 'j2', '--cfg', str(G1 / 'cfg_j2_s0.json'),
                               '--out', str(REAL_OUT), '--nboot', '5', '--result-dir', str(res_dir)], capture_output=True, text=True, env=ENV)

    def test_1_unmodified_passes_and_records(s):
        d = SCR / 'res_ok'; shutil.rmtree(d, ignore_errors=True)
        r = s.gate(d); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        rec = json.loads((d / 'i9' / 'phase_metrics_v2.json').read_text()); p = rec['provenance']
        s.assertEqual(rec['schema'], 'g1_phase_metrics_v2_gated')
        s.assertEqual(p['analysis_manifest_sha256'], sha(s.g / 'ANALYSIS_MANIFEST.json'))
        s.assertEqual(p['phase_metrics_sha256'], sha(s.g / 'phase_metrics.py'))
        s.assertEqual(p['score_sha256'], sha(REAL_OUT / 'i9' / 'score_i9.json'))
        s.assertEqual(p['our_lock_sha256'], sha(REAL_OUT / 'i9' / 'LOCK.json'))
        s.assertEqual(p['external_lock_sha256'], sha(Path(p['external_run']) / 'LOCK.json'))
        s.assertEqual(p['truth_manifest_sha256'], sha(Path(p['external_run']) / 'truth' / 'TRUTH_MANIFEST.json'))
        s.assertTrue(p['external_lock_ok'] and p['truth_manifest_ok'])
        s.assertEqual(rec['result']['schema'], 'g1_phase_metrics_v1')
        s.assertEqual(tree(REAL_OUT), s.before)                       # the real OUT is not written
        r2 = s.gate(d); s.assertNotEqual(r2.returncode, 0); s.assertIn('exists', r2.stderr + r2.stdout)   # no overwrite

    def test_2_modified_copy_warned(s):
        pm = s.g / 'phase_metrics.py'; orig = pm.read_bytes()
        try:
            pm.write_bytes(orig.replace(b'SEED = 20261127', b'SEED = 20261128'))
            d = SCR / 'res_mod'; shutil.rmtree(d, ignore_errors=True)
            r = s.gate(d); s.assertEqual(r.returncode, 0, r.stderr[-2000:])                # public release: warning, not refusal
            s.assertIn('analysis code differs', r.stderr + r.stdout); s.assertIn('not enforced', r.stderr)
            r = subprocess.run([sys.executable, '-B', str(s.g / 'freeze_analysis.py'), '--check'], capture_output=True, text=True, env=ENV)
            s.assertEqual(r.returncode, 1); s.assertIn('changed: studies/backbone_j2_potts/phase_metrics.py', r.stdout)
        finally:
            pm.write_bytes(orig)
        s.assertEqual(tree(REAL_OUT), s.before)


class TestUnit(unittest.TestCase):
    def setUp(s):
        import phase_metrics_gated as PG
        s.PG = PG; s.d = SCR / 'unit' / s._testMethodName; shutil.rmtree(s.d, ignore_errors=True)
        out = s.d / 'OUT'; s.base = out / 'i9'; s.ext = s.d / 'EXT'; s.out = out
        (s.base).mkdir(parents=True); (s.ext / 'truth').mkdir(parents=True)
        (s.base / 'LOCK.json').write_text('{"ours": 1}'); (s.ext / 'LOCK.json').write_text('{"ext": 1}')
        (s.ext / 'truth' / 'TRUTH_MANIFEST.json').write_text('{"tm": 1}'); (s.ext / 'truth' / 'truth_hyst_L32.npz').write_bytes(b'npz')
        s.score = dict(our_lock=dict(lock_sha256=sha(s.base / 'LOCK.json')), external_lock=dict(sha=sha(s.ext / 'LOCK.json')),
                       external_truth_manifest=dict(manifest_sha256=sha(s.ext / 'truth' / 'TRUTH_MANIFEST.json')))
        (s.d / 'cfg.json').write_text('{}')
        s.inner = dict(schema='g1_phase_metrics_v1', protocols={'hyst_L32': dict(methods={'u': dict(E_m2_phase=0.1, E_m2_full_record=0.3)})})
        import phase_metrics as PMx
        from h2hlib import lock
        s.PMx, s.lock = PMx, lock
        s.saved = (PMx.bases, PMx.compute, lock.verify, lock.verify_truth_manifest, PG.gate_code)
        PMx.bases = lambda kind, cfg, out: [(s.base, {}, s.ext, ['u'])]

        def compute(base, cfg, ext, units, nb, allow):
            sp = Path(str(base)) / 'score_i9.json'
            res = dict(s.inner, score_sha256=sha(sp), our_lock_sha256=sha(Path(str(base)) / 'LOCK.json'))
            (base / 'phase_metrics.json').write_text(json.dumps(res))     # must land in the redirected temp file
            return res
        PMx.compute = compute
        lock.verify = lambda p, b: dict(ok=True, lock_sha256=sha(p))
        lock.verify_truth_manifest = lambda b, l: dict(ok=True)
        PG.gate_code = lambda: ('m' * 64, {'studies/backbone_j2_potts/phase_metrics.py': 'p' * 64})
        s.args = ['--kind', 'j2', '--cfg', str(s.d / 'cfg.json'), '--out', str(s.out), '--result-dir', str(s.d / 'res')]

    def tearDown(s):
        s.PMx.bases, s.PMx.compute, s.lock.verify, s.lock.verify_truth_manifest, s.PG.gate_code = s.saved

    def run_gate(s):
        PG = s.PG; g = PG.gate_loaded; PG.gate_loaded = lambda files: None
        try:
            return PG.run(s.args)
        finally:
            PG.gate_loaded = g

    def test_normal_records_provenance(s):
        (s.base / 'score_i9.json').write_text(json.dumps(s.score))
        w = s.run_gate(); rec = json.loads(Path(w[0]).read_text())
        s.assertEqual(rec['result']['protocols'], s.inner['protocols'])        # names E_m2_phase / E_m2_full_record kept
        p = rec['provenance']
        s.assertEqual(p['truth_files_sha256'], {'hyst_L32': sha(s.ext / 'truth' / 'truth_hyst_L32.npz')})
        s.assertEqual(p['analysis_manifest_sha256'], 'm' * 64)
        s.assertFalse((s.base / 'phase_metrics.json').exists()); s.assertFalse((s.base / 'phase_metrics_v2.json').exists())
        s.assertEqual(sorted(os.listdir(s.d / 'res' / 'i9')), ['phase_metrics_v2.json'])   # temp file removed

    def test_binding_mismatch_refused(s):
        for k, bad in (('our_lock', dict(lock_sha256='0' * 64)), ('external_lock', dict(sha='0' * 64)),
                       ('external_truth_manifest', dict(manifest_sha256='0' * 64))):
            sc = dict(s.score, **{k: bad}); (s.base / 'score_i9.json').write_text(json.dumps(sc))
            with s.assertRaises(SystemExit) as e:
                s.run_gate()
            s.assertIn('refused', str(e.exception)); s.assertFalse((s.d / 'res').exists())

    def test_existing_result_refused(s):
        (s.base / 'score_i9.json').write_text(json.dumps(s.score)); s.run_gate()
        with s.assertRaises(SystemExit) as e:
            s.run_gate()
        s.assertIn('exists', str(e.exception))

    def test_unlisted_loaded_module_warned(s):
        import warnings
        nxt = os.path.realpath(NEXT)                                         # every module file of studies/ loaded now = the listed closure
        files = {s.PG.rel(m.__file__): 'x' for m in list(sys.modules.values()) if getattr(m, '__file__', None) and os.path.isabs(m.__file__)
                 and os.path.realpath(m.__file__).startswith(nxt + os.sep) and os.path.isfile(os.path.realpath(m.__file__))}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); s.PG.gate_loaded(files)        # the listed closure alone: no warning
        s.assertEqual([str(x.message) for x in w], [])
        fake = types.ModuleType('m01_fake_unlisted'); fake.__file__ = str(G1 / 'summarize.py')   # exists, not analysis code
        sys.modules['m01_fake_unlisted'] = fake
        try:
            with warnings.catch_warnings(record=True) as w:                  # public release: warning, not refusal
                warnings.simplefilter('always'); s.PG.gate_loaded(files)
            msg = ' '.join(str(x.message) for x in w)
            s.assertIn('not in ANALYSIS_MANIFEST.json', msg); s.assertIn('summarize.py', msg)
        finally:
            del sys.modules['m01_fake_unlisted']


if __name__ == '__main__':
    print('scratch:', SCR, flush=True)
    unittest.main(verbosity=2)
