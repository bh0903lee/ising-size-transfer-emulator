"""Audit N7-02: freeze / launch / resume refusal tests on a realistic stand-in N7 tree (CPU, temporary files only).
Layout <tmp>/studies/{protocol -> REAL protocol (symlink, read only), headtohead -> REAL headtohead (symlink),
protocol_j2 = copy of the N7 scripts}, <tmp>/shared/tc/out_tc/RESULTS.md = copy of the real Tc* source. The REAL
make_configs.py, ops/stage_a.py, precal_j2.py (identity sidecars, provenance, verify), ops/freeze_n7.py, ops/verify_n7.py,
ops/run_j2.sh and ops/resume_j2.sh run unchanged; only the calibration NPZ payloads, nets and contract are tiny fakes
(their hashes and identities are real). `taskset` is a stub that only records that a stage was reached.
Checks: a normal tree freezes and verifies; changing the calibration (decision / raw NPZ / precal script), the config,
a net, an N7 script, the Tc* source, the contract config or the stage-A manifest makes verify_n7, run_j2.sh (rc 64, no
stage) and resume_j2.sh (ALERT rc 3, no stage) refuse; freeze refuses on broken calibration provenance, a config that is
not i9_cfg(K, decision), a changed phase-A script, an existing manifest, a missing / failed / stale calibration
reproduction record; precal reuse refuses on identity mismatch. Calibration payloads are synthetic periodic arrays of the
registered shape so the real precal_j2.analyse and the independent calib_reproduce/reproduce.py run on them."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

H = Path(__file__).resolve().parents[1]; CN = H.parent; PY = 'python'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', PRECAL_L='', PRECAL_CHAINS='')
for k in ('PRECAL_L', 'PRECAL_CHAINS', 'PRECAL_NOT_MAIN'):
    ENV.pop(k, None)
MKCAL = r'''
import json, sys
import numpy as np
from pathlib import Path
H = Path(sys.argv[1]); sys.path.insert(0, str(H)); import precal_j2 as PJ, proto
out = H / 'precal_J050'; out.mkdir(); ps, ev, _ = PJ.periodic(False)
# synthetic but well-formed periodic payloads (registered shapes: frozen schedule, 660 chains), so that the REAL
# precal_j2.analyse / choose and the independent calib_reproduce/reproduce.py both run on them
for p in ps:
    Tk, rec, ts = proto.schedule(p); ph = 2 * np.pi * ts / p['period']
    for r in range(12):
        g = np.random.RandomState(100 + r); B = PJ.BASE_CHAINS
        m = (0.5 + 0.3 * np.sin(ph - 0.5))[:, None] + 0.05 * g.randn(len(ts), B)
        ec = (-1 + 0.2 * np.sin(ph - 0.3))[:, None] + 0.02 * g.randn(len(ts), B)
        f = out / f"precal_J050_{p['name']}_L{PJ.L}_r{r}.npz"
        PJ.save_run(f, dict(t=ts, T=Tk[rec], m=m.astype(np.float32), ec=ec.astype(np.float32)), PJ.identity(p, r, False, ev))
res = PJ.analyse(out, 12); assert res['decision'] is not None, res
(out / 'decision.json').write_text(json.dumps(res['decision'], indent=1)); PJ.write_provenance(out, 12, False); print('cal ok', res['decision'])
'''
REUSE = r'''
import json, sys
from pathlib import Path
H = Path(sys.argv[1]); sys.path.insert(0, str(H)); import precal_j2 as PJ
ps, ev, _ = PJ.periodic(False); p = ps[0]; f = H / 'precal_J050' / f"precal_J050_{p['name']}_L{PJ.L}_r0.npz"
PJ.check_reuse(f, PJ.identity(p, 0, False, ev)); print('reuse ok')
q = dict(p, period=p['period'] + 1)
try:
    PJ.check_reuse(f, PJ.identity(q, 0, False, ev)); print('WRONG: reused')
except RuntimeError as e:
    print('refused:', str(e)[:80])
'''

AMEND = r'''
import hashlib, json, sys
from pathlib import Path
H = Path(sys.argv[1]); sys.path.insert(0, str(H)); import make_configs as MC, precal_j2 as PJ
cal = H / 'precal_J050'; dec = json.loads((cal / 'decision.json').read_text())
eff = PJ.choose(MC.restrict(json.loads((cal / 'analysis.json').read_text()), int(sys.argv[2]))); assert eff is not None
(H / 'AMENDMENT_A1.json').write_text(json.dumps(dict(schema='n7_amendment_v1', id='A1', chain_floor=int(sys.argv[2]), registered_decision=dec,
    registered_decision_sha256=hashlib.sha256((cal / 'decision.json').read_bytes()).hexdigest(), effective_decision=eff), indent=1))
'''


def sh(cmd, cwd, env=None, timeout=300):
    return subprocess.run(cmd, cwd=cwd, env=env or ENV, capture_output=True, text=True, timeout=timeout, shell=isinstance(cmd, str))


@unittest.skipUnless((H / 'ops').is_dir() and (CN.parent / 'shared/tc/out_tc/RESULTS.md').exists(),
                     'freeze/launch scripts (ops/, calib_reproduce/) and Tc source table not released; code/config hash pins are not enforced in the release')
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Path(tempfile.mkdtemp(prefix='n7freeze_base_')); cls.build(cls.base)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.base, ignore_errors=True)

    @classmethod
    def build(cls, root):
        cn = root / 'studies'; cn.mkdir(); (cn / 'protocol').symlink_to(CN / 'protocol'); (cn / 'headtohead').symlink_to(CN / 'headtohead')
        (root / 'shared/tc/out_tc').mkdir(parents=True); shutil.copy2(CN.parent / 'shared/tc/out_tc/RESULTS.md', root / 'shared/tc/out_tc/RESULTS.md')
        h = cn / 'protocol_j2'; h.mkdir()
        for f in ('make_configs.py', 'precal_j2.py', 'build_nets.py', 'PREREGISTRATION_DRAFT.md'):
            shutil.copy2(H / f, h / f)
        (h / 'calib_reproduce').mkdir(); shutil.copy2(H / 'calib_reproduce' / 'reproduce.py', h / 'calib_reproduce' / 'reproduce.py')
        shutil.copytree(H / 'ops', h / 'ops', ignore=shutil.ignore_patterns('ALERTS.log', '.resumed*', '*.log', 'AUDIT_OK', 'FREEZE_OK', '__pycache__', 'gpu_peaks.jsonl'))
        for c in ([PY, '-B', 'make_configs.py'], [PY, '-B', 'ops/stage_a.py', 'write'], [PY, '-B', str(root / 'mkcal.py'), str(h)], [PY, '-B', 'make_configs.py'],
                  [PY, '-B', 'calib_reproduce/reproduce.py', 'run']):
            (root / 'mkcal.py').write_text(MKCAL); r = sh(c, h, timeout=1800); assert r.returncode == 0, (c, r.stdout, r.stderr)
        cfg = json.loads((h / 'cfg_i9_J050_s1.json').read_text()); assert 'placeholder' not in cfg
        for mc in cfg['kernels'].values():
            p = Path(os.path.normpath(cn / 'protocol' / mc['net'])); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(p.name.encode())
            import hashlib
            p.with_name(p.stem + '.manifest.json').write_text(json.dumps(dict(net_sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
        con = Path(os.path.normpath(cn / 'protocol' / cfg['contract'])); con.mkdir(parents=True, exist_ok=True); (con / 'contract.json').write_text('{"seed": 1}')
        bn = h / 'bin'; bn.mkdir(); (bn / 'taskset').write_text('#!/bin/bash\necho STAGE_REACHED "$@" >> "$PWD/stage_calls.txt"\nexit 1\n'); (bn / 'taskset').chmod(0o755)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='n7freeze_')); shutil.rmtree(self.root)
        shutil.copytree(self.base, self.root, symlinks=True); self.h = self.root / 'studies' / 'protocol_j2'
        self.env = dict(ENV, PATH=f"{self.h}/bin:{os.environ['PATH']}", RESUME_TRIES='1', RESUME_SLEEP='0')

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def freeze(self):
        return sh([PY, '-B', 'ops/freeze_n7.py', '1'], self.h)

    def verify(self):
        return sh([PY, '-B', 'ops/verify_n7.py', '1'], self.h)

    def stages(self):
        p = self.h / 'stage_calls.txt'; return p.read_text() if p.exists() else ''

    def launch_and_resume_refuse(self):
        v = self.verify(); self.assertEqual(v.returncode, 64, v.stdout)
        r = sh('ops/run_j2.sh 1 0', self.h, self.env); self.assertEqual(r.returncode, 64, r.stdout + r.stderr); self.assertEqual(self.stages(), '')
        r = sh('ops/resume_j2.sh 1', self.h, self.env); self.assertEqual(r.returncode, 3); self.assertIn('N7 freeze verification failed', r.stdout)
        self.assertEqual(self.stages(), '')

    def frozen(self):
        r = self.freeze(); self.assertEqual(r.returncode, 0, r.stdout + r.stderr); return r

    # --- normal path
    def test_normal_freeze_verify_and_launch_reaches_stage(self):
        self.frozen(); v = self.verify(); self.assertEqual(v.returncode, 0, v.stdout)
        r = sh('ops/run_j2.sh 1 0', self.h, self.env); self.assertIn('STAGE_REACHED', self.stages(), r.stdout + r.stderr)
        rec = json.loads((self.h / 'FREEZE_MANIFEST_s1.json').read_text())
        self.assertEqual(rec['tc_source']['value'], 3.80766); self.assertIn('../../shared/tc/out_tc/RESULTS.md', rec['all_files'])
        self.assertTrue(any(k.startswith('precal_J050/') and k.endswith('.npz') for k in rec['all_files']))

    # --- changes after the freeze: launch and resume refuse
    def _after(self, path, data=b'\n# changed\n'):
        self.frozen(); p = self.h / path
        with open(p, 'ab') as f:
            f.write(data)
        self.launch_and_resume_refuse()

    def test_calibration_decision_changed(self):
        self._after('precal_J050/decision.json', b' ')

    def test_calibration_raw_npz_changed(self):
        self._after('precal_J050/precal_J050_hyst_L128_r3.npz', b'x')

    def test_precal_script_changed(self):
        self._after('precal_j2.py')

    def test_config_changed(self):
        self._after('cfg_i9_J050_s1.json', b' ')

    def test_net_changed(self):
        self._after('C_OUT/s1/pred/net_emu_s2.pt', b'x')

    def test_n7_script_changed(self):
        self._after('ops/lock_state.py')

    def test_run_script_itself_changed(self):
        self._after('ops/run_j2.sh')

    def test_contract_cfg_changed(self):
        self._after('cfg_contract_J050.json', b' ')

    def test_stage_a_manifest_changed(self):
        self._after('STAGE_A_MANIFEST.json', b' ')

    def test_tc_source_changed(self):
        self.frozen()
        with open(self.root / 'shared/tc/out_tc/RESULTS.md', 'a') as f:
            f.write('\n')
        self.launch_and_resume_refuse()

    def test_missing_manifest(self):
        self.launch_and_resume_refuse()

    # --- freeze refusals
    def test_freeze_refuses_broken_calibration(self):
        with open(self.h / 'precal_J050/precal_J050_hystslow_L128_r0.npz', 'ab') as f:
            f.write(b'x')
        r = self.freeze(); self.assertNotEqual(r.returncode, 0); self.assertIn('calibration provenance failed', r.stdout + r.stderr)

    def test_freeze_refuses_extra_raw_file(self):
        shutil.copy2(self.h / 'precal_J050/precal_J050_hyst_L128_r0.npz', self.h / 'precal_J050/precal_J050_hyst_L128_r99.npz')
        r = self.freeze(); self.assertNotEqual(r.returncode, 0); self.assertIn('calibration provenance failed', r.stderr)

    def test_freeze_refuses_config_not_from_decision(self):
        p = self.h / 'cfg_i9_J050_s1.json'; c = json.loads(p.read_text()); c['eval']['chains'] += 660; p.write_text(json.dumps(c, indent=1))
        r = self.freeze(); self.assertNotEqual(r.returncode, 0); self.assertIn('is not make_configs.i9_cfg', r.stderr)

    def test_freeze_refuses_phase_a_script_changed(self):
        with open(self.h / 'ops/run_contract.sh', 'a') as f:
            f.write('# x\n')
        r = self.freeze(); self.assertNotEqual(r.returncode, 0); self.assertIn('stage A verification failed', r.stderr)

    def test_freeze_never_overwrites(self):
        self.frozen(); r = self.freeze(); self.assertNotEqual(r.returncode, 0); self.assertIn('refusing to overwrite', r.stderr)

    def test_precal_reuse_identity(self):
        r = sh([PY, '-B', '-c', REUSE, str(self.h)], self.h); self.assertIn('reuse ok', r.stdout, r.stderr); self.assertIn('refused:', r.stdout)
        self.assertNotIn('WRONG', r.stdout)

    def test_stage_a_write_refuses_after_outputs_and_verify_detects(self):
        (self.h / 'STAGE_A_MANIFEST.json').unlink(); r = sh([PY, '-B', 'ops/stage_a.py', 'write'], self.h)
        self.assertNotEqual(r.returncode, 0); self.assertIn('phase-A outputs exist before the manifest', r.stderr)
        r = sh([PY, '-B', 'ops/stage_a.py', 'verify'], self.h); self.assertEqual(r.returncode, 3)
        r = sh('ops/run_contract.sh 1 0', self.h, self.env); self.assertEqual(r.returncode, 3); self.assertEqual(self.stages(), '')

    # --- calibration decision reproduction from raw (Audit re-audit 2026-10-19 section 8)
    def reproduce(self, what='run'):
        return sh([PY, '-B', 'calib_reproduce/reproduce.py', what], self.h, timeout=1800)

    def record(self):
        return json.loads((self.h / 'calib_reproduce/REPRODUCTION.json').read_text())

    def _rewrite_decision(self, mutate):
        """Change decision.json and re-link it consistently (provenance rewritten, configs regenerated): every hash link
        verifies, only the raw-data reproduction can tell that the decision is not what the rule gives."""
        p = self.h / 'precal_J050/decision.json'; d = json.loads(p.read_text()); mutate(d); p.write_text(json.dumps(d, indent=1))
        r = sh([PY, '-B', '-c', 'import sys; sys.path.insert(0, "."); import precal_j2 as PJ; PJ.write_provenance(PJ.H / "precal_J050", 12, False)'], self.h)
        self.assertEqual(r.returncode, 0, r.stderr); r = sh([PY, '-B', 'make_configs.py'], self.h); self.assertEqual(r.returncode, 0, r.stderr)
        r = sh([PY, '-B', 'precal_j2.py', 'verify', 'precal_J050', '12'], self.h); self.assertEqual(r.returncode, 0, r.stdout)   # hash links OK

    def test_reproduction_record_normal(self):
        rec = self.record(); self.assertTrue(rec['ok'], rec['problems']); self.assertEqual(rec['branch'], 'base'); self.assertTrue(rec['decision_equal'])
        self.assertEqual(rec['recomputed_decision'], json.loads((self.h / 'precal_J050/decision.json').read_text()))
        self.assertEqual(rec['analyses']['analysis.json']['n_mismatches'], 0); self.assertGreater(rec['analyses']['analysis.json']['n'], 100)
        self.assertTrue(all(c['equal'] and not c['placeholder'] for c in rec['configs'].values()))
        self.assertEqual(rec['n_raw'] if 'n_raw' in rec else rec['bound']['n_raw'], 24)
        r = self.reproduce('check'); self.assertEqual(r.returncode, 0, r.stdout)
        fm = self.frozen(); self.assertIn('calib_reproduce/REPRODUCTION.json', json.loads((self.h / 'FREEZE_MANIFEST_s1.json').read_text())['all_files'])

    def test_freeze_refuses_without_reproduction(self):
        (self.h / 'calib_reproduce/REPRODUCTION.json').unlink()
        r = self.freeze(); self.assertNotEqual(r.returncode, 0); self.assertIn('calibration reproduction check failed', r.stderr)

    def test_reproduction_rejects_decision_not_from_raw(self):
        def bump(d):
            pn = sorted(d['protocols'])[0]; d['protocols'][pn]['window_start'] += 1
        self._rewrite_decision(bump)
        r = self.freeze(); self.assertNotEqual(r.returncode, 0); self.assertIn('calibration reproduction check failed', r.stderr)   # stale record
        r = self.reproduce(); self.assertEqual(r.returncode, 1); rec = self.record()
        self.assertFalse(rec['ok']); self.assertIn('recomputed decision differs from precal_J050/decision.json', rec['problems'])
        self.assertTrue(any(self.h.joinpath('calib_reproduce/history').glob('REPRODUCTION.*.json')))   # earlier record kept
        r = self.freeze(); self.assertNotEqual(r.returncode, 0); self.assertIn('reproduction did not pass', r.stderr)

    def test_reproduction_rejects_chain_change(self):
        self._rewrite_decision(lambda d: d.update(chains=1980))
        r = self.reproduce(); self.assertEqual(r.returncode, 1); self.assertFalse(self.record()['decision_equal'])

    def test_reproduction_rejects_stored_analysis_mismatch(self):
        p = self.h / 'precal_J050/analysis.json'; a = json.loads(p.read_text()); pn = sorted(a['protocols'])[0]
        a['protocols'][pn]['per_cycle_mean_m2'][0] += 1e-6; p.write_text(json.dumps(a, indent=1))
        sh([PY, '-B', '-c', 'import sys; sys.path.insert(0, "."); import precal_j2 as PJ; PJ.write_provenance(PJ.H / "precal_J050", 12, False)'], self.h)
        r = self.reproduce(); self.assertEqual(r.returncode, 1); rec = self.record()
        self.assertTrue(any('analysis.json' in x for x in rec['problems'])); self.assertEqual(rec['analyses']['analysis.json']['n_mismatches'], 1)

    def test_reproduction_rejects_config_not_from_recomputed_decision(self):
        p = self.h / 'cfg_i9_J050_s2.json'; c = json.loads(p.read_text()); c['eval']['chains'] += 660; p.write_text(json.dumps(c, indent=1))
        r = self.reproduce(); self.assertEqual(r.returncode, 1); rec = self.record()
        self.assertFalse(rec['configs']['cfg_i9_J050_s2.json']['equal']); self.assertTrue(rec['configs']['cfg_i9_J050_s1.json']['equal'])

    def test_reproduction_check_detects_later_raw_change(self):
        with open(self.h / 'precal_J050/precal_J050_hyst_L128_r5.npz', 'ab') as f:
            f.write(b'x')
        r = self.reproduce('check'); self.assertEqual(r.returncode, 1); self.assertIn('raw NPZ set changed since the reproduction', r.stdout)
        r = self.reproduce(); self.assertEqual(r.returncode, 1); self.assertTrue(any('sidecar' in x for x in self.record()['problems']))

    def test_reproduction_record_changed_after_freeze(self):
        self._after('calib_reproduce/REPRODUCTION.json', b' ')

    def test_reproduce_script_changed_after_freeze(self):
        self._after('calib_reproduce/reproduce.py')

    def test_precal_run_refuses_existing_decision(self):
        r = sh([PY, '-B', 'precal_j2.py', 'run', 'precal_J050', '12'], self.h); self.assertNotEqual(r.returncode, 0); self.assertIn('use `verify`', r.stderr)

    # --- amendment A1 (PREREGISTRATION_DRAFT.md section 4, 2026-10-21): chain levels >= chain_floor
    def _write_amendment(self, floor=1980, mutate=None):
        r = sh([PY, '-B', '-c', AMEND, str(self.h), str(floor)], self.h); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        if mutate:
            p = self.h / 'AMENDMENT_A1.json'; a = json.loads(p.read_text()); mutate(a); p.write_text(json.dumps(a, indent=1))

    def _stage_a_amend(self):
        """C_OUT of the fixture holds fake nets (built for the freeze tests); the real tree has none at amendment time."""
        os.replace(self.h / 'C_OUT', self.root / 'C_OUT_aside'); r = sh([PY, '-B', 'ops/stage_a.py', 'amend'], self.h)
        os.replace(self.root / 'C_OUT_aside', self.h / 'C_OUT'); return r

    def amended(self, floor=1980, stage_a=True):
        """Registered order: amendment -> make_configs -> stage_a amend -> reproduce run (binds both amendment files)."""
        self._write_amendment(floor); r = sh([PY, '-B', 'make_configs.py'], self.h); self.assertEqual(r.returncode, 0, r.stderr)
        if stage_a:
            r = self._stage_a_amend(); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.reproduce(); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_amendment_normal_freeze(self):
        self.amended()
        self.assertEqual(sh([PY, '-B', 'ops/stage_a.py', 'verify'], self.h).returncode, 0)
        am = json.loads((self.h / 'AMENDMENT_A1.json').read_text()); cfg = json.loads((self.h / 'cfg_i9_J050_s1.json').read_text())
        self.assertEqual(am['effective_decision']['chains'], 1980); self.assertEqual(cfg['eval']['chains'], 1980); self.assertEqual(cfg['tierB']['chains'], 1980)
        rec = self.record(); self.assertTrue(rec['ok'], rec['problems']); self.assertEqual(rec['effective_decision'], am['effective_decision'])
        self.assertTrue(rec['decision_equal'])   # the registered decision itself is still what the registered rule gives
        self.frozen(); v = self.verify(); self.assertEqual(v.returncode, 0, v.stdout)
        fm = json.loads((self.h / 'FREEZE_MANIFEST_s1.json').read_text())
        self.assertIn('AMENDMENT_A1.json', fm['all_files']); self.assertIn('STAGE_A_AMEND_A1.json', fm['all_files'])
        self.assertEqual(fm['effective_decision'], am['effective_decision'])
        r = sh('ops/run_j2.sh 1 0', self.h, self.env); self.assertIn('STAGE_REACHED', self.stages(), r.stdout + r.stderr)

    def test_amendment_changed_after_freeze(self):
        self.amended(); self._after('AMENDMENT_A1.json', b' ')

    def test_amendment_without_stage_a_record(self):
        self.amended(stage_a=False); r = self.freeze(); self.assertNotEqual(r.returncode, 0); self.assertIn('calibration reproduction check failed', r.stderr)
        self.assertIn('without STAGE_A_AMEND_A1.json', r.stderr)
        r = sh([PY, '-B', 'ops/stage_a.py', 'verify'], self.h); self.assertEqual(r.returncode, 3); self.assertIn('AMENDMENT_A1.json', r.stdout)

    def test_amendment_wrong_effective_decision(self):
        def bump(a):
            pn = sorted(a['effective_decision']['protocols'])[0]; a['effective_decision']['protocols'][pn]['window_start'] += 1
        self._write_amendment(mutate=bump)
        r = sh([PY, '-B', 'make_configs.py'], self.h); self.assertNotEqual(r.returncode, 0); self.assertIn('effective_decision is not', r.stderr)
        r = self.reproduce(); self.assertEqual(r.returncode, 1); self.assertTrue(any('effective_decision is not' in x for x in self.record()['problems']))

    def test_amendment_stale_registered_decision(self):
        self._write_amendment(mutate=lambda a: a.update(registered_decision_sha256='0' * 64))
        r = sh([PY, '-B', 'make_configs.py'], self.h); self.assertNotEqual(r.returncode, 0); self.assertIn('does not refer to the current', r.stderr)
        r = self.reproduce(); self.assertEqual(r.returncode, 1); self.assertTrue(any('registered_decision_sha256' in x for x in self.record()['problems']))

    def test_amendment_reproduction_record_stale(self):
        self.amended()
        (self.h / 'AMENDMENT_A1.json').unlink(); r = self.reproduce('check'); self.assertEqual(r.returncode, 1)
        self.assertIn('AMENDMENT_A1.json added, removed or changed', r.stdout)

    def test_stage_a_overlay_limited_to_amendment_files(self):
        """Audit reaudit4 P2-1: a changed phase-A script whose new hash is added to STAGE_A_AMEND_A1.json must not verify."""
        self.amended(); import hashlib
        with open(self.h / 'ops/run_contract.sh', 'a') as f:
            f.write('# x\n')
        p = self.h / 'STAGE_A_AMEND_A1.json'; a = json.loads(p.read_text())
        a['own']['ops/run_contract.sh'] = hashlib.sha256((self.h / 'ops/run_contract.sh').read_bytes()).hexdigest(); p.write_text(json.dumps(a, indent=1))
        r = sh([PY, '-B', 'ops/stage_a.py', 'verify'], self.h); self.assertEqual(r.returncode, 3); self.assertIn('outside the amendment list', r.stdout)
        r = self.reproduce('check'); self.assertEqual(r.returncode, 1); self.assertIn('STAGE_A_AMEND_A1.json added, removed or changed', r.stdout)

    def test_stage_a_amend_refusals(self):
        self._write_amendment()
        r = sh([PY, '-B', 'ops/stage_a.py', 'amend'], self.h); self.assertNotEqual(r.returncode, 0); self.assertIn('contract outputs exist', r.stderr)
        with open(self.h / 'ops/run_contract.sh', 'a') as f:
            f.write('# x\n')
        r = self._stage_a_amend(); self.assertNotEqual(r.returncode, 0); self.assertIn('differences outside the amendment files', r.stderr)
        self.assertFalse((self.h / 'STAGE_A_AMEND_A1.json').exists())


if __name__ == '__main__':
    unittest.main()
