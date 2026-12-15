"""Tests for E7 failed_spatial. Frozen inputs (driven_xi, headtohead, ml_baselines, protocol, why_spatial) are only read.

  CPU:  CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu python -B tests_fsp.py
  GPU:  CUDA_VISIBLE_DEVICES=<g> python -B tests_fsp.py     (also exercises N3's runtime-flag check for the dilated ResNet)
Scratch output goes to $FSP_SCRATCH (default: a fresh temporary directory).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fsp_dxi  # noqa: E402
import fsp_post  # noqa: E402
import smoke_fsp  # noqa: E402
from fsp_dxi import dxi  # noqa: E402

NEXT = HERE.parent
CFG = json.loads((HERE / 'cfg.json').read_text())
SCR = Path(os.environ.get('FSP_SCRATCH') or tempfile.mkdtemp(prefix='fsp_tests_'))
SCR.mkdir(parents=True, exist_ok=True)


def fake_n13_records(root, c):
    """Stand-in N13 OUT records (cfg_effective, per fmodel kernel selection.json / bundle.json / train done record) so
    that a production-mode (standin false) cfg can be frozen in a test; N13 has published nothing yet."""
    out = Path(root) / 'N13_OUT'; (out / 'done').mkdir(parents=True, exist_ok=True); (out / 'cfg_effective.json').write_text('{}')
    for mc in c['kernels'].values():
        if mc['type'] == 'fmodel':
            n = f"{mc['key']}_s{mc['seed']}"; d = out / 'pred' / 'models' / n; d.mkdir(parents=True, exist_ok=True)
            (d / 'selection.json').write_text('{}'); (d / 'bundle.json').write_text('{}'); (out / 'done' / f'train_{n}.json').write_text('{}')
    return str(out)


def missing_net(c, role):
    """Path of the role's checkpoint if it is not in the release (dilated ResNet, N16 local kernels), else None."""
    p = fsp_dxi.dxi.inh.resolve_from(fsp_dxi.dxi.HERE, c['kernels'][role]['net'])
    return None if p.exists() else p


def released_n16(base):
    """Copy of a cfg that names N16's real cfg_dxi.json / SELECTION.json, as released. The released SELECTION.json has
    its net paths made relative, so its sha256 differs from the selection_sha256 pinned at run time; the copy (cfg_dxi.json
    written to the scratch folder) carries the sha256 of the released file, so the remaining checks run on the real
    selection."""
    from h2hlib import lock
    c = json.loads(json.dumps(base)); n = json.loads((NEXT / 'local_kernel' / 'cfg_dxi.json').read_text())
    sha = lock.sha256(NEXT / 'local_kernel' / 'OUT' / 'SELECTION.json')
    if sha != n['selection_sha256']:
        n['selection_sha256'] = sha; p = SCR / 'n16_released' / 'cfg_dxi.json'; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(n))
        c['n16'] = dict(c['n16'], cfg_dxi=str(p))
        if c.get('selection_sha256'):
            c['selection_sha256'] = sha
    return c


class Records(unittest.TestCase):
    def test_existing_driven_runs_have_no_spatial_record(self):
        """The premise of the re-run: the I9 / N3 driven files of the failing models hold only t, T, m, ec."""
        for f in (NEXT / 'protocol/MAIN_OUT/pred/m3c4_hyst_L128.npz', NEXT / 'protocol/MAIN_OUT/pred/m3_hyst_L128.npz',
                  NEXT / 'ml_baselines/MAIN_OUT/i9/pred/dilres_s1_hyst_L128.npz', NEXT / 'ml_baselines/MAIN_OUT/i9/pred/dilres_s3_hystslow_L128.npz'):
            if f.exists():
                self.assertEqual(sorted(np.load(f).files), ['T', 'ec', 'm', 't'], f.name)

    def test_kernels_load_and_record(self):
        """Every kernel type loads with its provenance checks (real checkpoints; the N13 reference nets as stand-ins) and
        the frozen runner records the 2D spectrum for it; a segmented, interrupted and resumed run equals the unsegmented
        one; the N14b group runner installed by fsp_dxi.install(cfg) returns the same arrays plus SkG."""
        fsp_dxi._K.clear(); c, _ = smoke_fsp.tiny_cfg(SCR / 'kl', n16=False); frozen = fsp_dxi.sgr._orig['run_driven']
        p = dict(name='P40', kind='periodic', T_mid=2.27, amp=0.25, period=40, n_periods=3, rec_every=1, burn=4, window_start=1)
        skipped = []
        for role, npar, ar in (('emu_s11', 18, 1), ('emu_s12', 22, 4), ('emu_s21', 50797, 4), ('emu_s101', 46085, 4)):
            if missing_net(c, role):
                skipped.append(role); continue
            k, sha = fsp_dxi.kernel_of(c, role); self.assertEqual((sha, k.hist, k.ar), (c['kernels'][role]['sha256'], 1, ar))
            self.assertEqual(sum(q.numel() for q in k.parameters()), npar)
            run = lambda **kw: frozen('emu', k, 16, p, 24, 4, ('fsp_test', role, 'P40', 16), **kw)
            a = run(segmented=False); self.assertEqual(a['Sk'].shape, (60, 8, 5)); self.assertTrue(np.isfinite(a['Sk']).all() and np.isfinite(a['s1']).all())
            ck = SCR / f'ck_{role}.pt'; self.assertRaises(dxi.Interrupted, run, ckpt=ck, seg_max=7, stop_after=2); b = run(ckpt=ck, seg_max=7)
            self.assertTrue(all(np.array_equal(a[q], b[q], equal_nan=True) for q in a), role)
            g = fsp_dxi.install(c).run_driven('emu', k, 16, p, 24, 4, ('fsp_test', role, 'P40', 16), segmented=False)
            self.assertTrue(all(np.array_equal(a[q], g[q], equal_nan=True) for q in a), role); self.assertEqual(g['SkG'].shape[:2], (23, 8))
        self.assertIs(fsp_dxi.install(c).run_job, fsp_dxi.sgr.run_job_checked); self.assertIs(fsp_dxi.dxi._fail, fsp_dxi.sgr.fail_record)   # GPU fault policy hooks
        if 'emu_s21' not in skipped:
            self.assertEqual(fsp_dxi.kernel_of(c, 'emu_s21')[0].fwd_chunk, 864)                   # N3's validated forward path
        cn = json.loads(json.dumps(CFG)); cn['kernels']['emu_s101']['sha256'] = None; fsp_dxi._K.clear()   # audit 12-05: the production cfg is pinned now
        self.assertRaisesRegex(RuntimeError, 'null', fsp_dxi.kernel_of, cn, 'emu_s101'); fsp_dxi._K.clear()
        if skipped:
            self.skipTest(f'checkpoint not released for {skipped} (dilated ResNet); the other kernels passed')

    def test_loader_refuses(self):
        for role, key, val, msg in (('emu_s11', 'sha256', '0' * 64, 'sha256'), ('emu_s12', 'ar', 1, 'ar differs'), ('emu_s22', 'arch_family', 'mpnn', 'family'),
                                    ('emu_s22', 'mlb_name', 'dilres_s1', 'is not net_'), ('emu_s11', 'type', 'zzz', 'unknown kernel type')):
            with self.subTest(role=role, key=key):
                c = json.loads(json.dumps(CFG)); c['kernels'][role][key] = val; fsp_dxi._K.clear()
                if key not in ('sha256', 'type') and missing_net(c, role):
                    self.skipTest(f'checkpoint not released: {missing_net(c, role).name}')
                self.assertRaisesRegex(Exception, msg, fsp_dxi.kernel_of, c, role)
        c = json.loads(json.dumps(CFG)); c['contract_id'] = '0' * 64; fsp_dxi._K.clear()
        self.assertRaisesRegex(RuntimeError, 'contract', fsp_dxi.kernel_of, c, 'emu_s12'); fsp_dxi._K.clear()


class Adapter(unittest.TestCase):
    def test_cfg(self):
        self.assertEqual(len(fsp_dxi.check_cfg(CFG)), 15); self.assertEqual(CFG['reference_family'], 'AR4-RF5'); self.assertEqual(CFG['n16']['added'], ['B1', 'B2', 'B3', 'B3p'])   # audit 12-05: addn16 run
        self.assertEqual(sorted(e['seed'] for e in CFG['role_map'].values() if e['family'] == 'AR4-RF5'), [1, 2, 3, 4, 5, 6])
        self.assertTrue(all(CFG['kernels'][f'emu_s10{s}']['key'] == 'AR4-RF5-retrain' for s in range(1, 7))); self.assertEqual(CFG['groups']['G'], 40)
        c = json.loads(json.dumps(CFG)); c['models']['final'] = dict(code=2, family='final', view='final', key='AR4-RF7', struct=dict(ar=4, rf=7, hist=1), seeds=[1, 2, 3, 4, 5, 6], net=CFG['models']['AR4-RF5-retrain']['net'])
        fsp_dxi.build(c); fsp_dxi.check_cfg(c); self.assertEqual(c['kernels']['emu_s203']['net'], '../drive_structure/OUT/pred/models/AR4-RF7_s3/net.pt')
        self.assertTrue(all(c['kernels'][r] == CFG['kernels'][r] for r in CFG['kernels']))
        n13 = json.loads((NEXT / 'drive_structure' / 'cfg.json').read_text())
        self.assertEqual(CFG['periods'], n13['periods'])                                                 # P = 200, 400 (N12 definition), 1600
        self.assertEqual((CFG['burn'], CFG['chains'], CFG['drive']), (n13['burn'], n13['chains'], n13['drive']))
        self.assertEqual(sorted(e['seed'] for e in CFG['role_map'].values() if e['family'] == 'dilated-ResNet'), [1, 2, 3])
        for bad_edit, msg in ((lambda c: c['role_map']['emu_s11'].update(view='k18'), 'letters only'), (lambda c: c['role_map'].pop('emu_s11'), 'same roles'),
                              (lambda c: c['role_map']['emu_s102'].update(seed=1), 'duplicate'), (lambda c: c['kernels']['emu_s11'].update(sha256=None), 'null sha256'),
                              (lambda c: c['kernels']['emu_s101'].update(net='x'), 'derives from models'), (lambda c: c.update(groups=dict(G=7)), 'multiple of 3'),
                              (lambda c: c['n16'].update(added=['B3']), 'N16 roles differ')):
            c = json.loads(json.dumps(CFG)); bad_edit(c); self.assertRaisesRegex(RuntimeError, msg, fsp_dxi.check_cfg, c)

    def test_n16_inclusion(self):
        """addn16 adds exactly the gate-passing N16 families (from a stand-in cfg_dxi.json), the kernel loads through N16's
        own loader, N16's selection records are locked, and freeze_check refuses a cfg that misses a gate-passing family."""
        c, cp = smoke_fsp.tiny_cfg(SCR / 'n16a'); self.assertEqual(c['n16']['added'], ['B0']); fsp_dxi.check_cfg(c)
        self.assertEqual(c['role_map']['emu_s31'], dict(family='N16-B0', view='lkBzero', seed=1)); self.assertNotIn('emu_s32', c['kernels']); self.assertIn(31, c['emu']['seeds'])
        self.assertEqual(fsp_dxi.addn16(cp), 0)                                                          # idempotent
        fsp_dxi._K.clear(); k, sha = fsp_dxi.kernel_of(c, 'emu_s31'); self.assertEqual((k.ar, k.hist, sum(p.numel() for p in k.parameters())), (4, 1, 22))
        code = fsp_dxi.install().lock_code(c, str(cp))
        self.assertTrue(any(x.endswith('n16a/n16/OUT/SELECTION.json') for x in code) and any(x.endswith('B0.gate.json') for x in code) and str(fsp_dxi.LK_DIR / 'lk_dxi.py') in code)
        bad = json.loads(json.dumps(c)); bad['kernels']['emu_s31']['family'] = 'B3'; fsp_dxi._K.clear()
        self.assertRaisesRegex(RuntimeError, 'type/family', fsp_dxi.kernel_of, bad, 'emu_s31'); fsp_dxi._K.clear()
        c0, cp0 = smoke_fsp.tiny_cfg(SCR / 'n16b', n16=False); c0['n16'] = dict(c0['n16'], cfg_dxi=c['n16']['cfg_dxi']); c0.update(chains=1320, nboot=400, groups=dict(G=40)); c0['emu'] = dict(c0['emu'], L=128); c0['n13'] = dict(c0['n13'], standin=False, out=fake_n13_records(SCR / 'n16b', c0))
        cp0.write_text(json.dumps(c0)); man = SCR / 'n16b' / 'FM.json'; fsp_dxi.freeze([cp0], man)
        self.assertRaisesRegex(RuntimeError, 'run addn16', fsp_dxi.freeze_check, man, cp0)
        c['n16']['added'] = ['B0', 'B3']; cp.write_text(json.dumps(c)); self.assertRaisesRegex(RuntimeError, 'already lists', fsp_dxi.addn16, cp)

    def test_n16_set_is_small_system_selection(self):
        """Audit final audit 12-05 (E7 section 4): the N16 set E7 adds = N16's small-system SELECTION set. Real N16 files:
        cfg_dxi.json gate-passing families == SELECTION.json families with chosen.passed, same net hashes, gate on L <= 24.
        Stand-in: a cfg_dxi.json that disagrees with its SELECTION.json (gate flag, hash, missing family, big-L gate,
        SELECTION edited) is refused by n16_state, hence by addn16 and freeze_check."""
        cR = released_n16(CFG); ok, fams = fsp_dxi.n16_state(cR); self.assertTrue(ok); self.assertEqual(sorted(CFG['n16']['added']), sorted(fams))   # production cfg: added = N16's set
        for r in ('emu_s31', 'emu_s32', 'emu_s33', 'emu_s34'):   # the added roles load through N16's own loader with the SELECTION hashes
            with self.subTest(role=r):
                if missing_net(cR, r):
                    self.skipTest(f'N16 local-kernel checkpoint not released: {missing_net(cR, r).name}')
                fsp_dxi._K.clear(); k, sha = fsp_dxi.kernel_of(cR, r); f = CFG['role_map'][r]['family'][len('N16-'):]
                self.assertEqual((sha, getattr(k, 'hist', None)), (sel_nets_sha(f), 1))
        fsp_dxi._K.clear()
        sel = json.loads((NEXT / 'local_kernel' / 'OUT' / 'SELECTION.json').read_text())
        self.assertEqual(sorted(fams), sorted(f for f, v in sel['families'].items() if v['chosen']['passed']))
        self.assertTrue(all(fams[f]['sha256'] == sel['nets'][f]['sha256'] and fams[f]['candidate'] == sel['families'][f]['chosen']['name'] for f in fams))
        self.assertTrue(all(int(s.lstrip('L')) <= 24 for s in sel['active_components']))
        from h2hlib import lock
        root = SCR / 'n16sel'; base = json.loads(json.dumps(CFG))
        for i, edit in enumerate(('flag', 'hash', 'missing', 'bigL', 'seledit')):
            p = smoke_fsp.fake_n16(root / edit, base, fams=(('B0', True), ('B3', False))); n = json.loads(p.read_text()); sp = Path(n['selection_dir']) / 'SELECTION.json'; s = json.loads(sp.read_text())
            if edit == 'flag':
                n['kernels']['emu_s2']['gate_passed'] = True
            elif edit == 'hash':
                n['kernels']['emu_s1']['sha256'] = '0' * 64
            elif edit == 'missing':
                n['kernels'].pop('emu_s1')
            elif edit == 'bigL':
                s['active_components']['L64'] = {}; sp.write_text(json.dumps(s)); n['selection_sha256'] = lock.sha256(sp)
            else:
                s['families']['B3']['chosen']['passed'] = True; sp.write_text(json.dumps(s))
            p.write_text(json.dumps(n)); c = dict(base, n16=dict(base['n16'], cfg_dxi=str(p)))
            self.assertRaisesRegex(RuntimeError, {'flag': 'gate_passed', 'hash': 'net sha256', 'missing': 'missing from cfg_dxi', 'bigL': 'not the small-system', 'seledit': 'sha256 differs'}[edit], fsp_dxi.n16_state, c)
        p = smoke_fsp.fake_n16(root / 'good', base); self.assertEqual(sorted(fsp_dxi.n16_state(dict(base, n16=dict(base['n16'], cfg_dxi=str(p))))[1]), ['B0'])

    def test_lock_and_freeze(self):
        CR = released_n16(CFG); cfgR = SCR / 'cfg_released.json'; cfgR.write_text(json.dumps(CR))
        d = fsp_dxi.install(CR); code = d.lock_code(CR, str(HERE / 'cfg.json'))
        for f in ('fsp_dxi.py', 'fsp_post.py', 'cfg.json'):   # PLAN.md: not released
            self.assertIn(str(HERE / f), code)
        self.assertIn(str(fsp_dxi.SGR_PY), code)
        for tail in ('net_m3.pt', 'net_m3.manifest.json', 'net_m3c4.manifest.json', 'net_dilres_s2.pt', 'net_dilres_s2.manifest.json', 'AR4-RF5-retrain_s6/net.manifest.json', 'mlblib/models.py', 'mlb.py'):
            self.assertTrue(any(x.endswith(tail) for x in code), tail)
        fl = fsp_dxi.freeze_list(cfgR); self.assertTrue({str(Path(x).resolve()) for x in code} - {str(HERE / 'cfg.json')} <= set(fl))   # fl lists the scratch copy cfgR
        for f in ('tests_fsp.py', 'smoke_fsp.py', 'run_fsp.sh'):
            self.assertIn(str(HERE / f), fl)
        self.assertIn(str(NEXT / 'why_spatial' / 'wsp.py'), fl)
        cn = json.loads(json.dumps(CFG)); cn['net_sha256'].pop('AR4-RF5-retrain_s1'); fsp_dxi.build(cn); (SCR / 'cfg_null.json').write_text(json.dumps(cn))   # audit 12-05: production cfg is pinned now
        self.assertRaisesRegex(RuntimeError, 'null net hashes', fsp_dxi.freeze_check, SCR / 'none.json', SCR / 'cfg_null.json')
        self.assertRaises(FileNotFoundError, fsp_dxi.freeze_check, SCR / 'none.json', cfgR)   # audit 12-05: pinned + addn16 run: every pre-manifest check passes, only the manifest is missing
        cr = json.loads(json.dumps(CR)); cr['n16']['added'] = []; [(cr['kernels'].pop(r), cr['role_map'].pop(r), cr['emu']['seeds'].remove(int(r[5:]))) for r in ('emu_s31', 'emu_s32', 'emu_s33', 'emu_s34')]; [cr.pop(k) for k in ('selection_dir', 'selection_sha256')]; (SCR / 'cfg_no_addn16.json').write_text(json.dumps(cr))
        self.assertRaisesRegex(RuntimeError, r"gate-passing families \['B1', 'B2', 'B3', 'B3p'\] but the cfg adds \[\] \(run addn16\)", fsp_dxi.freeze_check, SCR / 'none.json', SCR / 'cfg_no_addn16.json')
        # pinned production-size copy with a stand-in N16 selection: freeze -> check passes; changed / missing file refused
        c, cp = smoke_fsp.tiny_cfg(SCR / 'fz'); c.update(chains=1320, nboot=400, groups=dict(G=40)); c['emu'] = dict(c['emu'], L=128); cp.write_text(json.dumps(dict(c, n13=dict(c['n13'], standin=True))))
        _m = SCR / ('std_' + cp.parent.name + '.json'); _m.write_text(json.dumps(dict(files={})))
        self.assertRaisesRegex(RuntimeError, 'standin', fsp_dxi.freeze_check, _m, cp)   # stand-in nets are refused by the freeze
        c['n13'] = dict(c['n13'], standin=False, out=fake_n13_records(SCR / 'fz', c)); cp.write_text(json.dumps(c))
        man = SCR / 'FREEZE_MANIFEST.json'; fsp_dxi.freeze([cp], man); self.assertGreater(fsp_dxi.freeze_check(man, cp), 50)
        self.assertRaisesRegex(RuntimeError, 'exists', fsp_dxi.freeze, [cp], man)
        m = json.loads(man.read_text()); m2 = json.loads(json.dumps(m)); m2['files']['studies/failed_spatial/fsp_post.py'] = '0' * 64
        (SCR / 'bad1.json').write_text(json.dumps(m2)); self.assertWarnsRegex(UserWarning, 'differ', fsp_dxi.freeze_check, SCR / 'bad1.json', cp)   # code pinning: warning only
        del m['files']['studies/driven_xi/dxi.py']; (SCR / 'bad2.json').write_text(json.dumps(m))
        self.assertWarnsRegex(UserWarning, 'not in the manifest', fsp_dxi.freeze_check, SCR / 'bad2.json', cp)
        c2 = dict(c, n16=dict(c['n16'], cfg_dxi=str(SCR / 'absent' / 'cfg_dxi.json'))); cp2 = SCR / 'cfg_non16.json'; cp2.write_text(json.dumps(c2))
        self.assertRaisesRegex(RuntimeError, 'waits for N16', fsp_dxi.freeze_check, man, cp2)                 # E7 is frozen only after N16 selected
        cp3 = SCR / 'cfg_small.json'; cp3.write_text(json.dumps(dict(c, chains=120))); self.assertRaisesRegex(RuntimeError, 'production', fsp_dxi.freeze_check, man, cp3)

    @unittest.skipUnless((HERE / 'run_fsp.sh').exists(), 'launch script not released')
    def test_launcher_refuses_without_freeze(self):
        self.assertFalse((HERE / 'FREEZE_MANIFEST.json').exists(), 'the study is not frozen yet: this test expects no manifest')
        for args in (['0'],):
            r = subprocess.run(['bash', str(HERE / 'run_fsp.sh')] + args, capture_output=True, text=True)
            self.assertEqual(r.returncode, 1); self.assertIn('FREEZE_MANIFEST.json missing', r.stdout)
        txt = (HERE / 'run_fsp.sh').read_text(); self.assertNotIn('kill', txt.replace('killed', ''))
        self.assertIsNone(re.search(r'(?<!fsp_)dxi\.py +(plan|worker|driver|small|emu|lock|truth|score)', txt))

    def test_rng_labels_unique(self):
        mine = {CFG['rng_root'], CFG['boot_label']}; self.assertEqual(len(mine), 2); hits = []
        for f in NEXT.glob('*/cfg*.json'):
            if f.parent == HERE:
                continue
            try:
                c = json.loads(f.read_text())
            except Exception:
                continue
            if isinstance(c, dict) and ({c.get('rng_root'), c.get('boot_label')} & mine):
                hits.append(str(f))
        self.assertEqual(hits, [])


def synth(dest, lr):
    """A minimal wsp-shaped result: one study, P 200, L 128; families {view: [per-seed dict R -> log ratio]} with a
    reference I(R) growing linearly to I_L = 100 at R = 64 (so delta_frac(R) = (exp(lr) - 1) R / 64)."""
    wsp = fsp_post._wsp(); comps = []; runs = {}; st = 'x/VIEW'
    for fam, seeds in lr.items():
        for s, f in enumerate(seeds, 1):
            sp = {}; inc = {a: {} for a in wsp.MAIN_AGGS}
            for a in wsp.MAIN_AGGS:
                prev = 0.
                for R in wsp.R_LIST:
                    d = float(np.expm1(f(R)) * R / 64); lab = wsp.label_iv(f(R) - 0.02, f(R) + 0.02)
                    sp.setdefault(f'I_R{R}', dict(aggs={}))['aggs'][a] = dict(log_ratio=f(R), lo=f(R) - 0.02, hi=f(R) + 0.02, label=lab, se=0.005, se_ref=0.003, delta_frac_of_IL=d)
                    inc[a][str(R)] = dict(diff_frac_of_IL=d - prev); prev = d
                sp.setdefault('I_all', dict(aggs={}))['aggs'][a] = dict(log_ratio=f(64), lo=f(64) - 0.02, hi=f(64) + 0.02, label=wsp.label_iv(f(64) - 0.02, f(64) + 0.02), se=0.005, se_ref=0.003)
                sp.setdefault('R_conn_half', dict(aggs={}))['aggs'][a] = dict(log_ratio=0.01, lo=-0.05, hi=0.07, label='consistent')
            pc = {q: {a: dict(point=-0.2, lo=-0.3, hi=-0.1, label='deficit', se=0.05, se_ref=0.01) for a in wsp.MAIN_AGGS} for q in wsp.PERCHAIN}
            bins = {q: dict(log_ratio=[0.1 * np.sin(2 * np.pi * (b + 0.5) / 20) for b in range(20)], n_flagged=2, expected_null_max=1.0) for q in ('I_all', 'I_R8', 'I_R24')}
            role = f'{fam}_s{s}'; runs[f'{st}|{role}|P200|L128'] = dict(phase_mean={b: (i + 0.5) / 20 for i, b in enumerate(wsp.BIN_AGGS)})
            comps.append(dict(study=st, role=role, family=fam, seed=s, P=200, L=128, stationary_both=s != 2, spectral=sp, perchain=pc, increments=inc, bins=bins,
                              first_R={a: dict(first_nonconsistent=wsp.first_R({R: sp[f'I_R{R}']['aggs'][a]['label'] for R in wsp.R_LIST})[0]) for a in wsp.MAIN_AGGS}))
    res = dict(meta=dict(studies={st: dict(label='T', out=str(dest / 'VIEW'))}, mark_R={}), comparisons=comps, runs=runs, seed_spread=wsp.seed_spread(comps))
    dest.mkdir(parents=True, exist_ok=True); (dest / 'why_spatial.json').write_text(json.dumps(res))
    (dest / 'VIEWS.json').write_text(json.dumps({str(dest / 'VIEW'): dict(families={'emu': 'AR4-RF5', 'kern': 'kernel-18', 'dilres': 'dilated-ResNet'}, reference_family='AR4-RF5')}))


class Post(unittest.TestCase):
    def test_group_estimator_importable(self):
        SP = fsp_post._sgr_post(); self.assertTrue(callable(SP.analyse) and callable(fsp_post.apply_groups) and callable(fsp_post.vs_reference_groups))

    def test_names(self):
        wsp = fsp_post._wsp(); rt = fsp_post.role_table(CFG)
        self.assertEqual({v for _, v, _ in rt.values()}, {'emu', 'kern', 'kernc', 'dilres', 'lkBone', 'lkBtwo', 'lkBthree', 'lkBthreep'})   # audit 12-05: + the N16 families of addn16
        for _, v, s in rt.values():
            nm = wsp.parse_name(f'{v}_s{s}_P200_L128.npz'); self.assertEqual((nm['family'], nm['seed']), (v, s))
        self.assertIsNone(wsp.parse_name('B3_P200_L128.npz')); self.assertEqual([fsp_post.letters(x) for x in ('B3', 'B3p', 'B0', 'kernel-18')], ['Bthree', 'Bthreep', 'Bzero', 'kneloneeight'.replace('knel', 'kernel')])
        n16 = json.loads((NEXT / 'local_kernel' / 'cfg_dxi_template.json').read_text()); rt = fsp_post.role_table(n16)        # N16's role_map form
        self.assertEqual(rt['emu_s1'], ('B3', 'Bthree', 1)); self.assertEqual(len({v for _, v, _ in rt.values()}), len(rt))
        self.assertEqual(fsp_post.view_tag(NEXT / 'local_kernel' / 'OUT_dxi'), 'local_kernel__OUT_dxi')

    def test_audit_e7_m01_linear_decomposition(self):
        """Audit r2-B R2B-E7-M01 (fails on the r3 code: total 2, R > 64 = -2, share 2): two seeds with model / reference
        I_L ratios 1 and 9, every error inside the first shell -> total linear error 4 (arithmetic seed mean of
        (I_M - I_R) / I_R,L), R > 64 remainder 0, share within R <= 12 = 1."""
        import math as _m
        d = SCR / 'e7m01'; synth(d, dict(emu=[lambda R: 0.0] * 2, kern=[lambda R: 0.0, lambda R: _m.log(9.0)]))
        res = json.loads((d / 'why_spatial.json').read_text())
        for c in res['comparisons']:
            if c['family'] != 'kern':
                continue
            r = 1.0 if c['seed'] == 1 else 9.0
            for a in ('window', 'heat', 'cool'):
                c['spectral']['I_all']['aggs'][a]['log_ratio'] = _m.log(r)
                for R in (4, 8, 12, 16, 24, 32, 64):
                    c['spectral'][f'I_R{R}']['aggs'][a]['delta_frac_of_IL'] = r - 1; c['increments'][a][str(R)]['diff_frac_of_IL'] = (r - 1) if R == 4 else 0.0
        (d / 'why_spatial.json').write_text(json.dumps(res))
        k = next(x for x in fsp_post.stage_table(d)['rows'] if x['view'] == 'kern')['I']['window']
        self.assertAlmostEqual(k['I_all']['delta_frac_of_IL'], 4.0); self.assertAlmostEqual(k['beyond_64'], 0.0); self.assertAlmostEqual(k['share_within']['12'], 1.0)
        self.assertEqual(k['decomposition_seeds'], [1, 2]); self.assertEqual(k['decomposition_missing_seeds'], [])

    def test_audit_e7_m01_model_df(self):
        """Audit r2-B R2B-E7-m01 (fails on the r3 code, which passed the two-sample Welch df 78): after the reference
        cancels, a one-net family's side carries the model-only df G_model - 1 = 39."""
        import types
        units = [dict(G_model=40, G_ref=40, family='kernel-18', seed=1, spectral={q: {a: dict(log_ratio=0.1, lo=0.0, hi=0.2, label='excess', se=0.05, se_ref=0.03, df=78.0)
                                                                                     for a in ('window', 'heat', 'cool')} for q in [f'I_R{R}' for R in (4, 8, 12, 16, 24, 32, 64)] + ['I_all']},
                      heat_minus_cool={q: dict(log_ratio=0.0, lo=-0.1, hi=0.1, se_ref=0.01) for q in ('I_all', 'I_R8', 'I_R24')})]
        row = dict(I={a: {q: {} for q in [f'I_R{R}' for R in (4, 8, 12, 16, 24, 32, 64)] + ['I_all']} for a in ('window', 'heat', 'cool')}, phase={q: {} for q in ('I_all', 'I_R8', 'I_R24')})
        for a in row['I']:
            row['I'][a]['first_R'] = {}
        fsp_post.apply_groups(row, units, None, fsp_post._wsp())
        u = row['group_units']['window']['I_R8'][0]; self.assertEqual(u['df_model'], 39); self.assertEqual(u['df_welch'], 78.0)

    def test_table_arithmetic(self):
        """Synthetic wsp output: the emulator is consistent up to R = 16 and has a deficit beyond; 'kern' is wrong from
        the shortest distance; 'dilres' (3 seeds) has an excess at every R."""
        d = SCR / 'synth'; synth(d, dict(emu=[lambda R: 0.0 if R <= 16 else -0.1] * 3, kern=[lambda R: 0.5], dilres=[lambda R: 0.2, lambda R: 0.3, lambda R: 0.4]))
        t = fsp_post.stage_table(d); rows = {r['view']: r for r in t['rows']}; self.assertEqual(set(rows), {'emu', 'kern', 'dilres'})
        self.assertTrue(rows['emu']['is_reference'] and not rows['kern']['is_reference']); self.assertEqual(rows['kern']['family'], 'kernel-18')
        e, k, r3 = rows['emu']['I']['window'], rows['kern']['I']['window'], rows['dilres']
        self.assertEqual(k['first_R']['first_nonconsistent'], 4); self.assertEqual(k['I_R4']['label'], 'excess')
        self.assertEqual(e['first_R']['per_seed'], [24, 24, 24])
        self.assertEqual((e['first_R']['first_nonconsistent'], e['I_R16']['label'], e['I_R24']['label']), (24, 'consistent', 'deficit'))   # seed-pooled labels
        self.assertEqual((r3['I']['window']['I_R4']['label'], r3['I']['window']['first_R']['first_nonconsistent']), ('excess', 4))
        tot = k['I_all']['delta_frac_of_IL']; self.assertAlmostEqual(tot, np.expm1(0.5)); self.assertAlmostEqual(sum(k['increments'].values()) + k['beyond_64'], tot)
        self.assertAlmostEqual(k['share_within']['12'], 12 / 64); self.assertAlmostEqual(k['share_within']['24'], 24 / 64); self.assertEqual(k['largest_increment_shell'], '64')
        self.assertAlmostEqual(e['share_within']['12'], 0.); self.assertAlmostEqual(e['I_R24']['log_ratio'], -0.1)
        self.assertEqual((r3['seeds'], r3['n_stationary']), ([1, 2, 3], 2)); self.assertAlmostEqual(r3['I']['window']['I_R8']['log_ratio'], 0.3); self.assertAlmostEqual(r3['I']['window']['I_R8']['sd'], 0.1)
        v = rows['kern']['vs_reference']['window']; self.assertAlmostEqual(v['I_R8']['diff'], 0.5); self.assertAlmostEqual(v['I_R64']['diff'], 0.6); self.assertTrue(v['I_R8']['excludes_0'])
        self.assertAlmostEqual(rows['dilres']['vs_reference']['window']['I_R8']['se'], np.hypot(0.1 / np.sqrt(3), 0.004 / np.sqrt(3)))   # seed SD vs model half-split
        self.assertNotIn('vs_reference', rows['emu'])
        ph = rows['kern']['phase']['I_all']; self.assertAlmostEqual(ph['heat_minus_cool'], 0.); self.assertEqual(ph['peak_bin'], 4); self.assertAlmostEqual(ph['peak_phase'], 0.225)
        self.assertAlmostEqual(rows['kern']['local']['window']['nn_disagree_norm']['log_ratio'], -0.2); self.assertEqual(rows['kern']['local']['window']['nn_disagree_norm']['label'], 'deficit')
        md = (d / 'fsp_compare.md').read_text(); self.assertIn('AR4-RF5 (reference)', md); self.assertIn('kernel-18', md)
        fsp_post.stage_plot(d); self.assertGreater((d / 'fig_e7.pdf').stat().st_size, 1000)


# ------------------------------------------------------------------------------------------------ Audit final audit 12-05: card pinning
def _render_worker(launcher, root, busy_rc=0):
    """The worker.sh that LAUNCHER writes (its heredoc, expanded by bash with stand-in paths), plus a fake nvidia-smi
    and a fake python that log their calls. Fake nvidia-smi = nodeA with the dead GPU 3: `-i 3` and `-i <UUID>` fail
    with rc 255 (as on nodeA); `-i N --query-gpu=uuid` prints GPU-fake-N; no compute processes. busy_rc != 0 (Audit
    re-audit 12-05 R04): the busy query `--query-compute-apps` prints nothing and exits busy_rc (and writes OUT/STOP so the
    loop ends). The fake python also logs H2H_DEVICE; the returned env carries an inherited H2H_DEVICE=cpu (R02)."""
    root = Path(root); (root / 'bin').mkdir(parents=True, exist_ok=True); (root / 'OUT' / 'logs').mkdir(parents=True, exist_ok=True)
    txt = Path(launcher).read_text().splitlines(); a = next(i for i, l in enumerate(txt) if l.startswith('cat > "$OUT/logs/worker.sh" <<WRK'))
    b = next(i for i in range(a + 1, len(txt)) if txt[i] == 'WRK'); heredoc = '\n'.join(txt[a:b + 1])
    nv = root / 'bin' / 'nvidia-smi'
    nv.write_text(f"""#!/usr/bin/env bash
echo "$*" >> {root}/nvsmi.log
case " $* " in *" -i GPU-"*) echo "No devices were found" >&2; exit 255;; esac
case " $* " in *" -i 3 "*) echo "Unable to determine the device handle for GPU0000:1E:00.0: Unknown Error" >&2; touch {root}/OUT/STOP; exit 255;; esac
BUSY_RC={busy_rc}; case " $* " in *"--query-compute-apps"*) [ "$BUSY_RC" -ne 0 ] && {{ touch {root}/OUT/STOP; exit "$BUSY_RC"; }};; esac
case " $* " in *"--query-gpu=uuid"*) i=$(echo "$*" | sed -E 's/.*-i ([0-9]+).*/\\1/'); echo "GPU-fake-$i"; exit 0;; esac
exit 0
""")
    py = root / 'bin' / 'fakepy'; py.write_text(f'#!/usr/bin/env bash\necho "CVD=$CUDA_VISIBLE_DEVICES ARGS=$* DEV=${{H2H_DEVICE-unset}}" >> {root}/py.log\nexit 0\n')
    nv.chmod(0o755); py.chmod(0o755)
    head = f'set -e; HERE={root}; PY={py}; SGR={root}/sgr.py; CFG={root}/cfg.json; OUT={root}/OUT; WAIT_S=0\n'
    subprocess.run(['bash', '-c', head + heredoc], check=True)
    return root / 'OUT' / 'logs' / 'worker.sh', dict(os.environ, PATH=f"{root / 'bin'}:{os.environ['PATH']}", H2H_DEVICE='cpu')


def check_launcher_card_pinning(tc, launcher, worker_args, root):
    """Worker of nvidia-smi index 4 runs with CUDA_VISIBLE_DEVICES = that card's UUID (not an index, so the shifted CUDA
    enumeration on nodeA cannot move it to another card); the busy check queries nvidia-smi by INDEX; nvidia-smi is
    never called with -i <UUID>; the dead card (index 3, no UUID) never starts a worker."""
    w, env = _render_worker(launcher, Path(root) / 'g4'); subprocess.run(['bash', str(w), '4'], env=env, check=True, timeout=60)
    r = Path(root) / 'g4'; py = (r / 'py.log').read_text().splitlines(); nv = (r / 'nvsmi.log').read_text().splitlines()
    tc.assertIn(f'CVD=GPU-fake-4 ARGS=-B {worker_args}', [l.split(' --cfg')[0] for l in py])
    tc.assertTrue(any(l.startswith('-i 4 --query-compute-apps') for l in nv), nv); tc.assertFalse(any('-i GPU-' in l for l in nv), nv)
    tc.assertTrue(any('quarantine' in l and '--gpu 4 --uuid GPU-fake-4' in l for l in py), py)
    # R02 (Audit re-audit 12-05): the GPU worker gets H2H_DEVICE=cuda although the caller exported H2H_DEVICE=cpu;
    # the CPU-side quarantine check is not forced onto CUDA
    tc.assertTrue(all(l.endswith(' DEV=cuda') for l in py if f'ARGS=-B {worker_args}' in l) and any(f'ARGS=-B {worker_args}' in l for l in py), py)
    tc.assertTrue(all(l.endswith(' DEV=cpu') for l in py if 'quarantine' in l), py)
    w, env = _render_worker(launcher, Path(root) / 'g3'); subprocess.run(['bash', str(w), '3'], env=env, check=True, timeout=60)
    r = Path(root) / 'g3'; py = (r / 'py.log').read_text() if (r / 'py.log').exists() else ''
    tc.assertNotIn('worker', py); tc.assertIn('GPU 3: no UUID', (r / 'OUT' / 'logs' / 'worker_' f'{os.uname().nodename}_g3.log').read_text())


def sel_nets_sha(fam):
    return json.loads((NEXT / 'local_kernel' / 'OUT' / 'SELECTION.json').read_text())['nets'][fam]['sha256']


def check_launcher_busy_query_failure(tc, launcher, worker_args, root):
    """Audit re-audit 12-05 R04 counterexample: the busy query `nvidia-smi -i 4 --query-compute-apps` exits 255 with EMPTY
    stdout. Before the fix `if nvidia-smi ... | grep -q .` read that as an idle card and started the worker; now the
    failed query counts as busy: no worker starts, the log says so."""
    w, env = _render_worker(launcher, Path(root) / 'g4rc', busy_rc=255); subprocess.run(['bash', str(w), '4'], env=env, check=True, timeout=60)
    r = Path(root) / 'g4rc'; py = (r / 'py.log').read_text() if (r / 'py.log').exists() else ''
    tc.assertNotIn(worker_args, py)
    tc.assertTrue(any(l.startswith('-i 4 --query-compute-apps') for l in (r / 'nvsmi.log').read_text().splitlines()))
    tc.assertIn('GPU 4 busy query failed (rc 255)', (r / 'OUT' / 'logs' / f'worker_{os.uname().nodename}_g4.log').read_text())


FORCED_CUDA = r'''
import json, sys, tempfile
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
import fsp_dxi as A
dxi = A.dxi
assert dxi.DEV == 'cuda', dxi.DEV
o = Path(tempfile.mkdtemp(dir=sys.argv[2])); claims = []
js = [dict(id='j1', stage='emu', blocks=1, chains=1, L=8, family='emu', file='pred/j1.npz')]
kw = dict(dropped=lambda *a: [], jobs=lambda *a: js, is_done=lambda o, j: False, exhausted=lambda *a: False, failed_cards=lambda *a: set(),
          fatal=lambda *a: False, claim=lambda *a: claims.append(a[1]['id']) or None)
with patch.multiple(dxi, **kw):
    rc = dxi.worker(dict(jobs=dict(stale_s=1, heartbeat_s=60, poll_s=0, min_free_gb=0)), o, ['emu'], wait=False)
print(json.dumps(dict(rc=rc, claims=claims)))
'''


def check_forced_cuda_without_card(tc, root):
    """Audit re-audit 12-05 R02: with H2H_DEVICE=cuda (as the launcher now sets it) and NO usable CUDA device the worker
    does not fall back to the CPU: the frozen dxi.gpu_preflight raises CardUnusable before any claim -> rc 3 (the
    launcher's 'card unusable: wait' path), no job claimed."""
    Path(root).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, '-B', '-c', FORCED_CUDA, str(HERE), str(root)], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cuda'), cwd=str(HERE))
    tc.assertEqual(r.returncode, 0, r.stderr[-2000:]); res = json.loads(r.stdout.strip().splitlines()[-1])
    tc.assertEqual(res, dict(rc=3, claims=[]), r.stdout + r.stderr[-500:]); tc.assertIn('CUDA preflight failed', r.stdout + r.stderr)


# ------------------------------------------------------------------------------------------------ nodeC production device (user decision 2026-12-05)
def check_launcher_host_guard(tc, launcher, root):
    """Host / card / mirror guard of the launcher (production device = nodeC GPUs 4-7, repository mirror /home/user/mirror).
    The launcher text is copied into a stand-in repository root/p3/studies/<study>/ with a fake python (the freeze check
    and plan answer 0), a dummy FREEZE_MANIFEST.json, and fake hostname / tmux first in PATH. Refused (exit 1, the reason in
    stdout): nodeA and nodeB; nodeC with a GPU outside 4-7 (3, 0); nodeC + GPUs 4-7 from a copy that is not
    /home/user/mirror (the repository root is derived from the script's own location; no NAS path in the launcher). The
    freeze check still runs first; nothing is started (no tmux call, no plan, no OUT)."""
    launcher = Path(launcher); root = Path(root)
    d = root / 'p3' / 'studies' / launcher.parent.name; d.mkdir(parents=True, exist_ok=True); b = root / 'bin'; b.mkdir(exist_ok=True)
    txt = launcher.read_text(); tc.assertNotIn('/nas', txt); tc.assertIn('SGR=$P3/studies/spatial_groups/sgr.py', txt)
    txt = re.sub(r'^PY=.*$', f'PY={b}/fakepy', txt, count=1, flags=re.M)
    (d / launcher.name).write_text(txt); (d / 'FREEZE_MANIFEST.json').write_text('{}')
    (b / 'fakepy').write_text(f'#!/usr/bin/env bash\necho "py $*" >> {root}/calls.log\nexit 0\n')
    (b / 'hostname').write_text('#!/usr/bin/env bash\necho "$FAKE_HOST"\n')
    (b / 'tmux').write_text(f'#!/usr/bin/env bash\necho "tmux $*" >> {root}/calls.log\nexit 1\n')
    for f in ('fakepy', 'hostname', 'tmux'):
        (b / f).chmod(0o755)
    cases = (('nodeA', '4 5 6 7', 'refusing: run on nodeC'), ('nodeB', '0 1', 'refusing: run on nodeC'),
             ('nodeC', '3 4', 'GPUs 4-7 only (got 3)'), ('nodeC', '4 0', 'GPUs 4-7 only (got 0)'),
             ('nodeC', '4 5 6 7', f'mirror /home/user/mirror (this copy: {(root / "p3").resolve()})'))
    for host, gpus, msg in cases:
        r = subprocess.run(['bash', str(d / launcher.name), gpus], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", FAKE_HOST=host))
        tc.assertEqual(r.returncode, 1, (host, gpus, r.stdout, r.stderr)); tc.assertIn(msg, r.stdout, (host, gpus, r.stdout))
    calls = (root / 'calls.log').read_text()
    tc.assertEqual(calls.count('freeze_check'), len(cases)); tc.assertNotIn('tmux', calls); tc.assertNotIn(' plan ', calls); tc.assertFalse((d / 'OUT').exists())


class CardPinning(unittest.TestCase):
    @unittest.skipUnless((HERE / 'run_fsp.sh').exists(), 'cluster operations code not released')
    def test_launcher_pins_by_uuid(self):
        check_launcher_card_pinning(self, HERE / LAUNCHER, WORKER_ARGS, SCR / 'cardpin')

    @unittest.skipUnless((HERE / 'run_fsp.sh').exists(), 'cluster operations code not released')
    def test_busy_query_failure_is_not_idle(self):   # Audit re-audit 12-05 R04
        check_launcher_busy_query_failure(self, HERE / LAUNCHER, WORKER_ARGS, SCR / 'cardpin_busyrc')

    def test_forced_cuda_without_card_is_card_unusable(self):   # Audit re-audit 12-05 R02
        check_forced_cuda_without_card(self, SCR / 'forced_cuda')

    @unittest.skipUnless((HERE / 'run_fsp.sh').exists(), 'cluster operations code not released')
    def test_launcher_nodeC_guard(self):   # user decision 2026-12-05: production on nodeC GPUs 4-7, mirror /home/user/mirror
        check_launcher_host_guard(self, HERE / LAUNCHER, SCR / 'hostguard')


LAUNCHER, WORKER_ARGS = 'run_fsp.sh', 'fsp_dxi.py worker'

if __name__ == '__main__':
    print('device', fsp_dxi.DEV, 'scratch', SCR, flush=True)
    unittest.main(verbosity=2)
