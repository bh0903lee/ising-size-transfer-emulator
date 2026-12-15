"""CPU tests of rf_match_j2 (receptive radius on the J2 = 0.5 data sets). Run:
    CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu OMP_NUM_THREADS=4 python -B tests/test_rf.py 2>&1 | tee tests_rf_cpu.log
    optional RF_TEST_GPU=SMI:UUID (an idle row of cards_nas.json): the GPU jobs of our e2e stages run on that pinned card

A  TestRealConfigs   the 18 configs equal make_cfgs.py's output; widths / parameter counts; every config points to the
                     data set's contract run and protocol run (J2 = 0.5, the run's own windows), the radius-7 reference
                     and the same settings as G1; check_rf refuses changed configs; plans (jobs, entry rf_mlb.py, deps)
B  TestFemu          the 'femu' family = the N13 emulator: same initial weights and outputs as drive_structure's factory
                     (FieldEmu(fmodel.FEmu(...))) for both widths; radius; refusals (noise, hist, fwd_chunk)
C  TestUnitNames     the unit names of this study occur nowhere under studies/**/pred (RNG labels = unit names)
D  TestGuard         production stages: G1's truthguard and guard_extra refuse the reference, the external results and
                     predictions, the radius-7 outputs and this study's own result files; contract / run configs / locks
                     / truth manifest are allowed (real config, files opened in a guarded child process); P = 400 config
                     vs the P = 200 results; cfg_a0: other data sets' runs and G1 OUT* at any depth refused, own data allowed
E  TestPinnedWorker  allow-list (host, smi, UUID) of cards_nas.json, UUID check, jobs see only the UUID, nodeB GPU 5
                     excluded; cards_nas.json = the 14 NAS cards; OOM handling (no strike, no 'larger card', OOM_MAX);
                     rf_mem_probe.py CPU plumbing
L  TestLauncher      launch_cards.sh with fake ssh / tmux: all 14 windows (7 remote, ssh -n), the task list reaches
                     every window; run_rf.sh refuses without a freeze; P = 400 fenced (seed, MODE=stage2: rc 9);
                     per-task retry counters of the card loop and MODE=final exit 2 (fake interpreter)
S  TestE2ESmoke      J2 SMOKE runs (protocol_j2/smoke; read-only): a radius-7 stand-in reference made by G1's own driver
                     (bq.py -> j2_mlb.py -> frozen mlb), then OUR stage 1 (rq.py -> rf_mlb.py -> j2_mlb -> mlb, femu
                     family): select -> build -> i9roll -> lock -> score; rf_post.py (contrasts vs the emulator and the
                     reference, E_m2_phase, binding gates, atomic and never overwritten, idempotent re-run); stage 2:
                     rq.py seed (smoke config; copies the locked nets, re-verifies; truthguard + guard_extra) -> roll ->
                     lock -> score -> rf_post (stage-2 protocol only); pilot-window equality check
M  TestSummary       rf_summary.py on synthetic outputs with the REAL names: fixed 9-row blocks, 'not run' blocks,
                     verified training failure, missing files, invalid rf_post (score, code gate, external lock), missing
                     unit record, NLL only from locked records of ok rows (paired reference means), complete / PARTIAL
F  TestFreeze        rf_freeze.check() reports a missing manifest and a changed file; the worker / seed gate warns
                     (public release: code / config hashes not enforced); the P = 400 fence still refuses
P  TestPointEstimate (r4) rf_post.contrasts point values on >= 1000 float32 chains are bit-identical to the score's
                     cycles_report convention and G1 phase_metrics (unindexed chain means); bootstrap replicates unchanged
R  TestAmend         (r4) rf_freeze.py --amend: only the four allowed files may change; refusals otherwise (pure function)
Everything the tests write goes to SCRATCH_tests/ in this folder (wiped per class). External folders are only read.
"""
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent; S = HERE.parent; S_REL = 'studies/rf_match_j2/'; NEXT = S.parent; REPO = NEXT.parent; G1 = NEXT / 'backbone_j2_potts'
sys.path.insert(0, str(S)); sys.path.insert(1, str(G1))
import rflib  # noqa: E402
import bjplib  # noqa: E402
from bjplib import jq  # noqa: E402

PY = sys.executable
SCR = S / 'SCRATCH_tests'
ENV = dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'), BJP_ALLOW_CPU='1')
# RF_TEST_GPU=SMI:UUID (a row of cards_nas.json, idle): the GPU jobs of OUR e2e stages run on that one pinned card (PinnedWorker,
# busy check on; card logs in the scratch folder); the stand-in reference and every other test stay on the CPU.
GPU = tuple(os.environ['RF_TEST_GPU'].split(':', 1)) if os.environ.get('RF_TEST_GPU') else None
J2_C = NEXT / 'protocol_j2' / 'smoke' / 'C'
J2_I9 = NEXT / 'protocol_j2' / 'smoke' / 'smoke_I9_1792365350'
TINY_FEMU = dict(family='femu', rf=9, ar=4, hist=1, hidden=4, rf_mode='depth')
TINY_MPNN = dict(family='mpnn', width=6, steps=2)
CONTRACTS = [NEXT / 'protocol_j2' / 'C_OUT' / f's{k}' / 'contract' / 'contract.json' for k in (0, 1, 2)]
NO_CONTRACT = 'contract data of the J2 = 0.5 data sets (protocol_j2/C_OUT/s*/contract) not released'
NO_SMOKE = 'J2 smoke runs (protocol_j2/smoke) not released'
NO_LAUNCH = 'launch script not released'
NO_CARDS = 'cluster operations code not released (cards_nas.json)'


def run(args, **kw):
    return subprocess.run([PY, '-B'] + [str(a) for a in args], capture_output=True, text=True, env=kw.pop('env', ENV), **kw)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree(d):
    d = Path(d); return {str(p.relative_to(d)): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(d.rglob('*')) if p.is_file()}


def cfg(t):
    return json.loads((S / f'cfg_{t}.json').read_text())


def mk():
    import rf_mlb
    return rf_mlb.cfgs_module()


class TestRealConfigs(unittest.TestCase):
    def test_1_generated_and_widths(s):
        r = run([S / 'make_cfgs.py']); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        s.assertNotIn('wrote', r.stdout); s.assertEqual(r.stdout.count('unchanged'), 18)
        w = json.loads(r.stdout.strip().splitlines()[-1])
        s.assertEqual(w, dict(rf9p=40, rf9p_params=48085, rf9_params=119941, mp2=58, mp2_params=49189, mp7_params=47653))
        M = mk(); fm = M._fmodel()
        s.assertLess(fm.FEmu(hist=1, rf=9, ar=4, hidden=39).n_params(), M.C4R5_PARAMS)               # smallest width at or above the target
        s.assertLess(M._mpnn_params(57, 2), M.MPNN7_PARAMS)

    def test_2_runs_and_settings(s):
        import rf_mlb
        M = mk()
        for a in ('a', 'ap', 'b'):
            for k in (0, 1, 2):
                for st in ('', '_p400'):
                    c = cfg(f'{a}{k}{st}'); g = json.loads((G1 / f'cfg_j2_s{k}.json').read_text())
                    s.assertEqual(rf_mlb.check_rf(c), (a, k, 'p200' if not st else 'p400'))
                    s.assertEqual(c['i5_runs'], {str(k): f'../protocol_j2/C_OUT/s{k}'}); s.assertEqual(c['i9_run'], f'../protocol_j2/I9_OUT_s{k}')
                    for key in ('i5_runs', 'i9_run', 'ref_method', 'model_seeds', 'nboot', 'nboot_i9'):
                        s.assertEqual(c[key], g[key], key)
                    s.assertEqual(c['exec']['ckpt_interval_s'], g['exec']['ckpt_interval_s']); s.assertEqual(c['exec']['device'], 'cuda')
                    s.assertEqual(c['i9_protocols'], ['hystslow'] if st else ['hyst'])
                    s.assertNotIn('selection_override', c); s.assertNotIn('i9_eval_override', c); s.assertNotIn('smoke', c['g1']); s.assertNotIn('smoke', c['rf'])
                    alias = M.ALIAS[a].format(k=k); s.assertEqual(list(c['families']), [alias]); s.assertEqual(c['families'][alias], M.ARCH[a])
                    s.assertEqual(c['noise_grid'], [0.0, 0.02] if a == 'b' else [0.0]); s.assertEqual(c['ledger'], '../rf_match_j2/LOCK_LEDGER_GLOBAL.txt')
                    s.assertEqual(c['rf']['ref_mpnn7'], dict(base=f'../backbone_j2_potts/OUT_j2_s{k}/i9', alias=f'j{k}mpnn', note=c['rf']['ref_mpnn7']['note']))
            if CONTRACTS[k].exists():                                                     # contract data not released: check skipped
                con = json.loads(CONTRACTS[k].read_text())
                s.assertEqual(float(con['cfg']['J2']), 0.5)
        for k in (0, 1, 2):   # the protocol run's settings (read by mlb, not copied): L = 128, 1980 chains, windows
            e = json.loads((NEXT / 'protocol_j2' / f'I9_OUT_s{k}' / 'cfg_effective.json').read_text())
            s.assertEqual(e['eval']['sizes'], [128]); s.assertEqual(e['eval']['chains'], 1980)
            P = {p['name']: p for p in e['protocols']}
            s.assertEqual((P['hyst']['n_periods'], P['hyst']['window_start']), (24, 8)); s.assertEqual((P['hystslow']['n_periods'], P['hystslow']['window_start']), (16, 5))
            ce = [NEXT / 'protocol_j2' / 'C_OUT' / f's{kk}' / 'cfg_effective.json' for kk in (0, 1, 2)]
            if all(x.exists() for x in ce):
                sel = [json.loads(x.read_text())['methods']['emu_s1']['selection'] for x in ce]
                s.assertEqual(sel[0], sel[k])
        s.assertEqual(M.ARCH['a'], dict(family='femu', rf=9, ar=4, hist=1, hidden=64, rf_mode='depth'))
        s.assertEqual(M.ARCH['b'], dict(family='mpnn', width=58, steps=2, compile=True))

    def test_3_refusals(s):
        import rf_mlb
        base = cfg('a1')
        muts = [lambda c: c.update(noise_grid=[0.0, 0.02]), lambda c: c.update(model_seeds=[1, 2]), lambda c: c.update(i9_protocols=['hyst', 'hystslow']),
                lambda c: c.update(i9_run='../protocol_j2/I9_OUT_s2'), lambda c: c.update(i5_runs={'1': '../protocol_j2/C_OUT/s0'}),
                lambda c: c.update(ref_method='emu_s2'), lambda c: c['families']['r1rf9'].update(hidden=32), lambda c: c['exec'].update(device='cpu'),
                lambda c: c['exec'].update(fwd_chunk={'r1rf9': 200}), lambda c: c.update(selection_override={'lr': [0.002]}),
                lambda c: c['rf']['ref_mpnn7'].update(base='../backbone_j2_potts/OUT_j2_s0/i9'), lambda c: c['rf'].update(stage1_out='OUT_a1'),
                lambda c: c['rf'].update(arm='b'), lambda c: c['g1'].update(expect_J2=0.0), lambda c: c['rf'].update(smoke=True)]
        for i, f in enumerate(muts):
            c = json.loads(json.dumps(base)); f(c)
            with s.assertRaises(ValueError, msg=f'mutation {i}'):
                rf_mlb.check_rf(c)
        r = run([S / 'rf_mlb.py', 'select', '--cfg', S / 'cfg_a0_p400.json', '--out', SCR / 'refuse', '--k', '0', '--method', 'r0rf9_s1', '--cand', '0.002,2000,0'])
        s.assertNotEqual(r.returncode, 0); s.assertIn('stage p400 trains nothing', r.stderr)

    @unittest.skipUnless(all(c.exists() for c in CONTRACTS), NO_CONTRACT)
    def test_4_plans(s):
        import rq
        for t, n in (('a0', 6 * 3 + 3 + 3 + 2), ('ap2', 26), ('b1', 12 * 3 + 3 + 3 + 2), ('a0_p400', 3 + 2), ('b2_p400', 5)):
            J, lim = rq.plan(S / f'cfg_{t}.json', SCR / 'plan' / t)
            s.assertEqual(len(J), n, t); s.assertEqual(lim, cfg(t)['g1']['max_gpu_h'])
            for j in J:
                s.assertEqual(j['argv'][2], 'studies/rf_match_j2/rf_mlb.py'); s.assertEqual(j['check'][-1], '--check')
            if t.endswith('_p400'):
                s.assertEqual({j['kind'] for j in J}, {'roll', 'lock', 'score'}); s.assertTrue(all(not j['deps'] for j in J if j['kind'] == 'roll'))
                s.assertTrue(all('hystslow' in j['argv'] for j in J if j['kind'] == 'roll'))
        s.assertFalse((SCR / 'plan').exists())   # nothing written without --write


class TestFemu(unittest.TestCase):
    def test_equal_to_n13_factory(s):
        import torch
        rflib.register()
        from mlblib.models import build
        from h2hlib.kernels import FieldEmu
        from rflib.femu import fmodel
        for hid in (64, 40):
            torch.manual_seed(7); a = build(dict(family='femu', rf=9, ar=4, hist=1, hidden=hid, rf_mode='depth', noise=0.0))
            torch.manual_seed(7); b = FieldEmu(fmodel.FEmu(hist=1, rf=9, ar=4, hidden=hid))        # drive_structure.dstr.factory_of
            dev = next(a.parameters()).device; b = b.to(dev)        # build() places the model on DEV (CUDA if available)
            sa, sb = a.state_dict(), b.state_dict(); s.assertEqual(sorted(sa), sorted(sb))
            s.assertTrue(all(torch.equal(sa[k], sb[k]) for k in sa))
            s.assertEqual(a.n_params, {64: 119941, 40: 48085}[hid]); s.assertEqual(a.radius, 4)
            g = torch.Generator().manual_seed(3); l = 12; B = 2
            ys = torch.randint(-1, 2, (B, 1, l, l), generator=g).float(); T = torch.full((B,), 2.3)
            vis = torch.randint(-1, 2, (B, l, l), generator=g).float(); known = torch.randint(0, 2, (B, l, l), generator=g).float(); stg = torch.zeros(4, 1, 1); stg[1] = 1
            ys, T, vis, known, stg = (t.to(dev) for t in (ys, T, vis, known, stg))
            a.eval(); b.eval()
            with torch.no_grad():
                s.assertTrue(torch.equal(a(ys, T, vis, known, stg), b(ys, T, vis, known, stg)))
        for bad in (dict(noise=0.02), dict(hist=2)):
            with s.assertRaises(ValueError):
                build(dict(dict(family='femu', rf=9), **bad))
        k = build(dict(family='femu', rf=9, noise=0.0)); k.fwd_chunk = 100
        with s.assertRaises(RuntimeError):
            k(None, None)


class TestUnitNames(unittest.TestCase):
    def test_unique(s):
        M = mk(); names = [M.ALIAS[a].format(k=k) for a in ('a', 'ap', 'b') for k in (0, 1, 2)]
        s.assertEqual(len(set(names)), 9)
        pats = sum([['-name', f'{n}_*', '-o'] for n in names], [])[:-1]
        r = subprocess.run(['find', str(NEXT), '-path', str(S), '-prune', '-o', '-path', '*/pred/*', '(', *pats, ')', '-print', '-quit'],
                           capture_output=True, text=True)                                            # this study's own folder (test outputs) excluded
        s.assertEqual(r.stdout.strip(), '', 'a unit name of this study already occurs under a pred/ folder')
        n = subprocess.run(f"find {NEXT} -path '*/pred/*' -type f | head -2000 | wc -l", shell=True, capture_output=True, text=True).stdout.strip()
        s.assertGreater(int(n), 100)    # the search did look at prediction folders (public release: fewer prediction files)


GUARD_CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import rf_mlb
from pathlib import Path
cfg = json.loads(Path(sys.argv[2]).read_text()); rf_mlb.check_rf(cfg); rf_mlb.install_guards(cfg, Path(sys.argv[3]), 'test')
res = {}
for p in sys.argv[4:]:
    try:
        open(p, 'rb').close(); res[p] = 'opened'
    except PermissionError:
        res[p] = 'refused'
    except FileNotFoundError:
        res[p] = 'allowed-missing'
    except IsADirectoryError:
        res[p] = 'opened'
print(json.dumps(res))
'''


class TestGuard(unittest.TestCase):
    def test_refusals(s):
        out = SCR / 'guard'; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
        k = 1; I9 = NEXT / 'protocol_j2' / f'I9_OUT_s{k}'; C = NEXT / 'protocol_j2' / 'C_OUT' / f's{k}'; R = G1 / f'OUT_j2_s{k}'
        had = {x: (S / x).exists() for x in ('OUT_a1', 'OUT_a0')}                          # released result folders may exist already
        refuse = [I9 / 'truth' / 'truth_hyst_L128.npz', I9 / 'score.json', next((I9 / 'pred').iterdir()), C / 'pred' / 'net_emu_s1.pt',
                  C / 'pred' / 'emu_s1_selection.json', R / 'i9' / 'score_i9.json', R / 'i9' / 'LOCK.json', next((R / 'i9' / 'pred').iterdir()),
                  R / f's{k}' / 'pred' / f'j{k}mpnn_s1_selection.json', G1 / 'SUMMARY.md', S / 'OUT_a1' / 'i9' / 'score_i9.json',
                  S / 'OUT_a1' / 'i9' / 'rf_post.json', S / 'SUMMARY.json', NEXT / 'protocol_j2' / 'I9_OUT_s0' / 'truth' / 'truth_hyst_L128.npz']
        allow = [C / 'contract' / 'contract.json', C / 'cfg_effective.json', I9 / 'cfg_effective.json', I9 / 'LOCK.json', I9 / 'truth' / 'TRUTH_MANIFEST.json',
                 S / 'cfg_a1.json', S / 'OUT_a1' / 'i9' / 'LOCK.json', S / 'OUT_a1' / 'i9' / 'pred' / 'r1rf9_s1_hyst_L128.npz']
        r = run(['-c', GUARD_CHILD, S, S / 'cfg_a1.json', out] + refuse + allow); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        res = json.loads(r.stdout.strip().splitlines()[-1])
        for p in refuse:
            s.assertEqual(res[str(p)], 'refused', p)
        for p in allow:
            s.assertIn(res[str(p)], ('opened', 'allowed-missing'), p)
        s.assertEqual((S / 'OUT_a1').exists(), had['OUT_a1'])
        # audit m3: a P = 400 production stage cannot read the P = 200 results of the same arm / data set
        p200 = [S / 'OUT_a1' / 'i9' / 'score_i9.json', S / 'OUT_a1' / 'i9' / 'rf_post.json', S / 'OUT_a1' / 'i9' / 'phase_metrics.json',
                S / 'OUT_a1' / 'subsets' / 'r1rf9' / 'i9' / 'score_i9.json', R / 'i9' / 'score_i9.json']
        ok = [S / 'OUT_a1' / 'i9' / 'LOCK.json', S / 'OUT_a1' / 's1' / 'pred' / 'net_r1rf9_s1.pt']
        r = run(['-c', GUARD_CHILD, S, S / 'cfg_a1_p400.json', out] + p200 + ok); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        res = json.loads(r.stdout.strip().splitlines()[-1])
        for p in p200:
            s.assertEqual(res[str(p)], 'refused', p)
        for p in ok:
            s.assertIn(res[str(p)], ('opened', 'allowed-missing'), p)
        # Audit C4: other data sets' J2 runs and every G1 OUT* folder (any depth) are closed; own data controls stay open
        P = NEXT / 'protocol_j2'
        refuse = [P / 'I9_OUT_s1' / 'score.json', P / 'I9_OUT_s2' / 'score.md', P / 'C_OUT' / 's2' / 'pred' / 'emu_s1_selection.json',
                  P / 'C_OUT' / 's1' / 'pred' / 'net_emu_s1.pt', G1 / 'SCRATCH_cudacheck' / 'OUT_j2' / 'i9' / 'score_i9.json', G1 / 'SUMMARY.json']
        own = [P / 'C_OUT' / 's0' / 'contract' / 'contract.json', P / 'I9_OUT_s0' / 'cfg_effective.json', P / 'I9_OUT_s0' / 'LOCK.json',
               S / 'OUT_a0' / 's0' / 'pred' / 'net_r0rf9_s1.pt', S / 'OUT_a0' / 's0' / 'pred' / 'r0rf9_s1_selection.json', G1 / 'phase_metrics.py', G1 / 'j2_mlb.py']
        for p in refuse:
            s.assertTrue(p.exists() or p.name == 'score_i9.json' or not CONTRACTS[1].exists(), p)   # some inputs not released
        r = run(['-c', GUARD_CHILD, S, S / 'cfg_a0.json', out] + refuse + own); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        res = json.loads(r.stdout.strip().splitlines()[-1])
        for p in refuse:
            s.assertEqual(res[str(p)], 'refused', p)
        for p in own:
            s.assertIn(res[str(p)], ('opened', 'allowed-missing'), p)
        if own[0].exists():
            s.assertEqual(res[str(own[0])], 'opened')
        s.assertEqual((S / 'OUT_a0').exists(), had['OUT_a0'])


class TestPinnedWorker(unittest.TestCase):
    def test_pinning(s):
        import rq
        out = SCR / 'pinned'; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
        U = 'GPU-00000000-test-uuid'; mark = out / 'env.txt'
        code = f"import os; open(r'{mark}', 'w').write(os.environ.get('CUDA_VISIBLE_DEVICES', '') + '|' + os.environ.get('H2H_DEVICE', '-'))"
        job = dict(id='g', kind='roll', argv=[PY, '-c', code], check=[PY, '-c', f"import os, sys; sys.exit(0 if os.path.exists(r'{mark}') else 3)"],
                   deps=[], gpu=True, mem_GiB=1)
        jq.write_plan(out, [job])
        env = {k: v for k, v in ENV.items() if k != 'BJP_ALLOW_CPU'}; allow = {('testhost', 4, U), ('nodeB', 5, U)}
        with s.assertRaises(RuntimeError):
            rq.PinnedWorker(out, 4, U, uuid_of=lambda i: U, env=env, cards_dir=out / 'cards', allow=allow, host='otherhost')   # not a row
        with s.assertRaises(RuntimeError):
            rq.PinnedWorker(out, 4, U, uuid_of=lambda i: 'GPU-other', env=env, cards_dir=out / 'cards', allow=allow, host='testhost')
        w = rq.PinnedWorker(out, 4, U, uuid_of=lambda i: U, env=env, cards_dir=out / 'cards', allow=allow, host='testhost', poll_s=.05, idle_exit=True,
                            busy_check=False, log=lambda *a: None, card_override=dict(ip='10.9.9.9'))
        s.assertIn(U, w.card['key']); s.assertEqual(w.gpu, '4')
        s.assertEqual(w.loop(), 0); s.assertEqual(mark.read_text(), U + '|-')
        old = jq.HOST
        try:
            jq.HOST = 'nodeB'
            with s.assertRaises(RuntimeError):
                rq.PinnedWorker(out, 5, U, uuid_of=lambda i: U, env=env, cards_dir=out / 'cards', allow=allow)
        finally:
            jq.HOST = old
        s.assertEqual(rq.CARDS, S / 'cards')
        if not (S / 'cards_nas.json').exists():
            s.skipTest(NO_CARDS + '; the pinning checks above passed')
        cards = json.loads((S / 'cards_nas.json').read_text())['cards']
        s.assertEqual(len(cards), 14); s.assertNotIn(('nodeB', 5), {(c['host'], c['smi']) for c in cards}); s.assertNotIn(('nodeA', 3), {(c['host'], c['smi']) for c in cards})
        s.assertEqual(len({c['uuid'] for c in cards}), 14); s.assertEqual(rq.allowed_cards(), {(c['host'], c['smi'], c['uuid']) for c in cards})
        s.assertEqual(cards, json.loads((NEXT / 'backbone_nn_c12' / 'cards_nas.json').read_text())['cards'])   # the shared card plan

    def test_oom_transient(s):
        """audit m5: an OOM is no card strike (jq), the 'larger card' override is ignored (one card type), and after
        rq.OOM_MAX OOM attempts the job is recorded as failed instead of waiting for ever."""
        import rq
        out = SCR / 'oom'; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True); U = 'GPU-00000000-test-uuid'
        job = dict(id='roll_x', kind='roll', argv=[PY, '-c', 'pass'], check=[PY, '-c', 'import sys; sys.exit(3)'], deps=[], gpu=True, mem_GiB=18)
        jq.write_plan(out, [job])
        w = rq.PinnedWorker(out, 4, U, uuid_of=lambda i: U, env=dict(ENV), cards_dir=out / 'cards', allow={('h', 4, U)}, host='h', card_gib=47.5,
                            busy_check=False, log=lambda *a: None)
        jq._wjson(out / 'queue' / 'mem_override' / 'roll_x.json', dict(mem_GiB=48.0))
        s.assertEqual(w.mem_of(job), 48.0); s.assertTrue(w.fits(job))                       # jq would wait for a larger card; we do not
        att = [dict(card='c1', gpu='4', cause='oom')] * 2; jq._wjson(out / 'queue' / 'attempts' / 'roll_x.json', att)
        s.assertTrue(w.fits(job)); s.assertFalse((out / 'queue' / 'failed' / 'roll_x.json').exists())
        s.assertEqual(w.failed_cards('roll_x'), set()); s.assertNotIn('oom', jq.STRIKE_CAUSES)
        jq._wjson(out / 'queue' / 'attempts' / 'roll_x.json', att + [dict(card='c2', gpu='4', cause='oom')])
        s.assertFalse(w.fits(job)); s.assertIn('out-of-memory', json.loads((out / 'queue' / 'failed' / 'roll_x.json').read_text())['rule'])
        big = dict(job, id='roll_y', mem_GiB=47); s.assertFalse(w.fits(big))                 # planned memory still respected

    @unittest.skipUnless((S / 'rf_mem_probe.py').exists(), 'memory probe script not released')
    def test_mem_probe_cpu(s):
        r = run([S / 'rf_mem_probe.py', '--cpu', '--small', '--json', SCR / 'memprobe.json']); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        m = json.loads((SCR / 'memprobe.json').read_text()); s.assertEqual(set(m['cases']), {'a', 'b'}); s.assertEqual(m['card'], 'cpu')
        s.assertTrue(all('error' not in v[k] for v in m['cases'].values() for k in ('train', 'roll')))
        r = run([S / 'rf_mem_probe.py', '--smi', '4', '--uuid', 'GPU-not-a-row']); s.assertNotEqual(r.returncode, 0); s.assertIn('not a row', r.stderr + r.stdout)
        import rf_mem_probe
        s.assertEqual(rf_mem_probe.cases()['b'], dict(family='mpnn', width=58, steps=2, compile=True))


class TestLauncher(unittest.TestCase):
    @unittest.skipUnless((S / 'launch_cards.sh').exists() and (S / 'cards_nas.json').exists(), NO_LAUNCH)
    def test_launch_all_cards(s):
        d = SCR / 'launch'; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); log = d / 'calls.log'
        fs = d / 'fake_ssh'; ft = d / 'fake_tmux'
        fs.write_text(f'#!/bin/bash\n[ "$1" = -n ] && exec < /dev/null || echo "NO -n" >> {log}\necho "ssh $*" >> {log}\ncat > /dev/null\necho started\n')   # like ssh: reads stdin unless -n
        ft.write_text(f'#!/bin/bash\necho "tmux $*" >> {log}\n[ "$1" = has-session ] && exit 1\n[ "$1" = list-windows ] && exit 0\nexit 0\n')
        os.chmod(fs, 0o755); os.chmod(ft, 0o755)
        lst = d / 'cmds.txt'
        lst.write_text(''.join(f"{c['host']} {c['ssh'] or '-'} {c['smi']} {c['uuid']}\n" for c in json.loads((S / 'cards_nas.json').read_text())['cards']))
        r = subprocess.run(['bash', str(S / 'launch_cards.sh'), str(lst)], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120,
                           env=dict(ENV, RF_SSH=str(fs), RF_TMUX=str(ft), RF_STAGGER_S='0', TASKS='a0 b0', TAG='s1'))
        s.assertEqual(r.returncode, 0, r.stdout + r.stderr); s.assertIn('cards handled: 14 of 14', r.stdout)
        calls = log.read_text(); s.assertNotIn('NO -n', calls)
        lines = calls.splitlines()
        s.assertEqual(sum(x.startswith('ssh -n ') for x in lines), 7); s.assertEqual(sum(x.startswith('tmux new-window') for x in lines), 7)
        s.assertEqual(sum('new-window' in x for x in lines if x.startswith('ssh ')), 7)                   # every remote line starts its window
        s.assertEqual(calls.count("TASKS='a0 b0'"), 14)
        for i in (0, 1, 2, 3, 4, 6, 7):
            s.assertIn(f's1_nodeB_g{i}', calls)
        r = subprocess.run(['bash', str(S / 'run_rf.sh')], capture_output=True, text=True, env=dict(ENV, DRY='1'))
        s.assertNotEqual(r.returncode, 0); s.assertIn('refusing', r.stdout + r.stderr)
        r = subprocess.run(['bash', str(S / 'run_rf.sh'), 'card', '0', 'GPU-x'], capture_output=True, text=True, env=dict(ENV, TASKS='a0'))
        s.assertEqual(r.returncode, 8); s.assertIn('rf_freeze.py --check fails', r.stdout)

    def test_p400_fenced(s):
        """Audit C1: the P = 400 path is fenced in this GO (seed and MODE=stage2 refuse with the same words, rc 9)."""
        import rq
        d = SCR / 'fence'; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        c = d / 'cfg_a0_p400.json'; shutil.copy2(S / 'cfg_a0_p400.json', c)
        s.assertEqual(rq.seed(c, d / 'OUT'), 9); s.assertFalse((d / 'OUT').exists())
        if not (S / 'run_rf.sh').exists():
            s.skipTest(NO_LAUNCH + ' (run_rf.sh); rq.seed fence checked above')
        outs = sorted(S.glob('OUT_*'))
        r = subprocess.run(['bash', str(S / 'run_rf.sh')], capture_output=True, text=True, env=dict(ENV, MODE='stage2', DRY='1', TASKS='a0_p400'))
        s.assertEqual(r.returncode, 9); s.assertIn('P = 400 not frozen in this GO', r.stdout)
        s.assertEqual(sorted(S.glob('OUT_*')), outs)

    def _fake_py(s, d, body):
        f = d / 'fake_py'; f.write_text('#!/bin/bash\n' + body); os.chmod(f, 0o755); return f

    @unittest.skipUnless((S / 'run_rf.sh').exists(), NO_LAUNCH)
    def test_card_loop_per_task_counters(s):
        """Audit C6: T1 always rc 1 is given up after 3 tries; T2 (rc 5, 5, then 0) completes; the loop ends with 0."""
        d = SCR / 'cardloop'; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        for t in ('T1', 'T2'):
            (d / f'OUT_{t}' / 'queue').mkdir(parents=True); (d / f'OUT_{t}' / 'queue' / 'plan.json').write_text('{}')
        fp = s._fake_py(d, f'''echo "$*" >> {d}/calls.log
case "$*" in *rf_freeze.py*) exit 0;; esac
case "$*" in *"--task T1"*) exit 1;; esac
case "$*" in *"--task T2"*) n=$(grep -c "task T2" {d}/calls.log); [ $n -ge 3 ] && exit 0 || exit 5;; esac
exit 99
''')
        r = subprocess.run(['bash', str(S / 'run_rf.sh'), 'card', '0', 'GPU-x'], capture_output=True, text=True, timeout=120,
                           env=dict(ENV, TASKS='T1 T2', P3_PY=str(fp), RF_TEST_WORKDIR=str(d), RF_SLEEP_S='0'))
        s.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = (d / 'calls.log').read_text()
        s.assertEqual(calls.count('--task T1'), 3); s.assertEqual(calls.count('--task T2'), 3)
        s.assertIn('task T1 given up on this card', r.stdout); s.assertIn('task T2: every job done', r.stdout)

    @unittest.skipUnless((S / 'run_rf.sh').exists(), NO_LAUNCH)
    def test_final_mode_partial(s):
        """Audit C2: MODE=final exits 2 and names the failed task when one task fails; the summary is still written."""
        d = SCR / 'final'; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        for t in ('a0', 'a1'):
            (d / f'cfg_{t}.json').write_text('{}'); (d / f'OUT_{t}' / 'queue').mkdir(parents=True); (d / f'OUT_{t}' / 'queue' / 'plan.json').write_text('{}')
        fp = s._fake_py(d, f'''echo "$*" >> {d}/calls.log
case "$*" in *torch.__version__*) echo 2.9.0+cu128; exit 0;; *bjplib.site*) echo nas; exit 0;; *rf_freeze.py*) exit 0;; esac
case "$*" in *"rq.py worker --task a1"*) exit 1;; *rq.py*) exit 0;; *rf_post.py*) exit 0;; esac
case "$*" in *rf_summary.py*) echo '{{"complete": false}}' > SUMMARY.json; exit 0;; esac
case "$*" in *SUMMARY.json*) exec {PY} "$@";; esac
exit 0
''')
        r = subprocess.run(['bash', str(S / 'run_rf.sh')], capture_output=True, text=True, timeout=120,
                           env=dict(ENV, MODE='final', TASKS='a0 a1', P3_PY=str(fp), RF_TEST_WORKDIR=str(d)))
        s.assertEqual(r.returncode, 2, r.stdout + r.stderr); s.assertIn('NOT COMPLETE', r.stdout); s.assertIn('a1(lock/score)', r.stdout)
        s.assertIn('complete = False', r.stdout); s.assertIn('rf_summary.py --write', (d / 'calls.log').read_text())


class TestE2ESmoke(unittest.TestCase):
    """Plumbing on the J2 smoke runs (tiny models, CPU). The 'radius-7' reference is a tiny MPNN made by G1's own driver."""

    @classmethod
    def setUpClass(cls):
        if not (J2_C / 'contract' / 'contract.json').exists():
            raise unittest.SkipTest(NO_SMOKE)
        cls.root = SCR / 'e2e'; shutil.rmtree(cls.root, ignore_errors=True); cls.root.mkdir(parents=True)
        cls.before = {str(e): tree(e) for e in (J2_C, J2_I9)}
        common = dict(i5_runs={'0': str(J2_C)}, i9_run=str(J2_I9), i9_contract_seed=0, ref_method='emu_s1', contract_seeds=[0], model_seeds=[1],
                      nboot=20, nboot_i9=20, smoke_allow_external_integrity_failure=True, ledger=str(cls.root / 'LEDGER.txt'))
        # 1. reference (G1 driver, G1 entry)
        ref = dict(common, lock_note='TEST reference (plumbing only)', families={'tjref': TINY_MPNN}, noise_grid=[0.0], i9_protocols=['hyst', 'kz_lin_r400'],
                   exec=dict(fwd_chunk={'tjref': 0}, ckpt_interval_s=1e9, device='cpu'), g1=dict(smoke=True, expect_J2=0.5))
        cls.ref_cp = cls.root / 'cfg_ref.json'; cls.ref_cp.write_text(json.dumps(ref, indent=1)); cls.ref_out = cls.root / 'REF'
        a = ['--kind', 'j2', '--cfg', cls.ref_cp, '--out', cls.ref_out]; t0 = time.time()
        r = run([G1 / 'bq.py', 'plan'] + a + ['--write']); assert r.returncode == 0, r.stderr[-3000:]
        cls.r_ref = run([G1 / 'bq.py', 'worker'] + a + ['--gpu', 'cpu', '--idle-exit', '--poll', '0.2', '--max-attempts', '1'])
        # 2. our stage 1 (femu)
        rfb = dict(smoke=True, arm='a', contract=0, stage='p200', unit_alias='tjrf9', ref_emu=dict(units={'1': 'emu'}),
                   ref_mpnn7=dict(base=str(cls.ref_out / 'i9'), alias='tjref'), stage1_out=None)
        ours = dict(common, lock_note='TEST stage 1 (plumbing only)', families={'tjrf9': TINY_FEMU}, noise_grid=[0.0], i9_protocols=['hyst'],
                    exec=dict(fwd_chunk={'tjrf9': 0}, ckpt_interval_s=1e9, device='cuda' if GPU else 'cpu'), g1=dict(smoke=True, expect_J2=0.5), rf=rfb)
        wk = (['--smi', GPU[0], '--uuid', GPU[1], '--cards-dir', cls.root / 'cards'] if GPU else ['--gpu', 'cpu'])
        genv = {k: v for k, v in ENV.items() if k not in ('H2H_DEVICE', 'CUDA_VISIBLE_DEVICES', 'BJP_ALLOW_CPU')} if GPU else ENV
        cls.cp = cls.root / 'cfg.json'; cls.cp.write_text(json.dumps(ours, indent=1)); cls.out = cls.root / 'OUT'
        cls.env = dict(ENV, RF_TEST_UNFROZEN='1'); cls.wenv = dict(genv, RF_TEST_UNFROZEN='1'); a = ['--cfg', cls.cp, '--out', cls.out]
        r = run([S / 'rq.py', 'plan'] + a + ['--write']); assert r.returncode == 0, r.stderr[-3000:]
        cls.r = run([S / 'rq.py', 'worker'] + a + wk + ['--idle-exit', '--poll', '0.2', '--max-attempts', '1'], env=cls.wenv)
        cls.st = jq.status(cls.out); cls.st_ref = jq.status(cls.ref_out)
        # 3. our stage 2 (seeded from the locked stage 1; protocol kz_lin_r400 stands in for hystslow)
        s2 = dict(ours, lock_note='TEST stage 2 (plumbing only)', i9_protocols=['kz_lin_r400'], rf=dict(rfb, stage='p400', stage1_out=str(cls.out)))
        cls.cp2 = cls.root / 'cfg2.json'; cls.cp2.write_text(json.dumps(s2, indent=1)); cls.out2 = cls.root / 'OUT2'; a2 = ['--cfg', cls.cp2, '--out', cls.out2]
        cls.r_seed = run([S / 'rq.py', 'seed'] + a2, env=cls.env)
        r = run([S / 'rq.py', 'plan'] + a2 + ['--write']); assert r.returncode == 0, r.stderr[-3000:]
        cls.r2 = run([S / 'rq.py', 'worker'] + a2 + wk + ['--idle-exit', '--poll', '0.2', '--max-attempts', '1'], env=cls.wenv)
        cls.st2 = jq.status(cls.out2)
        print(f"  e2e ({'GPU ' + GPU[0] + ' ' + GPU[1] if GPU else 'CPU'}): ref rc {cls.r_ref.returncode} {cls.st_ref['counts']}; stage 1 rc {cls.r.returncode} {cls.st['counts']}; seed rc {cls.r_seed.returncode}; "
              f"stage 2 rc {cls.r2.returncode} {cls.st2['counts']}; {time.time() - t0:.0f} s")

    def _ok(s, r, st, out):
        s.assertEqual(r.returncode, 0, (st['failed'], r.stdout[-1500:], r.stderr[-1500:],
                                        [(out / 'queue' / 'logs' / f'{j}.log').read_text()[-2500:] for j in st['failed'][:2]]))
        s.assertEqual(st['counts']['done'], st['n_jobs'])

    def test_1_stage1(s):
        s._ok(s.r_ref, s.st_ref, s.ref_out); s._ok(s.r, s.st, s.out)
        s.assertEqual(s.st['n_jobs'], 1 + 1 + 1 + 2)
        for e in (J2_C, J2_I9):
            s.assertEqual(tree(e), s.before[str(e)], f'external folder {e} changed')
        runs = [json.loads(x) for x in (s.out / 'guard_runs.jsonl').read_text().splitlines()]
        s.assertGreaterEqual(len(runs), 6); s.assertEqual(sum(x['refused'] for x in runs), 0); s.assertTrue(all('score' not in x['stage'] for x in runs))
        s.assertFalse((s.out / 'guard_extra_refused.jsonl').exists())
        base = s.out / 'i9'; sc = json.loads((base / 'score_i9.json').read_text())
        s.assertIn('tjrf9_s1_vs_emu', sc['primaries']); s.assertLessEqual(sc['frozen_point_reproduction']['max_abs_diff'], 1e-9)
        s.assertEqual(sc['external_state_at_our_lock']['lock_relation'], 'post_truth')
        ident = json.loads((base / 'pred' / 'tjrf9_s1_hyst_L32.npz.sidecar.json').read_text())['identity']
        s.assertEqual(ident['rng'], ['protocol', 'tjrf9_s1', 'hyst', 32])
        man = json.loads((s.out / 's0' / 'pred' / 'net_tjrf9_s1.manifest.json').read_text())
        s.assertEqual(man['arch']['family'], 'femu'); s.assertEqual(man['contract_J2'], 0.5)
        L = json.loads((base / 'LOCK.json').read_text())
        codes = ' '.join(L['code'])
        for f in ('rflib/femu.py', 'rflib/__init__.py', 'factorial/fmodel.py', 'rf_mlb.py', 'backbone_j2_potts/j2_mlb.py'):
            s.assertIn(f, codes, f)
        led = (s.root / 'LEDGER.txt').read_text().split(); s.assertIn(sha(base / 'LOCK.json'), led)
        logs = ''.join(q.read_text() for q in (s.out / 'queue' / 'logs').glob('*.log')); s.assertNotIn('Traceback', logs)
        sel = json.loads((s.out / 's0' / 'pred' / 'tjrf9_s1_selection.json').read_text())
        s.assertIsInstance(sel['chosen']['val_nll'], float)
        ev = [json.loads(x) for f in (s.out / 'queue' / 'events').glob('*.jsonl') for x in f.read_text().splitlines() if x.strip()]
        gpu_ev = [e for e in ev if e.get('kind') in ('select', 'build', 'roll') and e.get('rc') == 0]
        s.assertTrue(gpu_ev)
        if GPU:
            s.assertTrue(all(e['uuid'] == GPU[1] for e in gpu_ev), gpu_ev[:2]); print('  e2e GPU jobs on', GPU[1], [e['job'] for e in gpu_ev])

    def test_2_post(s):
        a = ['--cfg', s.cp, '--out', s.out, '--nboot', '20', '--unfrozen']
        r = run([S / 'rf_post.py'] + a); s.assertEqual(r.returncode, 0, r.stderr[-3000:])
        P = json.loads((s.out / 'i9' / 'rf_post.smoke.json').read_text()); sc = json.loads((s.out / 'i9' / 'score_i9.json').read_text())
        g = json.loads((s.ref_out / 'i9' / 'score_i9.json').read_text())
        e = P['protocols']['hyst_L32']; u = e['units']['tjrf9_s1']; s.assertEqual(P['refs'], {'tjrf9_s1': dict(emu='emu', mp7='tjref_s1')})
        cyc, gcyc = sc['protocols']['hyst_L32']['cycles'], g['protocols']['hyst_L32']['cycles']
        for n in ('tjrf9_s1', 'emu'):
            s.assertEqual(e['stationary'][n], bool((cyc['methods'][n].get('stationary_test') or {}).get('passed')))   # untested (truth fails) = False
        s.assertEqual(e['stationary']['tjref_s1'], bool((gcyc['methods']['tjref_s1'].get('stationary_test') or {}).get('passed')))
        s.assertEqual(e['reference_stationary'], bool(cyc['truth_test']['passed']))
        for tag, n in (('emu', 'emu'), ('mp7', 'tjref_s1')):
            d = u[f'D_r_{tag}']
            if d.get('point') is not None:
                s.assertAlmostEqual(d['point'], abs(e['r']['tjrf9_s1']) - abs(e['r'][n]), places=12)
                src = cyc['methods'][n]['rel_A_m'] if n != 'tjref_s1' else gcyc['methods'][n]['rel_A_m']
                s.assertLess(abs(e['r'][n] - src), 1e-12)
            else:
                s.assertIn('not available', d['status'])
            de = u[f'D_Eph_{tag}']; s.assertAlmostEqual(de['point'], e['E_m2_phase']['tjrf9_s1']['point'] - e['E_m2_phase'][n]['point'], places=12)
            s.assertIn(de['class'], ('steady_state', 'finite_window')); s.assertEqual(len(de['ci95']), 2)
        ph = P['phase']['protocols']['hyst_L32']['methods']['tjrf9_s1']['E_m2_phase']
        s.assertAlmostEqual(ph, e['E_m2_phase']['tjrf9_s1']['point'], places=12)               # G1 phase_metrics.compute, same definition
        s.assertEqual(P['code_gate'], 'SKIPPED (--unfrozen, tests only)'); s.assertIn('truth_files', P['provenance'])
        s.assertFalse(list(s.out.glob('.rf_post_phase_*'))); s.assertFalse(list((s.out / 'i9').glob('.rf_post*tmp*')))
        s.assertFalse((s.out / 'i9' / 'rf_post.json').exists())                                # smoke never writes the production name
        r = run([S / 'rf_post.py'] + a); s.assertEqual(r.returncode, 0); s.assertIn('already complete', r.stdout)   # idempotent
        P2 = json.loads((s.out / 'i9' / 'rf_post.smoke.json').read_text()); s.assertEqual(P2['provenance']['utc'], P['provenance']['utc'])
        r = run([S / 'rf_post.py', '--cfg', s.cp, '--out', s.out, '--nboot', '21', '--unfrozen']); s.assertNotEqual(r.returncode, 0)
        s.assertIn('never overwritten', r.stderr + r.stdout)
        r = run([S / 'rf_post.py', '--task', 'a0', '--unfrozen']); s.assertNotEqual(r.returncode, 0); s.assertIn('tests only', r.stderr + r.stdout)
        r = run([S / 'rf_post.py', '--cfg', s.cp, '--out', s.out]); s.assertNotEqual(r.returncode, 0); s.assertIn('FREEZE_MANIFEST', r.stderr + r.stdout)

    def test_3_binding_gates(s):
        import rf_post
        h = rf_post.input_hashes(s.out / 'i9', J2_I9.resolve(), s.ref_out / 'i9'); rf_post.gate_binding(h, allow_ext=True)
        d = s.root / 'tamper'; shutil.rmtree(d, ignore_errors=True); d.mkdir()
        sc = json.loads((s.out / 'i9' / 'score_i9.json').read_text()); sc['our_lock']['lock_sha256'] = '0' * 64; (d / 'score_i9.json').write_text(json.dumps(sc))
        with s.assertRaises(SystemExit) as cm:
            rf_post.gate_binding(dict(h, score_file=str(d / 'score_i9.json')), allow_ext=True)
        s.assertIn('our LOCK.json', str(cm.exception))
        g = json.loads((s.ref_out / 'i9' / 'score_i9.json').read_text()); g['external_lock']['sha'] = 'f' * 64
        d2 = s.root / 'tamper_ref'; shutil.rmtree(d2, ignore_errors=True); d2.mkdir(); (d2 / 'score_i9.json').write_text(json.dumps(g))
        shutil.copy2(s.ref_out / 'i9' / 'LOCK.json', d2 / 'LOCK.json')
        with s.assertRaises(SystemExit) as cm:
            rf_post.gate_binding(dict(h, ref_base=str(d2)), allow_ext=True)
        s.assertIn('another external lock', str(cm.exception))

    def test_5_r_contrasts_forced_stationary(s):
        """The smoke reference chains are not periodic-stationary, so the D_r branch is exercised here on the same locked
        predictions with the verdicts forced to 'passed' and rel_A_m recomputed independently with proto.cycle_areas:
        r and D_r = |r_u| - |r_ref| must match, and a score value off by 1e-9 must stop the computation."""
        import numpy as np
        import rf_post
        bjplib.use_mlb(); import proto
        from h2hlib import lock
        ec = json.loads((J2_I9 / 'cfg_effective.json').read_text()); p = [q for q in ec['protocols'] if q['name'] == 'hyst'][0]; key = 'hyst_L32'
        t = dict(np.load(J2_I9 / 'truth' / f'truth_{key}.npz'))
        Po = lock.Locked(s.out / 'i9' / 'LOCK.json', s.out / 'i9'); Pe = lock.Locked(J2_I9 / 'LOCK.json', J2_I9); Pg = lock.Locked(s.ref_out / 'i9' / 'LOCK.json', s.ref_out / 'i9')
        M = {'tjrf9_s1': Po.npz(f'pred/tjrf9_s1_{key}.npz')['m'], 'emu': Pe.npz(f'pred/emu_{key}.npz')['m'], 'tjref_s1': Pg.npz(f'pred/tjref_s1_{key}.npz')['m']}
        W = list(range(int(p['window_start']), int(p['n_periods'])))
        area = lambda y: proto.cycle_areas(t['t'], t['T'], y, p)[W].mean()
        a0 = area((t['m'] ** 2).mean(1)); rel = {n: area((x ** 2).mean(1)) / a0 - 1 for n, x in M.items()}
        meth = lambda ns: {n: dict(stationary_test=dict(passed=True), rel_A_m=rel[n]) for n in ns}
        cyc = dict(pilot_window=W, truth_test=dict(passed=True), methods=meth(['tjrf9_s1', 'emu'])); gcyc = dict(pilot_window=W, truth_test=dict(passed=True), methods=meth(['tjref_s1']))
        refs = {'tjrf9_s1': dict(emu='emu', mp7='tjref_s1')}
        e = rf_post.contrasts(p, key, t, M, {'tjrf9_s1': 1}, refs, cyc, gcyc, 10, np.random.RandomState(0))
        for n in M:
            s.assertLess(abs(e['r'][n] - rel[n]), 1e-12)
        for tag, n in (('emu', 'emu'), ('mp7', 'tjref_s1')):
            d = e['units']['tjrf9_s1'][f'D_r_{tag}']; s.assertAlmostEqual(d['point'], abs(rel['tjrf9_s1']) - abs(rel[n]), places=12)
            s.assertEqual(len(d['ci95']), 2); s.assertEqual(e['units']['tjrf9_s1'][f'D_Eph_{tag}']['class'], 'steady_state')
        bad = json.loads(json.dumps(cyc)); bad['methods']['emu']['rel_A_m'] += 1e-9
        with s.assertRaises(RuntimeError):
            rf_post.contrasts(p, key, t, M, {'tjrf9_s1': 1}, refs, bad, gcyc, 2, np.random.RandomState(0))
        gw = json.loads(json.dumps(gcyc)); gw['pilot_window'] = W[1:]                                  # audit m1: other window -> stop
        with s.assertRaises(RuntimeError):
            rf_post.contrasts(p, key, t, M, {'tjrf9_s1': 1}, refs, cyc, gw, 2, np.random.RandomState(0))
        sc = dict(protocols={key: dict(cycles=cyc)}); g_ = dict(protocols={key: dict(cycles=gw)})
        s.assertEqual(len(rf_post.window_problems(sc, g_, dict(i9_protocols=['hyst']))), 1)
        s.assertEqual(rf_post.window_problems(sc, dict(protocols={key: dict(cycles=gcyc)}), dict(i9_protocols=['hyst'])), [])
        s.assertEqual(rf_post.window_problems(sc, g_, dict(i9_protocols=['hystslow'])), [])              # other stage: not checked
        gn = json.loads(json.dumps(gcyc)); gn['methods']['tjref_s1']['stationary_test']['passed'] = False
        e2 = rf_post.contrasts(p, key, t, M, {'tjrf9_s1': 1}, refs, cyc, gn, 2, np.random.RandomState(0))
        s.assertIsNone(e2['units']['tjrf9_s1']['D_r_mp7']['point']); s.assertIn('tjref_s1', e2['units']['tjrf9_s1']['D_r_mp7']['status'])
        s.assertEqual(e2['units']['tjrf9_s1']['D_Eph_mp7']['class'], 'finite_window'); s.assertIsNotNone(e2['units']['tjrf9_s1']['D_r_emu']['point'])

    def test_4_stage2_seed(s):
        s.assertEqual(s.r_seed.returncode, 0, s.r_seed.stdout[-1500:] + s.r_seed.stderr[-2000:]); s.assertIn('all 1 units verify', s.r_seed.stdout)
        s._ok(s.r2, s.st2, s.out2); s.assertEqual(s.st2['n_jobs'], 1 + 2)
        s.assertEqual(sha(s.out2 / 's0' / 'pred' / 'net_tjrf9_s1.pt'), sha(s.out / 's0' / 'pred' / 'net_tjrf9_s1.pt'))
        sc = json.loads((s.out2 / 'i9' / 'score_i9.json').read_text()); s.assertIn('kz_lin_r400_L32', sc['protocols'])
        s.assertFalse(list((s.out2 / 's0').glob('.pred.seed_tmp.*')))
        r = run([S / 'rq.py', 'seed', '--cfg', s.cp2, '--out', s.out2], env=s.env); s.assertEqual(r.returncode, 0)   # re-run: verifies, copies nothing
        s.assertIn('already populated', r.stdout)
        # a stage-2 config whose stage-1 lock does not verify is refused
        o3 = s.root / 'OUT1_tampered'; shutil.copytree(s.out, o3); n = o3 / 's0' / 'pred' / 'net_tjrf9_s1.pt'; n.write_bytes(n.read_bytes() + b'x')
        c3 = json.loads(s.cp2.read_text()); c3['rf']['stage1_out'] = str(o3); p3 = s.root / 'cfg3.json'; p3.write_text(json.dumps(c3))
        r = run([S / 'rq.py', 'seed', '--cfg', p3, '--out', s.root / 'OUT3'], env=s.env); s.assertNotEqual(r.returncode, 0)
        s.assertFalse((s.root / 'OUT3' / 's0' / 'pred').exists())
        r = run([S / 'rf_mlb.py', 'build', '--cfg', s.cp2, '--out', s.root / 'OUT4', '--k', '0', '--method', 'tjrf9_s1']); s.assertNotEqual(r.returncode, 0)
        # audit m2: rf_post on the stage-2 output scores only the stage-2 protocol (smoke: kz_lin_r400, not periodic -> no rows), never hyst
        r = run([S / 'rf_post.py', '--cfg', s.cp2, '--out', s.out2, '--nboot', '5', '--unfrozen']); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        P = json.loads((s.out2 / 'i9' / 'rf_post.smoke.json').read_text()); s.assertEqual(P['protocols'], {}); s.assertNotIn('hyst_L32', json.dumps(P['phase']))
        # audit m3: the seed process runs under guard_extra (a result file of stage 1 cannot be opened after seed)
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import rq; from pathlib import Path; from rflib import guard_extra; from bjplib import truthguard; "
                "rq.seed(Path(sys.argv[2]), Path(sys.argv[3]), run=lambda *a, **k: type('R', (), dict(returncode=0, stdout='', stderr=''))()); "
                "st = guard_extra.state(); st['truthguard'] = truthguard.state()['installed']\ntry:\n    open(sys.argv[4]).close(); st['opened'] = True\nexcept PermissionError:\n    st['opened'] = False\nexcept OSError:\n    st['opened'] = 'not refused'\nprint(json.dumps(st))")
        r = run(['-c', code, S, s.cp2, s.out2, S / 'OUT_a0' / 'i9' / 'score_i9.json'], env=s.env); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        st = json.loads(r.stdout.strip().splitlines()[-1]); s.assertTrue(st['installed']); s.assertTrue(st['truthguard']); s.assertIs(st['opened'], False); s.assertFalse((S / 'OUT_a0').exists())


FAKE_MANIFEST = SCR / 'summary_fake_FREEZE_MANIFEST.json'   # stands in for rf_freeze.MANIFEST in the summary test (no freeze now)


def _fake_post(base, score, units, k, nb=1000, code=True, prot='hyst_L128', vals=None, sels=None):
    """A synthetic locked base with the production bindings: selection records in <base.parent>/s<k>/pred recorded in the
    base's LOCK.json code map, score_i9.json, rf_post.json with provenance inputs = rf_post.input_hashes (real external
    run and radius-7 reference of the config), cfg_sha256 of the base's cfg_effective.json, code gate = sha256 of the
    stand-in freeze manifest."""
    import rf_post
    cfg = json.loads((base.parent / 'cfg_effective.json').read_text()); pred = base.parent / f's{k}' / 'pred'; pred.mkdir(parents=True, exist_ok=True)
    codemap = {}
    for u, j in units.items():
        sp = pred / f'{u}_selection.json'
        if not sp.exists():
            sp.write_text(json.dumps((sels or {}).get(u) or dict(chosen=dict(val_nll=1.0 + 0.001 * j), per_noise={'0': dict(candidates=[dict(val_nll=1.0 + 0.001 * j)])})))
        codemap[str(sp.resolve())] = sha(sp)
    base.mkdir(parents=True, exist_ok=True); (base / 'LOCK.json').write_text(json.dumps(dict(code=codemap)))
    sc = base / 'score_i9.json'; sc.write_text(json.dumps(score))
    inputs = rf_post.input_hashes(base, rf_post.rpath(cfg['i9_run']), rf_post.rpath(cfg['rf']['ref_mpnn7']['base']))
    P = dict(schema='rf_match_post_v1', code_gate=dict(freeze_manifest_sha256=sha(FAKE_MANIFEST)) if code else 'SKIPPED',
             cfg_sha256=sha(base.parent / 'cfg_effective.json'), provenance=dict(inputs=inputs, nboot=nb),
             protocols={prot: dict(window_r=[8, 23], window_phase=list(range(8, 24)), reference_stationary=True, reference_verdict_agreement=True,
                                   r={}, stationary={}, E_m2_phase={}, units={})})
    e = P['protocols'][prot]
    for u, j in units.items():
        v = (vals or {}).get(u, 0.01 * j); emu = 'emu' if j == 1 else f'emu_s{j}'; mp7 = f'j{k}mpnn_s{j}'
        e['r'].update({u: v, emu: 0.06, mp7: 0.02}); e['stationary'].update({u: True, emu: True, mp7: True})
        e['E_m2_phase'].update({u: dict(point=0.09, ci95=[0.08, 0.1]), emu: dict(point=0.08, ci95=[0.07, 0.09]), mp7: dict(point=0.1, ci95=[0.09, 0.11])})
        e['units'][u] = dict(D_r_emu=dict(point=abs(v) - 0.06, ci95=[abs(v) - 0.07, abs(v) - 0.05]), D_r_mp7=dict(point=abs(v) - 0.02, ci95=[-0.01, 0.01]),
                             D_Eph_emu=dict(point=0.01, ci95=[0.0, 0.02], **{'class': 'steady_state'}), D_Eph_mp7=dict(point=-0.01, ci95=[-0.02, 0.0], **{'class': 'steady_state'}))
    (base / 'rf_post.json').write_text(json.dumps(P))
    return P


def _edit_post(base, f):
    P = json.loads((base / 'rf_post.json').read_text()); f(P); (base / 'rf_post.json').write_text(json.dumps(P))


class TestSummary(unittest.TestCase):
    """rf_summary.py on synthetic outputs with the production names (real configs; only cfg_effective / plan written)."""

    @unittest.skipUnless(all(c.exists() for c in CONTRACTS), NO_CONTRACT)
    def test_grid_failed_missing(s):
        import rf_freeze
        import rf_summary
        bjplib.use_mlb(); mlb = rflib.register()
        root = SCR / 'summary'; shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True)
        FAKE_MANIFEST.write_text('{"stand-in": true}'); old_manifest = rf_freeze.MANIFEST; rf_freeze.MANIFEST = FAKE_MANIFEST
        s.addCleanup(setattr, rf_freeze, 'MANIFEST', old_manifest)
        E = rf_summary.summarize(root)                                                            # Audit J1: A' is required
        s.assertTrue(E['blocks']['ap/p200']['required']); s.assertEqual(E['blocks']['ap/p200']['status'], 'NOT RUN (required)'); s.assertFalse(E['complete'])
        s.assertEqual(E['blocks']['a/p400']['status'], 'not run (held: P = 400 not in this GO)')
        for t in ('a0', 'a1', 'a2', 'b0', 'ap0', 'ap1', 'ap2'):
            r = run([S / 'rq.py', 'plan', '--cfg', S / f'cfg_{t}.json', '--out', root / f'OUT_{t}', '--write']); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        # a0: all three ok; a1: seed 2 verified training failure (subset base holds seeds 1, 3); a2: score sha256 changed -> invalid;
        # b0: no lock, but an unlocked selection record (Audit C2 regression); b1, b2: no output ('not run' rows of a run block);
        # ap0: unit records of seeds 2 / 3 absent (Audit C3); ap1: code gate 'x'; ap2: external lock hash altered
        for k in (0, 2):
            _fake_post(root / f'OUT_a{k}' / 'i9', dict(x=k), {f'r{k}rf9_s{j}': j for j in (1, 2, 3)}, k)
        _edit_post(root / 'OUT_a2' / 'i9', lambda P: P['provenance']['inputs'].update(score_sha256='bad'))
        o = root / 'OUT_a1'; c = json.loads((o / 'cfg_effective.json').read_text()); pred = o / 's1' / 'pred'; pred.mkdir(parents=True)
        (pred / 'r1rf9_s2_TRAINING_FAILED.json').write_text(json.dumps(dict(build_identity_sha=mlb.sha_obj(mlb.build_identity(c, 1, 'r1rf9_s2')))))
        (pred / 'r1rf9_s2_selection.json').write_text(json.dumps(dict(chosen=dict(val_nll=7.0), per_noise={})))   # J2: never read
        sub = o / 'subsets' / 'r1rf9'; (sub / 'i9').mkdir(parents=True); cs = dict(c, model_seeds=[1, 3])
        (sub / 'cfg.json').write_text(json.dumps(cs)); (sub / 'cfg_effective.json').write_text(json.dumps(cs))
        sel = dict(chosen=dict(val_nll=0.9461), per_noise={'0': dict(candidates=[dict(val_nll=0.9461), dict(val_nll=0.9459)])})
        _fake_post(sub / 'i9', dict(x=1), {'r1rf9_s1': 1, 'r1rf9_s3': 3}, 1, sels={'r1rf9_s1': sel})
        pb = root / 'OUT_b0' / 's0' / 'pred'; pb.mkdir(parents=True)
        (pb / 'r0mp2_s1_selection.json').write_text(json.dumps(dict(chosen=dict(val_nll=9.99), per_noise={'0': dict(candidates=[dict(val_nll=9.99)])})))
        _fake_post(root / 'OUT_ap0' / 'i9', dict(x='ap0'), {f'r0rf9p_s{j}': j for j in (1, 2)}, 0)
        _edit_post(root / 'OUT_ap0' / 'i9', lambda P: P['protocols']['hyst_L128']['units'].pop('r0rf9p_s2'))
        _fake_post(root / 'OUT_ap1' / 'i9', dict(x='ap1'), {f'r1rf9p_s{j}': j for j in (1, 2, 3)}, 1)
        _edit_post(root / 'OUT_ap1' / 'i9', lambda P: P.update(code_gate=dict(freeze_manifest_sha256='x')))
        _fake_post(root / 'OUT_ap2' / 'i9', dict(x='ap2'), {f'r2rf9p_s{j}': j for j in (1, 2, 3)}, 2)
        _edit_post(root / 'OUT_ap2' / 'i9', lambda P: P['provenance']['inputs'].update(external_lock_sha256='0' * 64))
        S_ = rf_summary.summarize(root)
        s.assertEqual(len(S_['rows']), 54); B = S_['blocks']
        row = lambda b, k, j: next(r for r in S_['rows'] if r['block'] == b and r['data_set'] == k and r['seed'] == j)
        st = lambda b, k, j: row(b, k, j)['status']
        s.assertEqual([st('a/p200', 0, j) for j in (1, 2, 3)], ['ok'] * 3)
        s.assertEqual([st('a/p200', 1, j) for j in (1, 2, 3)], ['ok', 'training_failed', 'ok'])
        s.assertEqual([st('a/p200', 2, j) for j in (1, 2, 3)], ['missing:rf_post invalid'] * 3)
        s.assertEqual(st('b/p200', 0, 1), 'missing:lock'); s.assertEqual(st('b/p200', 1, 1), 'not run')
        s.assertEqual([st('ap/p200', 0, j) for j in (1, 2, 3)], ['ok', 'missing:unit record', 'missing:unit record'])
        s.assertEqual([st('ap/p200', 1, j) for j in (1, 2, 3)], ['missing:rf_post invalid'] * 3)
        s.assertEqual([st('ap/p200', 2, j) for j in (1, 2, 3)], ['missing:rf_post invalid'] * 3)
        s.assertTrue(any('code gate' in m for m in S_['missing'])); s.assertTrue(any('provenance inputs differ' in m for m in S_['missing']))
        a = B['a/p200']['all']; s.assertEqual((a['n_planned'], a['n_ok'], a['n_training_failed'], a['n_missing']), (9, 5, 1, 3))
        s.assertEqual(B['a/p200']['data_set_1']['n_planned'], 3); s.assertEqual(B['b/p200']['status'], 'run'); s.assertEqual(B['ap/p200']['status'], 'run')
        s.assertEqual(B['a/p400']['all']['n_not_run'], 9)
        s.assertFalse(B['a/p200']['complete']); s.assertFalse(S_['complete'])
        s.assertEqual(a['D_r_emu']['n_negative'], 5); s.assertEqual(a['D_r_emu']['n_not_available'], 4); s.assertEqual(a['D_r_emu']['n_ci_excludes_0'], 5)
        s.assertEqual(a['abs_r_new']['n'], 5); s.assertAlmostEqual(a['abs_r_new']['mean'], statistics.fmean([.01, .02, .03, .01, .03]))
        s.assertAlmostEqual(a['abs_r_new']['sd'], statistics.stdev([.01, .02, .03, .01, .03]))
        r11 = row('a/p200', 1, 1)
        s.assertEqual(r11['nll']['new'], dict(selected=0.9461, lowest=0.9459, n_candidates=2))
        emu = json.loads((NEXT / 'protocol_j2' / 'C_OUT' / 's1' / 'pred' / 'emu_s1_selection.json').read_text())
        s.assertEqual(r11['nll']['emu']['selected'], emu['chosen']['val_nll']); s.assertEqual(r11['nll']['emu']['lowest'], min(c['val_nll'] for c in emu['candidates']))
        s.assertIsNotNone(r11['nll']['mp7']['lowest']); s.assertAlmostEqual(r11['D_nll_min_emu']['point'], 0.9459 - r11['nll']['emu']['lowest'])
        s.assertEqual(row('a/p200', 1, 2)['nll']['new']['selected'], None)                           # J2: training_failed row, no NLL
        s.assertEqual(a['nll_selected_new']['n'], 5); s.assertEqual(a['nll_selected_emu']['n'], 5); s.assertEqual(a['nll_selected_emu_ref_all9']['n'], 9)
        b = B['b/p200']['all']                                                                       # Audit C2 (i): unlocked record unused
        s.assertEqual(row('b/p200', 0, 1)['nll']['new']['selected'], None); s.assertEqual(b['nll_selected_new']['n'], 0)
        s.assertEqual(b['D_nll_sel_emu']['n'], 0); s.assertEqual(b['nll_selected_emu']['n'], 0)
        ap = B['ap/p200']['all']; s.assertEqual(ap['nll_selected_emu']['n'], 1); s.assertEqual(ap['nll_selected_mp7']['n'], 1)   # C2 (ii): paired rows
        s.assertEqual(len(S_['missing']), 6 + 2 + 6)                                                 # a2 x3, b0 x3, ap0 x2, ap1 x3, ap2 x3
        s.assertEqual(a['D_Eph_emu_class_counts'], dict(steady_state=5, finite_window=0)); s.assertEqual(r11['nll']['new']['n_candidates'], 2)
        s.assertEqual(r11['nll']['emu']['n_candidates'], len(emu['candidates'])); s.assertIn(2, a['nll_n_candidates_new'])
        # Audit C2: a selection record changed after the lock is not used (row missing, no NLL)
        q = root / 'OUT_a0' / 's0' / 'pred' / 'r0rf9_s3_selection.json'; q.write_text(json.dumps(dict(chosen=dict(val_nll=0.5), per_noise={})))
        S3 = rf_summary.summarize(root); r03 = next(r for r in S3['rows'] if r['block'] == 'a/p200' and r['data_set'] == 0 and r['seed'] == 3)
        s.assertEqual(r03['status'], 'missing:selection not locked'); s.assertIsNone(r03['nll']['new']['selected'])
        # audit m2: the P = 400 block reads only the P = 400 output (hystslow_L128), never the P = 200 rows
        r = run([S / 'rq.py', 'plan', '--cfg', S / 'cfg_a0_p400.json', '--out', root / 'OUT_a0_p400', '--write']); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
        _fake_post(root / 'OUT_a0_p400' / 'i9', dict(x='p400'), {f'r0rf9_s{j}': j for j in (1, 2, 3)}, 0, prot='hystslow_L128', vals={f'r0rf9_s{j}': -0.2 * j for j in (1, 2, 3)})
        S4 = rf_summary.summarize(root)
        r4 = [x for x in S4['rows'] if x['block'] == 'a/p400' and x['data_set'] == 0]; r2 = [x for x in S4['rows'] if x['block'] == 'a/p200' and x['data_set'] == 0]
        s.assertEqual([x['r_new'] for x in r4], [-0.2, -0.4, -0.6000000000000001]); s.assertEqual([x['protocol'] for x in r4], ['hystslow_L128'] * 3)
        s.assertEqual([x['r_new'] for x in r2[:2]], [0.01, 0.02]); s.assertEqual(S4['blocks']['a/p400']['all']['n_ok'], 3)
        s.assertEqual(S4['blocks']['a/p400']['all']['n_not_run'], 6)
        md = rf_summary.markdown(S_); s.assertIn('Fixed denominator: 9 units per block', md); s.assertIn('not run (held', md); s.assertIn('PARTIAL', md.splitlines()[0])
        s.assertIn('similar parameter budget', md)
        r = run([S / 'rf_summary.py', '--root', root, '--write', root]); s.assertEqual(r.returncode, 0, r.stderr[-1500:])
        s.assertTrue((root / 'SUMMARY.md').exists()); s.assertFalse(list(root.glob('.SUMMARY*')))
        s.assertIs(json.loads((root / 'SUMMARY.json').read_text())['complete'], False)


class TestPointEstimate(unittest.TestCase):
    """r4 (RFPOST_DIAG_20261212): with B >= 1000 float32 chains, m2[:, arange(B)].mean(1) (F-ordered copy, sequential
    float32 sum) differs from m2.mean(1) (C order, pairwise sum) at ~1e-7, so the old point estimates failed the 1e-12
    checks against the score (rel_A_m) and G1 phase_metrics_v2 (E_m2_phase). The smoke data (B = 24) cannot show this."""

    @unittest.skipUnless((J2_I9 / 'cfg_effective.json').exists(), NO_SMOKE)
    def test_point_equals_score_convention(s):
        import numpy as np
        import rf_post
        bjplib.use_mlb(); import proto
        import phase_metrics as PM
        from h2hlib.score import strat_resample
        ec = json.loads((J2_I9 / 'cfg_effective.json').read_text()); p = [q for q in ec['protocols'] if q['name'] == 'hyst'][0]; key = 'hyst_L32'
        t0 = dict(np.load(J2_I9 / 'truth' / f'truth_{key}.npz')); B = 1980
        rng = np.random.RandomState(7); i = np.arange(B) % t0['m'].shape[1]
        chains = lambda sc_: (t0['m'][:, i] * (1 + sc_) + rng.normal(0, 0.05, (len(t0['t']), B))).astype(np.float32)
        t = dict(t=t0['t'], T=t0['T'], m=np.ascontiguousarray(chains(0.0)))
        M = {'tjrf9_s1': np.ascontiguousarray(chains(0.03)), 'emu': np.ascontiguousarray(chains(0.01)), 'tjref_s1': np.ascontiguousarray(chains(-0.02))}
        for x in [t['m']] + list(M.values()):
            s.assertEqual(x.dtype, np.float32); s.assertTrue(x.flags.c_contiguous); s.assertGreaterEqual(x.shape[1], 1000)
        # non-vacuous: on these arrays the indexed (old) and unindexed chain means differ
        s.assertTrue(any(not np.array_equal((x ** 2)[:, np.arange(x.shape[1])].mean(1), (x ** 2).mean(1)) for x in [t['m']] + list(M.values())))
        W = list(range(int(p['window_start']), int(p['n_periods'])))
        area = lambda y: proto.cycle_areas(t['t'], t['T'], y, p)[W].mean()
        a0 = area((t['m'] ** 2).mean(1)); rel = {n: area((x ** 2).mean(1)) / a0 - 1 for n, x in M.items()}       # proto.cycles_report
        cref = PM.curve(t['t'], (t['m'] ** 2).mean(1), p, W); eg1 = {n: PM.e_phase(PM.curve(t['t'], (x ** 2).mean(1), p, W), cref) for n, x in M.items()}  # G1
        meth = lambda ns: {n: dict(stationary_test=dict(passed=True), rel_A_m=rel[n]) for n in ns}
        cyc = dict(pilot_window=W, truth_test=dict(passed=True), methods=meth(['tjrf9_s1', 'emu'])); gcyc = dict(pilot_window=W, truth_test=dict(passed=True), methods=meth(['tjref_s1']))
        refs = {'tjrf9_s1': dict(emu='emu', mp7='tjref_s1')}; nb = 3
        e = rf_post.contrasts(p, key, t, M, {'tjrf9_s1': 1}, refs, cyc, gcyc, nb, np.random.RandomState(0))    # old code: RuntimeError here
        for n in M:
            s.assertEqual(e['r'][n], rel[n]); s.assertEqual(e['E_m2_phase'][n]['point'], eg1[n])                 # bit-identical (|diff| = 0)
        # bootstrap replicates unchanged: the same RandomState sequence and the indexed means as before r4
        rs = np.random.RandomState(0); M2 = {n: x ** 2 for n, x in M.items()}; reps = []
        for _ in range(nb):
            ti = strat_resample(rs, B); ix = {n: strat_resample(rs, M2[n].shape[1]) for n in M2}
            c_ = PM.curve(t['t'], (t['m'] ** 2)[:, ti].mean(1), p, W)
            reps.append({n: PM.e_phase(PM.curve(t['t'], M2[n][:, ix[n]].mean(1), p, W), c_) for n in M2})
        from h2hlib.score import paired_ci
        for n in M:
            lo, hi, sd = paired_ci(eg1[n], [b_[n] for b_ in reps]); s.assertEqual(e['E_m2_phase'][n]['sd'], sd); s.assertEqual(e['E_m2_phase'][n]['ci95'], [lo, hi])


class TestAmend(unittest.TestCase):
    """r4: rf_freeze.amend_problems (the decision of --amend, no file written)."""

    def test_amend_rules(s):
        import rf_freeze as F
        old = {f: 'a' * 64 for f in F.NEED}
        s.assertEqual(F.amend_problems(old, dict(old)), ['nothing changed: no amendment needed'])
        ok = dict(old, **{F.S + f: 'b' * 64 for f in F.AMENDABLE})
        s.assertEqual(F.amend_problems(old, ok), [])
        s.assertEqual(sorted(F.AMENDABLE), sorted(['rf_post.py', 'tests/test_rf.py', 'PLAN.md', 'rf_freeze.py']))
        bad = dict(ok, **{F.S + 'rf_summary.py': 'c' * 64}); s.assertTrue(any('rf_summary.py' in x for x in F.amend_problems(old, bad)))
        bad = dict(ok, **{F.G + 'phase_metrics.py': 'c' * 64}); s.assertTrue(any('phase_metrics.py' in x for x in F.amend_problems(old, bad)))
        o2 = dict(old); o2.pop(F.S + 'cfg_a0.json'); s.assertTrue(any('cfg_a0.json' in x for x in F.amend_problems(o2, ok)))
        o3 = dict(old, extra='d' * 64); s.assertTrue(any('extra' in x for x in F.amend_problems(o3, ok)))
        r = run([S / 'rf_freeze.py', '--amend']); s.assertNotEqual(r.returncode, 0); s.assertIn('REASON', r.stdout + r.stderr)


class TestFreeze(unittest.TestCase):
    def test_freeze_gates(s):
        """Public release: the freeze of code and configuration files is reported, not enforced. rf_freeze.check() lists a
        changed file; the worker / seed gate (rq.frozen_ok) warns and lets the command proceed; the P = 400 fence stays."""
        import contextlib
        import io
        import rf_freeze
        import rq
        for f in ('studies/factorial/fmodel.py', 'studies/backbone_j2_potts/phase_metrics.py', 'studies/ml_baselines/mlb.py',
                  'studies/rf_match_j2/rflib/femu.py', 'studies/rf_match_j2/cfg_b2_p400.json'):
            s.assertIn(f, rf_freeze.NEED)
        d = SCR / 'freeze'; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); old = rf_freeze.MANIFEST
        s.addCleanup(setattr, rf_freeze, 'MANIFEST', old)
        rf_freeze.MANIFEST = d / 'none.json'; s.assertEqual(rf_freeze.check(), ['FREEZE_MANIFEST.json missing'])
        m = d / 'FREEZE_MANIFEST.json'; m.write_text(json.dumps(dict(files={f: rf_freeze.sha(rf_freeze.REPO / f) for f in rf_freeze.NEED if (rf_freeze.REPO / f).is_file()}
                                                                            | {S_REL + 'rq.py': '0' * 64})))
        rf_freeze.MANIFEST = m; bad = rf_freeze.check(); s.assertIn(f'changed or missing: {S_REL}rq.py', bad)
        env_old = os.environ.pop('RF_TEST_UNFROZEN', None); err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                s.assertTrue(rq.frozen_ok())
        finally:
            if env_old is not None:
                os.environ['RF_TEST_UNFROZEN'] = env_old
        s.assertIn('warning: rf_freeze.check() fails (not enforced)', err.getvalue())
        outs = sorted(S.glob('OUT_*')); env = {k: v for k, v in ENV.items()}; env.pop('RF_TEST_UNFROZEN', None)
        r = run([S / 'rq.py', 'seed', '--task', 'a0_p400'], env=env); s.assertEqual(r.returncode, 9); s.assertIn('P = 400 not frozen in this GO', r.stderr)
        s.assertEqual(sorted(S.glob('OUT_*')), outs)


if __name__ == '__main__':
    SCR.mkdir(exist_ok=True)
    import torch
    print('device', os.environ.get('H2H_DEVICE'), '| torch', torch.__version__, '|', time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()))
    unittest.main(verbosity=2)
