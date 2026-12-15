"""Regression tests for the Audit re-audit 2026-10-19 N4 findings (CPU; run: H2H_DEVICE=cpu python -m unittest tests.test_reaudit).

  R4-01  protocol jobs: one job = one (kernel, protocol, L); 2 protocols x 2 sizes, 3 worker PROCESSES, one killed inside a
         rollout: every job computes only its own output, exactly one completed computation per job, one writer per
         output, arrays equal to an uninterrupted recomputation
  R4-02  pass-1 parent bundle: readable accumulator / RNG / field changes, other-L / other-run state, missing state,
         sidecar-consistent accumulator change - rejected by extend / finalize / runner done, no truth manifest;
         runner path recomputes pass 1 instead of using it; real-truth extension bitwise = uninterrupted continuation
  R4-03  extension decision verifier: cell delete / add / duplicate / other T / other L / status / rule / stationarity /
         foreign lock - rejected by verify_decision, every runner done and the stages; runner path blocked without a
         manifest; normal path: exactly one extension of exactly the nonstationary cells, still-failing -> unavailable
  R4-04  candidate commit: interruption before the commit point, after the commit record, after pt, after json, before /
         after the sidecar (through the real Runner: success and done agree), unknown-provenance pt/json (invalidated,
         retrained, never sealed), two candidates of one method concurrently (no cross-candidate scrub), final
         selection: only newly trained candidates committed
  R4-05  final decision binding: score change / delete / re-score, truth-manifest change, decision edit, lock-only
         decision - runner done false; re-decide archives the stale decision
  R-OPS  every CUDA stage is kind 'gpu' with a memory requirement; defaults; per-card flock race (2 processes, one card);
         admission waits before the claim; OOM releases the card, backs off, bounded retries; forbidden cards
  claim  live same-host pid with a stale heartbeat is never reclaimed; pid reuse is; foreign host is not; host pin;
         attempt-token fencing at commit points; release never deletes another worker's claim
  precal generated protocol config bound to draft / generation code / precal decision / net hashes
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('H2H_DEVICE', 'cpu')   # CPU regression tests (also on a machine with a GPU)
os.environ.setdefault('POTTS_TASK_LEDGER', str(Path(tempfile.gettempdir()) / f'potts_test_ledger_{os.getpid()}.txt'))
import decide  # noqa: E402
import potts_eq as EQ  # noqa: E402
import potts_proto as PP  # noqa: E402
import potts_run as RUN  # noqa: E402
import test_fixes as F  # noqa: E402
from pottslib import guard as G_  # noqa: E402
from pottslib import rollout as R  # noqa: E402
from pottslib.guard import ProvenanceError  # noqa: E402
from pottslib.runner import CardLock, Job, Runner, proc_start  # noqa: E402

PY = sys.executable
if R.DEV != 'cpu':
    raise unittest.SkipTest('CPU regression tests: run with H2H_DEVICE=cpu')


class _Boom(Exception):
    pass


def eq_setup(root, n_methods=1):
    cfg = F.run_cfg(n_methods); out = F.make_out(root, cfg); F.fake_classical(cfg, out, {8: F.OK6, 12: F.OK6})
    for n in cfg['methods']:
        F.fake_select(cfg, out, n)
    EQ.stage_kernels(cfg, out); EQ.stage_lock(cfg, out, out / 'cfg_effective.json'); return cfg, out


def job(jobs, jid):
    return next(j for j in jobs if j.id == jid)


def done(jobs, jid):
    try:
        return bool(job(jobs, jid).done())
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------------------ R4-01
class TestProtocolJobScope(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.root = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def _fixture(s):
        cfg = F.run_cfg(1); eqo = F.make_out(s.root / 'eq', cfg); F.fake_classical(cfg, eqo, {8: F.OK6, 12: F.OK6}); F.fake_select(cfg, eqo, 'emu_s1')
        prot = [dict(name=n, kind='periodic', T_mid=.995, amp=.1, period=8, n_periods=3, rec_every=2, burn=2, window_start=1) for n in ('pA', 'pB')]
        pc = dict(lock_note='t', smoke=True, eq_run=os.path.relpath(eqo, HERE), kernels={'emu': 'emu_s1'},
                  net_sha256={'emu_s1': G_.sha256(eqo / 'pred' / 'net_emu_s1.pt')}, protocols=prot, eval=dict(sizes=[8, 12], chains=6, burn=2),
                  periodic={}, precal=dict(sizes=[8], chains=[6], n_rep=1, schedule=[3], accept_chains=6))
        po = s.root / 'po'; po.mkdir(); (po / 'cfg_effective.json').write_text(json.dumps(pc)); return cfg, eqo, pc, po

    def test_dispatch_arguments_distinct(s):
        cfg, eqo, pc, po = s._fixture(); calls = []
        with mock.patch.object(PP, 'stage_kernels', side_effect=lambda *a, **k: calls.append(a[2:5])):
            jobs = [j for j in RUN.proto_jobs(pc, po, po / 'cfg_effective.json', {}) if j.id.startswith('proto:roll:')]
            for j in jobs:
                j.run()
        s.assertEqual([j.id for j in jobs], ['proto:roll:emu:pA:L8', 'proto:roll:emu:pA:L12', 'proto:roll:emu:pB:L8', 'proto:roll:emu:pB:L12'])
        s.assertEqual(calls, [(['emu'], ['pA'], [8]), (['emu'], ['pA'], [12]), (['emu'], ['pB'], [8]), (['emu'], ['pB'], [12])])

    def test_multiworker_interrupted_each_job_own_output_once(s):
        cfg, eqo, pc, po = s._fixture()
        env = dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', POTTS_TASK_LEDGER=str(s.root / 'ledger.txt'), MW_SLEEP='0.8')
        env.pop('POTTS_FAULT', None)
        w = [PY, '-B', str(HERE / 'tests' / '_mw_proto.py'), str(s.root)]
        p1 = subprocess.run(w + ['W1'], env=dict(env, POTTS_FAULT='record@proto:emu:pA:L8@5'), capture_output=True, text=True)
        s.assertEqual(p1.returncode, 91, p1.stdout[-500:] + p1.stderr[-2000:])        # killed inside pA:L8, claim held
        procs = [subprocess.Popen(w + [n], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for n in ('W2', 'W3')]
        outs = [p.communicate(timeout=300) for p in procs]
        s.assertEqual([p.returncode for p in procs], [0, 0], [o[1][-2000:] for o in outs])
        ev = [json.loads(x) for x in (s.root / 'calls.jsonl').read_text().splitlines()]
        ids = ['proto:roll:emu:pA:L8', 'proto:roll:emu:pA:L12', 'proto:roll:emu:pB:L8', 'proto:roll:emu:pB:L12']
        for e in ev:
            if e['ev'] in ('compute_start', 'compute_end'):
                s.assertEqual(e['what'], e['job'])                                       # a job computes only its own (k, p, L)
            if e['ev'] == 'write':
                s.assertEqual('proto:roll:' + e['file'][:-4].replace('_', ':'), e['job'])          # ... and writes only its own file
        ends = {i: sum(e['ev'] == 'compute_end' and e['job'] == i for e in ev) for i in ids}
        starts = {i: sum(e['ev'] == 'compute_start' and e['job'] == i for e in ev) for i in ids}
        writes = {}
        for e in ev:
            if e['ev'] == 'write':
                writes.setdefault(e['file'], []).append(e['pid'])
        s.assertEqual(ends, {i: 1 for i in ids})                                         # exactly one completed computation per job
        s.assertEqual(starts, {**{i: 1 for i in ids}, 'proto:roll:emu:pA:L8': 2})        # the killed one restarted once
        s.assertTrue(any(e['ev'] == 'compute_start' and e['job'] == ids[0] and e['resumed_from_ckpt'] for e in ev))
        s.assertEqual({f: len(set(p)) for f, p in writes.items()}, {f'emu_{i.split(":")[3]}_{i.split(":")[4]}.npz': 1 for i in ids})
        s.assertGreaterEqual(len({e['worker'] for e in ev if e['ev'] == 'compute_end'}), 2)   # really two concurrent workers
        rev = [json.loads(x) for x in (eqo / 'work' / 'runner' / 'events.jsonl').read_text().splitlines()]
        s.assertEqual([e['job'] for e in rev if e['ev'] == 'stale_reclaimed'], [ids[0]])
        s.assertEqual(sorted(e['job'] for e in rev if e['ev'] == 'run_ok'), sorted(ids))
        net, _ = EQ.load_net(cfg, eqo, 'emu_s1')                                         # arrays = uninterrupted recomputation
        for p in pc['protocols']:
            for L in (8, 12):
                ref = R.run_protocol('emu', net, L, p, 6, 2, 'emu'); got = dict(np.load(po / 'pred' / f"emu_{p['name']}_L{L}.npz"))
                for k in ref:
                    np.testing.assert_array_equal(np.asarray(ref[k]), got[k])
        s.assertFalse((po / 'pred' / 'emu_info.json').exists())                          # written only by the lock stage


# ------------------------------------------------------------------------------------------------ R4-02
P1 = {8: ['drift'] + ['ok'] * 5, 12: ['ok'] * 6}; EXT = {8: ['ok'] * 6, 12: ['ok'] * 6}


class TestPass1Bundle(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.root = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def _tamper_cases(s):
        def acc(st, sf, f, out, cfg):
            st['acc']['m2'][:6] *= 1.25; G_.atomic_torch_save(sf, st)

        def rng(st, sf, f, out, cfg):
            g = torch.Generator(); g.manual_seed(12345); st['g'] = g.get_state(); G_.atomic_torch_save(sf, st)

        def field(st, sf, f, out, cfg):
            st['x'][0, 0, 0] = (int(st['x'][0, 0, 0]) + 1) % 3; G_.atomic_torch_save(sf, st)

        def nrec(st, sf, f, out, cfg):
            st['nrec'] = 5; G_.atomic_torch_save(sf, st)

        def other_L(st, sf, f, out, cfg):
            shutil.copyfile(EQ._truth_paths(out, 12)[1], sf)

        def missing(st, sf, f, out, cfg):
            sf.unlink()

        def acc_and_sidecar(st, sf, f, out, cfg):       # readable change with a CONSISTENT recorded hash
            st['acc']['m2'][:6] *= 1.25; G_.atomic_torch_save(sf, st)
            sc = json.loads(G_.sidecar_of(f).read_text()); sc['state_sha256'] = G_.sha256(sf); G_.atomic_write_json(G_.sidecar_of(f), sc)
        return dict(acc=acc, rng=rng, field=field, nrec=nrec, other_L=other_L, missing=missing, acc_and_sidecar=acc_and_sidecar)

    def test_tampered_state_rejected_everywhere(s):
        other_cfg, other_out = eq_setup(s.root / 'other')
        with F.synth(P1, EXT):
            EQ.stage_truth_pass1(other_cfg, other_out)
        cases = s._tamper_cases()
        cases['other_run'] = lambda st, sf, f, out, cfg: shutil.copyfile(EQ._truth_paths(other_out, 8)[1], sf)
        for name, tamper in cases.items():
            with s.subTest(name):
                cfg, out = eq_setup(s.root / name)
                with F.synth(P1, EXT):
                    EQ.stage_truth_pass1(cfg, out); dec = EQ.stage_truth_decide(cfg, out)
                    f, sf, _ = EQ._truth_paths(out, 8)
                    st = torch.load(sf, weights_only=False) if sf.exists() else None
                    tamper(st, sf, f, out, cfg)
                    with s.assertRaises(ProvenanceError):
                        EQ.verify_pass1_bundle(cfg, out, 8)
                    jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
                    s.assertFalse(done(jobs, 'eq:truth_pass1:L8')); s.assertFalse(done(jobs, 'eq:truth_decide'))
                    s.assertFalse(done(jobs, 'eq:truth_ext:L8')); s.assertFalse(done(jobs, 'eq:truth_final'))
                    with s.assertRaises(ProvenanceError):
                        EQ.stage_truth_extend(cfg, out)
                    with s.assertRaises(ProvenanceError):
                        EQ.stage_truth_finalize(cfg, out)
                    s.assertFalse((out / 'truth' / 'TRUTH_MANIFEST.json').exists())
                    s.assertEqual(dec['sizes']['8']['extend_cells'], [0])

    def test_runner_recomputes_rejected_pass1_instead_of_using_it(s):
        ref_cfg, ref_out = eq_setup(s.root / 'ref')
        with F.synth(P1, EXT):
            EQ.stage_truth(ref_cfg, ref_out)
        cfg, out = eq_setup(s.root / 'run')
        with F.synth(P1, EXT) as st:
            EQ.stage_truth_pass1(cfg, out); f, sf, _ = EQ._truth_paths(out, 8)
            x = torch.load(sf, weights_only=False); x['acc']['m2'][:6] *= 1.25; G_.atomic_torch_save(sf, x)    # the Audit counterexample
            jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
            r = Runner(out / 'work' / 'runner', jobs, max_retries=0, poll_s=.01, max_wait_s=2).run(lambda j: j.startswith('eq:truth'))
        s.assertEqual(r['status'], 'complete')
        inv = ''.join(p.read_text() for p in (out / 'work').rglob('INVALIDATED.jsonl'))
        s.assertIn('pass-1 bundle rejected', inv); s.assertIn('differs from the one recorded', inv)
        for L in (8, 12):
            a, b = dict(np.load(out / 'truth' / f'eq_L{L}.npz')), dict(np.load(ref_out / 'truth' / f'eq_L{L}.npz'))
            for k in a:
                if k != 'lock_sha':
                    np.testing.assert_array_equal(a[k], b[k])
        s.assertEqual(st.ext_calls, [(8, [0])])

    def test_real_truth_extension_bitwise_continuation(s):
        """Real microscopic truth: pass 1 -> decision (cell 0 forced nonstationary by the diagnostics stub) -> extension
        interrupted at step 3 and resumed; the extension equals the uninterrupted continuation of the same chains."""
        cfg, out = eq_setup(s.root / 'real'); real = EQ.eq_diagnostics

        def diag(d, c=None):
            r = real(d, c); r['status'] = ['nonstationary'] + r['status'][1:]; r['cells'][0] = dict(r['cells'][0], status='nonstationary'); return r
        with mock.patch.object(EQ, 'eq_diagnostics', side_effect=diag):
            EQ.stage_truth_pass1(cfg, out); EQ.stage_truth_decide(cfg, out)
            with mock.patch.object(R, 'maybe_fault', side_effect=lambda p, j='', k=None: (_ for _ in ()).throw(_Boom()) if k == 3 and 'ext' in j else None):
                with s.assertRaises(_Boom):
                    EQ.stage_truth_extend(cfg, out, ckpt_every_steps=2)
            EQ.stage_truth_extend(cfg, out, ckpt_every_steps=2); EQ.stage_truth_finalize(cfg, out)
        d, tag, Gd = EQ.truth_ctx(out); tg = cfg['targets']; dec = json.loads((EQ.work(out) / 'truth' / 'extension_decision.json').read_text())
        for L in tg['sizes']:
            cells = dec['sizes'][str(L)]['extend_cells']; s.assertEqual(cells[0], 0)
            _, st = R.eq_curve('truth', None, L, Gd[L], tg['chains'], tg['burn'][str(L)], tg['nrec'][str(L)], tag, return_state=True)
            ref = R.eq_extend(L, Gd[L], tg['chains'], cells, st, tg['nrec'][str(L)]); got = dict(np.load(EQ._truth_paths(out, L)[2]))
            for k in ref:
                np.testing.assert_array_equal(ref[k].numpy(), got[k])
        s.assertTrue((out / 'truth' / 'TRUTH_MANIFEST.json').exists())


# ------------------------------------------------------------------------------------------------ R4-03
class TestDecisionVerifier(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.root = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    P1 = {8: ['drift', 'ok', 'ok', 'drift', 'ok', 'ok'], 12: ['ok'] * 6}
    EXT = {8: ['ok', 'ok', 'ok', 'drift', 'ok', 'ok'], 12: ['ok'] * 6}

    def _tampers(s):
        def sz(f):
            return lambda d: f(d['sizes']['8'])
        return {
            'delete_cell': sz(lambda x: x.update(extend_cells=[0], extend_T=x['extend_T'][:1])),
            'empty': sz(lambda x: x.update(extend_cells=[], extend_T=[])),
            'add_cell': sz(lambda x: x.update(extend_cells=[0, 3, 5], extend_T=x['extend_T'] + [F.TS[5]])),
            'duplicate': sz(lambda x: x.update(extend_cells=[0, 0, 3], extend_T=[x['extend_T'][0]] + x['extend_T'])),
            'other_T': sz(lambda x: x.update(extend_T=[0.5, x['extend_T'][1]])),
            'status': sz(lambda x: x['status'].__setitem__(3, 'stationary')),
            'other_L': lambda d: d['sizes'].update({'16': d['sizes'].pop('8')}),
            'rule': lambda d: d.update(rule=d['rule'].replace('ONCE', 'TWICE')),
            'stationarity': lambda d: d['stationarity'].update(tol_m2=0.5),
            'foreign_lock': lambda d: d.update(lock_sha='f' * 64),
        }

    def test_code_hash_in_decision_warns_only(s):
        """A different code hash in the decision record is reported with a warning (code hash pins are not enforced)."""
        cfg, out = eq_setup(s.root / 'code')
        with F.synth(s.P1, s.EXT):
            EQ.stage_truth_pass1(cfg, out); EQ.stage_truth_decide(cfg, out)
            p = EQ.work(out) / 'truth' / 'extension_decision.json'; d = json.loads(p.read_text())
            d['code'].update({'potts_eq.py': '0' * 64}); p.write_text(json.dumps(d))
            with s.assertWarns(UserWarning):
                dec, _ = EQ.verify_decision(cfg, out)
            s.assertEqual(dec['sizes']['8']['extend_cells'], [0, 3])

    def test_tampered_decision_rejected_everywhere(s):
        for name, tamper in s._tampers().items():
            with s.subTest(name):
                cfg, out = eq_setup(s.root / name)
                with F.synth(s.P1, s.EXT) as st:
                    EQ.stage_truth_pass1(cfg, out); dec = EQ.stage_truth_decide(cfg, out)
                    s.assertEqual(dec['sizes']['8']['extend_cells'], [0, 3])
                    p = EQ.work(out) / 'truth' / 'extension_decision.json'; d = json.loads(p.read_text()); tamper(d); p.write_text(json.dumps(d))
                    with s.assertRaises(ProvenanceError):
                        EQ.verify_decision(cfg, out)
                    jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
                    for jid in ('eq:truth_decide', 'eq:truth_ext:L8', 'eq:truth_ext:L12', 'eq:truth_final'):
                        s.assertFalse(done(jobs, jid), jid)
                    with s.assertRaisesRegex(RuntimeError, 'differs from the recorded'):
                        EQ.stage_truth_decide(cfg, out)
                    for stage in (EQ.stage_truth_extend, EQ.stage_truth_finalize):
                        with s.assertRaises(ProvenanceError):
                            stage(cfg, out)
                    r = Runner(out / 'work' / 'runner', jobs, max_retries=0, poll_s=.01, max_wait_s=2).run(lambda j: j.startswith('eq:truth'))
                    s.assertEqual(r['status'], 'blocked'); s.assertIn('eq:truth_decide', r['exhausted'])
                    s.assertFalse((out / 'truth' / 'TRUTH_MANIFEST.json').exists()); s.assertEqual(st.ext_calls, [])

    def test_runner_normal_path_exactly_once_and_unavailable(s):
        cfg, out = eq_setup(s.root / 'ok')
        with F.synth(s.P1, s.EXT) as st:
            jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
            r = Runner(out / 'work' / 'runner', jobs, max_retries=0, poll_s=.01, max_wait_s=2).run(lambda j: j.startswith('eq:truth'))
            s.assertEqual(r['status'], 'complete')
            for jid in ('eq:truth_pass1:L8', 'eq:truth_decide', 'eq:truth_ext:L8', 'eq:truth_ext:L12', 'eq:truth_final'):
                s.assertTrue(done(jobs, jid), jid)
            r2 = Runner(out / 'work' / 'runner', jobs, poll_s=.01).run(lambda j: j.startswith('eq:truth'))   # complete -> nothing re-run
        s.assertEqual(r2['status'], 'complete'); s.assertEqual(st.ext_calls, [(8, [0, 3])])
        proc = json.loads((out / 'truth' / 'TRUTH_PROCEDURE.json').read_text())['sizes']['8']
        s.assertEqual((proc['extended_cells'], proc['unavailable_cells'], proc['n_nonstationary_pass1'], proc['n_unavailable']), ([0, 3], [3], 2, 1))
        ev = [json.loads(x) for x in (out / 'work' / 'runner' / 'events.jsonl').read_text().splitlines()]
        ok = [e['job'] for e in ev if e['ev'] == 'run_ok']; s.assertEqual(len(ok), len(set(ok)))
        p = EQ.work(out) / 'truth' / 'extension_decision.json'; d = json.loads(p.read_text()); d['sizes']['8']['extend_cells'] = []
        p.write_text(json.dumps(d))                                                      # tampering AFTER the final: final not done
        s.assertFalse(done(jobs, 'eq:truth_final'))


# ------------------------------------------------------------------------------------------------ R4-04
class FakeTrainer:
    """Stands in for the frozen trainer (h2hlib.kernels.train_candidate writes <cache>/<cn>.pt then <cn>.json): counts
    trainings per candidate; the commit / recovery / runner logic under test is the real code."""

    def __init__(s, block=None):
        s.trained = []; s.lock = threading.Lock(); s.block = block

    def write(s, cache, lr, it, factory):
        from h2hlib.kernels import _cand_name
        cn = _cand_name(lr, it); Path(cache).mkdir(parents=True, exist_ok=True)
        torch.manual_seed(int(it * 1000 + lr * 1e6)); m = factory()
        torch.save(m.state_dict(), Path(cache) / f'{cn}.pt')
        rec = dict(lr=lr, iters=int(it), val_nll=1. / it + lr, val_nll_per_entry=[1.], val_nll_per_chain=[1., 1.], name=cn)
        (Path(cache) / f'{cn}.json').write_text(json.dumps(rec)); return m, rec

    def __call__(s, factory, data, sel, seed, qf=.25, cache=None, only=None):
        from h2hlib.kernels import _cand_name
        if only is not None:
            with s.lock:
                s.trained.append(_cand_name(*only))
            return None, s.write(cache, only[0], only[1], factory)[1]
        cands = []; models = {}
        grid = [(lr, it) for lr in sel['lr'] for it in sel['iters']] + [(sel['lr'][-1] * 4, sel['iters'][-1])]   # one 'expansion'
        for lr, it in grid:
            cn = _cand_name(lr, it); pt, js = Path(cache) / f'{cn}.pt', Path(cache) / f'{cn}.json'
            if pt.exists() and js.exists():
                torch.manual_seed(seed); m = factory(); m.load_state_dict(torch.load(pt)); rec = json.loads(js.read_text())
            else:
                with s.lock:
                    s.trained.append(cn)
                m, rec = s.write(cache, lr, it, factory)
            rf = Path(cache) / f'{cn}.roll_3_4_8.json'
            if not rf.exists():
                G_.atomic_write_json(rf, dict(score=rec['val_nll']))
            cands.append(rec); models[cn] = m
        bc = min(cands, key=lambda c: c['val_nll'])
        return models[bc['name']], dict(candidates=cands, chosen=dict(lr=bc['lr'], iters=bc['iters'], val_nll=bc['val_nll'], name=bc['name']),
                                        initial_winner=dict(name=bc['name'], lr=bc['lr'], iters=bc['iters'], criterion='rollout_val'),
                                        edge_flags_initial=[], expansion=[list(grid[-1])], edge_flags_final=[], split=dict(fake=True))


class TestCandidateCommit(unittest.TestCase):
    POINTS = ['before_commit', 'cand_after_intent', 'cand_after_pt', 'cand_after_json', 'cand_before_sidecar', 'cand_after_sidecar']

    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.root = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def _out(s, name):
        cfg = F.run_cfg(1); out = F.make_out(s.root / name, cfg); return cfg, out

    def _patches(s, ft, fault):
        return [mock.patch.object(EQ, 'select_and_train', side_effect=ft), mock.patch.object(EQ.Contract, 'training_data', return_value={}),
                mock.patch.object(EQ.G_, 'maybe_fault', side_effect=fault)]

    def test_interruptions_through_runner(s):
        for point in s.POINTS:
            with s.subTest(point):
                cfg, out = s._out(point); ft = FakeTrainer(); fired = []
                cid = 'eq:sel:emu_s1:0.002,4'; cn = 'cand_lr0.002_it4'

                def fault(p, j='', k=None):
                    if p == point and cn in j and not fired:
                        fired.append(p); raise _Boom(p)
                jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
                ps = s._patches(ft, fault)
                for p in ps:
                    p.start()
                try:
                    r = Runner(out / 'work' / 'runner', jobs, max_retries=1, poll_s=.01, max_wait_s=2).run(lambda j: j == cid)
                finally:
                    for p in ps:
                        p.stop()
                s.assertEqual(r['status'], 'complete'); s.assertEqual(fired, [point])
                rec = json.loads((out / 'work' / 'runner' / f'{cid.replace(":", "__")}.json').read_text())
                s.assertEqual([h['error']['type'] if h['error'] else None for h in rec['history']], ['_Boom', None])
                s.assertTrue(done(jobs, cid))
                cache = EQ.sel_cache(cfg, out, 'emu_s1'); isha = G_.sha_obj(EQ.sel_identity(cfg, out, 'emu_s1'))
                st, sc = EQ.candidate_status(cache, cn, isha); s.assertEqual(st, 'complete')
                s.assertEqual(sc['pt_sha256'], G_.sha256(cache / f'{cn}.pt'))
                s.assertFalse(EQ._intent_path(cache, cn).exists())
                s.assertEqual(list((out / 'work' / 'sel_tmp' / 'emu_s1').glob('*')), [])         # no empty staging directory left (P3)
                # before the commit point -> retrained; after it -> completed from the commit record, not retrained
                s.assertEqual(ft.trained.count(cn), 2 if point == 'before_commit' else 1)

    def test_unknown_provenance_never_sealed(s):
        """The Audit counterexample: readable pt/json without a sidecar used to be reported 'already complete'."""
        cfg, out = s._out('unknown'); ft = FakeTrainer(); cn = 'cand_lr0.002_it4'; cache = EQ.sel_cache(cfg, out, 'emu_s1'); cache.mkdir(parents=True)
        G_.atomic_torch_save(cache / f'{cn}.pt', {'fixture': torch.zeros(1)}); (cache / f'{cn}.json').write_text(json.dumps({'name': cn, 'val_nll': 1.}))
        ps = s._patches(ft, lambda *a, **k: None)
        for p in ps:
            p.start()
        try:
            EQ.stage_select(cfg, out, ['emu_s1'], (.002, 4))
        finally:
            for p in ps:
                p.stop()
        s.assertEqual(ft.trained, [cn]); s.assertTrue(EQ.candidate_complete(cfg, out, 'emu_s1', cn))
        s.assertNotIn('fixture', torch.load(cache / f'{cn}.pt'))
        inv = ''.join(p.read_text() for p in (out / 'work').rglob('INVALIDATED.jsonl')); s.assertIn('unknown provenance', inv)
        jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {}); s.assertTrue(done(jobs, 'eq:sel:emu_s1:0.002,4'))

    def test_two_candidates_concurrently_no_cross_scrub(s):
        for point in ('cand_after_pt', 'cand_after_json', 'cand_after_intent'):
            with s.subTest(point):
                cfg, out = s._out('conc_' + point); ft = FakeTrainer(); paused = threading.Event(); go = threading.Event()
                c1, c2 = 'cand_lr0.002_it4', 'cand_lr0.005_it8'

                def fault(p, j='', k=None):
                    if p == point and c1 in j:
                        paused.set(); go.wait(30)
                errs = []

                def run(cand):
                    try:
                        EQ.stage_select(cfg, out, ['emu_s1'], cand)
                    except Exception as e:  # noqa: BLE001
                        errs.append(e)
                ps = s._patches(ft, fault)
                for p in ps:
                    p.start()
                try:
                    a = threading.Thread(target=run, args=((.002, 4),)); a.start(); s.assertTrue(paused.wait(30))
                    run((.005, 8))                                 # the other candidate runs completely meanwhile
                    s.assertTrue(EQ.candidate_complete(cfg, out, 'emu_s1', c2)); s.assertFalse(EQ.candidate_complete(cfg, out, 'emu_s1', c1))
                    go.set(); a.join(30)
                finally:
                    for p in ps:
                        p.stop()
                s.assertEqual(errs, []); s.assertTrue(EQ.candidate_complete(cfg, out, 'emu_s1', c1)); s.assertTrue(EQ.candidate_complete(cfg, out, 'emu_s1', c2))
                s.assertEqual(list((out / 'work').rglob('INVALIDATED.jsonl')), []); s.assertEqual(sorted(ft.trained), sorted([c1, c2]))

    def test_final_selection_commits_only_new_candidates(s):
        cfg, out = s._out('final'); ft = FakeTrainer(); cache = EQ.sel_cache(cfg, out, 'emu_s1')
        ps = s._patches(ft, lambda *a, **k: None)
        for p in ps:
            p.start()
        try:
            for lr in (.002, .005):
                for it in (4, 8):
                    EQ.stage_select(cfg, out, ['emu_s1'], (lr, it))
            base_sc = {p.name: p.read_text() for p in cache.glob('*.sidecar.json')}
            exp = 'cand_lr0.02_it8'                                     # leftover of a crashed earlier final selection: unsealed
            ft.write(cache, .02, 8, EQ.factory_of(cfg['methods']['emu_s1'], EQ.Contract(out / 'contract')))
            EQ.stage_select(cfg, out, ['emu_s1'])
        finally:
            for p in ps:
                p.stop()
        s.assertEqual(ft.trained.count(exp), 1)                          # the unsealed leftover was NOT sealed: retrained
        s.assertEqual({p.name: p.read_text() for p in cache.glob('*.sidecar.json') if not p.name.startswith(exp)}, base_sc)
        s.assertTrue(EQ.candidate_complete(cfg, out, 'emu_s1', exp)); EQ.verify_net(cfg, out, 'emu_s1')
        s.assertTrue(all(EQ._roll_valid(cache, rf, rf.name.split('.roll_')[0]) for rf in cache.glob('*.roll_*.json')))
        s.assertFalse([p for p in (out / 'pred').rglob('*') if p.name.startswith('.') or p.name.endswith(('.tmp', '.ckpt'))])


# ------------------------------------------------------------------------------------------------ R4-05
class TestFinalDecision(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.root = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def test_binding_and_runner_done(s):
        cfg, out, _ = F.full_run(s.root / 'r', {8: F.OK6, 12: F.OK6}); jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
        s.assertFalse(done(jobs, 'eq:decide'))
        r = Runner(out / 'work' / 'runner', jobs, poll_s=.01, max_wait_s=2).run(lambda j: j == 'eq:decide')
        s.assertEqual(r['status'], 'complete'); s.assertTrue(done(jobs, 'eq:decide'))
        rec = json.loads((out / 'decision.json').read_text()); s.assertEqual(rec['final_binding']['score_sha256'], G_.sha256(out / 'score.json'))
        sc = (out / 'score.json').read_text()
        d = json.loads(sc); d['deltas_vs_ref']['gpfss']['E_m2_L12']['delta'] = 9.; (out / 'score.json').write_text(json.dumps(d))
        s.assertFalse(done(jobs, 'eq:decide')); (out / 'score.json').write_text(sc); s.assertTrue(done(jobs, 'eq:decide'))
        dc = (out / 'decision.json').read_text(); d = json.loads(dc); d['E_m2_L12']['status'] = 'EMULATOR_BETTER'; (out / 'decision.json').write_text(json.dumps(d))
        s.assertFalse(done(jobs, 'eq:decide')); (out / 'decision.json').write_text(dc); s.assertTrue(done(jobs, 'eq:decide'))
        tm = out / 'truth' / 'TRUTH_MANIFEST.json'; t = tm.read_text(); tm.write_text(t.replace('"', '"', 1) + ' ')
        s.assertFalse(done(jobs, 'eq:decide')); tm.write_text(t); s.assertTrue(done(jobs, 'eq:decide'))
        time.sleep(1.1); EQ.stage_score(cfg, out); s.assertFalse(done(jobs, 'eq:decide'))   # re-scored: the old decision is not valid
        r = Runner(out / 'work' / 'runner', jobs, poll_s=.01, max_wait_s=2).run(lambda j: j == 'eq:decide')
        s.assertEqual(r['status'], 'complete'); s.assertTrue(done(jobs, 'eq:decide'))
        s.assertEqual(len(list((out / 'work' / 'superseded_decisions').glob('*.json'))), 1)
        (out / 'score.json').unlink(); s.assertFalse(done(jobs, 'eq:decide'))
        s.assertFalse(decide.check_final(out, 'proto')[0])

    def test_lock_only_decision_not_done(s):
        """Audit counterexample: LOCK.json + a decision carrying only the lock digest used to be 'done'."""
        cfg = F.run_cfg(1); out = F.make_out(s.root / 'x', cfg); jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
        (out / 'LOCK.json').write_text('{}')
        (out / 'decision.json').write_text(json.dumps({'integrity': {'lock_sha256': RUN.lock.current_sha(out / 'LOCK.json')}}))
        s.assertFalse(done(jobs, 'eq:decide'))


# ------------------------------------------------------------------------------------------------ R-OPS-01
class TestGpuAdmission(unittest.TestCase):
    GPU = ('eq:contract', 'eq:sel:', 'eq:selfinal:', 'eq:roll:', 'eq:truth_pass1:', 'eq:truth_ext:', 'proto:classical', 'proto:roll:', 'proto:truth')

    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.d = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def test_every_cuda_stage_is_gpu(s):
        cfg = F.run_cfg(1); out = F.make_out(s.d / 'eq', cfg); F.fake_classical(cfg, out, {8: F.OK6, 12: F.OK6}); F.fake_select(cfg, out, 'emu_s1')
        pc = dict(lock_note='t', smoke=True, eq_run=os.path.relpath(out, HERE), kernels={'emu': 'emu_s1'}, net_sha256={'emu_s1': '0' * 64},
                  protocols=[dict(name='pA', kind='periodic', T_mid=.995, amp=.1, period=8, n_periods=3, rec_every=2, burn=2, window_start=1)],
                  eval=dict(sizes=[8], chains=6, burn=2))
        jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {}) + RUN.proto_jobs(pc, s.d / 'po', s.d / 'x.json', {})
        kinds = {j.id: (j.kind, j.mem_gib) for j in jobs}
        for jid, (k, m) in kinds.items():
            if jid.startswith(s.GPU):
                s.assertEqual(k, 'gpu', jid); s.assertIsNotNone(m, jid)
            else:
                s.assertEqual(k, '', jid)
        s.assertEqual(kinds['eq:sel:emu_s1:0.002,4'][1], RUN.STAGE_PEAK_GIB['train'] + RUN.HEADROOM_GIB)
        s.assertEqual(RUN.need_gib(job(jobs, 'eq:roll:emu_s1:L8'), 'auto', 4.), 4.96 + 4.)
        s.assertEqual(RUN.need_gib(job(jobs, 'eq:roll:emu_s1:L8'), '12', 4.), 12.)
        s.assertEqual(RUN.DEFAULT_MEM_CAP_GIB, 28.)
        s.assertTrue(RUN.forbidden('nodeB', '5', 'nodeB:5')); s.assertFalse(RUN.forbidden('nodeA', '5', 'nodeB:5'))

    def test_two_workers_one_card_never_overlap(s):
        lockf = s.d / 'locks' / 'host__card0.lock'; logf = s.d / 'iv.jsonl'
        cmd = lambda w: [PY, '-B', str(HERE / 'tests' / '_mw_card.py'), str(s.d / f'st_{w}'), str(lockf), str(logf), w, '4', '0.3']
        ps = [subprocess.Popen(cmd(w), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for w in ('A', 'B')]
        outs = [p.communicate(timeout=120) for p in ps]
        s.assertEqual([p.returncode for p in ps], [0, 0], [o[1][-1500:] for o in outs])
        iv = sorted((json.loads(x) for x in logf.read_text().splitlines()), key=lambda r: r['start'])
        s.assertEqual(len(iv), 8); s.assertEqual({r['worker'] for r in iv}, {'A', 'B'})
        s.assertTrue(all(a['end'] <= b['start'] for a, b in zip(iv, iv[1:])), iv)          # never two GPU jobs on the card at once
        ev = [json.loads(x) for w in ('A', 'B') for x in (s.d / f'st_{w}' / 'events.jsonl').read_text().splitlines()]
        s.assertTrue(any(e['ev'] == 'card_lock_wait' for e in ev))

    def test_admission_waits_before_claim_and_oom_backoff(s):
        st = s.d / 'st'; calls = []; n = [0]; card = CardLock(s.d / 'card.lock'); other = CardLock(s.d / 'card.lock')

        def admit(j):
            calls.append((time.time(), (st / 'g.claim').exists(), other.try_acquire())); other.release()
            return len(calls) > 3
        done_ = set()

        def run():
            n[0] += 1
            if n[0] == 1:
                raise torch.cuda.OutOfMemoryError('CUDA out of memory (injected)')
            done_.add('g')
        t_fail = []; freed = []
        jobs = [Job('g', run, lambda: 'g' in done_, kind='gpu', mem_gib=9.)]
        Rn = Runner(st, jobs, max_retries=2, poll_s=.02, max_wait_s=5, card_lock=card, oom_backoff_s=.5)
        orig = Rn._execute

        def ex(jid, token):
            ok = orig(jid, token)
            if not ok:
                t_fail.append(time.time())
            return ok
        Rn._execute = ex

        def watch():                                       # during the OOM backoff another worker can take the card
            while not t_fail:
                time.sleep(.005)
            t_end = time.time() + .3
            while time.time() < t_end and not freed:
                if other.try_acquire():
                    freed.append(time.time()); other.release()
                time.sleep(.01)
        wt = threading.Thread(target=watch, daemon=True); wt.start()
        r = Rn.run(admit=admit)
        wt.join(2); s.assertEqual(r['status'], 'complete'); s.assertEqual(n[0], 2); s.assertTrue(freed)
        s.assertTrue(all(not claimed for _, claimed, _ in calls))                         # admission happens BEFORE the claim
        s.assertTrue(all(not free for _, _, free in calls))                               # ... while this worker holds the card
        rec = Rn.record('g'); s.assertEqual([h['error']['type'] if h['error'] else None for h in rec['history']], ['oom', None])
        s.assertGreaterEqual(max(t for t, _, _ in calls) - t_fail[0], .5 - .05)            # retried only after the backoff
        ev = [json.loads(x) for x in (st / 'events.jsonl').read_text().splitlines()]
        s.assertTrue(any(e['ev'] == 'admission_wait' for e in ev))

    def test_oom_bounded(s):
        jobs = [Job('g', lambda: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError('out of memory')), lambda: False, kind='gpu')]
        r = Runner(s.d / 'st', jobs, max_retries=2, poll_s=.01, max_wait_s=5, card_lock=s.d / 'c.lock', oom_backoff_s=.05).run(admit=lambda j: True)
        s.assertEqual((r['status'], r['exhausted']), ('blocked', ['g']))
        s.assertEqual(Runner(s.d / 'st', jobs).record('g')['attempts'], 3)
        s.assertTrue(CardLock(s.d / 'c.lock').try_acquire())


# ------------------------------------------------------------------------------------------------ claims / fencing
class TestClaims(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.d = Path(s.td.name); s.done = set(); s.runs = []

    def tearDown(s):
        s.td.cleanup()

    def job(s, jid):
        return Job(jid, lambda: (s.runs.append(jid), s.done.add(jid)), lambda: jid in s.done)

    def _claim(s, jid, **kw):
        st = s.d / 'st'; st.mkdir(exist_ok=True); c = st / f'{jid}.claim'; c.write_text(json.dumps(dict(job=jid, **kw)))
        old = time.time() - 7200; os.utime(c, (old, old)); hb = st / f'{jid}.hb'; hb.write_text('x'); os.utime(hb, (old, old)); return c

    def test_live_same_host_pid_with_stale_heartbeat_not_reclaimed(s):
        child = subprocess.Popen([PY, '-c', 'import time; time.sleep(60)'])
        try:
            c = s._claim('a', host=os.uname().nodename, pid=child.pid, pid_start=proc_start(child.pid), token='T')
            r = Runner(s.d / 'st', [s.job('a')], poll_s=.01, max_wait_s=.3, stale_s=1).run()
            s.assertEqual(r['status'], 'timeout_waiting'); s.assertEqual(s.runs, []); s.assertTrue(c.exists())
        finally:
            child.kill(); child.wait()
        r = Runner(s.d / 'st', [s.job('a')], poll_s=.01, max_wait_s=2, stale_s=1).run()     # owner dead -> reclaimed
        s.assertEqual(r['status'], 'complete'); s.assertEqual(s.runs, ['a'])

    def test_pid_reuse_reclaimed_and_foreign_host_not(s):
        s._claim('a', host=os.uname().nodename, pid=os.getpid(), pid_start=-1, token='T')      # live pid, other start time
        s._claim('b', host='otherhost', pid=1, token='U')
        r = Runner(s.d / 'st', [s.job('a'), s.job('b')], poll_s=.01, max_wait_s=.3, stale_s=1).run()
        s.assertEqual(r['status'], 'timeout_waiting'); s.assertEqual(s.runs, ['a'])
        ev = [json.loads(x) for x in (s.d / 'st' / 'events.jsonl').read_text().splitlines()]
        s.assertTrue(any(e['ev'] == 'stale_reclaimed' and 'reused' in e['reason'] for e in ev))
        s.assertTrue(any(e['ev'] == 'foreign_claim_wait' and e['job'] == 'b' for e in ev))

    def test_host_pin(s):
        (s.d / 'st').mkdir(); (s.d / 'st' / 'HOST_PIN.json').write_text(json.dumps(dict(host='otherhost')))
        with s.assertRaisesRegex(RuntimeError, 'pinned to host'):
            Runner(s.d / 'st', [s.job('a')])

    def test_token_fencing_at_commit_points(s):
        st = s.d / 'st'; f = s.d / 'o.npz'; stolen = {}

        def run():
            c = st / 'a.claim'; rec = json.loads(c.read_text()); stolen.update(rec, token='NEW', worker='other')
            c.write_text(json.dumps(stolen))                       # the claim was reclaimed by someone else meanwhile
            G_.write_output(f, dict(x=np.arange(3)), dict(a=1))
        r = Runner(st, [Job('a', run, lambda: f.exists())], max_retries=0, poll_s=.01, max_wait_s=1).run()
        s.assertEqual(r['status'], 'blocked'); s.assertFalse(f.exists())
        rec = Runner(st, [Job('a', run, lambda: False)]).record('a'); s.assertEqual(rec['history'][0]['error']['type'], 'fenced')
        s.assertEqual(json.loads((st / 'a.claim').read_text())['token'], 'NEW')          # the other worker's claim is not deleted
        G_.write_output(f, dict(x=np.arange(3)), dict(a=1)); s.assertTrue(f.exists())     # outside the runner: no fence


# ------------------------------------------------------------------------------------------------ precal generation binding
class TestPrecalGeneration(unittest.TestCase):
    def setUp(s):
        t = F.TestPrecal(); t.setUp(); s.t = t

    def tearDown(s):
        s.t.tearDown()

    def test_bound_inputs(s):
        t = s.t; t.precal({36}); p = t.root / 'pc' / 'precal_decision.json'; c = F.gen_proto_cfg(t.cfg, p, t.root)
        PP.verify_precal_binding(c)
        c2 = json.loads(json.dumps(c)); c2['derived_from'].update(generation_code_sha256={})   # code hash pin: warning only
        with s.assertWarnsRegex(UserWarning, 'generation code'):
            PP.verify_precal_binding(c2)
        for mut, msg in ((lambda c: c.pop('derived_from'), 'derived_from'),
                         (lambda c: c['derived_from'].update(net_sha256={'emu_s1': 'b' * 64}), 'net hashes'),
                         (lambda c: c.update(net_sha256={'emu_s1': 'b' * 64}), 'net hashes'),
                         (lambda c: c['periodic'].update(delta_phase=.3), 'precal decision rejected|differs from its generation')):
            c2 = json.loads(json.dumps(c)); mut(c2)
            with s.assertRaisesRegex(ProvenanceError, msg):
                PP.verify_precal_binding(c2)
        dp = HERE / c['derived_from']['draft']; dp.write_text(dp.read_text() + ' ')   # config hash pin: warning only
        with s.assertWarnsRegex(UserWarning, 'draft file missing or changed'):
            PP.verify_precal_binding(c)
        dp.write_text(json.dumps(dict(json.loads(dp.read_text()), chains=[1])))          # a different draft content: regeneration differs
        with s.assertRaisesRegex(ProvenanceError, 'differs from its generation'):
            PP.verify_precal_binding(c)


# ------------------------------------------------------------------------------------------------ internal audit 2026-10-20 (N-1..N-4, P3)
class FakeCuda:
    """Stand-in for torch.cuda in gpu_admit: device free = total - context - own reserved - others (GiB)."""

    def __init__(s, total=47.99, ctx=.5, reserved=0., allocated=0., others=0., cache_clears=True):
        s.total, s.ctx, s.reserved, s.allocated, s.others, s.cache_clears, s.n_empty = total, ctx, reserved, allocated, others, cache_clears, 0

    def mem_get_info(s):
        return (s.total - s.ctx - s.reserved - s.others) * 2 ** 30, s.total * 2 ** 30

    def memory_reserved(s):
        return s.reserved * 2 ** 30

    def memory_allocated(s):
        return s.allocated * 2 ** 30

    def empty_cache(s):
        s.n_empty += 1
        if s.cache_clears:
            s.reserved = s.allocated


class TestAdmissionOwnCache(unittest.TestCase):
    """N-1: after a training job this process keeps ~22 GiB cached; device free (25 GiB) alone would never admit the next
    training job (need 26.42)."""
    TRAIN = Job('t', None, None, kind='gpu', mem_gib=RUN.STAGE_PEAK_GIB['train'] + RUN.HEADROOM_GIB)

    def test_after_training_job_next_training_admitted(s):
        fc = FakeCuda(reserved=22., allocated=0.)                       # auditor's scenario: free = 47.99 - .5 - 22 = 25.49
        s.assertLess(fc.mem_get_info()[0] / 2 ** 30, 26.42)
        s.assertTrue(RUN.gpu_admit(s.TRAIN, 'auto', RUN.HEADROOM_GIB, fc)); s.assertEqual(fc.n_empty, 1)
        fc = FakeCuda(reserved=22., allocated=0., cache_clears=False)    # even if empty_cache frees nothing: reserved - allocated counts
        s.assertTrue(RUN.gpu_admit(s.TRAIN, 'auto', RUN.HEADROOM_GIB, fc))
        fc = FakeCuda(reserved=22., allocated=22., cache_clears=False)   # genuinely in use by this process: not free
        s.assertFalse(RUN.gpu_admit(s.TRAIN, 'auto', RUN.HEADROOM_GIB, fc))
        fc = FakeCuda(others=23.)                                        # another process holds the card: wait
        s.assertFalse(RUN.gpu_admit(s.TRAIN, 'auto', RUN.HEADROOM_GIB, fc))
        s.assertTrue(RUN.gpu_admit(Job('c', None, None), 'auto', 4., FakeCuda(others=47.)))   # cpu job: always
        s.assertTrue(RUN.gpu_admit(s.TRAIN, '20', 4., FakeCuda(reserved=22., allocated=0., cache_clears=False)))

    def test_runner_calls_post_gpu_after_every_gpu_job(s):
        with tempfile.TemporaryDirectory() as td:
            calls = []; done_ = set(); n = [0]

            def flaky():
                n[0] += 1
                if n[0] == 1:
                    raise RuntimeError('first attempt fails')
                done_.add('g')
            jobs = [Job('g', flaky, lambda: 'g' in done_, kind='gpu'), Job('c', lambda: done_.add('c'), lambda: 'c' in done_)]
            r = Runner(Path(td) / 'st', jobs, max_retries=1, poll_s=.01, post_gpu=lambda: calls.append(1)).run(admit=lambda j: True)
            s.assertEqual(r['status'], 'complete'); s.assertEqual(len(calls), 2)                    # failure + success; not for the cpu job


class TestCrashSafeCreateOnce(unittest.TestCase):
    """N-2: the four create-once files. Own writers: tmp + fsync + os.link (a crash leaves no truncated file). Frozen
    writers (LOCK.json, TRUTH_MANIFEST.json via h2hlib.lock): an unreadable file is quarantined by the N4 stage before the
    frozen call, so the runner recovers; a parseable lock/manifest is never touched."""

    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.root = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def test_exclusive_write_json(s):
        p = s.root / 'd' / 'x.json'; G_.exclusive_write_json(p, dict(a=1)); s.assertEqual(json.loads(p.read_text()), dict(a=1))
        with s.assertRaises(FileExistsError):
            G_.exclusive_write_json(p, dict(a=2))
        s.assertEqual(json.loads(p.read_text()), dict(a=1))                                        # create-once kept
        with mock.patch.object(G_.os, 'link', side_effect=_Boom):                                  # crash before the link
            with s.assertRaises(_Boom):
                G_.exclusive_write_json(s.root / 'd' / 'y.json', dict(a=3))
        s.assertEqual(sorted(q.name for q in (s.root / 'd').iterdir()), ['x.json'])                # no truncated file, no tmp

    def test_extension_decision_crash_and_truncated(s):
        cfg, out = eq_setup(s.root / 'dec'); p = EQ.work(out) / 'truth' / 'extension_decision.json'
        with F.synth(P1, EXT) as st:
            EQ.stage_truth_pass1(cfg, out)
            with mock.patch.object(G_.os, 'link', side_effect=_Boom):                              # crash inside the write
                with s.assertRaises(_Boom):
                    EQ.stage_truth_decide(cfg, out)
            s.assertFalse(p.exists()); s.assertEqual([q.name for q in p.parent.glob('.*.tmp')], [])
            jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
            r = Runner(out / 'work' / 'runner', jobs, max_retries=0, poll_s=.01, max_wait_s=2).run(lambda j: j.startswith('eq:truth'))
            s.assertEqual(r['status'], 'complete')
            # auditor's case: a truncated decision left by an old writer -> quarantined and recomputed, not blocked
            full = p.read_text(); p.write_text(full[:len(full) // 2])
            for q in (out / 'truth').iterdir():
                q.unlink()
            s.assertFalse(done(jobs, 'eq:truth_decide'))
            r = Runner(out / 'work' / 'runner', jobs, max_retries=0, poll_s=.01, max_wait_s=2).run(lambda j: j.startswith('eq:truth'))
        s.assertEqual(r['status'], 'complete'); s.assertEqual(json.loads(p.read_text())['sizes']['8']['extend_cells'], [0])
        inv = ''.join(q.read_text() for q in (out / 'work').rglob('INVALIDATED.jsonl')); s.assertIn('extension decision: unreadable', inv)
        s.assertEqual(st.ext_calls, [(8, [0])])             # the recomputed decision is byte-identical -> the committed extension is reused

    def test_precal_decision_crash_and_truncated(s):
        t = F.TestPrecal(); t.setUp()
        try:
            with mock.patch.object(G_.os, 'link', side_effect=_Boom):
                with s.assertRaises(_Boom):
                    t.precal({36})
            p = t.root / 'pc' / 'precal_decision.json'; s.assertFalse(p.exists()); s.assertEqual(list(p.parent.glob('.*.tmp')), [])
            n = len(t.calls); d = t.precal({36}); s.assertEqual(d['accepted']['n_periods'], 36); s.assertEqual(len(t.calls), n)   # raw runs reused
            full = p.read_text(); p.write_text(full[:len(full) // 2])
            d2 = t.precal({36}); s.assertEqual(d2['accepted'], d['accepted']); s.assertEqual(json.loads(p.read_text())['accepted'], d['accepted'])
            s.assertIn('precal decision: unreadable', ''.join(q.read_text() for q in (t.root / 'pc' / 'work').rglob('INVALIDATED.jsonl')))
            PP.verify_precal_decision(p, t.cfg)
        finally:
            t.tearDown()

    def _eq_prelock(s, name):
        cfg = F.run_cfg(1); out = F.make_out(s.root / name, cfg); F.fake_classical(cfg, out, {8: F.OK6, 12: F.OK6}); F.fake_select(cfg, out, 'emu_s1')
        EQ.stage_kernels(cfg, out); return cfg, out

    @staticmethod
    def _half_dump(target_name):
        real = json.dump

        def dump(obj, fh, **kw):
            name = getattr(fh, 'name', None)
            if isinstance(name, str) and Path(name).name == target_name:
                fh.write(json.dumps(obj, **kw)[:200]); fh.flush(); raise _Boom(target_name)
            return real(obj, fh, **kw)
        return dump

    def test_truncated_lock_quarantined_and_relocked(s):
        cfg, out = s._eq_prelock('lock'); jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
        with mock.patch.object(EQ.lock.json, 'dump', side_effect=s._half_dump('LOCK.json')):
            with s.assertRaises(_Boom):
                EQ.stage_lock(cfg, out, out / 'cfg_effective.json')
        lp = out / 'LOCK.json'; s.assertTrue(lp.exists()); s.assertIsNotNone(G_.unreadable_json(lp))
        s.assertFalse(done(jobs, 'eq:lock'))                                                       # N-3: existence is not done
        s.assertEqual(EQ.lock._ledger_entries(EQ.TASK_LEDGER(), lp.resolve()), [])
        r = Runner(out / 'work' / 'runner', jobs, max_retries=0, poll_s=.01, max_wait_s=2).run(lambda j: j == 'eq:lock')
        s.assertEqual(r['status'], 'complete'); s.assertTrue(done(jobs, 'eq:lock')); s.assertTrue(EQ.lock_done(out))
        inv = ''.join(q.read_text() for q in (out / 'work').rglob('INVALIDATED.jsonl')); s.assertIn('LOCK.json: unreadable', inv)
        d = EQ.lock.current_sha(lp); s.assertEqual(EQ.lock._ledger_entries(EQ.TASK_LEDGER(), lp.resolve()), [d])
        good = lp.read_bytes(); EQ.stage_lock(cfg, out, out / 'cfg_effective.json')             # a valid lock is never touched
        s.assertEqual(lp.read_bytes(), good)

    def test_lock_ledger_entry_repaired(s):
        cfg, out = eq_setup(s.root / 'ledger'); lp = out / 'LOCK.json'; jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
        key = str(lp.resolve()); d = EQ.lock.current_sha(lp)
        for lg in EQ.lock_ledgers(out):                                                            # crash between the lock write and the ledger append
            lg.write_text(''.join(ln for ln in lg.read_text().splitlines(True) if key not in ln))
        s.assertFalse(done(jobs, 'eq:lock'))
        r = Runner(out / 'work' / 'runner', jobs, max_retries=0, poll_s=.01, max_wait_s=2).run(lambda j: j == 'eq:lock')
        s.assertEqual(r['status'], 'complete'); s.assertTrue(done(jobs, 'eq:lock')); s.assertEqual(EQ.lock.current_sha(lp), d)
        s.assertTrue(all(EQ.lock._ledger_entries(lg, lp.resolve()) == [d] for lg in EQ.lock_ledgers(out)))

    def test_truncated_truth_manifest_quarantined_and_refinished(s):
        cfg, out = eq_setup(s.root / 'tm'); tm = out / 'truth' / 'TRUTH_MANIFEST.json'
        with F.synth(P1, EXT):
            jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {})
            with mock.patch.object(EQ.lock.json, 'dump', side_effect=s._half_dump('TRUTH_MANIFEST.json')):
                r = Runner(out / 'work' / 'runner', jobs, max_retries=0, poll_s=.01, max_wait_s=2).run(lambda j: j.startswith('eq:truth'))
            s.assertEqual(r['status'], 'blocked'); s.assertTrue(tm.exists()); s.assertIsNotNone(G_.unreadable_json(tm))
            s.assertFalse(done(jobs, 'eq:truth_final'))
            for q in (out / 'work' / 'runner').glob('eq__truth_final.json'):
                q.unlink()                                                                         # operator clears the exhausted record; nothing else
            r = Runner(out / 'work' / 'runner', jobs, max_retries=0, poll_s=.01, max_wait_s=2).run(lambda j: j.startswith('eq:truth'))
        s.assertEqual(r['status'], 'complete'); s.assertTrue(done(jobs, 'eq:truth_final'))
        s.assertTrue(EQ.lock.verify_truth_manifest(out, EQ.lock.current_sha(out / 'LOCK.json'))['ok'])
        s.assertIn('TRUTH_MANIFEST.json: unreadable', ''.join(q.read_text() for q in (out / 'work').rglob('INVALIDATED.jsonl')))
        with s.assertRaisesRegex(RuntimeError, 'already finalized'):                               # a parseable manifest is never touched
            EQ.stage_truth_finalize(cfg, out)


class TestLockDone(unittest.TestCase):
    """N-3: eq:lock / proto:lock done() is semantic."""

    def test_truncated_tampered_foreign_lock_not_done(s):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); cfg, out = eq_setup(root / 'a'); _, other = eq_setup(root / 'b')
            jobs = RUN.eq_jobs(cfg, out, out / 'cfg_effective.json', {}); lp = out / 'LOCK.json'; good = lp.read_text()
            s.assertTrue(done(jobs, 'eq:lock'))
            lp.write_text(good[:len(good) // 2]); s.assertFalse(done(jobs, 'eq:lock'))             # truncated
            rec = json.loads(good); k = next(iter(rec['predictions'])); rec['predictions'][k] = '0' * 64
            lp.write_text(json.dumps(rec, indent=1)); s.assertFalse(done(jobs, 'eq:lock'))        # tampered hash (ledger digest differs too)
            lp.write_text((other / 'LOCK.json').read_text()); s.assertFalse(done(jobs, 'eq:lock'))  # another run's lock
            lp.write_text(good); s.assertTrue(done(jobs, 'eq:lock'))
            (out / 'pred' / 'eval_grid.json').write_text('{}'); s.assertFalse(done(jobs, 'eq:lock'))   # a covered file changed
            s.assertFalse(done(RUN.proto_jobs(dict(eval={}, eq_run=os.path.relpath(out, HERE), kernels={}, protocols=[], net_sha256={}),
                                              root / 'po', root / 'x', {}), 'proto:lock'))


class TestEqManifestBinding(unittest.TestCase):
    """N-4: derived_from.eq_net_manifest_sha256 must hold one matching entry per selected method."""

    def test_empty_missing_extra_changed_rejected(s):
        t = F.TestPrecal(); t.setUp()
        try:
            t.precal({36}); p = t.root / 'pc' / 'precal_decision.json'; c = F.gen_proto_cfg(t.cfg, p, t.root); PP.verify_precal_binding(c)
            for mut, msg in ((lambda c: c['derived_from'].update(eq_net_manifest_sha256={}), 'exactly one EQ selection manifest'),
                             (lambda c: c['derived_from'].pop('eq_net_manifest_sha256'), 'derived_from.eq_net_manifest_sha256 missing'),
                             (lambda c: c['derived_from']['eq_net_manifest_sha256'].update(emu_s9='a' * 64), 'exactly one EQ selection manifest'),
                             (lambda c: c['derived_from']['eq_net_manifest_sha256'].update(emu_s1='a' * 64), 'manifest of emu_s1 missing or changed')):
                c2 = json.loads(json.dumps(c)); mut(c2)
                with s.assertRaisesRegex(ProvenanceError, msg):
                    PP.verify_precal_binding(c2)
            m = HERE / t.cfg['eq_run'] / 'pred' / 'net_emu_s1.manifest.json'; m.write_text(m.read_text() + ' ')
            with s.assertRaisesRegex(ProvenanceError, 'manifest of emu_s1 missing or changed'):
                PP.verify_precal_binding(c)
            m.unlink()
            with s.assertRaisesRegex(ProvenanceError, 'manifest of emu_s1 missing or changed'):
                PP.verify_precal_binding(c)
        finally:
            t.tearDown()


class TestP3Cleanups(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.d = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def test_status_does_not_pin(s):
        cfg = F.run_cfg(1); out = F.make_out(s.d / 'o', cfg); (s.d / 'cfg.json').write_text(json.dumps(cfg))
        (out / 'work' / 'runner').mkdir(parents=True); (out / 'work' / 'runner' / 'HOST_PIN.json').write_text(json.dumps(dict(host='otherhost')))
        with mock.patch('sys.stdout'):
            RUN.main(['--eq-cfg', str(s.d / 'cfg.json'), '--eq-out', str(out), '--status'])        # read-only on a foreign-pinned state
        (out / 'work' / 'runner' / 'HOST_PIN.json').unlink()
        with mock.patch('sys.stdout'):
            RUN.main(['--eq-cfg', str(s.d / 'cfg.json'), '--eq-out', str(out), '--status'])
        s.assertFalse((out / 'work' / 'runner' / 'HOST_PIN.json').exists())

    def test_wait_events_rate_limited(s):
        jobs = [Job('g', lambda: None, lambda: False, kind='gpu')]
        Runner(s.d / 'st', jobs, poll_s=.01, max_wait_s=.3, wait_event_s=600.).run(admit=lambda j: False)
        ev = [json.loads(x) for x in (s.d / 'st' / 'events.jsonl').read_text().splitlines()]
        s.assertEqual(sum(e['ev'] == 'admission_wait' for e in ev), 1)
        Runner(s.d / 'st2', jobs, poll_s=.01, max_wait_s=.3, wait_event_s=0.).run(admit=lambda j: False)
        ev = [json.loads(x) for x in (s.d / 'st2' / 'events.jsonl').read_text().splitlines()]
        s.assertGreater(sum(e['ev'] == 'admission_wait' for e in ev), 3)


if __name__ == '__main__':
    unittest.main()
