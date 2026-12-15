"""Regression tests for the Audit 2026-10-19 N4 findings (CPU; run: H2H_DEVICE=cpu python -m unittest tests.test_fixes).

  N4-01  provenance: manifest-bound nets (a different checkpoint with the same contract id is REFUSED), rollout sidecars,
         lock refuses stale sidecars, production refused after the lock, protocol requires registered net hashes and the
         parent EQ lock, decide refuses without the current lock / truth / score binding
  N4-02  precal: first candidate succeeds / last succeeds / all fail / corrupt or missing decision / schedule mismatch;
         deterministic re-run; independent verification reps; file-access evidence
  N4-03  truth stationarity extension: exactly one extension of the nonstationary cells, second failure -> unavailable,
         success -> 2 nrec cell, decision independent of method outputs, decision tampering refused
  N4-05  resumable rollouts bit-identical to uninterrupted runs and to the pre-fix implementation; identity-mismatched
         checkpoints and corrupt outputs invalidated (kept, with reason); runner claims / stale claims / OOM retries
  N4-07  support gate on finite GP-FSS predictions: finite 0 / 4 / 5, outside_support, in-support failure, truth
         nonstationarity (fixed by the extension or not)
  item 8 torch.compile refused in configs (not adopted)
"""
import contextlib
import json
import os
import sys
import tempfile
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
import _rollout_prefix as OLD  # noqa: E402
from pottslib import guard as G_  # noqa: E402
from pottslib import rollout as R  # noqa: E402
from pottslib.emu import new_emu  # noqa: E402
from pottslib.guard import ProvenanceError  # noqa: E402
from pottslib.runner import Job, Runner  # noqa: E402
from pottslib.rollout import ACC_KEYS, acc_out  # noqa: E402

if R.DEV != 'cpu':
    raise unittest.SkipTest('CPU regression tests: run with H2H_DEVICE=cpu')
TS = [0.96, 0.98, 0.995, 1.01, 1.03, 1.06]


# ------------------------------------------------------------------------------------------------ fixtures
def run_cfg(n_methods=2):
    sel = dict(lr=[0.002, 0.005], iters=[4, 8], eval_every=4, val_frac=0.25, split_seed=20261020, expand_on_edge=True,
               criterion='rollout_val', rollout=dict(chains=3, burn=4, nrec=8))
    m = lambda s: dict(type='potts_emu', variant='AR4-RF5', hidden=4, seed=s, train_sizes=[16, 24], train_on_quench=True,
                       quench_fraction=0.25, selection=sel)
    return dict(target_name='T', lock_note='unit test', contract=dict(seed=0, sizes=[8, 16, 24]),
                methods={f'emu_s{s}': m(s) for s in range(1, n_methods + 1)},
                targets=dict(sizes=[8, 12], Ts=TS, chains=6, burn={'8': 2, '12': 2}, nrec={'8': 4, '12': 4}, crossing_pairs=[[8, 12]],
                             focus_T=0.995, n_dense=0, n_cross=3), nboot=10, score_ref='emu_s1',
                stationarity=dict(tol_m2=0.05, tol_U4=0.02, tol_group_sd=0.06), penalty=dict(m2=1.0, U4=1.0))


def make_out(root, cfg):
    out = Path(root); (out / 'contract').mkdir(parents=True, exist_ok=True); (out / 'pred').mkdir(exist_ok=True)
    (out / 'contract' / 'contract.json').write_text(json.dumps(dict(cfg=dict(sizes=[8, 16, 24]), pilot=dict(centre=0.98), files={})))
    (out / 'cfg_effective.json').write_text(json.dumps(cfg, indent=1)); return out


def fake_select(cfg, out, name, seed_shift=0):
    """A 'selected' checkpoint with a real manifest (no training): only the provenance chain is under test."""
    mc = cfg['methods'][name]; C = EQ.Contract(out / 'contract'); ident = EQ.sel_identity(cfg, out, name)
    torch.manual_seed(mc['seed'] + seed_shift); net = EQ.factory_of(mc, C)()
    rec = dict(candidates=[dict(name='cand_a')], chosen=dict(lr=.002, iters=4, val_nll=1., name='cand_a'),
               initial_winner=dict(name='cand_a', lr=.002, iters=4, criterion='rollout_val'), edge_flags_initial=[], expansion=[],
               edge_flags_final=[], split=dict(fake=True))
    sp = out / 'pred' / f'{name}_selection.json'; G_.atomic_write_json(sp, dict(rec, selection_identity=ident, selection_identity_sha=G_.sha_obj(ident)))
    npath = out / 'pred' / f'net_{name}.pt'; G_.atomic_torch_save(npath, net.state_dict())
    G_.atomic_write_json(out / 'pred' / f'net_{name}.manifest.json', EQ.selection_manifest(cfg, out, name, rec, net, npath, sp, ident))
    return G_.sha256(npath)


def fake_classical(cfg, out, gp):
    """gp: {L: (status codes list, finite list)}; eval grid = TS for every L."""
    pred = out / 'pred'; pts = {}
    for L in cfg['targets']['sizes']:
        st, fin = gp[L]; st = np.asarray(st); fin = np.asarray(fin, bool)
        pts[f'T_L{L}'] = np.asarray(TS); pts[f'status_L{L}'] = st; pts[f'promised_L{L}'] = st != 1
        pts[f'm2_L{L}'] = np.where(fin & (st == 0), 0.3, np.nan); pts[f'U4_L{L}'] = np.where(fin & (st == 0), 0.6, np.nan)
    G_.atomic_savez(pred / 'gpfss_points.npz', **pts)
    G_.atomic_write_json(pred / 'eval_grid.json', dict(grid={str(L): TS for L in cfg['targets']['sizes']}, cross={'8_12': TS[1:4]},
                                                        broad=TS, dense={}, support={}))
    G_.atomic_write_json(pred / 'classical_info.json', dict(contract_id=EQ.contract_id(out / 'contract')))
    G_.atomic_write_json(pred / 'gpfss.json', dict(fake=True))


class SynthTruth:
    """Synthetic truth simulator (patched into potts_eq): per cell 'ok' or 'drift' in pass 1 and in the extension."""

    def __init__(s, p1, ext):
        s.p1, s.ext, s.ext_calls = p1, ext, []

    def base(s, L, nT, ch):
        return 0.3 + 0.0005 * np.random.RandomState(L).rand(nT, ch)

    def eq_curve(s, kind, model, L, Ts, chains, burn, nrec, tag, label='roll', ckpt=None, job='', return_state=False):
        assert kind == 'truth'
        nT = len(Ts); b = s.base(L, nT, chains); n1, n2 = nrec // 2, nrec - nrec // 2
        f = np.array([1.3 if s.p1[L][i] == 'drift' else 1. for i in range(nT)])[:, None]
        h1 = b * n1; h2 = b * f * n2; q1 = 1.5 * b ** 2 * n1; q2 = 1.5 * (b * f) ** 2 * n2
        acc = dict(m2=h1 + h2, m4=q1 + q2, ma=np.sqrt(b) * nrec, ec=-np.ones_like(b) * nrec, h1=h1, h2=h2, q1=q1, q2=q2)
        acc = {k: torch.as_tensor(v.reshape(-1).copy()) for k, v in acc.items()}
        res = acc_out(acc, nrec, (nT, chains)); st = dict(x=torch.zeros(nT * chains, L, L, dtype=torch.int8), g=torch.Generator().get_state(),
                                                          acc=acc, nrec=nrec)
        return (res, st) if return_state else res

    def eq_extend(s, L, Ts, chains, cells, state, nrec, ckpt=None, job=''):
        s.ext_calls.append((L, list(cells)))
        idx = np.concatenate([np.arange(c * chains, (c + 1) * chains) for c in cells])
        a = {k: state['acc'][k].numpy()[idx] for k in ACC_KEYS}; mean_p1 = a['m2'] / nrec; m4_p1 = a['m4'] / nrec
        g = np.repeat([1.6 if s.ext[L][c] == 'drift' else 1. for c in cells], chains)
        m2 = mean_p1 * g * nrec; m4 = m4_p1 * g ** 2 * nrec
        out = dict(m2=m2, m4=m4, ma=a['ma'], ec=a['ec'], h1=m2, q1=m4, h2=np.zeros_like(m2), q2=np.zeros_like(m2))
        return {k: torch.as_tensor(v) for k, v in out.items()}


@contextlib.contextmanager
def synth(p1, ext):
    st = SynthTruth(p1, ext)
    with mock.patch.object(EQ, 'eq_curve', side_effect=lambda *a, **k: st.eq_curve(*a, **k) if a[0] == 'truth' else R.eq_curve(*a, **k)), \
            mock.patch.object(EQ, 'eq_extend', side_effect=st.eq_extend):
        yield st


def full_run(root, gp, p1=None, ext=None, n_methods=2, perturb_methods=False):
    cfg = run_cfg(n_methods); out = make_out(root, cfg); fake_classical(cfg, out, gp)
    for n in cfg['methods']:
        fake_select(cfg, out, n)
    EQ.stage_kernels(cfg, out)
    if perturb_methods:
        for n in cfg['methods']:
            f = out / 'pred' / f'{n}_L8.npz'; d = dict(np.load(f)); d['m2'] = d['m2'] * 0 + 0.123
            ident = json.loads(G_.sidecar_of(f).read_text())['identity']; G_.write_output(f, d, ident)
    EQ.stage_lock(cfg, out, out / 'cfg_effective.json')
    p1 = p1 or {L: ['ok'] * len(TS) for L in cfg['targets']['sizes']}; ext = ext or {L: ['ok'] * len(TS) for L in cfg['targets']['sizes']}
    with synth(p1, ext) as st:
        EQ.stage_truth(cfg, out)
    EQ.stage_score(cfg, out); return cfg, out, st


OK6 = ([0] * 6, [True] * 6)


def gen_proto_cfg(draft, dec_path, root, net_sha=None):
    """finalize_cfg's generation without an EQ run: draft file + precal decision + given net hashes + derived_from."""
    net_sha = net_sha or {src: 'a' * 64 for src in draft['kernels'].values()}
    dp = Path(root) / 'draft_proto.json'; dp.write_text(json.dumps(draft))
    dec = PP.verify_precal_decision(dec_path, draft); rel = os.path.relpath(dec_path, HERE); sha = G_.sha256(dec_path)
    c = PP._generate(draft, dec, rel, sha, net_sha)
    eqp = HERE / draft['eq_run'] / 'pred'; eqp.mkdir(parents=True, exist_ok=True); em = {}
    for src in net_sha:                                   # the EQ selection manifests the config is bound to (N-4)
        m = eqp / f'net_{src}.manifest.json'
        if not m.exists():
            m.write_text(json.dumps(dict(method=src, net_sha256=net_sha[src])))
        em[src] = G_.sha256(m)
    c['derived_from'] = dict(draft=os.path.relpath(dp, HERE), draft_sha256=G_.sha256(dp), generation_code_sha256=G_.code_sha(PP.GEN_CODE),
                             precal_decision_sha256=sha, net_sha256=net_sha, eq_net_manifest_sha256=em, utc=G_.utc())
    return c


# ------------------------------------------------------------------------------------------------ N4-05 rollouts
class _Boom(Exception):
    pass


def _boom_at(n):
    def f(point, job='', k=None):
        if k is not None and k == n:
            raise _Boom()
    return f


class TestRollout(unittest.TestCase):
    def setUp(s):
        torch.manual_seed(0); s.net = new_emu(hidden=4, centre=0.98).eval(); s.td = tempfile.TemporaryDirectory(); s.w = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def test_bit_identical_to_prefix_implementation(s):
        for kind, net in (('emu', s.net), ('truth', None)):
            a = R.eq_curve(kind, net, 8, TS[:3], 6, 3, 6, 'x'); b = OLD.eq_curve(kind, net, 8, TS[:3], 6, 3, 6, 'x')
            for k in b:
                np.testing.assert_array_equal(a[k], b[k])
        p = dict(name='hyst', kind='periodic', T_mid=.995, amp=.1, period=8, n_periods=3, rec_every=2)
        for kind, net in (('emu', s.net), ('truth', None)):
            a = R.run_protocol(kind, net, 8, p, 6, 3, 'y'); b = OLD.run_protocol(kind, net, 8, p, 6, 3, 'y')
            for k in b:
                np.testing.assert_array_equal(a[k], b[k])

    def _resume(s, fn, ident, n_fail):
        ck = G_.Ckpt(s.w / 'c.ckpt', ident, s.w, every_steps=2)
        with mock.patch.object(R, 'maybe_fault', _boom_at(n_fail)):
            with s.assertRaises(_Boom):
                fn(ck)
        s.assertTrue((s.w / 'c.ckpt').exists())
        st = torch.load(s.w / 'c.ckpt', weights_only=False); s.assertEqual(st['k'], n_fail - (n_fail % 2) if n_fail % 2 else n_fail - 2)
        return fn(G_.Ckpt(s.w / 'c.ckpt', ident, s.w, every_steps=2))

    def test_resume_exact_burn_and_record(s):
        for kind, net in (('emu', s.net), ('truth', None)):
            ref = R.eq_curve(kind, net, 8, TS[:3], 6, 4, 6, 'z')
            for n_fail in (3, 7):            # inside the burn (4 steps) and inside the record
                (s.w / 'c.ckpt').unlink(missing_ok=True)
                res = s._resume(lambda ck: R.eq_curve(kind, net, 8, TS[:3], 6, 4, 6, 'z', ckpt=ck), dict(a=kind), n_fail)
                for k in ref:
                    np.testing.assert_array_equal(res[k], ref[k])

    def test_resume_exact_protocol_and_extension(s):
        p = dict(name='hyst', kind='periodic', T_mid=.995, amp=.1, period=8, n_periods=3, rec_every=2)
        for kind, net in (('emu', s.net), ('truth', None)):
            ref = R.run_protocol(kind, net, 8, p, 6, 3, 'y'); (s.w / 'c.ckpt').unlink(missing_ok=True)
            res = s._resume(lambda ck: R.run_protocol(kind, net, 8, p, 6, 3, 'y', ckpt=ck), dict(p=kind), 5)
            for k in ref:
                np.testing.assert_array_equal(res[k], ref[k])
        _, st = R.eq_curve('truth', None, 8, TS[:3], 6, 2, 4, 'e', return_state=True)
        ref = R.eq_extend(8, TS[:3], 6, [0, 2], st, 6); (s.w / 'c.ckpt').unlink(missing_ok=True)
        res = s._resume(lambda ck: R.eq_extend(8, TS[:3], 6, [0, 2], st, 6, ckpt=ck), dict(e=1), 3)
        for k in ref:
            np.testing.assert_array_equal(res[k].numpy(), ref[k].numpy())

    def test_extension_equals_longer_run_of_same_chains(s):
        """Appending nrec blocks to ALL cells = one run with record 2 nrec (same stream): the continuation is exact."""
        res1, st = R.eq_curve('truth', None, 8, TS[:2], 6, 2, 4, 'f', return_state=True)
        ext = R.eq_extend(8, TS[:2], 6, [0, 1], st, 4)
        long_ = R.eq_curve('truth', None, 8, TS[:2], 6, 2, 8, 'f')
        comb = {k: st['acc'][k] + ext[k] for k in ('m2', 'm4', 'ma', 'ec')}
        np.testing.assert_allclose(acc_out(dict(comb, h1=st['acc']['m2'], h2=ext['m2'], q1=st['acc']['m4'], q2=ext['m4']), 8, (2, 6))['m2'],
                                   long_['m2'], rtol=1e-12)

    def test_saved_net_hash_independent_of_process(s):
        G_.atomic_torch_save(s.w / 'a' / 'n.pt', s.net.state_dict()); G_.atomic_torch_save(s.w / 'b' / 'n.pt', s.net.state_dict())
        s.assertEqual(G_.sha256(s.w / 'a' / 'n.pt'), G_.sha256(s.w / 'b' / 'n.pt'))
        sd = torch.load(s.w / 'a' / 'n.pt'); s.assertTrue(all(torch.equal(sd[k], v) for k, v in s.net.state_dict().items()))

    def test_checkpoint_of_other_identity_is_invalidated(s):
        ref = R.eq_curve('emu', s.net, 8, TS[:2], 6, 2, 4, 'q')
        with mock.patch.object(R, 'maybe_fault', _boom_at(3)):
            with s.assertRaises(_Boom):
                R.eq_curve('emu', s.net, 8, TS[:2], 6, 2, 4, 'q', ckpt=G_.Ckpt(s.w / 'c.ckpt', dict(net='A'), s.w, every_steps=2))
        res = R.eq_curve('emu', s.net, 8, TS[:2], 6, 2, 4, 'q', ckpt=G_.Ckpt(s.w / 'c.ckpt', dict(net='B'), s.w, every_steps=2))
        np.testing.assert_array_equal(res['m2'], ref['m2'])
        rec = (next((s.w / 'invalidated').glob('*')) / 'INVALIDATED.jsonl').read_text()
        s.assertIn('checkpoint identity differs', rec)

    def test_output_commit_and_corruption(s):
        f = s.w / 'o.npz'; ident = dict(a=1)
        G_.write_output(f, dict(x=np.arange(3)), ident)
        s.assertEqual(G_.check_output(f, ident), (True, 'ok'))
        s.assertFalse(G_.check_output(f, dict(a=2))[0])
        f.write_bytes(f.read_bytes()[:-5])
        s.assertFalse(G_.check_output(f, ident)[0]); s.assertFalse(G_.ensure_or_invalidate(f, ident, s.w)); s.assertFalse(f.exists())
        s.assertIn('file hash differs', (next((s.w / 'invalidated').glob('*')) / 'INVALIDATED.jsonl').read_text())
        G_.atomic_savez(f, x=np.arange(3)); s.assertEqual(G_.check_output(f, ident)[1], 'no sidecar (interrupted before commit)')


# ------------------------------------------------------------------------------------------------ N4-01 provenance
class TestProvenance(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.cfg = run_cfg(); s.out = make_out(s.td.name, s.cfg)
        fake_classical(s.cfg, s.out, {8: OK6, 12: OK6})
        for n in s.cfg['methods']:
            fake_select(s.cfg, s.out, n)

    def tearDown(s):
        s.td.cleanup()

    def test_changed_checkpoint_same_contract_refused(s):
        """Audit counterexample: a different checkpoint under the same contract id used to be accepted."""
        EQ.load_net(s.cfg, s.out, 'emu_s1')
        torch.manual_seed(99); other = new_emu(hidden=4, centre=0.98); torch.save(other.state_dict(), s.out / 'pred' / 'net_emu_s1.pt')
        with s.assertRaisesRegex(ProvenanceError, 'net file hash differs'):
            EQ.load_net(s.cfg, s.out, 'emu_s1')

    def test_manifest_fields_bound(s):
        for mut, msg in ((lambda c: c['methods']['emu_s1'].update(seed=7), 'seed differs'),
                         (lambda c: c['methods']['emu_s1']['selection'].update(lr=[0.1]), 'selection_cfg differs'),
                         (lambda c: c['methods']['emu_s1'].update(hidden=8), 'hidden differs')):
            c = json.loads(json.dumps(s.cfg)); mut(c)
            with s.assertRaisesRegex(ProvenanceError, msg):
                EQ.verify_net(c, s.out, 'emu_s1')
        with s.assertRaisesRegex(ProvenanceError, 'is not the registered'):
            EQ.verify_net(s.cfg, s.out, 'emu_s1', expected_sha='0' * 64)
        (s.out / 'contract' / 'contract.json').write_text(json.dumps(dict(cfg=dict(sizes=[8, 16, 24]), pilot=dict(centre=0.97), files={})))
        with s.assertRaisesRegex(ProvenanceError, 'different contract'):
            EQ.verify_net(s.cfg, s.out, 'emu_s1')

    def test_sidecar_records_actual_values_and_lock_refuses_stale(s):
        EQ.stage_kernels(s.cfg, s.out)
        sc = json.loads(G_.sidecar_of(s.out / 'pred' / 'emu_s1_L8.npz').read_text())['identity']
        s.assertEqual(sc['net_sha256'], G_.sha256(s.out / 'pred' / 'net_emu_s1.pt'))
        s.assertEqual((sc['chains'], sc['burn'], sc['nrec'], sc['Ts'], sc['rng']), (6, 2, 4, TS, ['roll', 'emu_s1', 8]))
        fake_select(s.cfg, s.out, 'emu_s1', seed_shift=5)          # re-selection after the rollout: consistent manifest, stale rollout
        with s.assertRaisesRegex(ProvenanceError, 'identity differs'):
            EQ.stage_lock(s.cfg, s.out, s.out / 'cfg_effective.json')
        EQ.stage_kernels(s.cfg, s.out)                              # recomputes only the stale emu_s1 rollouts
        EQ.stage_lock(s.cfg, s.out, s.out / 'cfg_effective.json')
        for st in (EQ.stage_kernels, EQ.stage_classical):
            with s.assertRaisesRegex(RuntimeError, 'refused after the lock'):
                st(s.cfg, s.out)
        with s.assertRaisesRegex(RuntimeError, 'refused after the lock'):
            EQ.stage_select(s.cfg, s.out)

    def _proto(s, **kw):
        c = dict(lock_note='t', smoke=True, eq_run=os.path.relpath(s.out, HERE), kernels={'emu': 'emu_s1', 'emu_s2': 'emu_s2'},
                 net_sha256={n: G_.sha256(s.out / 'pred' / f'net_{n}.pt') for n in ('emu_s1', 'emu_s2')},
                 protocols=[dict(name='hyst', kind='periodic', T_mid=.995, amp=.1, period=8, n_periods=3, rec_every=2, burn=2, window_start=1)],
                 eval=dict(sizes=[8], chains=6, burn=2), periodic={}, precal=dict(sizes=[8], chains=[6], n_rep=1, schedule=[3], accept_chains=6))
        c.update(kw); return c

    def test_protocol_requires_registered_hash_and_parent_lock(s):
        po = Path(s.td.name) / 'proto'; po.mkdir()
        bad = s._proto(net_sha256={'emu_s1': G_.sha256(s.out / 'pred' / 'net_emu_s1.pt')})
        with s.assertRaisesRegex(ProvenanceError, 'net_sha256 must register'):
            PP.stage_kernels(bad, po)
        wrong = s._proto(); wrong['net_sha256']['emu_s2'] = '1' * 64
        with s.assertRaisesRegex(ProvenanceError, 'is not the registered'):
            PP.stage_kernels(wrong, po)
        c = s._proto(); PP.stage_kernels(c, po)
        sc = json.loads(G_.sidecar_of(po / 'pred' / 'emu_hyst_L8.npz').read_text())['identity']
        s.assertEqual(sc['net_sha256'], c['net_sha256']['emu_s1'])
        with s.assertRaisesRegex(ProvenanceError, 'parent EQ LOCK.json'):
            PP.verify_parent(c)
        EQ.stage_kernels(s.cfg, s.out); EQ.stage_lock(s.cfg, s.out, s.out / 'cfg_effective.json')
        s.assertEqual(PP.verify_parent(c), G_.sha256(s.out / 'LOCK.json'))
        c2 = s._proto(); c2['net_sha256']['emu_s1'] = '2' * 64
        with s.assertRaisesRegex(ProvenanceError, 'EQ-locked net hash'):
            PP.verify_parent(c2)
        (s.out / 'pred' / 'eval_grid.json').write_text('{}')           # EQ predictions changed after its lock
        with s.assertRaisesRegex(RuntimeError, 'preflight failed'):
            PP.verify_parent(c)

    def test_compile_refused(s):
        c = json.loads(json.dumps(s.cfg)); c['methods']['emu_s1']['compile'] = True; p = Path(s.td.name) / 'c.json'; p.write_text(json.dumps(c))
        with s.assertRaisesRegex(RuntimeError, 'torch.compile is not adopted'):
            EQ.effective_cfg(p, Path(s.td.name) / 'o2')


# ------------------------------------------------------------------------------------------------ N4-01/07 decide
class TestDecide(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.root = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def test_score_without_lock_is_unverified(s):
        """Audit counterexample: score.json alone used to yield EMULATOR_BETTER."""
        cfg = dict(targets=dict(sizes=[128]), methods={f'emu_s{i}': {} for i in (1, 2, 3)}, score_ref='emu_s1')
        d = dict(delta=.5, ci95=[.2, .8], n_cells=5, method=1., ref=.5)
        (s.root / 'cfg_effective.json').write_text(json.dumps(cfg))
        (s.root / 'score.json').write_text(json.dumps(dict(deltas_vs_ref=dict(gpfss=dict(E_m2_L128=d)), integrity=dict(lock_sha256='x'))))
        r = decide.eq(s.root)
        s.assertEqual(r['E_m2_L128']['status'], decide.UNVERIFIED); s.assertFalse(r['integrity']['ok'])

    def test_finite_counts_and_binding(s):
        cases = {  # name: (gp at L12 [status, finite], expected L12 status kind, n_finite)
            'finite0': (([0] * 6, [False] * 6), 'insufficient', 0),
            'finite4': (([0] * 6, [True] * 4 + [False] * 2), 'insufficient', 4),
            'finite5': (([0] * 6, [True] * 5 + [False]), 'directional', 5),
            'outside1_finite5': (([1] + [0] * 5, [True] * 6), 'directional', 5),
            'outside2_finite4': (([1, 1] + [0] * 4, [True] * 6), 'insufficient', 4),
            'failed2_finite4': (([2, 2] + [0] * 4, [True] * 6), 'insufficient', 4),
        }
        for name, (gp12, kind, nf) in cases.items():
            with s.subTest(name):
                cfg, out, _ = full_run(s.root / name, {8: OK6, 12: gp12})
                r = decide.eq(out); st = r['E_m2_L12']['status']; sp = json.loads((out / 'score.json').read_text())['support']['L12']
                s.assertTrue(r['integrity']['ok']); s.assertEqual(sp['n_finite_both'], nf)
                if kind == 'insufficient':
                    s.assertEqual(st, 'insufficient_support'); s.assertEqual(r['E_U4_L12']['status'], 'insufficient_support')
                else:
                    s.assertNotIn(st, ('insufficient_support', decide.UNVERIFIED))
                if name == 'failed2_finite4':
                    s.assertEqual(sp['n_failed_in_support'], 2)
                    s.assertEqual(json.loads((out / 'score.json').read_text())['summary']['gpfss']['n_fail_L12']['point'], 2)   # penalty kept
                if name == 'finite0':   # the frozen scorer still gives a finite delta (penalty), the gate stops the claim
                    s.assertIsNotNone(json.loads((out / 'score.json').read_text())['deltas_vs_ref']['gpfss']['E_m2_L12']['delta'])
        # stale / tampered bindings on the last run
        sc = json.loads((out / 'score.json').read_text()); sc['deltas_vs_ref']['gpfss']['E_m2_L12']['delta'] = 9.
        (out / 'score.json').write_text(json.dumps(sc))
        s.assertEqual(decide.eq(out)['E_m2_L12']['status'], decide.UNVERIFIED)

    def test_truth_nonstationarity_combinations(s):
        L12 = {8: ['ok'] * 6}
        # one truth cell nonstationary in pass 1 AND after the extension -> unavailable -> 5 finite GP cells left of 6 -> ok
        cfg, out, st = full_run(s.root / 'a', {8: OK6, 12: OK6}, p1={**L12, 12: ['drift'] + ['ok'] * 5}, ext={**L12, 12: ['drift'] + ['ok'] * 5})
        sp = json.loads((out / 'score.json').read_text())['support']['L12']
        s.assertEqual((sp['n_truth_nonstationary'], sp['n_finite_both']), (1, 5)); s.assertNotEqual(decide.eq(out)['E_m2_L12']['status'], 'insufficient_support')
        # 5 finite GP cells, one of them on a truth cell that stays nonstationary -> 4 -> insufficient
        gp = ([0] * 6, [True] * 5 + [False])
        cfg, out, st = full_run(s.root / 'b', {8: OK6, 12: gp}, p1={**L12, 12: ['drift'] + ['ok'] * 5}, ext={**L12, 12: ['drift'] + ['ok'] * 5})
        s.assertEqual(json.loads((out / 'score.json').read_text())['support']['L12']['n_finite_both'], 4)
        s.assertEqual(decide.eq(out)['E_m2_L12']['status'], 'insufficient_support')
        # the same cell fixed by the one-time extension -> available again -> 5 -> directional token
        cfg, out, st = full_run(s.root / 'c', {8: OK6, 12: gp}, p1={**L12, 12: ['drift'] + ['ok'] * 5}, ext={**L12, 12: ['ok'] * 6})
        s.assertEqual(json.loads((out / 'score.json').read_text())['support']['L12']['n_finite_both'], 5)
        s.assertNotEqual(decide.eq(out)['E_m2_L12']['status'], 'insufficient_support')


# ------------------------------------------------------------------------------------------------ N4-03 truth state machine
class TestTruthExtension(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.root = Path(s.td.name)

    def tearDown(s):
        s.td.cleanup()

    def test_exactly_one_extension_second_failure_unavailable(s):
        p1 = {8: ['ok', 'drift', 'ok', 'ok', 'drift', 'ok'], 12: ['ok'] * 6}; ext = {8: ['ok', 'ok', 'ok', 'ok', 'drift', 'ok'], 12: ['ok'] * 6}
        cfg, out, st = full_run(s.root / 'x', {8: OK6, 12: OK6}, p1, ext)
        s.assertEqual(st.ext_calls, [(8, [1, 4])])                       # only L8, only the two nonstationary cells, once
        proc = json.loads((out / 'truth' / 'TRUTH_PROCEDURE.json').read_text())['sizes']['8']
        s.assertEqual((proc['extended_cells'], proc['unavailable_cells']), ([1, 4], [4]))
        t = dict(np.load(out / 'truth' / 'eq_L8.npz'))
        s.assertEqual(t['nrec_cell'].tolist(), [4, 8, 4, 4, 8, 4]); s.assertEqual(t['unavailable'].tolist(), [False] * 4 + [True, False])
        sc = json.loads((out / 'score.json').read_text())
        s.assertEqual(sc['truth_excluded_nonstationary']['L8'], [TS[4]])    # the frozen scorer gate excludes exactly the unavailable cell
        with s.assertRaisesRegex(RuntimeError, 'already finalized'):
            EQ.stage_truth(cfg, out)

    def test_decision_independent_of_method_outputs(s):
        p1 = {8: ['drift'] + ['ok'] * 5, 12: ['ok'] * 6}
        _, a, _ = full_run(s.root / 'a', {8: OK6, 12: OK6}, p1)
        _, b, _ = full_run(s.root / 'b', {8: OK6, 12: OK6}, p1, perturb_methods=True)
        da = json.loads((a / 'work' / 'truth' / 'extension_decision.json').read_text())
        db = json.loads((b / 'work' / 'truth' / 'extension_decision.json').read_text())
        s.assertEqual({L: v['extend_cells'] for L, v in da['sizes'].items()}, {L: v['extend_cells'] for L, v in db['sizes'].items()})
        s.assertEqual([c['status'] for c in da['sizes']['8']['cells']], [c['status'] for c in db['sizes']['8']['cells']])
        proc = json.loads((b / 'truth' / 'TRUTH_PROCEDURE.json').read_text())
        s.assertFalse([f for f in proc['files_opened_during_truth'] if '/pred/' in f and not f.endswith('eval_grid.json')])

    def test_decision_tampering_and_pass1_change_refused(s):
        cfg = run_cfg(); out = make_out(s.root / 't', cfg); fake_classical(cfg, out, {8: OK6, 12: OK6})
        for n in cfg['methods']:
            fake_select(cfg, out, n)
        EQ.stage_kernels(cfg, out); EQ.stage_lock(cfg, out, out / 'cfg_effective.json')
        p1 = {8: ['drift'] + ['ok'] * 5, 12: ['ok'] * 6}
        with synth(p1, {8: ['ok'] * 6, 12: ['ok'] * 6}):
            EQ.stage_truth_pass1(cfg, out); EQ.stage_truth_decide(cfg, out); EQ.stage_truth_decide(cfg, out)   # reproducible
            p = out / 'work' / 'truth' / 'extension_decision.json'; d = json.loads(p.read_text()); d['sizes']['8']['extend_cells'] = []
            p.write_text(json.dumps(d))
            with s.assertRaisesRegex(RuntimeError, 'differs from the recorded'):
                EQ.stage_truth_decide(cfg, out)


# ------------------------------------------------------------------------------------------------ N4-02 precal
class TestPrecal(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.root = Path(s.td.name)
        s.cfg = dict(eq_run=os.path.relpath(s.root / 'eqx', HERE), protocols=[dict(name='hyst', kind='periodic', T_mid=.995, amp=.1, period=8,
                     n_periods=24, rec_every=2, burn=2, window_start=8)], eval=dict(sizes=[8], chains=6, burn=2),
                     periodic=dict(min_cycles=3, delta_phase=.15), kernels={'emu': 'emu_s1'},
                     precal=dict(sizes=[8], chains=[3, 6], n_rep=2, schedule=[24, 36, 48], max_tries=3, accept_chains=6, verify_reps=2))
        s.calls = []

    def tearDown(s):
        s.td.cleanup()

    def fake_run(s, kind, model, L, p, ch, burn, label, ckpt=None, job=''):
        assert kind == 'truth'; s.calls.append(label); Tk, rec, ts = PP.PR.schedule(p)
        rs = np.random.RandomState(abs(hash(label)) % 2 ** 31)
        return dict(t=ts, T=Tk[rec], m=rs.rand(len(rec), ch).astype(np.float32), ec=-rs.rand(len(rec), ch).astype(np.float32))

    def fake_test(s, pass_n):
        return lambda t, T, m, ec, p, W, pcfg, rs: dict(passed=p['n_periods'] in pass_n and W[0] == p['window_start'], checks={'x': True})

    def precal(s, pass_n, out='pc'):
        return PP.stage_precal(s.cfg, s.root / out, run=s.fake_run, test=s.fake_test(pass_n))

    def test_first_candidate_succeeds(s):
        d = s.precal({24, 36, 48})
        s.assertEqual((d['status'], d['accepted']), ('accepted', dict(try_index=0, n_periods=24, window_start=8)))
        s.assertEqual(len(d['tries']), 1); s.assertEqual(d['verification']['results']['hyst_L8_ch6']['n'], 2)
        s.assertTrue(all(c.startswith(('precal|t0|n24', 'precal_verify|n24')) for c in s.calls)); s.assertEqual(len(set(s.calls)), len(s.calls))
        s.assertEqual(d['method_outputs_opened'], [])

    def test_last_candidate_succeeds(s):
        d = s.precal({48})
        s.assertEqual(d['accepted'], dict(try_index=2, n_periods=48, window_start=16)); s.assertEqual([t['accepted'] for t in d['tries']], [False, False, True])
        s.assertEqual(len({c.split('|')[1] for c in s.calls if c.startswith('precal|')}), 3)        # independent RNG label per try

    def test_all_fail_final_failure(s):
        d = s.precal(set())
        s.assertEqual((d['status'], d['accepted'], d['verification']), ('failed', None, None)); s.assertEqual(len(d['tries']), 3)
        cfg = dict(s.cfg, periodic_primary_status=PP.NOT_AVAILABLE_PRECAL)
        with s.assertRaisesRegex(RuntimeError, 'calibration failed'):
            PP.check_cfg(cfg, 'kernels')

    def test_rerun_deterministic_and_corrupt_or_missing_decision(s):
        d1 = s.precal({36}); n = len(s.calls); d2 = s.precal({36})
        s.assertEqual(d1['accepted'], d2['accepted']); s.assertEqual(len(s.calls), n)                # complete raw runs reused
        p = s.root / 'pc' / 'precal_decision.json'
        s.assertEqual(PP.verify_precal_decision(p, s.cfg)['accepted']['n_periods'], 36)
        raw = next((s.root / 'pc' / 'precal_raw').glob('*.npz')); b = raw.read_bytes(); raw.write_bytes(b[:-3])
        with s.assertRaisesRegex(ProvenanceError, 'missing or changed'):
            PP.verify_precal_decision(p, s.cfg)
        raw.write_bytes(b); good = p.read_text(); p.write_text(good[:-20])
        with s.assertRaisesRegex(ProvenanceError, 'unreadable'):
            PP.verify_precal_decision(p, s.cfg)
        d3 = s.precal({36})                      # N-2 (2026-10-20): an unreadable record is quarantined and recomputed from the raw runs
        s.assertEqual(d3['accepted'], d1['accepted']); s.assertEqual(json.loads(p.read_text())['accepted'], d1['accepted'])
        s.assertIn('precal decision: unreadable', ''.join(q.read_text() for q in (s.root / 'pc' / 'work').rglob('INVALIDATED.jsonl')))
        p.write_text(good)
        with s.assertRaisesRegex(ProvenanceError, 'missing'):
            PP.verify_precal_decision(s.root / 'none' / 'precal_decision.json', s.cfg)
        with s.assertRaisesRegex(RuntimeError, 'differs from the recorded'):
            s.precal({24})                                                                          # same folder, different outcome: refused

    def test_schedule_mismatch(s):
        s.precal({36}); p = s.root / 'pc' / 'precal_decision.json'
        c = json.loads(json.dumps(s.cfg)); c['precal']['schedule'] = [24, 48]; c['precal']['max_tries'] = 2
        with s.assertRaisesRegex(ProvenanceError, 'schedule'):
            PP.verify_precal_decision(p, c)
        c = gen_proto_cfg(s.cfg, p, s.root)                                                     # = finalize_cfg's generation
        s.assertEqual((c['protocols'][0]['n_periods'], c['protocols'][0]['window_start']), (36, 12)); PP.verify_precal_binding(c)   # consistent
        c['protocols'][0].update(n_periods=24, window_start=8)
        with s.assertRaisesRegex(ProvenanceError, 'differs from its generation|!= precal decision'):
            PP.verify_precal_binding(c)
        c['protocols'][0].update(n_periods=36, window_start=12)
        c['precal_decision']['sha256'] = '0' * 64
        with s.assertRaisesRegex(ProvenanceError, 'changed since'):
            PP.verify_precal_binding(c)
        with s.assertRaisesRegex(ValueError, 'strictly increasing'):
            PP.precal_schedule(dict(precal=dict(schedule=[36, 24], chains=[6], accept_chains=6)))

    def test_method_output_access_detected(s):
        (s.root / 'eqx' / 'pred').mkdir(parents=True); (s.root / 'eqx' / 'pred' / 'emu_s1_L128.npz').write_bytes(b'x')

        def peeking(*a, **k):
            open(s.root / 'eqx' / 'pred' / 'emu_s1_L128.npz', 'rb').read(); return s.fake_run(*a, **k)
        with s.assertRaisesRegex(ProvenanceError, 'method outputs were opened'):
            PP.stage_precal(s.cfg, s.root / 'pk', run=peeking, test=s.fake_test({24}))


# ------------------------------------------------------------------------------------------------ N4-05 runner
class TestRunner(unittest.TestCase):
    def setUp(s):
        s.td = tempfile.TemporaryDirectory(); s.d = Path(s.td.name); s.done = set(); s.runs = []

    def tearDown(s):
        s.td.cleanup()

    def job(s, jid, parents=(), fail=None):
        def run():
            s.runs.append(jid)
            if fail and fail():
                raise fail.exc
            s.done.add(jid)
        return Job(jid, run, lambda: jid in s.done, parents)

    def test_order_skip_and_stale_claim(s):
        jobs = [s.job('a'), s.job('b', ['a']), s.job('c', ['b'])]
        (s.d / 'st').mkdir(); (s.d / 'st' / 'b.claim').write_text(json.dumps(dict(job='b', host=os.uname().nodename, pid=999999999)))
        r = Runner(s.d / 'st', jobs, poll_s=.01).run()
        s.assertEqual(r['status'], 'complete'); s.assertEqual(s.runs, ['a', 'b', 'c'])
        ev = [json.loads(x) for x in (s.d / 'st' / 'events.jsonl').read_text().splitlines()]
        s.assertTrue(any(e['ev'] == 'stale_reclaimed' and e['job'] == 'b' for e in ev))
        Runner(s.d / 'st', jobs, poll_s=.01).run(); s.assertEqual(s.runs, ['a', 'b', 'c'])            # completed jobs are skipped

    def test_oom_retry_then_exhausted(s):
        n = [0]

        class F:
            exc = torch.cuda.OutOfMemoryError('CUDA out of memory (injected)')

            def __call__(self):
                n[0] += 1; return n[0] <= 1
        jobs = [s.job('a', fail=F()), s.job('b', ['a'])]
        r = Runner(s.d / 'st', jobs, max_retries=2, poll_s=.01).run(); s.assertEqual(r['status'], 'complete')
        rec = json.loads((s.d / 'st' / 'a.json').read_text()); s.assertEqual(rec['history'][0]['error']['type'], 'oom')

        class G:
            exc = RuntimeError('always')

            def __call__(self):
                return True
        jobs = [s.job('x', fail=G()), s.job('y', ['x'])]
        r = Runner(s.d / 'st2', jobs, max_retries=1, poll_s=.01).run()
        s.assertEqual((r['status'], r['exhausted']), ('blocked', ['x'])); s.assertEqual(s.runs.count('x'), 2)

    def test_live_claim_elsewhere_times_out(s):
        jobs = [s.job('a')]; (s.d / 'st').mkdir()
        (s.d / 'st' / 'a.claim').write_text(json.dumps(dict(job='a', host='otherhost', pid=1))); (s.d / 'st' / 'a.hb').write_text('x')
        r = Runner(s.d / 'st', jobs, poll_s=.01, max_wait_s=.1, stale_s=60).run()
        s.assertEqual(r['status'], 'timeout_waiting'); s.assertEqual(s.runs, [])


    def test_memory_admission_holds_gpu_jobs(s):
        jobs = [s.job('a'), Job('g', lambda: s.done.add('g'), lambda: 'g' in s.done, ['a'], kind='gpu')]
        r = Runner(s.d / 'st', jobs, poll_s=.01, max_wait_s=.1).run(admit=lambda j: j.kind != 'gpu')
        s.assertEqual(r['status'], 'timeout_waiting'); s.assertIn('a', s.done); s.assertNotIn('g', s.done)
        s.assertEqual(Runner(s.d / 'st', jobs, poll_s=.01).run(admit=lambda j: True)['status'], 'complete')


class TestSupportBlock(unittest.TestCase):
    def test_counts(s):
        gp = dict(status_L8=np.array([0, 0, 1, 2, 0, 0]), promised_L8=np.array([1, 1, 0, 1, 1, 1], bool),
                  m2_L8=np.array([.1, np.nan, .1, np.nan, .1, .1]), U4_L8=np.array([.5, .5, .5, np.nan, np.nan, .5]))
        b = EQ.support_block(gp, {'L8': ['stationary', 'stationary', 'stationary', 'stationary', 'stationary', 'nonstationary']}, [8])['L8']
        s.assertEqual((b['n_common'], b['n_finite_m2'], b['n_finite_U4'], b['n_finite_both'], b['n_outside_support'], b['n_failed_in_support'],
                       b['status']), (4, 2, 2, 1, 1, 1, 'insufficient_support'))


if __name__ == '__main__':
    unittest.main()
