"""CPU tests of G1 (backbone_j2_potts). Run:
    CUDA_VISIBLE_DEVICES= H2H_DEVICE=cpu OMP_NUM_THREADS=4 python -B tests/test_g1.py 2>&1 | tee tests_g1_cpu.log

A  TestPottsModels   bjplib.pmodels: budget, input/output widths, S3 invariance, translation equivariance, locality radius,
                     normalisation, sampler, training noise, determinism, training on contract data, resume of a rollout
B  TestTruthGuard    bjplib.truthguard in a subprocess: reference / result / pred files are refused, the rest is allowed
C  TestQueue         bjplib.jq: dependency order, bounded attempts, blocked dependants, STOP, dead-claim takeover
D  TestJ2EndToEnd    bq.py worker -> j2_mlb.py -> FROZEN mlb.py on the J2 SMOKE runs (protocol_j2/smoke; smoke reference,
                     read-only): select -> build -> i9roll -> lock -> score; guard logs; refusals
E  TestPottsEndToEnd bq.py worker -> pbb.py on the Potts SMOKE runs (potts/smoke_eq, potts/smoke_proto_r2; read-only)
R  TestRelocated    production on a copy at another root (copy_list.py files only, no reference), final on the original;
                   run_g1.sh refusal path in the copy; TestRelocatedPotts: the same for the Potts task
F  TestRealConfigs   the four real configs: checks pass, plans have the expected job counts, nothing is written
Everything the tests write goes to SCRATCH_tests/ inside this folder (wiped at start). The external smoke folders are
only read; their file lists and hashes are compared before / after (D, E). Numbers of D / E are plumbing only.
GPU-only checks (compiled MPNN vs eager on Potts shapes) are skipped on CPU: run this file on a free card before the freeze.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent; G1 = HERE.parent; NEXT = G1.parent
sys.path.insert(0, str(G1))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import bjplib  # noqa: E402
from bjplib import jq  # noqa: E402
from bjplib import pmodels as PM  # noqa: E402
from pottslib import rollout as R  # noqa: E402
from pottslib import guard as G_  # noqa: E402
from pottslib.contract import Contract  # noqa: E402
from pottslib.emu import PottsEmu  # noqa: E402
from pottslib.sim import DEV, NCAT, PERM_OUT, PERMS, encode, frac_of  # noqa: E402
from h2hlib import kernels as K  # noqa: E402

PY = sys.executable
SCR = G1 / 'SCRATCH_tests'
TINY = {'dilres': dict(family='dilres', width=6, dilations=[1, 2, 1]), 'mpnn': dict(family='mpnn', width=6, steps=2)}
REAL = {'dilres': dict(family='dilres', width=28, dilations=[1, 2, 4, 8, 4, 2, 1]), 'mpnn': dict(family='mpnn', width=32, steps=7, compile=False)}
ENV = dict(os.environ, H2H_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'), BJP_ALLOW_CPU='1')
J2_C = NEXT / 'protocol_j2' / 'smoke' / 'C'
J2_I9 = NEXT / 'protocol_j2' / 'smoke' / 'smoke_I9_1792365350'
P_EQ = NEXT / 'potts' / 'smoke_eq'
P_PR = NEXT / 'potts' / 'smoke_proto_r2'
NO_SMOKE_J2 = 'J2 smoke runs (protocol_j2/smoke) not released'
NO_SMOKE_POTTS = 'Potts smoke runs (potts/smoke_eq, potts/smoke_proto_r2) not released'
NO_COPY = 'cluster operations code not released (copy_list.py)'
HAVE_CONTRACTS = all((NEXT / 'protocol_j2' / 'C_OUT' / f's{k}' / 'contract' / 'contract.json').exists() for k in (0, 1, 2)) and \
    (NEXT / 'potts' / 'MAIN_OUT_eq' / 'contract' / 'contract.json').exists()
NO_CONTRACT = 'contract data of the J2 = 0.5 and Potts data sets (protocol_j2/C_OUT/s*/contract, potts/MAIN_OUT_eq/contract) not released'


def tree(d):
    """{relative path: (size, mtime_ns)} of a folder (cheap fingerprint: nothing added, removed or rewritten)."""
    d = Path(d); return {str(p.relative_to(d)): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(d.rglob('*')) if p.is_file()}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(args, **kw):
    return subprocess.run([PY, '-B'] + [str(a) for a in args], capture_output=True, text=True, env=kw.pop('env', ENV), **kw)


def mk(fam, noise=0., seed=0, arch=None):
    torch.manual_seed(seed); return PM.build(arch or TINY[fam], noise, 0.98)


def gen(seed):
    return torch.Generator(device=DEV).manual_seed(seed)


def ri(hi, shape, g):
    return torch.randint(0, hi, shape, generator=g, device=DEV)


# float32 comparisons: exact on CPU up to rounding; on CUDA the convolutions use TF32 (the declared N3 runtime flags), so
# symmetry / shift identities hold only to ~1e-3 there. float64 checks and exact-zero locality checks are device-independent.
TOL = 2e-5 if not DEV.startswith('cuda') else 3e-3
PERM_OUT_T = [torch.as_tensor(p, device=DEV) for p in PERM_OUT]


def perm_codes(c, g):
    return PERM_OUT_T[g][c]


class TestPottsModels(unittest.TestCase):
    """Runs on CPU (H2H_DEVICE=cpu) and on a GPU (default device). Fixture: potts/smoke_eq/contract."""

    def test_budget_widths_radius(s):
        ref = PM.emulator_params('AR4-RF5', 64); s.assertEqual(PM.CIN, 12)
        for fam, rad in (('dilres', 22), ('mpnn', 7)):
            m = mk(fam, arch=REAL[fam]); rel = m.n_params / ref
            print(f'  {fam}: {m.n_params} parameters = {rel:.3f} x PottsEmu AR4-RF5 ({ref}); radius {m.radius}')
            s.assertLess(abs(rel - 1), .25); s.assertEqual(m.radius, rad); s.assertEqual(m.hist, 1); s.assertEqual(m.ar, 4)
            first = m.net.k.enc if fam == 'dilres' else m.net.k.enc1
            s.assertEqual(first.in_channels, 12); s.assertEqual(m.net.k.dec[-1].out_channels, NCAT)
            s.assertEqual(first.in_channels, PottsEmu(hist=1, rf=5, ar=4, hidden=64).net[0].in_channels)

    def test_s3_invariance_and_translation(s):
        """float64 (no TF32 on any device): exact symmetries hold to 1e-10; an odd shift (the 4 colours move) changes the NLL."""
        for fam in TINY:
            m = mk(fam).double(); m.eval(); g = gen(1)
            c = ri(NCAT, (3, 1, 8, 8), g); y = ri(NCAT, (3, 8, 8), g); T = torch.tensor([.9, 1., 1.1], device=DEV, dtype=torch.float64)
            with torch.no_grad():
                a = m.nll_per_chain(encode(c).double(), T, y)
                for gi in range(len(PERMS)):
                    b = m.nll_per_chain(encode(perm_codes(c, gi)).double(), T, perm_codes(y, gi)); s.assertLess(float((a - b).abs().max()), 1e-10, (fam, gi))
                b = m.nll_per_chain(encode(c.roll((2, 4), (2, 3))).double(), T, y.roll((2, 4), (1, 2))); s.assertLess(float((a - b).abs().max()), 1e-10, fam)
                b = m.nll_per_chain(encode(c.roll(1, 3)).double(), T, y.roll(1, 2))
                s.assertGreater(float((a - b).abs().max()), 1e-6, fam)

    def test_locality_radius(s):
        for fam in TINY:
            m = mk(fam); m.eval(); rad = m.radius; l = 16; g = gen(2)
            c = ri(NCAT, (2, 1, l, l), g); T = torch.tensor([.95, 1.05], device=DEV); c2 = c.clone(); c2[:, 0, 5, 7] = (c2[:, 0, 5, 7] + 3) % NCAT
            m0, known, oh = m.stages(l)[0]; V = torch.zeros(2, 3, l, l, device=DEV)
            with torch.no_grad():
                d = (m(frac_of(c), T, V, known, oh) - m(frac_of(c2), T, V, known, oh)).abs().amax((0, 1)).cpu()
            ii, jj = torch.meshgrid(torch.arange(l), torch.arange(l), indexing='ij')
            dist = torch.maximum(torch.minimum((ii - 5) % l, (5 - ii) % l), torch.minimum((jj - 7) % l, (7 - jj) % l))
            s.assertEqual(float(d[dist > rad].max()), 0., fam); s.assertGreater(float(d[dist == rad].max()), 0., fam)

    def test_normalisation_l2(s):
        """sum over all 15^4 next frames of exp(-joint NLL) = 1 (staged model, l = 2)."""
        for fam in TINY:
            m = mk(fam); m.eval(); n = NCAT ** 4
            idx = torch.arange(n, device=DEV); y = torch.stack([(idx // NCAT ** k) % NCAT for k in range(4)], 1).view(n, 2, 2)
            c = ri(NCAT, (1, 1, 2, 2), gen(3)).expand(n, 1, 2, 2); T = torch.full((n,), 1.02, device=DEV)
            with torch.no_grad():
                tot = float(torch.exp(-4 * m.nll_per_chain(encode(c), T, y).double()).sum())
            s.assertAlmostEqual(tot, 1., delta=2e-4 if TOL < 1e-4 else 2e-3, msg=fam)

    def test_sampler_matches_first_stage_distribution(s):
        for fam in TINY:
            m = mk(fam); m.eval(); B = 8000; g = gen(4)
            c = ri(NCAT, (1, 1, 4, 4), g).expand(B, 1, 4, 4).contiguous(); T = torch.full((B,), .99, device=DEV)
            y = m.step_codes(c, T, g); m0, known, oh = m.stages(4)[0]
            with torch.no_grad():
                pr = torch.softmax(m(frac_of(c[:1]), T[:1], torch.zeros(1, 3, 4, 4, device=DEV), known, oh), 1)[0, :, 0, 0]   # site (0, 0) is in stage 0
            s.assertEqual(float(m0.reshape(4, 4)[0, 0]), 1.)
            emp = torch.bincount(y[:, 0, 0], minlength=NCAT).float() / B
            s.assertLess(float(.5 * (emp - pr).abs().sum()), .04, fam)
            s.assertTrue(0 <= int(y.min()) and int(y.max()) < NCAT)
            s.assertTrue(torch.equal(m.step(encode(c[:5]), T[:5], gen(9)), encode(m.step_codes(c[:5], T[:5], gen(9)))))

    def test_chunked_checkpointing_same_gradient(s):
        """exec.train_ckpt_sites: same loss and gradient (float64), smaller chunks only change memory."""
        for fam in TINY:
            g = gen(11); c = ri(NCAT, (10, 1, 8, 8), g); y = ri(NCAT, (10, 8, 8), g)
            T = torch.linspace(.9, 1.1, 10, dtype=torch.float64, device=DEV); res = []
            for n in (0, 64 * 3):                                     # off; chunks of 3 chains (l = 8 -> 64 sites per chain)
                m = mk(fam).double(); m.train_ckpt_sites = n; m.train()
                loss = m.nll(encode(c).double(), T, y); loss.backward()
                res.append((float(loss), torch.cat([q.grad.flatten() for q in m.parameters()])))
            s.assertAlmostEqual(res[0][0], res[1][0], places=12); s.assertLess(float((res[0][1] - res[1][1]).abs().max()), 1e-10, fam)

    def test_chunked_evaluation_same_values(s):
        """exec.max_sites (PottsEmu.MAX_SITES; evaluation without gradient: validation NLL, rollout_val, rollouts): chunked
        logits and NLL equal the unchunked ones (float64)."""
        for fam in TINY:
            g = gen(12); c = ri(NCAT, (10, 1, 8, 8), g); y = ri(NCAT, (10, 8, 8), g); T = torch.linspace(.9, 1.1, 10, dtype=torch.float64, device=DEV)
            m = mk(fam).double(); m.eval(); out = []
            for ms in (1 << 18, 64 * 3):                              # default (one chunk here); chunks of 3 chains
                m.MAX_SITES = ms
                with torch.no_grad():
                    out.append(m.nll_per_chain(encode(c).double(), T, y))
            s.assertLess(float((out[0] - out[1]).abs().max()), 1e-12, fam)

    def test_noise_only_in_training(s):
        for fam in TINY:
            a = mk(fam, 0.); b = mk(fam, .5); b.load_state_dict(a.state_dict()); g = gen(5)
            c = ri(NCAT, (4, 1, 8, 8), g); y = ri(NCAT, (4, 8, 8), g); T = torch.full((4,), 1., device=DEV)
            a.eval(); b.eval()
            with torch.no_grad():
                s.assertEqual(float(a.nll(encode(c), T, y)), float(b.nll(encode(c), T, y)))
                b.train(); torch.manual_seed(0); n1 = float(b.nll(encode(c), T, y)); a.train(); s.assertNotEqual(n1, float(a.nll(encode(c), T, y)))
            torch.manual_seed(0); big = encode(torch.zeros(1, 1, 200, 200, dtype=torch.long, device=DEV)); frac = float((b.corrupt(big) != big).float().mean())
            s.assertAlmostEqual(frac, .5 * 14 / 15, delta=.01)
            b.eval(); s.assertTrue(torch.equal(b.corrupt(big), big))

    @unittest.skipUnless((P_EQ / 'contract' / 'contract.json').exists(), NO_SMOKE_POTTS)
    def test_training_deterministic_and_loss_decreases(s):
        C = Contract(P_EQ / 'contract'); data = C.training_data([16], quench=True)
        data = [(fr[:40, ::6], T[::6], kind) for fr, T, kind in data]          # small subset: plumbing only
        for fam in TINY:
            sd = []
            for _ in range(2):
                torch.manual_seed(7); m = PM.build(TINY[fam], .02, float(C.meta['pilot']['centre'])); h = K.train_kernel(m, data, 12, 7, lr=5e-3); sd.append((m.state_dict(), h))
            if not DEV.startswith('cuda'):   # CPU: bitwise
                s.assertEqual(sd[0][1], sd[1][1]); s.assertTrue(all(torch.equal(sd[0][0][k], sd[1][0][k]) for k in sd[0][0]), fam)
            else:   # CUDA: N3's declared runtime (cudnn_deterministic False, deterministic_algorithms False) - not bitwise; close
                s.assertLess(max(abs(x - y) for x, y in zip(sd[0][1], sd[1][1])), 1e-3, fam)
                s.assertLess(max(float((sd[0][0][k] - sd[1][0][k]).abs().max()) for k in sd[0][0]), 1e-3, fam)
            torch.manual_seed(7); m = PM.build(TINY[fam], 0., float(C.meta['pilot']['centre'])); h = K.train_kernel(m, data, 40, 7, lr=5e-3)
            print(f'  {fam}: training loss {np.mean(h[:5]):.3f} -> {np.mean(h[-5:]):.3f} (40 iterations, contract subset)')
            s.assertLess(np.mean(h[-5:]), np.mean(h[:5]) - .05, fam)
            m2 = PM.build(TINY[fam], 0., 1.0); m2.load_state_dict(m.state_dict()); s.assertAlmostEqual(float(m2.centre), float(C.meta['pilot']['centre']), places=6)

    def test_rollout_resume_bitwise(s):
        """An interrupted + resumed protocol rollout equals the uninterrupted one (pottslib.rollout with a PottsBackbone)."""
        p = dict(name='hyst', kind='periodic', T_mid=.995, amp=.1096, period=8, n_periods=4, rec_every=2, burn=4, window_start=1)
        for fam in TINY:
            m = mk(fam); m.eval(); ref = R.run_protocol('emu', m, 8, p, 5, 4, 'tg1')
            again = R.run_protocol('emu', m, 8, p, 5, 4, 'tg1'); s.assertTrue(all(np.array_equal(ref[k], again[k]) for k in ref))
            wk = SCR / 'resume' / fam; shutil.rmtree(wk, ignore_errors=True); ident = dict(test='resume', fam=fam)
            old = R.maybe_fault

            def boom(point, job='', k=None):
                if k == 9:
                    raise KeyboardInterrupt
            try:
                R.maybe_fault = boom
                with s.assertRaises(KeyboardInterrupt):
                    R.run_protocol('emu', m, 8, p, 5, 4, 'tg1', ckpt=G_.Ckpt(wk / 'c.ckpt', ident, wk, 900., 3, 'j'))
            finally:
                R.maybe_fault = old
            ck = G_.Ckpt(wk / 'c.ckpt', ident, wk, 900., 3, 'j'); s.assertEqual(ck.load()['k'], 9)
            res = R.run_protocol('emu', m, 8, p, 5, 4, 'tg1', ckpt=ck)
            s.assertTrue(all(np.array_equal(ref[k], res[k]) for k in ref), fam)

    @unittest.skipUnless(DEV.startswith('cuda'), 'needs a CUDA GPU (compiled MPNN on Potts shapes)')
    def test_compiled_mpnn_matches_eager(s):
        a = mk('mpnn', arch=dict(REAL['mpnn'], compile=False)); b = mk('mpnn', arch=dict(REAL['mpnn'], compile=True)); b.load_state_dict(a.state_dict()); a.eval(); b.eval()
        s.assertEqual(list(a.state_dict()), list(b.state_dict()))
        for l in (8, 12, 32):
            g = torch.Generator(device=DEV).manual_seed(l)
            c = torch.randint(0, NCAT, (16, 1, l, l), generator=g, device=DEV); y = torch.randint(0, NCAT, (16, l, l), generator=g, device=DEV); T = torch.full((16,), 1., device=DEV)
            with torch.no_grad():
                s.assertLess(float((a.nll_per_chain(encode(c), T, y) - b.nll_per_chain(encode(c), T, y)).abs().max()), 1e-3, l)


GUARD_SCRIPT = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
import bjplib
from bjplib import truthguard
nxt = bjplib.NEXT; pr = nxt / 'potts' / 'MAIN_OUT_proto'; eq = nxt / 'potts' / 'MAIN_OUT_eq'; i9 = nxt / 'protocol_j2' / 'I9_OUT_s0'
log = sys.argv[2]; link = os.path.join(log, 'link_to_reference.npz')
if not os.path.islink(link):
    os.symlink(str(pr / 'truth' / 'truth_hyst_L128.npz'), link)
truthguard.install(nxt, ext_runs=[eq, pr, i9], pred_closed=[eq, pr, i9], log_dir=log, stage='test')
import numpy as np
res = {}
def attempt(name, f):
    try:
        f(); res[name] = 'opened'
    except PermissionError as e:
        res[name] = 'refused'
attempt('truth_npz', lambda: open(pr / 'truth' / 'truth_hyst_L128.npz', 'rb').close())
attempt('truth_npz_numpy', lambda: np.load(str(i9 / 'truth' / 'truth_hyst_L128.npz')))
attempt('truth_pilot', lambda: open(i9 / 'truth' / 'pilot_hyst_L128.npz', 'rb').close())
attempt('truth_via_symlink', lambda: open(link, 'rb').close())
attempt('truth_relative', lambda: (os.chdir(str(pr)), open('truth/truth_hyst_L128.npz', 'rb').close()))
attempt('truth_of_another_study', lambda: open(nxt / 'driven_xi_long' / 'OUT' / 'truth' / 'P1600_L128.npz', 'rb').close())
attempt('ext_score', lambda: open(pr / 'score.json').close())
attempt('ext_decision', lambda: open(i9 / 'prereg_decision.json').close())
attempt('ext_pred', lambda: open(pr / 'pred' / 'emu_hyst_L128.npz', 'rb').close())
attempt('eq_pred_net', lambda: open(eq / 'pred' / 'net_emu_s1.pt', 'rb').close())
attempt('truth_manifest', lambda: open(pr / 'truth' / 'TRUTH_MANIFEST.json').close())
attempt('ext_cfg', lambda: open(pr / 'cfg_effective.json').close())
attempt('ext_lock', lambda: open(pr / 'LOCK.json').close())
attempt('contract', lambda: open(eq / 'contract' / 'contract.json').close())
attempt('listing_truth_dir', lambda: os.listdir(pr / 'truth'))
res['state'] = truthguard.state()
print(json.dumps(res))
'''


class TestTruthGuard(unittest.TestCase):
    @unittest.skipUnless(all((NEXT / 'potts' / f).exists() for f in ('MAIN_OUT_proto/truth/TRUTH_MANIFEST.json', 'MAIN_OUT_proto/LOCK.json',
                                                                        'MAIN_OUT_proto/cfg_effective.json', 'MAIN_OUT_eq/contract/contract.json')),
                         'reference runs of the Potts study (potts/MAIN_OUT_proto truth and lock, potts/MAIN_OUT_eq contract) not released')
    def test_guard(s):
        d = SCR / 'guard'; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        (d / 'g.py').write_text(GUARD_SCRIPT)
        r = run([d / 'g.py', G1, d]); s.assertEqual(r.returncode, 0, r.stderr[-2000:]); res = json.loads(r.stdout.strip().splitlines()[-1])
        refused = ['truth_npz', 'truth_npz_numpy', 'truth_pilot', 'truth_via_symlink', 'truth_relative', 'truth_of_another_study', 'ext_score',
                   'ext_decision', 'ext_pred', 'eq_pred_net']
        opened = ['truth_manifest', 'ext_cfg', 'ext_lock', 'contract', 'listing_truth_dir']
        print('  guard:', {k: v for k, v in res.items() if k != 'state'})
        for k in refused:
            s.assertEqual(res[k], 'refused', k)
        for k in opened:
            s.assertEqual(res[k], 'opened', k)
        s.assertEqual(res['state']['refused'], len(refused))
        s.assertEqual(len((d / 'guard_refused.jsonl').read_text().splitlines()), len(refused))
        s.assertEqual(json.loads((d / 'guard_runs.jsonl').read_text().splitlines()[-1])['refused'], len(refused))


class TestQueue(unittest.TestCase):
    """bjplib.jq: order, claims on storage clocks, fencing, memory admission and the GPU fault policy
    (docs/GPU_FAULT_POLICY.md). Distinct cards are simulated with card_override (one machine, no GPU used:
    the jobs are tiny Python commands; CUDA_VISIBLE_DEVICES of a 'GPU' worker only reaches those commands)."""

    def setUp(s):
        s.out = SCR / 'queue' / s._testMethodName; shutil.rmtree(s.out, ignore_errors=True); s.out.mkdir(parents=True); s.cards = s.out / 'cards'

    def job(s, jid, deps=(), fail=False, gpu=False, code=None, mem=None):
        mark = s.out / f'{jid}.mark'
        code = code or ('import sys; sys.exit(1)' if fail else f"import time; open(r'{mark}', 'a').write(str(time.time_ns()) + chr(10))")
        return dict(id=jid, kind='t', argv=[PY, '-c', code], check=[PY, '-c', f"import os, sys; sys.exit(0 if os.path.exists(r'{mark}') else 3)"],
                    deps=list(deps), gpu=gpu, mem_GiB=mem)

    def worker(s, **kw):
        return jq.Worker(s.out, gpu='cpu', poll_s=.05, idle_exit=True, env=ENV, log=lambda *a: None, cards_dir=s.cards, **kw)

    def gworker(s, uuid, **kw):
        env = {k: v for k, v in ENV.items() if k != 'BJP_ALLOW_CPU'}
        return jq.Worker(s.out, gpu='0', poll_s=.05, idle_exit=True, env=env, log=lambda *a: None, busy_check=False, cards_dir=s.cards,
                         card_override=dict(ip='10.9.9.9', uuid=uuid), **kw)

    def attempts(s, jid):
        return json.loads((s.out / 'queue' / 'attempts' / f'{jid}.json').read_text())

    def test_order_and_done(s):
        jq.write_plan(s.out, [s.job('a'), s.job('b', ['a']), s.job('c', ['a', 'b'])])
        s.assertEqual(s.worker().loop(), 0); st = jq.status(s.out); s.assertEqual(st['counts']['done'], 3)
        t = {j: int((s.out / f'{j}.mark').read_text().split()[0]) for j in 'abc'}; s.assertTrue(t['a'] < t['b'] < t['c'])
        s.assertEqual(s.worker().loop(), 0); s.assertEqual(len((s.out / 'a.mark').read_text().split()), 1)      # nothing re-run
        with s.assertRaises(RuntimeError):
            jq.write_plan(s.out, [s.job('a')])                                                              # another plan is refused

    def test_cpu_jobs_bounded_attempts_and_blocked_dependants(s):
        jq.write_plan(s.out, [s.job('a', fail=True), s.job('b', ['a']), s.job('c', ['b']), s.job('d')])
        s.assertEqual(s.worker(max_attempts=2).loop(), 2); st = jq.status(s.out)
        s.assertEqual(st['failed'], ['a']); s.assertEqual(st['states']['d'], 'done'); s.assertEqual(st['states']['c'], 'pending')
        s.assertEqual(len(s.attempts('a')), 2)

    def test_storage_clock(s):
        q = s.out / 'queue'; q.mkdir(exist_ok=True); f = q / 'x'
        jq.touch_new(f, 'same'); m1 = f.stat().st_mtime; time.sleep(1.2); jq.touch_new(f, 'same'); m2 = f.stat().st_mtime
        s.assertGreater(m2, m1)                                       # same content, new file: new storage mtime
        n = jq.storage_now(q); s.assertLess(abs(n - os.stat(next((q / 'clock').iterdir())).st_mtime), 1e-6)

    def test_claims_stop_and_takeover(s):
        jq.write_plan(s.out, [s.job('a'), s.job('b'), s.job('c'), s.job('g', gpu=True)])
        q = s.out / 'queue'; (q / 'STOP').write_text('x')
        s.assertEqual(s.worker().loop(), 0); s.assertFalse((s.out / 'a.mark').exists()); (q / 'STOP').unlink()
        w = s.worker()
        mk = lambda jid, **st: ((q / 'claims' / jid).mkdir(parents=True), jq._wjson(q / 'claims' / jid / 'state.json', dict(token='old', state='running', **st)),
                                jq.touch_new(q / 'claims' / jid / 'hb', 'old'))
        mk('a', site=w.site, host=jq.HOST, boot=jq.BOOT, pid=2 ** 22 + 12345)            # this host, pid gone -> taken over
        mk('b', site='othersite', host=jq.HOST, boot='x', pid=1)                          # same hostname, other site, fresh hb -> untouched
        mk('c', site='othersite', host='h', boot='x', pid=1)                              # other site, heartbeat 2 h old (storage clock) -> stale
        old = (q / 'claims' / 'c' / 'hb').stat().st_mtime - 7200; os.utime(q / 'claims' / 'c' / 'hb', (old, old))
        cpu_only = jq.Worker(s.out, gpu='cpu', poll_s=.05, idle_exit=True, env={k: v for k, v in ENV.items() if k != 'BJP_ALLOW_CPU'},
                             log=lambda *a: None, cards_dir=s.cards)
        s.assertEqual(cpu_only.loop(), 3)
        s.assertTrue((s.out / 'a.mark').exists()); s.assertFalse((s.out / 'b.mark').exists()); s.assertTrue((s.out / 'c.mark').exists())
        s.assertFalse((s.out / 'g.mark').exists())                                       # a GPU job is never run by a CPU worker
        dead = sorted(p.name.split('.')[0] for p in (q / 'claims_dead').iterdir()); s.assertEqual(dead, ['a', 'c'])
        s.assertTrue(all((p / 'TAKEOVER.json').exists() for p in (q / 'claims_dead').iterdir()))  # takeover record moves with the old claim
        s.assertEqual(len(list((q / 'takeover').iterdir())), 2)                                   # one generation marker per takeover
        s.assertEqual(jq.gpu_hours(s.out), 0.)

    def test_heartbeat_and_fencing(s):
        hb_code = ("import os, time, json; d = os.path.dirname(os.environ['BJP_CLAIM_STATE']); a = os.stat(d + '/hb').st_mtime; time.sleep(2.5); "
                   f"b = os.stat(d + '/hb').st_mtime; open(r'{s.out / 'h.mark'}', 'w').write(json.dumps([a, b, os.environ['BJP_CARD']]))")
        jq.write_plan(s.out, [s.job('h', code=hb_code), dict(s.job('k', code='import time; time.sleep(60)'), kind='slow')])
        w = s.worker(hb_s=0.5, kinds=['t']); s.assertEqual(w.loop(), 2)                 # 2: job k (other kind) left
        a, b, card = json.loads((s.out / 'h.mark').read_text()); s.assertGreater(b, a); s.assertTrue(card.startswith('cpu:'))
        # fencing: the claim of the running job 'k' is replaced by another token -> the worker kills ITS OWN child, records nothing
        w2 = s.worker(hb_s=0.3); tok = w2.claim('k'); job = [j for j in jq.load_plan(s.out) if j['id'] == 'k'][0]
        import threading
        threading.Timer(1.0, lambda: jq._wjson(s.out / 'queue' / 'claims' / 'k' / 'state.json', dict(token='thief', state='running'))).start()
        t0 = time.time(); r = w2.run_job(job, tok); dt = time.time() - t0
        s.assertIsNone(r); s.assertLess(dt, 10); s.assertFalse((s.out / 'queue' / 'attempts' / 'k.json').exists()); s.assertFalse(w2.is_done('k'))
        w2.release('k', tok); s.assertTrue((s.out / 'queue' / 'claims' / 'k').exists())           # not ours any more: not released

    def test_memory_admission(s):
        jq.write_plan(s.out, [s.job('big', gpu=True, mem=30)])
        s.assertEqual(s.gworker('SMALL', card_gib=23.6).loop(), 3); s.assertFalse((s.out / 'big.mark').exists())
        s.assertEqual(s.gworker('LARGE', card_gib=47.4).loop(), 0); s.assertTrue((s.out / 'big.mark').exists())

    def test_gpu_fault_policy(s):
        """Strikes only for card causes; job causes give no strike; never twice on one card; give-up after 3 cards."""
        cuda = "import sys; print('RuntimeError: CUDA error: an illegal memory access was encountered'); sys.exit(1)"
        xm = s.out / 'x.mark'
        good_only = f"import os, sys; c = os.environ['BJP_CARD']; ok = c.endswith(':GOOD'); ok and open(r'{xm}', 'w').write(c); sys.exit(0 if ok else 1)"
        jq.write_plan(s.out, [s.job('x', gpu=True, code=good_only),                                            # fails (other) except on card GOOD
                              s.job('p1', gpu=True, fail=True), s.job('p2', gpu=True, fail=True),             # Python-type failures (cause other)
                              s.job('c1', gpu=True, code=cuda), s.job('c2', gpu=True, code=cuda)])             # card causes
        A = s.gworker('A')
        s.assertEqual(A.loop(), jq.EXIT_QUARANTINED)                 # x, p1, p2 fail (other: no strike), c1, c2 (cuda: strikes) -> quarantined
        ca = {j: [a['cause'] for a in s.attempts(j)] for j in ('p1', 'p2', 'c1', 'c2')}
        s.assertEqual(ca, {'p1': ['other'], 'p2': ['other'], 'c1': ['cuda'], 'c2': ['cuda']})
        s.assertEqual(sorted(j for _, j in A.strikes()), ['c1', 'c2'])
        s.assertEqual(s.gworker('A').loop(), jq.EXIT_QUARANTINED)     # a new worker of card A refuses while the file exists
        B = s.gworker('B'); r = B.loop()                              # p1, p2 fail (other); c1, c2 fail (cuda) -> B quarantined too
        G = s.gworker('GOOD'); G.loop()
        s.assertTrue(G.is_done('x')); s.assertEqual(json.loads((s.out / 'queue' / 'done' / 'x.json').read_text())['card']['uuid'], 'GOOD')
        fp = json.loads((s.out / 'queue' / 'failed' / 'p1.json').read_text())
        s.assertIn('3 distinct cards', fp['rule']); s.assertEqual([a['uuid'] for a in fp['attempts']], ['A', 'B', 'GOOD'])
        for j in ('p1', 'p2', 'c1', 'c2', 'x'):                       # never two attempts of one job on one card
            c = [a['card'] for a in s.attempts(j)] if (s.out / 'queue' / 'attempts' / f'{j}.json').exists() else []
            s.assertEqual(len(c), len(set(c)), j)
        s.assertTrue(G.strikes() and all(j in ('c1', 'c2') for _, j in G.strikes()))   # GOOD: strikes only from the cuda jobs
        s.assertTrue(all(e.get('uuid') for e in jq.events(s.out) if e.get('kind') == 't'))
        jq.release_card(s.cards, A.card['key'], 'test: checked'); s.assertFalse(A.qfile.exists())
        s.assertEqual(s.gworker('A').loop(), 2); s.assertFalse(A.qfile.exists())   # nothing left for A; counting restarted, no new quarantine

    def test_nonfinite_reproduced_or_not(s):
        """Non-finite on card A, finite on card B: A gets a strike (card fault). Non-finite on two cards: exit 78 = diverged, no strike."""
        flip = s.out / 'flip'
        code_once = f"import os, sys; p = r'{flip}'; first = not os.path.exists(p); open(p, 'a').write('x'); " \
                    f"(sys.exit(77) if first else open(r'{s.out / 'nf.mark'}', 'w').write('ok'))"
        cnt = s.out / 'dv.cnt'   # like a real stage: non-finite output is moved aside (no check file); on the second card: exit 78 with outputs
        div = f"import os, sys; open(r'{cnt}', 'a').write('x'); n = len(open(r'{cnt}').read()); n > 1 and open(r'{s.out / 'dv.mark'}', 'w').write('d'); sys.exit(77 if n == 1 else 78)"
        jq.write_plan(s.out, [s.job('nf', gpu=True, code=code_once), s.job('dv', gpu=True, code=div)])
        A = s.gworker('A'); A.loop()                                  # nf: 77; dv: 77 -> both unresolved, no strike yet
        s.assertEqual(A.strikes(), set())
        B = s.gworker('B'); B.loop()                                  # nf: finite (done) -> A's nf counts; dv: 78 -> diverged, A's dv does not
        s.assertTrue(json.loads((s.out / 'queue' / 'done' / 'dv.json').read_text())['diverged'])
        s.assertEqual(sorted(j for _, j in A.strikes()), ['nf']); s.assertFalse(A.qfile.exists())
        s.assertEqual(jq.status(s.out)['diverged'], ['dv'])

    def test_oom_reroutes(s):
        oom = "import sys; print('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB'); sys.exit(1)"
        big = s.out / 'big.mark'
        code = f"import os, sys; c = os.environ['BJP_CARD']; ok = 'LARGE' in c; ok and open(r'{big}', 'w').write(c); " + \
               "(sys.exit(0) if ok else (print('CUDA out of memory'), sys.exit(1)))"
        jq.write_plan(s.out, [s.job('m', gpu=True, code=code, mem=10), s.job('o', gpu=True, code=oom, mem=10)])
        S1 = s.gworker('SMALL1', card_gib=23.6); S1.loop()
        s.assertEqual([a['cause'] for a in s.attempts('m')], ['oom']); s.assertGreater(S1.mem_of({'id': 'm', 'mem_GiB': 10}), 23.6)
        s.assertEqual(S1.strikes(), set()); s.assertFalse(S1.qfile.exists())          # oom: no card strike
        s.assertEqual(s.gworker('SMALL2', card_gib=23.6).loop(), 3)                     # re-routed: no other small card takes it
        L = s.gworker('LARGE', card_gib=47.4, max_card_gib=47.4); L.loop()
        s.assertTrue(big.exists())                                                       # done on the large card
        f = json.loads((s.out / 'queue' / 'failed' / 'o.json').read_text()); s.assertIn('largest', f['rule'])   # oom on the largest card: job failure

    def test_stall_watchdog(s):
        prog = s.out / 'prog'
        jq.write_plan(s.out, [dict(s.job('roll_hang', gpu=True, code='import time; time.sleep(120)'), progress='files', progress_globs=[jq.os.path.relpath(prog, jq.REPO)]),
                              dict(s.job('train_long', gpu=True, code='import time; time.sleep(120)'), progress='wall')])
        prog.write_text('x')
        W = s.gworker('W', hb_s=0.5, stall_roll_s=2., stall_train_s=3.); t0 = time.time(); W.loop(); dt = time.time() - t0
        s.assertLess(dt, 40)
        s.assertEqual([a['cause'] for a in s.attempts('roll_hang')], ['hang']); s.assertEqual([a['cause'] for a in s.attempts('train_long')], ['hang'])
        s.assertTrue(W.qfile.exists())                                                   # two hang strikes -> quarantined

    def test_clock_sanity_atomic_takeover_heartbeat_and_torch(s):
        q = s.out / 'queue'
        jq.write_plan(s.out, [s.job('f'), s.job('t'), s.job('h', code='import time; time.sleep(60)')])
        w = s.worker()
        c = q / 'claims' / 'f'; c.mkdir(parents=True); jq._wjson(c / 'state.json', dict(token='o', state='running', site='x', host='h', boot='b', pid=1))
        jq.touch_new(c / 'hb', 'o'); fut = (c / 'hb').stat().st_mtime + 2 * 86400; os.utime(c / 'hb', (fut, fut))
        s.assertIsNone(w.claim('f'))                                  # heartbeat age negative (clock implausible): not taken over
        old = (c / 'hb').stat().st_mtime - 4 * 86400; os.utime(c / 'hb', (old, old))
        s.assertIsNone(w.claim('f'))                                  # age > 1 day: implausible, not taken over either
        c2 = q / 'claims' / 't'; c2.mkdir(parents=True); jq._wjson(c2 / 'state.json', dict(token='o', state='running', site='x', host='h', boot='b', pid=1))
        jq.touch_new(c2 / 'hb', 'o'); old = (c2 / 'hb').stat().st_mtime - 7200; os.utime(c2 / 'hb', (old, old))
        mk = q / 'takeover' / f"t.{jq.safe('t-o')}"; mk.parent.mkdir(parents=True, exist_ok=True)
        mk.write_text('another worker')                              # another worker already owns the takeover of this generation
        s.assertIsNone(w.claim('t'))
        mk.unlink(); tok = w.claim('t'); s.assertIsNotNone(tok); s.assertTrue(w.owns('t', tok))
        # heartbeat write failure for longer than hb_fail_s: own child killed, attempt recorded as lost
        w2 = s.worker(hb_s=0.3, hb_fail_s=0.5); tk = w2.claim('h'); job = [j for j in jq.load_plan(s.out) if j['id'] == 'h'][0]
        orig = jq.touch_new
        jq.touch_new = lambda p, cnt: (_ for _ in ()).throw(OSError('NFS down'))
        try:
            t0 = time.time(); r = w2.run_job(job, tk)
        finally:
            jq.touch_new = orig
        s.assertIsNone(r); s.assertLess(time.time() - t0, 15); s.assertTrue([e for e in jq.events(s.out) if e.get('cause') == 'lost'])
        jq._wjson(q / 'plan_env.json', dict(torch='0.0-other')); s.assertEqual(s.worker().loop(), jq.EXIT_TORCH)

    def test_takeover_race_and_late_records(s):
        """Audit r2-A G1-B01 (fails on the r3 queue): (1) A judges the original claim stale and pauses, B takes it over,
        A resumes -> A gets nothing and B still owns; (2) the child exits after the claim was replaced -> no done /
        attempt / card record, only a 'lost' event; (3) ownership lost during the check -> same; (4) the 'already
        complete' path does not write done for a claim that is no longer ours."""
        q = s.out / 'queue'; jq.write_plan(s.out, [s.job('j'), s.job('k')])
        A = s.worker(); B = s.worker(); orig = A.claim('j'); gen0 = A.generation(q / 'claims' / 'j'); ids = {}
        B.stale = lambda c: ('stale (controlled interleaving)', B.generation(c))
        def paused(c):
            ids['B'] = B.claim('j'); return 'A judged the original generation stale before B took it over', gen0
        A.stale = paused; ids['A'] = A.claim('j')
        s.assertIsNotNone(ids['B']); s.assertIsNone(ids['A']); s.assertTrue(B.owns('j', ids['B']))
        # (2) late child exit
        W = s.worker(); jq.Worker.release(B, 'j', ids['B']); tok = W.claim('j'); job = [x for x in jq.load_plan(s.out) if x['id'] == 'j'][0]
        class Late:
            def wait(self, timeout=None):
                jq._wjson(q / 'claims' / 'j' / 'state.json', dict(token='new-owner', state='running')); return 0
            def poll(self):
                return 0
            def kill(self):
                pass
        from unittest.mock import patch
        with patch.object(jq.subprocess, 'Popen', return_value=Late()), patch.object(W, 'check', return_value=True):
            s.assertIsNone(W.run_job(job, tok))
        s.assertFalse((q / 'done' / 'j.json').exists()); s.assertFalse((q / 'attempts' / 'j.json').exists())
        s.assertTrue([e for e in jq.events(s.out) if e.get('job') == 'j' and e.get('cause') == 'lost'])
        # (3) ownership lost during the check
        W2 = s.worker(); tk = W2.claim('k'); jk = [x for x in jq.load_plan(s.out) if x['id'] == 'k'][0]
        def check_steals(job):
            jq._wjson(q / 'claims' / 'k' / 'state.json', dict(token='thief', state='running')); return True
        with patch.object(W2, 'check', side_effect=check_steals):
            s.assertIsNone(W2.run_job(jk, tk))
        s.assertFalse((q / 'done' / 'k.json').exists())
        # (4) already-complete path of loop(): claim stolen during the check -> no done record
        for d in ('j', 'k'):
            c = q / 'claims' / d
            if c.exists():
                shutil.rmtree(c)
        (s.out / 'k.mark').write_text('x')
        W3 = s.worker(kinds=['t'])
        def check_then_steal(job):
            jq._wjson(q / 'claims' / job['id'] / 'state.json', dict(token='thief', state='running')); return True
        with patch.object(W3, 'check', side_effect=check_then_steal):
            W3.loop()
        s.assertFalse((q / 'done' / 'k.json').exists())

    def test_slow_warning(s):
        jq.write_plan(s.out, [s.job('r_s2', gpu=True, code=f"import time; time.sleep(0.6); open(r'{s.out / 'r_s2.mark'}', 'w').write('x')")])
        jq._append(s.out / 'queue' / 'events' / 'prior.jsonl', dict(job='r_s1', kind='t', rc=0, check=True, card='other', seconds=0.05))
        s.gworker('S').loop()
        s.assertTrue([e for e in jq.events(s.out) if e.get('kind') == 'slow_warning' and e['job'] == 'r_s2'])


class TestNonFinite(unittest.TestCase):
    """Stage-side detection (exit 77 path): j2_mlb checks the frozen mlb.py outputs; foreign checkpoints are set aside."""

    def test_j2_outputs_and_checkpoints(s):
        import j2_mlb
        out = SCR / 'nonfinite_j2'; shutil.rmtree(out, ignore_errors=True); cfg = dict(i9_contract_seed=0)
        nd = out / 's0' / 'pred' / 'sel_tm_s1' / 'noise0'; nd.mkdir(parents=True)
        (nd / 'cand_lr0.001_it20.json').write_text(json.dumps(dict(val_nll=float('nan'), train_loss_last100=1.0))); (nd / 'cand_lr0.001_it20.pt').write_text('x')
        r = j2_mlb.nonfinite_outputs(cfg, out, ['select', '--method', 'tm_s1', '--cand', '0.001,20,0'])
        s.assertIsNotNone(r); moved = j2_mlb.set_aside(out, r[0], r[1]); s.assertIn('cand_lr0.001_it20.json', moved); s.assertFalse((nd / 'cand_lr0.001_it20.pt').exists())
        (nd / 'cand_lr0.002_it20.json').write_text(json.dumps(dict(val_nll=1.2, train_loss_last100=1.0)))
        s.assertIsNone(j2_mlb.nonfinite_outputs(cfg, out, ['select', '--method', 'tm_s1', '--cand', '0.002,20,0']))
        pr = out / 'i9' / 'pred'; pr.mkdir(parents=True)
        np.savez(pr / 'tm_s1_hyst_L32.npz', m=np.array([[1., np.inf]]), t=np.arange(2)); (pr / 'tm_s1_hyst_L32.npz.sidecar.json').write_text('{}')
        r = j2_mlb.nonfinite_outputs(cfg, out, ['i9roll', '--method', 'tm_s1', '--protocol', 'hyst']); s.assertIn("['m']", r[1])
        w = out / 'i9' / 'work'; w.mkdir(parents=True)
        gens = ['tm_s1_hyst_L32.ckpt.pt', 'tm_s1_hyst_L32.ckpt.pt.meta.json', 'tm_s1_hyst_L32.ckpt.prev.pt', 'tm_s1_hyst_L32.ckpt.prev.pt.meta.json']
        for f in gens:
            (w / f).write_text('x')
        (w / 'tm_s2_hyst_L32.ckpt.prev.pt').write_text('x')          # another unit: never touched
        os.environ['BJP_CARD'] = 'site:ip:gpu0:B'
        try:
            (w / 'tm_s1_hyst_L32.ckpt.card.json').write_text(json.dumps(dict(card='site:ip:gpu0:A')))
            bad = j2_mlb.foreign_checkpoints(cfg, out, ['i9roll', '--method', 'tm_s1', '--protocol', 'hyst'])
            s.assertEqual(sorted(b.name for b in bad), sorted(gens + ['tm_s1_hyst_L32.ckpt.card.json']))   # every generation and meta file (audit M2)
            j2_mlb.set_aside(out, bad, 'test'); s.assertEqual(sorted(x.name for x in w.iterdir()), ['tm_s2_hyst_L32.ckpt.prev.pt'])
            for f in gens:
                (w / f).write_text('x')
            (w / 'tm_s1_hyst_L32.ckpt.card.json').write_text(json.dumps(dict(card='site:ip:gpu0:B')))
            s.assertEqual(j2_mlb.foreign_checkpoints(cfg, out, ['i9roll', '--method', 'tm_s1', '--protocol', 'hyst']), [])
            (w / 'tm_s1_hyst_L32.ckpt.card.json').unlink()           # no card record: treated as foreign
            s.assertEqual(len(j2_mlb.foreign_checkpoints(cfg, out, ['i9roll', '--method', 'tm_s1', '--protocol', 'hyst'])), 4)
        finally:
            del os.environ['BJP_CARD']

    def test_divergence_rule_with_frozen_selection(s):
        """bjplib.divergence: a candidate is marked only after non-finite results on 2 distinct cards; a marked candidate
        (val_nll +inf, cached rollout_val score +inf) is ranked last by the FROZEN pottslib.select / h2hlib selection."""
        from bjplib import divergence as DV
        out = SCR / 'divergence'; shutil.rmtree(out, ignore_errors=True)
        for card, n in (('c:A', 1), ('c:A', 1), ('c:B', 2)):
            os.environ['BJP_CARD'] = card
            try:
                cards = DV.register(out, 'u_s1', 0.02, 'cand_lr0.02_it8', dict(val_nll='nan'))
            finally:
                del os.environ['BJP_CARD']
            s.assertEqual(len(cards), n); s.assertEqual(DV.reproduced(cards), n == 2)
        if not (P_EQ / 'contract' / 'contract.json').exists():
            s.skipTest(NO_SMOKE_POTTS + '; the 2-card rule above passed')
        C = Contract(P_EQ / 'contract'); data = [(fr[:40, ::6], T[::6], kind) for fr, T, kind in C.training_data([16], quench=True)]
        sel = dict(lr=[0.002, 0.005], iters=[4], eval_every=4, val_frac=0.25, split_seed=20261020, expand_on_edge=False, criterion='rollout_val',
                   rollout=dict(chains=3, burn=2, nrec=4))
        nd = out / 'cache'; fac = lambda: PM.build(TINY['dilres'], 0., float(C.meta['pilot']['centre']))
        from pottslib import select as PS
        _, rec0 = PS.select_and_train(fac, data, sel, 1, .25, cache=nd)
        s.assertTrue(all(np.isfinite(r['score']) for r in rec0['rollout_val'].values()), rec0['rollout_val'])
        win = rec0['chosen']['name']; other = [c['name'] for c in rec0['candidates'] if c['name'] != win][0]
        DV.mark(nd, win, sel, ['c:A', 'c:B'])                          # the former winner diverged
        _, rec1 = PS.select_and_train(fac, data, sel, 1, .25, cache=nd)
        s.assertEqual(rec1['chosen']['name'], other); s.assertEqual(rec1['rollout_val'][win]['score'], float('inf'))
        DV.mark(nd, other, sel, ['c:A', 'c:B'])                        # every candidate diverged: the chosen score is +inf (unit fails)
        _, rec2 = PS.select_and_train(fac, data, sel, 1, .25, cache=nd)
        s.assertEqual(rec2['rollout_val'][rec2['chosen']['name']]['score'], float('inf'))



class TestJ2DivergenceAndSummary(unittest.TestCase):
    """Audit r2-A G1-M02 and G1-M01 (both fail on the r3 code)."""

    def unit(self, name, cands):
        import types, j2_mlb as J
        d = SCR / 'j2div' / name; shutil.rmtree(d, ignore_errors=True); nd = d / 's0' / 'pred' / 'sel_m_s1' / 'noise0'; nd.mkdir(parents=True)
        cfg = dict(i9_contract_seed=0, noise_grid=[0.0]); cf = d / 'cfg.json'; cf.write_text(json.dumps(cfg)); (d / 'cfg_effective.json').write_text(json.dumps(cfg))
        def write(n, v):
            (nd / f'{n}.json').write_text(json.dumps(dict(name=n, lr=0.001, iters=20, val_nll=v, val_nll_per_chain=[v, v], train_loss_last100=1.0)))
            (nd / f'{n}.pt').write_text('x'); (nd / f'{n}.roll_8_20_40.json').write_text(json.dumps(dict(score=v)))
        for n, v in cands.items():
            write(n, v)
        fake = types.SimpleNamespace(sha_obj=lambda x: 'bid', build_identity=lambda *a: {}, noise_dir=lambda pred, m, p: pred / f'sel_{m}' / f'noise{p:g}',
                                     train_settings=lambda c, k: dict(selection=dict(rollout=dict(chains=8, burn=20, nrec=40))),
                                     finalize_cand=lambda *a: None, cand_identity=lambda *a: {})
        return J, d, cf, nd, fake, write

    def run_build(self, J, d, cf, fake, card, call):
        from unittest.mock import patch
        os.environ['BJP_CARD'] = card
        try:
            with patch.dict(sys.modules, mlb=fake), patch.object(J, 'ext_dirs', return_value=(d, d)), patch.object(J.truthguard, 'state', return_value={'installed': True}), \
                    patch.object(J, 'check_cfg'), patch.object(J.bjplib, 'use_mlb'), patch.object(J, '_call', side_effect=call):
                return J.main(['build', '--cfg', str(cf), '--out', str(d), '--k', '0', '--method', 'm_s1'])
        finally:
            del os.environ['BJP_CARD']

    def test_all_nonfinite_goes_through_two_cards(s):
        nan = float('nan'); J, d, cf, nd, fake, write = s.unit('all', {'cand_a': nan, 'cand_b': nan})
        def raises(mlb, argv):
            raise RuntimeError('m_s1: no finite rollout_val score for any noise level (stop rule S3: family failed to train)')
        rc = s.run_build(J, d, cf, fake, 'site:ip:gpu0:A', raises)
        s.assertEqual(rc, J.EXIT_NONFINITE); s.assertFalse(J.failed_path(d, 0, 'm_s1').exists())     # first card: retry elsewhere, no unit failure
        s.assertFalse((nd / 'cand_a.json').exists())                                                     # set aside (recomputed on the next card)
        write('cand_a', nan); write('cand_b', nan)                                                       # card B reproduces both
        rc = s.run_build(J, d, cf, fake, 'site:ip:gpu0:B', raises)
        s.assertEqual(rc, 0); s.assertTrue(J.failed_path(d, 0, 'm_s1').exists())
        s.assertTrue(all(json.loads((nd / f'cand_{x}.json').read_text())['diverged'] for x in 'ab'))

    def test_partial_divergence_unit_continues(s):
        nan = float('nan'); J, d, cf, nd, fake, write = s.unit('partial', {'cand_a': nan, 'cand_b': 1.5})
        pred = d / 's0' / 'pred'
        def builds(mlb, argv):   # stub of the frozen build: selection record from the current candidate cache
            per = {'0': dict(candidates=[dict(name=n, val_nll=json.loads((nd / f'{n}.json').read_text())['val_nll']) for n in ('cand_a', 'cand_b')],
                             rollout_val={n: json.loads((nd / f'{n}.roll_8_20_40.json').read_text()) for n in ('cand_a', 'cand_b')})}
            (pred / 'm_s1_selection.json').write_text(json.dumps(dict(per_noise=per))); (pred / 'net_m_s1.pt').write_text('net'); return 0
        s.assertEqual(s.run_build(J, d, cf, fake, 'site:ip:gpu0:A', builds), J.EXIT_NONFINITE)
        write('cand_a', nan)
        s.assertEqual(s.run_build(J, d, cf, fake, 'site:ip:gpu0:B', builds), 0)
        s.assertFalse(J.failed_path(d, 0, 'm_s1').exists()); s.assertTrue(json.loads((nd / 'cand_a.json').read_text())['diverged'])
        s.assertTrue((pred / 'net_m_s1.pt').exists())

    def test_phase_vs_full_record_definitions(s):
        """Audit r2-A G1-M03 example: reference 1 in both cycles, model 0.5 then 1.5 -> E_m2_full_record = 0.5493,
        E_m2_phase = 0 (the window phase average is 1). The two estimands differ and are kept under different names."""
        import phase_metrics as PMx
        p = dict(name='x', kind='periodic', T_mid=1., amp=.1, period=4, n_periods=2, rec_every=1, window_start=0)
        t = np.arange(1, 5) * 2.0; ref = np.ones(4); mod = np.array([.5, .5, 1.5, 1.5])
        import proto
        cyc = proto.cycle_of(t, p); s.assertEqual(list(cyc), [0, 0, 1, 1])
        W = [0, 1]; s.assertAlmostEqual(PMx.e_full(mod, ref), 0.5493061443, places=8)
        s.assertAlmostEqual(PMx.e_phase(PMx.curve(t, mod, p, W), PMx.curve(t, ref, p, W)), 0.0, places=12)

    def test_copy_inventory(s):
        """copy_list.py --inventory flags files outside the lists and reference-like paths in a copy root."""
        if not (G1 / 'copy_list.py').exists():
            s.skipTest(NO_COPY)
        import copy_list
        root = SCR / 'inv'; shutil.rmtree(root, ignore_errors=True)
        for f in ('studies/a.py', 'studies/backbone_j2_potts/OUT_potts/queue/plan.json', 'G1_SITE.json'):
            (root / f).parent.mkdir(parents=True, exist_ok=True); (root / f).write_text('x')
        L = SCR / 'inv_LIST'; L.write_text('studies/a.py\n')   # the list lives outside the inventoried root
        s.assertEqual(copy_list.inventory(root, [L]), ([], []))
        (root / 'studies/old.py').write_text('x'); (root / 'studies/potts/MAIN_OUT_proto/truth').mkdir(parents=True)
        (root / 'studies/potts/MAIN_OUT_proto/truth/truth_hyst_L128.npz').write_text('x')
        un, rf = copy_list.inventory(root, [L])
        s.assertIn('studies/old.py', un); s.assertEqual(rf, ['studies/potts/MAIN_OUT_proto/truth/truth_hyst_L128.npz'])

    def test_summary_paths(s):
        import summarize
        d = SCR / 'summ'; shutil.rmtree(d, ignore_errors=True); (d / 'i9').mkdir(parents=True)
        (d / 'cfg_effective.json').write_text(json.dumps({'i9_contract_seed': 0, 'families': {'x_dilres': {}}, 'model_seeds': [1]}))
        (d / 'i9' / 'score_i9.json').write_text(json.dumps({'protocols': {}, 'primaries': {}}))
        t, why = summarize.load_j2(d); s.assertIsNotNone(t, why); s.assertEqual(t['rows'], [])                      # normal path (raised before)
        (d / 'i9' / 'score_i9.json').unlink(); t, why = summarize.load_j2(d); s.assertIsNone(t); s.assertIn('missing', why)   # missing


class _E2E(unittest.TestCase):
    kind = None

    @classmethod
    def launch(cls, name, cfg, ext):
        cls.root = SCR / name; shutil.rmtree(cls.root, ignore_errors=True); cls.root.mkdir(parents=True)
        cls.cp = cls.root / 'cfg.json'; cls.cp.write_text(json.dumps(cfg, indent=1)); cls.out = cls.root / 'OUT'; cls.ext = ext
        cls.before = {str(e): tree(e) for e in ext}
        a = ['--kind', cls.kind, '--cfg', cls.cp, '--out', cls.out]
        r = run([G1 / 'bq.py', 'plan'] + a + ['--write']); assert r.returncode == 0, r.stderr[-3000:]
        t0 = time.time()
        cls.r = run([G1 / 'bq.py', 'worker'] + a + ['--gpu', 'cpu', '--idle-exit', '--poll', '0.2', '--max-attempts', '1'])
        cls.wall = time.time() - t0; cls.st = jq.status(cls.out)
        print(f'  {name}: worker rc {cls.r.returncode}, {cls.st["counts"]}, {cls.wall:.0f} s')

    def common(s, lockfile):
        s.assertEqual(s.r.returncode, 0, (s.st['failed'], s.r.stdout[-1500:], [(s.out / 'queue' / 'logs' / f'{j}.log').read_text()[-1500:] for j in s.st['failed'][:2]]))
        s.assertEqual(s.st['counts']['done'], s.st['n_jobs'])
        for e in s.ext:
            s.assertEqual(tree(e), s.before[str(e)], f'external folder {e} changed')
        runs = [json.loads(x) for x in (s.out / 'guard_runs.jsonl').read_text().splitlines()]
        s.assertGreater(len(runs), 10); s.assertEqual(sum(x['refused'] for x in runs), 0); s.assertFalse((s.out / 'guard_refused.jsonl').exists())
        s.assertTrue(all('score' not in x['stage'] for x in runs))
        led = (s.root / 'LEDGER.txt').read_text().split(); s.assertEqual(led[-2], sha(lockfile)); s.assertEqual(Path(led[-1]), lockfile.resolve())


class TestJ2EndToEnd(_E2E):
    kind = 'j2'

    @classmethod
    def setUpClass(cls):
        if not (J2_C / 'contract' / 'contract.json').exists():
            raise unittest.SkipTest(NO_SMOKE_J2)
        cfg = dict(lock_note='TEST (plumbing only)', i5_runs={'0': str(J2_C)}, i9_run=str(J2_I9), i9_contract_seed=0, ref_method='emu_s1', contract_seeds=[0],
                   model_seeds=[1], families={'tjdilres': TINY['dilres'], 'tjmpnn': TINY['mpnn']}, noise_grid=[0.0, 0.02], nboot=20, nboot_i9=20,
                   smoke_allow_external_integrity_failure=True, ledger=str(SCR / 'j2' / 'LEDGER.txt'),
                   exec=dict(fwd_chunk={'tjdilres': 200, 'tjmpnn': 0}, ckpt_interval_s=1e9, device='cpu'), g1=dict(smoke=True, expect_J2=0.5))
        cls.launch('j2', cfg, [J2_C, J2_I9])

    def test_1_all_stages(s):
        base = s.out / 'i9'; s.common(base / 'LOCK.json'); sc = json.loads((base / 'score_i9.json').read_text())
        s.assertEqual(s.st['n_jobs'], 2 * (2 + 1 + 2) + 2)             # per unit: 2 candidates (1 lr x 1 iters x 2 noise), build, 2 protocols
        for k in ('tjdilres_s1_vs_emu', 'tjmpnn_s1_vs_emu', 'tjdilres_vs_fss_t', 'tjmpnn_vs_fss_t', 'frozen'):
            s.assertIn(k, sc['primaries'])
        for key in ('hyst_L32', 'kz_lin_r400_L32'):
            for m in ('tjdilres_s1', 'tjmpnn_s1', 'emu', 'fss_t'):
                s.assertIsNotNone(sc['protocols'][key]['summary'][m]['E_m2']['point'])
        s.assertEqual(sc['external_state_at_our_lock']['lock_relation'], 'post_truth'); s.assertTrue(sc['our_lock']['ok'])
        print('  j2 frozen-point gate:', sc['frozen_point_reproduction'], '| notes:', sc['notes'])
        s.assertGreater(sc['frozen_point_reproduction']['n'], 0); s.assertLessEqual(sc['frozen_point_reproduction']['max_abs_diff'], 1e-9)
        man = json.loads((s.out / 's0' / 'pred' / 'net_tjdilres_s1.manifest.json').read_text())
        s.assertEqual(man['contract_J2'], 0.5); s.assertEqual(man['arch']['family'], 'dilres'); s.assertEqual(man['backend']['fwd_chunk'], 200)
        ident = json.loads((base / 'pred' / 'tjmpnn_s1_hyst_L32.npz.sidecar.json').read_text())['identity']
        s.assertEqual(ident['rng'], ['protocol', 'tjmpnn_s1', 'hyst', 32]); s.assertEqual(ident['chains'], 24)

    def test_2_refusals(s):
        a = ['--cfg', s.cp, '--out', s.out]
        r = run([G1 / 'j2_mlb.py', 'i5roll'] + a + ['--k', '0', '--method', 'tjmpnn_s1', '--part', 'eq32']); s.assertNotEqual(r.returncode, 0)
        r = run([G1 / 'j2_mlb.py', 'lock'] + a + ['--task', 'i5', '--k', '0']); s.assertNotEqual(r.returncode, 0)
        r = run([G1 / 'j2_mlb.py', 'select'] + a + ['--k', '0', '--method', 'tjmpnn_s1', '--cand', '0.004,20,0']); s.assertNotEqual(r.returncode, 0)
        s.assertIn('locked outputs exist', r.stderr)                                                       # production after the lock is refused
        bad = json.loads(s.cp.read_text()); bad['g1'] = dict(expect_J2=0.5); p = s.root / 'cfg_nosmoke.json'; p.write_text(json.dumps(bad))
        r = run([G1 / 'j2_mlb.py', 'lock', '--cfg', p, '--out', s.root / 'OUT2', '--task', 'i9', '--check']); s.assertIn('g1.smoke', r.stderr)


    def test_4_phase_metrics(s):
        """Audit r2-A G1-M03: E_m2_phase on the fixed window as a separate post-processing step; its full-record companion
        equals the score's E_m2 exactly (same definition); summary rows carry both names, the window and the class."""
        r = run([G1 / 'phase_metrics.py', '--kind', 'j2', '--cfg', s.cp, '--out', s.out, '--nboot', '20']); s.assertEqual(r.returncode, 0, r.stderr[-1500:])
        pm = json.loads((s.out / 'i9' / 'phase_metrics.json').read_text()); e = pm['protocols']['hyst_L32']
        s.assertEqual(e['window_cycles'], list(range(2, 6)))
        for n, v in e['methods'].items():
            s.assertIn(v['class'], ('steady_state', 'finite_window')); s.assertTrue(np.isfinite(v['E_m2_phase']))
            if v['E_m2_full_record_score'] is not None:
                s.assertLess(abs(v['E_m2_full_record'] - v['E_m2_full_record_score']), 1e-6 * max(1., abs(v['E_m2_full_record_score'])), n)   # float32 records: same definition, summation order differs
        import summarize
        t, _ = summarize.load_j2(s.out); row = [x for x in t['rows'] if x['protocol'] == 'hyst_L32'][0]
        s.assertIsNotNone(row['E_m2_phase']); s.assertIn('E_m2_full_record', row); s.assertNotIn('E_m2', row); s.assertEqual(row['window_cycles'], list(range(2, 6)))

    def test_3_failed_unit_subsets(s):
        """PLAN.md 7.2 on a copy of the finished output: every candidate of tjmpnn_s1 diverged (marked through mlb's own
        marker) -> the rebuild records TRAINING_FAILED; lock and score run by family subsets; the unit is 'not available'."""
        import j2_mlb
        o2 = s.root / 'OUT_failed'; shutil.copytree(s.out, o2)
        for f in ('i9/LOCK.json', 'i9/LOCK_LEDGER.txt', 'i9/score_i9.json'):
            (o2 / f).unlink()
        bjplib.use_mlb(); import mlb
        ecfg = json.loads((o2 / 'cfg_effective.json').read_text()); m = 'tjmpnn_s1'; pred = o2 / 's0' / 'pred'
        for nd in sorted(pred.glob(f'sel_{m}/noise*')):
            for js in sorted(nd.glob('cand_*.json')):
                if '.roll_' in js.name or js.name.endswith('.identity.json'):
                    continue
                j2_mlb.mark_diverged(mlb, ecfg, o2, 0, m, float(nd.name[5:]), js.stem, ['c:A', 'c:B'])
        for f in [pred / f'net_{m}.pt', pred / f'net_{m}.manifest.json', pred / f'{m}_selection.json'] + sorted((o2 / 'i9' / 'pred').glob(f'{m}_*')):
            f.unlink()
        a = ['--cfg', s.cp, '--out', o2]
        r = run([G1 / 'j2_mlb.py', 'build'] + a + ['--k', '0', '--method', m]); s.assertEqual(r.returncode, 0, r.stderr[-1500:]); s.assertIn('TRAINING FAILED', r.stdout)
        s.assertTrue(j2_mlb.training_failed(mlb, ecfg, o2, 0, m))
        for st, extra in (('build', ['--k', '0', '--method', m]), ('i9roll', ['--method', m, '--protocol', 'hyst'])):
            s.assertEqual(run([G1 / 'j2_mlb.py', st] + a + extra + ['--check']).returncode, 0, st)
        for st in ('lock', 'score'):
            r = run([G1 / 'j2_mlb.py', st] + a + ['--task', 'i9']); s.assertEqual(r.returncode, 0, (st, r.stderr[-1500:]))
            s.assertEqual(run([G1 / 'j2_mlb.py', st] + a + ['--task', 'i9', '--check']).returncode, 0, st)
        s.assertTrue((o2 / 'subsets' / 'tjdilres' / 'i9' / 'score_i9.json').exists()); s.assertFalse((o2 / 'subsets' / 'tjmpnn').exists())
        import summarize
        t, why = summarize.load_j2(o2); s.assertEqual(t['training_failed'], [m])
        c = summarize.counts([t], {'dilres': 1, 'mpnn': 1}); s.assertEqual(c['mpnn']['training_failed'], 1); s.assertEqual(c['mpnn']['not_available'], 1)


class TestPottsEndToEnd(_E2E):
    kind = 'potts'

    @classmethod
    def setUpClass(cls):
        if not (P_EQ / 'contract' / 'contract.json').exists():
            raise unittest.SkipTest(NO_SMOKE_POTTS)
        cfg = dict(name='TEST (plumbing only)', smoke=True, lock_note='test',
                   reference=dict(eq_run=os.path.relpath(P_EQ, G1), proto_run=os.path.relpath(P_PR, G1), ref_method='emu_s1', emu_of_seed={'1': 'emu', '2': 'emu_s2'}),
                   model_seeds=[1, 2], families={'tpdilres': TINY['dilres'], 'tpmpnn': TINY['mpnn']}, noise_grid=[0.0, 0.02], param_budget_rel=1.0,
                   selection_override=dict(lr=[0.002, 0.005], iters=[2, 4], eval_every=2, expand_on_edge=True, rollout=dict(chains=3, burn=2, nrec=4)),
                   eval_override=dict(chains=30), smoke_data_subsample=dict(frames=40, chain_stride=6), allow_external_integrity_failure=True, nboot=20, ledger=str(SCR / 'potts' / 'LEDGER.txt'),
                   exec=dict(device='cpu', ckpt_every_s=1e9, max_sites=None, train_ckpt_sites=640))   # chunked checkpointing on (10 chains of l = 8)
        cls.launch('potts', cfg, [P_EQ, P_PR])

    def test_1_all_stages(s):
        s.common(s.out / 'LOCK.json'); sc = json.loads((s.out / 'score.json').read_text())
        s.assertEqual(s.st['n_jobs'], 4 * (8 + 1 + 1) + 2)             # per unit: 8 candidates (2 lr x 2 iters x 2 noise), build, 1 protocol
        for k in ('frozen', 'tpdilres_vs_fss_t', 'tpmpnn_vs_fss_t', 'tpdilres_s1_vs_emu', 'tpdilres_s2_vs_emu_s2', 'tpmpnn_s1_vs_emu', 'tpmpnn_s2_vs_emu_s2'):
            s.assertIn(k, sc['primaries'])
        e = sc['protocols']['hyst_L32']
        for m in ('tpdilres_s1', 'tpmpnn_s2', 'emu', 'emu_s2', 'relax', 'fss_t'):
            s.assertIsNotNone(e['summary'][m]['E_m2']['point']); s.assertIn(m, e['cycles']['methods'])
        print('  potts frozen-point gate:', sc['frozen_point_reproduction'], '| notes:', sc['notes'])
        s.assertGreater(sc['frozen_point_reproduction']['n'], 0); s.assertLessEqual(sc['frozen_point_reproduction']['max_abs_diff'], 1e-9)
        s.assertEqual(sc['external_state_at_our_lock']['lock_relation'], 'post_truth')
        man = json.loads((s.out / 'pred' / 'net_tpmpnn_s2.manifest.json').read_text())
        s.assertEqual(man['family'], 'mpnn'); s.assertEqual(man['seed'], 2); s.assertIn(str(man['chosen']['noise']), ('0.0', '0.02'))
        sel = json.loads((s.out / 'pred' / 'tpmpnn_s2_selection.json').read_text()); s.assertEqual(set(sel['per_noise']), {'0', '0.02'})
        print('  potts selection (tpmpnn_s2):', {k: (v['chosen']['name'], v['expansion']) for k, v in sel['per_noise'].items()})
        ident = json.loads((s.out / 'pred' / 'tpdilres_s1_hyst_L32.npz.sidecar.json').read_text())['identity']
        s.assertEqual(ident['rng'], ['protocol', 'tpdilres_s1', 'hyst', 32]); s.assertEqual(ident['chains'], 30)
        z = np.load(s.out / 'pred' / 'tpdilres_s1_hyst_L32.npz'); s.assertEqual(z['m'].shape[1], 30); s.assertTrue(np.isfinite(z['m']).all())

    def test_2_checks_and_refusals(s):
        a = ['--cfg', s.cp, '--out', s.out]
        for st, extra in (('select', ['--method', 'tpmpnn_s1', '--cand', '0.002,2,0']), ('build', ['--method', 'tpmpnn_s1']),
                          ('roll', ['--method', 'tpmpnn_s1', '--protocol', 'hyst', '--L', '32']), ('lock', []), ('score', [])):
            r = run([G1 / 'pbb.py', st] + a + extra + ['--check']); s.assertEqual(r.returncode, 0, (st, r.stderr[-800:]))
        r = run([G1 / 'pbb.py', 'select'] + a + ['--method', 'tpmpnn_s1', '--cand', '0.002,2,0.02']); s.assertNotEqual(r.returncode, 0); s.assertIn('LOCK.json exists', r.stderr)
        r = run([G1 / 'pbb.py', 'select'] + a + ['--method', 'tpmpnn_s1', '--cand', '0.002,2,0.3', '--check']); s.assertNotEqual(r.returncode, 0)   # noise off the grid
        bad = json.loads(s.cp.read_text()); bad.pop('smoke'); p = s.root / 'cfg_nosmoke.json'; p.write_text(json.dumps(bad))
        r = run([G1 / 'pbb.py', 'plan', '--cfg', p, '--out', s.root / 'OUT2']); s.assertIn('"smoke": true', r.stderr)

    def test_4_failed_unit(s):
        """PLAN.md 7.2 on a copy: every candidate of tpmpnn_s2 diverged -> TRAINING_FAILED; lock and score without it."""
        import pbb
        from bjplib import divergence as DV
        o2 = s.root / 'OUT_failed'; shutil.copytree(s.out, o2)
        for f in ('LOCK.json', 'LOCK_LEDGER.txt', 'score.json'):
            (o2 / f).unlink()
        cfg = json.loads((o2 / 'cfg_effective.json').read_text()); m = 'tpmpnn_s2'; pred = o2 / 'pred'; sel = pbb.train_settings(cfg)['selection']
        for nd in sorted(pred.glob(f'sel_{m}/noise*')):
            for js in sorted(nd.glob('cand_*.json')):
                if '.roll_' in js.name or js.name.endswith('.identity.json'):
                    continue
                DV.mark(nd, js.stem, sel, ['c:A', 'c:B']); rec = json.loads(js.read_text())
                pbb.finalize_cand(cfg, o2, m, float(nd.name[5:]), rec['lr'], rec['iters'])
        for f in [pred / f'net_{m}.pt', pred / f'net_{m}.manifest.json', pred / f'{m}_selection.json'] + sorted(pred.glob(f'{m}_hyst_*')):
            f.unlink()
        a = ['--cfg', s.cp, '--out', o2]

        def mark_all():
            names = []
            for nd in sorted(pred.glob(f'sel_{m}/noise*')):
                for js in sorted(nd.glob('cand_*.json')):
                    if '.roll_' in js.name or js.name.endswith('.identity.json') or DV.is_marked(json.loads(js.read_text())):
                        continue
                    DV.mark(nd, js.stem, sel, ['c:A', 'c:B']); rec = json.loads(js.read_text()); names.append(js.stem)
                    pbb.finalize_cand(cfg, o2, m, float(nd.name[5:]), rec['lr'], rec['iters'])
            return names
        # every cached candidate diverged, but the frozen edge expansion trains a NEW candidate: if it is finite the unit continues
        r = run([G1 / 'pbb.py', 'build'] + a + ['--method', m]); s.assertEqual(r.returncode, 0, r.stderr[-1500:])
        if 'TRAINING FAILED' not in r.stdout:
            man = json.loads((pred / f'net_{m}.manifest.json').read_text()); s.assertTrue(man['chosen']['name'])
            print(f"  potts {m}: all cached candidates diverged; continued with the new candidate {man['chosen']['name']}")
            s.assertTrue(mark_all())                                     # the expansion candidates diverge too
            for f in [pred / f'net_{m}.pt', pred / f'net_{m}.manifest.json', pred / f'{m}_selection.json']:
                f.unlink()
            r = run([G1 / 'pbb.py', 'build'] + a + ['--method', m]); s.assertEqual(r.returncode, 0, r.stderr[-1500:])
        s.assertIn('TRAINING FAILED', r.stdout)
        s.assertEqual(run([G1 / 'pbb.py', 'roll'] + a + ['--method', m, '--protocol', 'hyst', '--L', '32', '--check']).returncode, 0)
        for st in ('lock', 'score'):
            r = run([G1 / 'pbb.py', st] + a); s.assertEqual(r.returncode, 0, (st, r.stderr[-1500:]))
        sc = json.loads((o2 / 'score.json').read_text()); s.assertEqual(sc['training_failed'], [m])
        s.assertNotIn(m, sc['protocols']['hyst_L32']['summary'])
        s.assertIn('not available', json.dumps(sc['primaries'][f'{m}_vs_emu_s2']['primary']))
        import summarize
        t, why = summarize.load_potts(o2); c = summarize.counts([t], {'dilres': 2, 'mpnn': 2})
        s.assertEqual(c['mpnn']['training_failed'], 1); s.assertEqual(c['dilres']['training_failed'], 0); s.assertGreaterEqual(c['mpnn']['not_available'], 1)

    def test_5_phase_metrics(s):
        r = run([G1 / 'phase_metrics.py', '--kind', 'potts', '--cfg', s.cp, '--out', s.out, '--nboot', '20']); s.assertEqual(r.returncode, 0, r.stderr[-1500:])
        e = json.loads((s.out / 'phase_metrics.json').read_text())['protocols']['hyst_L32']
        for n, v in e['methods'].items():
            s.assertIn(v['class'], ('steady_state', 'finite_window'))
            if v['E_m2_full_record_score'] is not None:
                s.assertLess(abs(v['E_m2_full_record'] - v['E_m2_full_record_score']), 1e-6 * max(1., abs(v['E_m2_full_record_score'])), n)   # float32 records: same definition, summation order differs
        import summarize
        t, _ = summarize.load_potts(s.out); s.assertTrue(all('E_m2_phase' in x and 'class' in x for x in t['rows']))
        c = summarize.counts([t], {'dilres': 2, 'mpnn': 2}); s.assertIn('E_m2_phase_range_steady_state', c['mpnn'])

    def test_3_tamper_detected(s):
        """A copy of the finished output with one changed prediction: lock --check and score --check fail."""
        o2 = s.root / 'OUT_tamper'; shutil.copytree(s.out, o2); f = o2 / 'pred' / 'tpdilres_s1_hyst_L32.npz'
        z = dict(np.load(f)); z['m'] = z['m'] + 1e-3; np.savez(f, **z)
        r = run([G1 / 'pbb.py', 'roll', '--cfg', s.cp, '--out', o2, '--method', 'tpdilres_s1', '--protocol', 'hyst', '--L', '32', '--check']); s.assertEqual(r.returncode, 3)
        r = run([G1 / 'pbb.py', 'score', '--cfg', s.cp, '--out', o2, '--check']); s.assertEqual(r.returncode, 3)


class TestRelocated(unittest.TestCase):
    """PLAN.md section 14: production (select -> build -> roll) on a COPY of the repository at another root that holds
    only the files copy_list.py names (no reference file anywhere in it), OUT copied back unchanged, then lock -> score
    on the original repository. The original's lock stage recomputes every job identity from ITS files: they must be
    equal to the ones written in the copy."""

    @classmethod
    def setUpClass(cls):
        if not (G1 / 'copy_list.py').exists():
            raise unittest.SkipTest(NO_COPY)
        cls.root = SCR / 'reloc'; shutil.rmtree(cls.root, ignore_errors=True); cls.root.mkdir(parents=True); cls.copy = cls.root / 'COPYROOT'
        M = bjplib.MLB
        cfg = dict(lock_note='TEST relocation (plumbing only)', i5_runs={'0': os.path.relpath(J2_C, M)}, i9_run=os.path.relpath(J2_I9, M), i9_contract_seed=0,
                   ref_method='emu_s1', contract_seeds=[0], model_seeds=[1], families={'rjdilres': TINY['dilres']}, noise_grid=[0.0], nboot=20, nboot_i9=20,
                   i9_protocols=['hyst'], smoke_allow_external_integrity_failure=True, ledger=os.path.relpath(cls.root / 'LEDGER.txt', M),
                   exec=dict(fwd_chunk={'rjdilres': 200}, ckpt_interval_s=1e9, device='cpu'), g1=dict(smoke=True, expect_J2=0.5))
        cls.cp = cls.root / 'cfg.json'; cls.cp.write_text(json.dumps(cfg, indent=1)); cls.out = cls.root / 'OUT'
        r = run([G1 / 'copy_list.py', '--cfg', cls.cp, '--kind', 'j2', '--write', cls.root / 'LIST']); assert r.returncode == 0, r.stderr[-2000:]
        cls.files = (cls.root / 'LIST').read_text().split()
        for f in cls.files:
            d = cls.copy / f; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(bjplib.REPO / f, d)
        (cls.copy / 'G1_SITE.json').write_text(json.dumps(dict(site='testcopy', node_table='studies/backbone_j2_potts/nodes_nodeE.json')))
        cg = cls.copy / bjplib.rel(G1); cls.cg = cg; cls.ccp = cls.copy / bjplib.rel(cls.cp); cls.cout = cls.copy / bjplib.rel(cls.out)
        cls.env_c = dict(ENV, P3_REPO=str(cls.copy))
        a = ['--kind', 'j2', '--cfg', cls.ccp, '--out', cls.cout]
        cls.r_plan = run([cg / 'bq.py', 'plan'] + a + ['--write'], env=cls.env_c, cwd=str(cls.copy))
        t0 = time.time()
        cls.r_prod = run([cg / 'bq.py', 'worker'] + a + ['--gpu', 'cpu', '--idle-exit', '--poll', '0.2', '--max-attempts', '1', '--kinds', 'select', 'build', 'roll'],
                         env=cls.env_c, cwd=str(cls.copy))
        cls.wall = time.time() - t0
        cls.st_copy = jq.status(cls.cout)
        shutil.copytree(cls.cout, cls.out)                                                 # "rsync back" (unchanged bytes)
        b = ['--kind', 'j2', '--cfg', cls.cp, '--out', cls.out]
        cls.r_plan2 = run([G1 / 'bq.py', 'plan'] + b + ['--write'])
        cls.r_final = run([G1 / 'bq.py', 'worker'] + b + ['--gpu', 'cpu', '--idle-exit', '--poll', '0.2', '--max-attempts', '1', '--kinds', 'lock', 'score'])
        cls.st = jq.status(cls.out)
        print(f"  relocation: {len(cls.files)} files copied; production in the copy rc {cls.r_prod.returncode} {cls.st_copy['counts']} ({cls.wall:.0f} s); "
              f"final on the original rc {cls.r_final.returncode} {cls.st['counts']}")

    def test_1_copy_has_no_reference(s):
        s.assertEqual(s.r_plan.returncode, 0, s.r_plan.stderr[-2000:])
        s.assertFalse([f for f in s.files if 'truth' in Path(f).parts or Path(f).name in ('score.json', 'LOCK.json')])
        s.assertFalse([str(p) for p in s.copy.rglob('*') if p.is_file() and 'truth' in p.relative_to(s.copy).parts])
        plan = json.loads((s.cout / 'queue' / 'plan.json').read_text())
        s.assertFalse([a for j in plan for a in j['argv'] + j['check'] if a.startswith('/')], 'job commands must be relative to the repository root')

    def test_2_production_in_copy(s):
        s.assertEqual(s.r_prod.returncode, 2, s.r_prod.stdout[-2000:])                    # 2 = jobs of other kinds (lock, score) left
        s.assertEqual(s.st_copy['counts']['done'], s.st_copy['n_jobs'] - 2, s.st_copy)
        runs = [json.loads(x) for x in (s.cout / 'guard_runs.jsonl').read_text().splitlines()]
        s.assertGreater(len(runs), 3); s.assertEqual(sum(x['refused'] for x in runs), 0)
        r = run([s.cg / 'bq.py', 'status', '--kind', 'j2', '--cfg', s.ccp, '--out', s.cout], env=dict(ENV, P3_REPO=str(bjplib.REPO)), cwd=str(s.copy))
        s.assertNotEqual(r.returncode, 0); s.assertIn('P3_REPO', r.stderr)                 # code of one root with P3_REPO of another: refused

    def test_4_launcher_dry_run(s):
        r = run([s.cg / 'launch.py', '--tasks', 'j2s0', '--dry-run'], env=s.env_c, cwd=str(s.copy)); s.assertNotEqual(r.returncode, 0)
        s.assertIn('node table site nodeE', r.stdout + r.stderr)                          # the marker's site must be the table's site
        (s.copy / 'G1_SITE.json').write_text(json.dumps(dict(site='nodeE', node_table='studies/backbone_j2_potts/nodes_nodeE.json')))
        r = run([s.cg / 'launch.py', '--tasks', 'j2s0', 'potts', '--dry-run'], env=s.env_c, cwd=str(s.copy)); s.assertEqual(r.returncode, 0, r.stderr[-1500:])
        blocks = r.stdout.split('### ')[1:]; s.assertEqual(len(blocks), 7)
        g9 = [b for b in blocks if b.startswith('g9')][0]; s.assertIn('--gpu 7', g9); s.assertIn('--card-gib 47.4', g9); s.assertNotIn('--gpu 0', g9)
        c1 = [b for b in blocks if b.startswith('c1')][0]; s.assertIn('-J user@198.51.100.144:2222', c1); s.assertIn('--card-gib 23.6', c1)
        s.assertIn('export P3_REPO=/home/user/copyg1', c1); s.assertIn('[ $rc -eq 6 ]', c1)
        r = run([G1 / 'launch.py', '--tasks', 'j2s0', '--dry-run']); s.assertNotEqual(r.returncode, 0); s.assertIn('G1_SITE.json', r.stdout + r.stderr)

    def test_5_run_g1_refusal_in_copy(s):
        """Audit M1 / M7 / m7: run_g1.sh inside the copy refuses (1) without G1's FREEZE_MANIFEST, (2) with a manifest but
        without the A5000 bench record bound by cfg_potts.json, (3) when a frozen file of the copy differs from its manifest."""
        sh = s.cg / 'run_g1.sh'; env = dict(s.env_c, P3_PY=PY, TASKS='j2s0')
        r = subprocess.run(['bash', str(sh)], capture_output=True, text=True, env=env); s.assertNotEqual(r.returncode, 0); s.assertIn('FREEZE_MANIFEST.json missing', r.stdout)
        bench = s.cg / 'bench_a5000.json'; bench_orig = bench.read_bytes() if bench.exists() else None; bench.write_text('{}')
        import freeze
        need = list(freeze.NEED)
        (s.cg / 'FREEZE_MANIFEST.json').write_text(json.dumps(dict(files={f: sha(s.copy / f) for f in need})))
        r = subprocess.run(['bash', str(sh)], capture_output=True, text=True, env=env); s.assertNotEqual(r.returncode, 0)
        s.assertTrue('bench_status is not measured' in r.stderr or 'does not bind bench_a5000.json' in r.stderr, r.stderr[-800:])   # dummy record: not the bound bench
        if bench_orig is not None:   # with the real (bound) bench record the frozen-file check is reached first anyway
            bench.write_bytes(bench_orig); (s.cg / 'FREEZE_MANIFEST.json').write_text(json.dumps(dict(files={f: sha(s.copy / f) for f in need})))
        emu = s.copy / 'studies' / 'potts' / 'pottslib' / 'emu.py'; orig = emu.read_bytes(); emu.write_bytes(orig + b'# changed\n')
        try:
            r = subprocess.run(['bash', str(sh)], capture_output=True, text=True, env=env); s.assertNotEqual(r.returncode, 0); s.assertIn('frozen file changed', r.stderr)
        finally:
            emu.write_bytes(orig)
        (s.cg / 'FREEZE_MANIFEST.json').unlink()
        (bench.write_bytes(bench_orig) if bench_orig is not None else bench.unlink())

    def test_3_final_on_original(s):
        s.assertEqual(s.r_plan2.returncode, 0, s.r_plan2.stderr[-2000:])                  # the copied plan equals the plan made here
        s.assertEqual(s.r_final.returncode, 0, (s.r_final.stdout[-2000:], [(s.out / 'queue' / 'logs' / f'{j}.log').read_text()[-2000:] for j in s.st['failed']]))
        s.assertEqual(s.st['counts']['done'], s.st['n_jobs'])
        sc = json.loads((s.out / 'i9' / 'score_i9.json').read_text())
        s.assertTrue(sc['our_lock']['ok']); s.assertTrue(sc['frozen_point_reproduction']['passed'], sc['frozen_point_reproduction'])
        s.assertIn('rjdilres_s1_vs_emu', sc['primaries'])
        ev = jq.events(s.out)
        s.assertEqual({e['kind'] for e in ev if e['rc'] == 0 and e['check']}, {'select', 'build', 'roll', 'lock', 'score'})



class TestRelocatedPotts(unittest.TestCase):
    """Audit m10: the Potts task through the same two-site path as TestRelocated (production in a copy that holds only
    the copy_list.py files and no reference; OUT copied back; lock -> score on the original)."""

    @classmethod
    def setUpClass(cls):
        if not (G1 / 'copy_list.py').exists():
            raise unittest.SkipTest(NO_COPY)
        cls.root = SCR / 'reloc_potts'; shutil.rmtree(cls.root, ignore_errors=True); cls.root.mkdir(parents=True); cls.copy = cls.root / 'COPYROOT'
        cfg = dict(name='TEST relocation Potts (plumbing only)', smoke=True, lock_note='test',
                   reference=dict(eq_run=os.path.relpath(P_EQ, G1), proto_run=os.path.relpath(P_PR, G1), ref_method='emu_s1', emu_of_seed={'1': 'emu'}),
                   model_seeds=[1], families={'rpdilres': TINY['dilres']}, noise_grid=[0.0], param_budget_rel=1.0,
                   selection_override=dict(lr=[0.002], iters=[2], eval_every=2, expand_on_edge=False, rollout=dict(chains=3, burn=2, nrec=4)),
                   eval_override=dict(chains=12), smoke_data_subsample=dict(frames=40, chain_stride=6), allow_external_integrity_failure=True, nboot=20,
                   ledger=os.path.relpath(cls.root / 'LEDGER.txt', G1), exec=dict(device='cpu', ckpt_every_s=1e9, max_sites=None, train_ckpt_sites=640))
        cls.cp = cls.root / 'cfg.json'; cls.cp.write_text(json.dumps(cfg, indent=1)); cls.out = cls.root / 'OUT'
        r = run([G1 / 'copy_list.py', '--cfg', cls.cp, '--kind', 'potts', '--write', cls.root / 'LIST']); assert r.returncode == 0, r.stderr[-2000:]
        cls.files = (cls.root / 'LIST').read_text().split()
        for f in cls.files:
            d = cls.copy / f; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(bjplib.REPO / f, d)
        (cls.copy / 'G1_SITE.json').write_text(json.dumps(dict(site='testcopy', node_table='studies/backbone_j2_potts/nodes_nodeE.json')))
        cg = cls.copy / bjplib.rel(G1); ccp = cls.copy / bjplib.rel(cls.cp); cls.cout = cls.copy / bjplib.rel(cls.out); env_c = dict(ENV, P3_REPO=str(cls.copy))
        a = ['--kind', 'potts', '--cfg', ccp, '--out', cls.cout]
        cls.r_plan = run([cg / 'bq.py', 'plan'] + a + ['--write'], env=env_c, cwd=str(cls.copy))
        cls.r_prod = run([cg / 'bq.py', 'worker'] + a + ['--gpu', 'cpu', '--idle-exit', '--poll', '0.2', '--max-attempts', '1', '--kinds', 'select', 'build', 'roll'],
                         env=env_c, cwd=str(cls.copy))
        cls.st_copy = jq.status(cls.cout); shutil.copytree(cls.cout, cls.out)
        b = ['--kind', 'potts', '--cfg', cls.cp, '--out', cls.out]
        cls.r_plan2 = run([G1 / 'bq.py', 'plan'] + b + ['--write'])
        cls.r_final = run([G1 / 'bq.py', 'worker'] + b + ['--gpu', 'cpu', '--idle-exit', '--poll', '0.2', '--max-attempts', '1', '--kinds', 'lock', 'score'])
        cls.st = jq.status(cls.out)
        print(f"  relocation Potts: {len(cls.files)} files copied; copy rc {cls.r_prod.returncode} {cls.st_copy['counts']}; original rc {cls.r_final.returncode} {cls.st['counts']}")

    def test_copy_production_original_final(s):
        s.assertEqual(s.r_plan.returncode, 0, s.r_plan.stderr[-1500:]); s.assertEqual(s.r_plan2.returncode, 0, s.r_plan2.stderr[-1500:])
        s.assertFalse([f for f in s.files if 'truth' in Path(f).parts or Path(f).name in ('score.json', 'LOCK.json')])
        s.assertFalse([str(q) for q in s.copy.rglob('*') if q.is_file() and 'truth' in q.relative_to(s.copy).parts])
        s.assertEqual(s.r_prod.returncode, 2, s.r_prod.stdout[-1500:]); s.assertEqual(s.st_copy['counts']['done'], s.st_copy['n_jobs'] - 2)
        s.assertEqual(s.r_final.returncode, 0, s.r_final.stdout[-1500:]); s.assertEqual(s.st['counts']['done'], s.st['n_jobs'])
        sc = json.loads((s.out / 'score.json').read_text()); s.assertTrue(sc['our_lock']['ok']); s.assertTrue(sc['frozen_point_reproduction']['passed'])
        s.assertIn('rpdilres_s1_vs_emu', sc['primaries'])

@unittest.skipUnless(HAVE_CONTRACTS, NO_CONTRACT)
class TestRealConfigs(unittest.TestCase):
    def test_plans(s):
        before = sorted(p.name for p in G1.iterdir())
        for t, n in (('j2s0', 92), ('j2s1', 92), ('j2s2', 92), ('potts', 86)):
            r = run([G1 / 'bq.py', 'plan', '--task', t]); s.assertEqual(r.returncode, 0, r.stderr[-2000:])
            s.assertEqual(len(r.stdout.strip().splitlines()), n, t); s.assertIn(f'{n} jobs', r.stderr)
        s.assertEqual(sorted(p.name for p in G1.iterdir()), before)                # dry plans write nothing
        r = run([G1 / 'make_cfgs.py']); s.assertEqual(r.returncode, 0, r.stderr)     # the configs on disk are what make_cfgs.py generates

    def test_real_identities_and_names(s):
        import pbb
        cfg = json.loads((G1 / 'cfg_potts.json').read_text()); pbb.check_cfg(cfg); ts = pbb.train_settings(cfg)
        s.assertEqual(list(pbb.units(cfg)), ['pdilres_s1', 'pdilres_s2', 'pdilres_s3', 'pmpnn_s1', 'pmpnn_s2', 'pmpnn_s3'])
        s.assertEqual(ts['train_sizes'], [16, 24]); s.assertEqual(ts['selection']['lr'], [0.001, 0.002, 0.005]); s.assertTrue(ts['ref_selection_unmodified'])
        ps, ev = pbb.protocols(cfg); s.assertEqual([(p['name'], p['period'], p['n_periods'], p['window_start']) for p in ps], [('hyst', 200, 24, 8)])
        s.assertEqual((ev['chains'], ev['sizes']), (1320, [128]))
        ident = pbb.cand_identity(cfg, 'pmpnn_s1', 0.02, 0.002, 4000); s.assertEqual(ident['arch']['compile'], True); s.assertEqual(ident['seed'], 1)
        names = set()
        for k in (0, 1, 2):
            c = json.loads((G1 / f'cfg_j2_s{k}.json').read_text()); names |= {f'{f}_s{j}' for f in c['families'] for j in c['model_seeds']}
            s.assertEqual(c['i9_protocols'], ['hyst', 'hystslow'])
        names |= set(pbb.units(cfg)); s.assertEqual(len(names), 24)
        import bq                                                                  # job commands are relative to the repository root
        for t in ('j2s0', 'potts'):
            J, _ = bq.plan(bq.TASKS[t][0], G1 / bq.TASKS[t][1], G1 / bq.TASKS[t][2])
            s.assertFalse([x for j in J for x in j['argv'] + j['check'] if x.startswith('/')], t)
            s.assertEqual(J[0]['argv'][0], '{PY}')
        used = set()                                                               # unit names (RNG labels) of existing studies
        for d in ('ml_baselines/MAIN_OUT', 'protocol_j2', 'potts/MAIN_OUT_proto', 'protocol/MAIN_OUT', 'driven_xi/OUT'):
            for f in (NEXT / d).rglob('pred/*.npz'):
                used.add(f.name)
        s.assertFalse({u for u in used if any(u.startswith(n + '_') for n in names)})


if __name__ == '__main__':
    SCR.mkdir(exist_ok=True)   # every class clears only its own subfolder, so classes can run in parallel processes
    print('device', DEV, '| torch', torch.__version__, '| threads', torch.get_num_threads(), '|', time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()))
    unittest.main(verbosity=2)
