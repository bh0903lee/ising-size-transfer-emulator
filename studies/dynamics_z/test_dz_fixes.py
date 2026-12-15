"""Tests for the 2026-10-19 audit fixes (N5-01..04). CPU: DZ_DEVICE=cpu python test_dz_fixes.py. Scratch: $DZ_SCRATCH (default ./_test_fix_tmp).
Covers: corrupt / partial / meta-less final, other net, other tag, other length (final and checkpoint), pinned net hashes and the I5
nets, NaN -> seed+10 training rule, gates + gated decisions, chunked autocovariance equality. Worker tests: test_worker.py."""
import os, sys, math, json, shutil, copy, io, contextlib
import numpy as np, torch
import dz
TMP = os.environ.get('DZ_SCRATCH', os.path.join(dz.HERE, '_test_fix_tmp')); shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)
fails = []
def check(name, cond, info=''):
    print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)
    if not cond: fails.append(name)
def p(f): return os.path.join(TMP, f)
def skip(name, reason): print(f'SKIP {name}: {reason}', flush=True)
def raises(fn, exc=dz.IdentityMismatch):
    try: fn()
    except exc: return True
    return False
dn = open(os.devnull, 'w')
EQ = (16, 24, 40, 120)  # L, chains, burn_sw, nrec_sw


def eq(out, tag='t', net=None, kind='truth', L=16, C=24, b=40, n=120, **kw):
    return dz.eq_run(kind, net, L, C, b, n, tag, out, prefix='dz-test', ckpt_every=10 ** 9, log=dn, **kw)


# ---------- reference
eq(p('ref.npz')); ref = np.load(p('ref.npz'))['A']

# ---------- (a) corrupt / partial / meta-less final -> quarantined (kept), recomputed, identical to reference
shutil.copy(p('ref.npz'), p('c1.npz')); shutil.copy(p('ref.npz.meta.json'), p('c1.npz.meta.json'))
with open(p('c1.npz'), 'r+b') as fh: fh.seek(200); fh.write(b'\x00' * 64)  # bit rot / partial overwrite
r = eq(p('c1.npz'))
check('corrupt final (checksum) recomputed', r == 'done' and np.array_equal(np.load(p('c1.npz'))['A'], ref))
check('corrupt final quarantined, not deleted', any(f.startswith('c1.npz.invalid-') for f in os.listdir(TMP)))
open(p('c2.npz'), 'wb').write(b'interrupted-write'); r = eq(p('c2.npz'))  # Audit counterexample (b)
check('garbage final without meta recomputed', r == 'done' and np.array_equal(np.load(p('c2.npz'))['A'], ref))
shutil.copy(p('ref.npz'), p('c3.npz')); r = eq(p('c3.npz'))  # valid npz but meta missing (crash between the two replaces)
check('final without meta recomputed', r == 'done' and os.path.exists(p('c3.npz.meta.json')))
check('valid final skipped', eq(p('ref.npz')) == 'skipped')

# ---------- (b) other tag / other length / other net: final AND checkpoint refuse
check('final: other tag refused', raises(lambda: eq(p('ref.npz'), tag='OTHER')))
check('final: other length refused', raises(lambda: eq(p('ref.npz'), n=160)))
check('final: other chains refused', raises(lambda: eq(p('ref.npz'), C=12)))
eq(p('k.npz'), stop_after=45)  # checkpoint exists, no final
check('ckpt: other tag refused (Audit counterexample a)', raises(lambda: eq(p('k.npz'), tag='DIFFERENT_RNG_TAG')) and not os.path.exists(p('k.npz')))
check('ckpt: other length refused', raises(lambda: eq(p('k.npz'), n=160)))
check('ckpt: other burn refused', raises(lambda: eq(p('k.npz'), b=60)))
check('ckpt kept after refusal', os.path.exists(p('k.npz.ckpt')))
eq(p('k.npz')); check('ckpt: same identity resumes bitwise', np.array_equal(np.load(p('k.npz'))['A'], ref))
n1 = dz.load('I5H1', 1); n2 = dz.load('I5H1', 2)  # released nets of variant C4r5 (the pilot checkpoints are not released)
eq(p('e.npz'), kind='emu', net=n1, tag='I5H1_s1', stop_after=45)
check('ckpt: other net refused', raises(lambda: eq(p('e.npz'), kind='emu', net=n2, tag='I5H1_s1')))
eq(p('e.npz'), kind='emu', net=n1, tag='I5H1_s1')
check('final: other net refused', raises(lambda: eq(p('e.npz'), kind='emu', net=n2, tag='I5H1_s1')))
nz = copy.deepcopy(n1)
with torch.no_grad(): next(nz.parameters()).add_(1e-6)
check('state hash sensitive to 1e-6 weight change', dz.state_sha(nz) != dz.state_sha(n1))
torch.save(dict(garbage=1), p('g.npz.ckpt'))
open(p('u.npz.ckpt'), 'wb').write(b'truncated'); r = eq(p('u.npz'))
check('unreadable checkpoint quarantined, run from scratch', r == 'done' and np.array_equal(np.load(p('u.npz'))['A'], ref)
      and any(f.startswith('u.npz.ckpt.invalid-') for f in os.listdir(TMP)))
check('checkpoint of unknown provenance (no identity) refused', raises(lambda: eq(p('g.npz'))))
check('load_final verifies checksum', dz.load_final(p('ref.npz'))[1]['tag'] == 't')

# ---------- quench final identity
dz.quench_run('truth', None, 16, 64, 8, 'truth', p('q.npz'), batch=32, prefix='dz-qtest', log=dn)
check('quench: valid final skipped', dz.quench_run('truth', None, 16, 64, 8, 'truth', p('q.npz'), batch=32, prefix='dz-qtest', log=dn) == 'skipped')
check('quench: other tag refused', raises(lambda: dz.quench_run('truth', None, 16, 64, 8, 'X', p('q.npz'), batch=32, prefix='dz-qtest', log=dn)))
check('quench: other length refused', raises(lambda: dz.quench_run('truth', None, 16, 64, 12, 'truth', p('q.npz'), batch=32, prefix='dz-qtest', log=dn)))
open(p('q.npz'), 'wb').write(b'x')
check('quench: corrupt final recomputed', dz.quench_run('truth', None, 16, 64, 8, 'truth', p('q.npz'), batch=32, prefix='dz-qtest', log=dn) == 'done')

# ---------- pinned net hashes; I5 nets (N5-01)
for k in dz.MODELS:
    if dz.MODELS[k]['sha256'] is not None and not os.path.exists(dz.MODELS[k]['path']): skip(f'pinned hash verified {k}', 'pilot checkpoint not released')
    elif dz.MODELS[k]['sha256'] is not None:
        check(f'pinned hash verified {k}', dz.model_file_ok(*k) == dz.MODELS[k]['sha256'])
for s in (1, 2, 3):
    man = json.load(open(dz.MODELS[('I5H1', s)]['path'].replace('.pt', '.manifest.json')))
    check(f'I5H1 s{s} = I5 s0 emu_s{s} (variant C4r5, contract seed 0)', man['variant'] == 'C4r5' and man['contract_seed'] == 0 and man['method'] == f'emu_s{s}')
cfg9 = json.load(open(os.path.join(dz.P3, 'studies', 'protocol', 'cfg_main.json')))
FZ = os.path.join(dz.P3, 'studies', 'protocol', 'FREEZE_MANIFEST.json')
check('I9 cfg_main replication_methods use exactly the I5H1 nets', sorted(os.path.normpath(os.path.join(dz.P3, 'studies', 'protocol',
      cfg9['kernels'][m]['net'])) for m in cfg9['replication_methods']) == sorted(dz.MODELS[('I5H1', s)]['path'] for s in (1, 2, 3)))
if os.path.exists(FZ):
    fz = json.load(open(FZ)); fzs = {k: v for d in fz.values() if isinstance(d, dict) for k, v in d.items() if isinstance(v, str)}
    check('I5H1 pinned hashes = I9 FREEZE_MANIFEST', all(fzs.get(dz.MODELS[('I5H1', s)]['path']) == dz.MODELS[('I5H1', s)]['sha256'] for s in (1, 2, 3)))
else: skip('I5H1 pinned hashes = I9 FREEZE_MANIFEST', 'freeze manifest not released (the pinned hashes are checked against the files above)')
ni = dz.load('I5H1', 1)
check('I5H1 loads into p2.Emu C4r5 (hist 1, ar 4)', ni.hist == 1 and ni.ar == 4)
try:
    os.environ.setdefault('H2H_DEVICE', dz.DEV); sys.path.insert(0, os.path.join(dz.P3, 'studies', 'headtohead'))
    from h2hlib import kernels as K
    if K.DEV == dz.DEV:
        fe = K.load_p2_emu(dz.MODELS[('I5H1', 1)]['path'], 'C4r5'); ys = (torch.randint(0, 5, (4, 1, 8, 8), device=dz.DEV).float() - 2) / 2
        Tt = torch.full((4,), dz.TC, device=dz.DEV); g1 = dz.p2.gen('x'); g2 = dz.p2.gen('x')
        check('I5H1 via p2.Emu == headtohead FieldEmu (uniform T, bitwise samples)', torch.equal(ni.step(ys, Tt, g1), fe.step(ys, Tt, g2)))
    else: print('SKIP FieldEmu equality (h2hlib device differs)')
except Exception as exc:
    print('SKIP FieldEmu equality', repr(exc))
bad = p('bad_net.pt'); torch.save(nz.state_dict(), bad); orig = dict(dz.MODELS[('I5H1', 1)])  # weights altered by 1e-6
dz.MODELS[('I5H1', 1)]['path'] = bad
check('altered checkpoint file refused by pinned hash', raises(lambda: dz.load('I5H1', 1)))
dz.MODELS[('I5H1', 1)].update(orig)

# ---------- training rule: NaN -> seed+10 once; both fail -> failed manifest, permanent
def stub(fail_seeds):
    def f(name, seed, iters):
        torch.manual_seed(seed); net = dz.p2.Emu(**dz.p2.VARS[name]).to(dz.DEV)
        if seed in fail_seeds:
            with torch.no_grad(): next(net.parameters()).fill_(float('nan'))
            return net, dict(val_nll=float('nan'))
        return net, dict(val_nll=0.9)
    return f
P2_ORIG = dz.obs.P2  # the pilot-2 training arrays are not released: the stub trainer reads no data, so placeholders stand in for them
if not all(os.path.exists(os.path.join(P2_ORIG, fn)) for fn in dz.P2_DATA):
    dz.obs.P2 = p('pilot2_placeholder'); os.makedirs(dz.obs.P2)
    for fn in dz.P2_DATA: open(os.path.join(dz.obs.P2, fn), 'wb').close()
    shutil.copy(os.path.join(P2_ORIG, 'p2.py'), dz.obs.P2)  # the manifest records the trainer's sha256
nd = p('nets'); man = dz.train_h2(2, iters=1, nets_dir=nd, train_fn=stub({2}), log=dn)
check('train: NaN seed 2 -> replaced by seed 12', man['status'] == 'ok' and man['seed_used'] == 12 and man['replaced'] and len(man['attempts']) == 2)
check('train: manifest hash = file', dz.sha256_file(os.path.join(nd, 'net_C4r5h2_s2.pt')) == man['net_sha256'])
check('train: second call skips (manifest ok)', dz.train_h2(2, iters=1, nets_dir=nd, train_fn=stub(set()), log=dn)['seed_used'] == 12)
check('train: both seeds NaN -> TrainFailed', raises(lambda: dz.train_h2(3, iters=1, nets_dir=nd, train_fn=stub({3, 13}), log=dn), dz.TrainFailed))
check('train: failed manifest written, no net', json.load(open(os.path.join(nd, 'net_C4r5h2_s3.manifest.json')))['status'] == 'failed'
      and not os.path.exists(os.path.join(nd, 'net_C4r5h2_s3.pt')))
check('train: failed is permanent on rerun', raises(lambda: dz.train_h2(3, iters=1, nets_dir=nd, train_fn=stub(set()), log=dn), dz.TrainFailed))
check('train: finite seed not replaced', dz.train_h2(4, iters=1, nets_dir=nd, train_fn=stub(set()), log=dn)['seed_used'] == 4)
open(os.path.join(nd, 'net_C4r5h2_s5.pt'), 'wb').write(b'partial')
check('train: net without manifest quarantined and retrained', dz.train_h2(5, iters=1, nets_dir=nd, train_fn=stub(set()), log=dn)['status'] == 'ok')
dz.obs.P2 = P2_ORIG

# ---------- gates (N5-02)
rs = np.random.RandomState(3); phi = 0.9; nn_, C = 20000, 32; y = np.zeros((nn_, C)); e = rs.randn(nn_, C); y[0] = e[0] / math.sqrt(1 - phi ** 2)
for k in range(1, nn_): y[k] = phi * y[k - 1] + e[k]
L = 4096; A = np.round(np.sqrt(0.25 + 0.01 * y) * L * L / 2).astype(np.int64)
r = dz.tau_m2_full(A, L, maxlag=2000, W=dz.wmat(C, 100)); g = dz.tau_gates(r, A, L, 2 * nn_, 4000)
check('gate: well-sampled AR(1) passes', g['passed'], json.dumps(g['checks']))
r2 = dz.tau_m2_full(A, L, maxlag=12, W=dz.wmat(C, 100)); g2 = dz.tau_gates(r2, A, L, 2 * nn_, 4000)
check('gate: window not closed fails', not g2['checks']['window_closed'] and not g2['passed'])
Ad = A.copy(); Ad[nn_ // 2:] = np.round(Ad[nn_ // 2:] * 1.1)
check('gate: 21% m^2 drift fails stationarity', not dz.tau_gates(r, Ad, L, 2 * nn_, 4000)['checks']['stationary'])
check('gate: record < 50 tau fails estimability', not dz.tau_gates(r, A, L, int(40 * r['point']), 4000)['checks']['estimable'])
check('gate: burn < 10 tau fails estimability', not dz.tau_gates(r, A, L, 2 * nn_, int(5 * r['point']))['checks']['estimable'])
rn = dict(r, point=float('nan')); check('gate: nan tau fails', not dz.tau_gates(rn, A, L, 2 * nn_, 4000)['checks']['finite_positive'])
ok = dict(passed=True); badu = dict(passed=False)
check('gated: AGREE CI with one failing unit -> NOT_ASSESSABLE', dz.gated({'truth_L32': ok, 'C4r5_s2_L128': badu}, dz.decide_z, [-.02, .03], .0)
      == ('NOT_ASSESSABLE', ['C4r5_s2_L128']))
check('gated: all pass -> rule', dz.gated({'a': ok}, dz.decide_z, [-.02, .03], .0) == ('AGREE', []))
check('gated: memory with failing H2 unit -> NOT_ASSESSABLE', dz.gated({'C4r5h2_s3_L32': badu}, dz.decide_memory, [.1, .2], [-.01, .01])[0] == 'NOT_ASSESSABLE')
check('gated: non-finite CI -> NOT_ASSESSABLE', dz.gated({'a': ok}, dz.decide_z, [float('nan'), .03], .0)[0] == 'NOT_ASSESSABLE')
At = np.abs(np.round(rs.randn(513, 64) * 50)).astype(np.int32) + 1
zp, zb = dz.z_quench(np.zeros((513, 64), np.int32), 64, (16, 256), dz.wmat(64, 20))
check('quench gate: zero m^2 (no growth) fails', not dz.quench_gates(np.zeros((513, 64), np.int32), 64, (16, 256), zp, zb)['passed'])

# ---------- chunked autocovariance == one-shot (N5-04)
x = rs.rand(3000, 37); mu = np.full(37, x.mean())
g1 = dz.obs.acov_chains(x, 700, mu); g2 = dz.acov_chunked(x, 700, mu, chunk=5)
check('acov_chunked == obs.acov_chains', np.allclose(g1, g2, rtol=0, atol=1e-13 * np.abs(g1).max()), f'max diff {np.abs(g1 - g2).max():.2e}')
check('analysis device', dz.obs.DEV == dz.DEV, dz.DEV)
check('enforce_gpu_cap no-op on cpu / fraction on cuda', (dz.enforce_gpu_cap() is None) == (not str(dz.DEV).startswith('cuda')))
if str(dz.DEV).startswith('cuda'):
    dz.enforce_gpu_cap(1.0); torch.cuda.empty_cache()
    try:
        big = torch.empty(int(1.5 * 2 ** 30), dtype=torch.uint8, device=dz.DEV); capped = False; del big
    except torch.cuda.OutOfMemoryError:
        capped = True
    check('GPU cap enforced: 1.5 GiB allocation refused under a 1 GiB cap', capped)
    dz.enforce_gpu_cap()

shutil.rmtree(TMP, ignore_errors=True)
print('ALL PASS' if not fails else f'FAILED: {fails}'); sys.exit(1 if fails else 0)
