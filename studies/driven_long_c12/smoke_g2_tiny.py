"""G2 CPU smoke (r4, PLAN.md 16.5): the FROZEN dxi.py (unchanged, as run_g2.sh runs it) on a TINY configuration derived from
cfg_c1.json (the real contract-1 C4r5 nets, seeds 1-3), test RNG root, scratch output; then the r4 operations layer on it.
  python -B smoke_g2_tiny.py 2>&1 | tee smoke_g2_cpu_audit1205.log      (removes SCRATCH_smoke_tiny unless --keep)
Stages as separate dxi.py processes: plan, truth refused before the lock, small, emu, baseline, lock, truth, score.
Then: g2_ops.py finite on the run (every job file, raw m/ec finite) -> 0; g2_ops.py watch --once on the scratch root
(card_watch.py, no quarantine, no alarm, GPU-h report) -> 0; a copy with one NaN in a truth file's m -> finite 1 and
watch --once 2 with STOP + NONFINITE.json written in the copy. Numbers are tiny-run numbers (not physics).
Audit re-audit 12-05 (R03): the GPU stages small, emu and truth run through g2_worker.py (frozen dxi.main + quarantine
check before every claim, G2_ROOT = the scratch root), as the launcher's worker does; plan, baseline, lock, score: dxi.py."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; PY = sys.executable; CODE = H.parent / 'driven_xi'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
ok = True
def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  {info}' if info else ''), flush=True)
def dxi(*a):
    return subprocess.run([PY, '-B', 'dxi.py'] + list(a), env=ENV, cwd=str(CODE), capture_output=True, text=True)
def g2w(*a):   # Audit re-audit 12-05 R03: the launcher's worker wrapper (G2_ROOT = scratch root for its quarantine check)
    return subprocess.run([PY, '-B', str(H / 'g2_worker.py')] + list(a), env=dict(ENV, G2_ROOT=str(S)), cwd=str(CODE), capture_output=True, text=True)
def ops(*a):
    return subprocess.run([PY, '-B', str(H / 'g2_ops.py')] + list(a), env=ENV, capture_output=True, text=True)
print('smoke_g2_tiny', time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), flush=True); t00 = time.time()
c = json.loads((H / 'cfg_c1.json').read_text())
c.update(name='G2 smoke (tiny, not physics)', rng_root='g2_smoke_tiny_audit1205',
         periods=[dict(P=40, n=6, window_start=2, rec_every=1), dict(P=80, n=5, window_start=2, rec_every=2)], burn=40, chains=12,
         small_sizes=[8, 12, 16], sa_L=16, truth_sizes=[16, 32, 64], target_L=32, big_L=64, s_pairs=[[16, 32], [32, 64]], s_pairs_small=[[12, 16]],
         emu=dict(L=32, seeds=[1, 2, 3]), emu_big=dict(L=64, seeds=[1], P=[80], chains=6), nboot=24, n_halfsplit=6)
c['periodic'] = dict(c['periodic'], nb=20); c['jobs'] = dict(c['jobs'], ckpt_min_s=0, seg_max=16, poll_s=1, heartbeat_s=1, min_free_gb=1)
c['stop_rule'] = dict(c['stop_rule'], max_gpu_h=1)
S = H / 'SCRATCH_smoke_tiny'; shutil.rmtree(S, ignore_errors=True); S.mkdir(); cp = S / 'cfg_c1.json'; cp.write_text(json.dumps(c, indent=1))
out = S / 'OUT_c1'; A = ['--cfg', str(cp), '--out', str(out)]
r = dxi('plan', *A); check('plan', r.returncode == 0, f'{len(r.stdout.strip().splitlines()) - 1} jobs')
r = dxi('truth', *A); check('truth refused before the lock', r.returncode != 0 and 'LOCK.json' in r.stderr)
for st in ('small', 'emu', 'baseline', 'lock', 'truth', 'score'):
    t0 = time.time(); r = (g2w if st in ('small', 'emu', 'truth') else dxi)(st, *A); check(f'{st}' + (' (g2_worker.py)' if st in ('small', 'emu', 'truth') else ''), r.returncode == 0, f'{time.time() - t0:.0f} s ' + r.stderr[-300:])
sc = json.loads((out / 'score.json').read_text()); check('score.json (lock and truth manifest verified)', sc['lock']['ok'] and sc['truth_manifest']['ok'] and set(sc['P']) == {'40', '80'})
meta = json.loads(str(np.load(out / 'pred' / 'emu_s2_P80_L32.npz')['meta'])); check('emulator npz carries the contract-1 net sha of cfg_c1.json', meta['net_sha256'] == c['kernels']['emu_s2']['sha256'])
r = ops('finite', '--cfg', str(cp), '--out', str(out)); check('g2_ops finite on the run -> 0', r.returncode == 0, r.stdout.strip()[-160:])
r = ops('watch', '--once', '--root', str(S)); check('g2_ops watch --once -> 0 (no quarantine, no alarm), GPU-h reported', r.returncode == 0 and 'c1:' in r.stdout and not list(S.glob('QUARANTINE_*')),
                                                    [x for x in r.stdout.splitlines() if 'c1:' in x][-1:])
# a copy with one NaN in raw m of a truth file
S2 = H / 'SCRATCH_smoke_tiny_nan'; shutil.rmtree(S2, ignore_errors=True); shutil.copytree(S, S2); o2 = S2 / 'OUT_c1'; cp2 = S2 / 'cfg_c1.json'
f = o2 / 'truth' / 'truth_P40_L32.npz'; z = dict(np.load(f)); z['m'] = z['m'].copy(); z['m'][3, 1] = np.nan; f.unlink(); np.savez(f, **z)
r = ops('finite', '--cfg', str(cp2), '--out', str(o2)); check('NaN in raw m of a truth file: finite -> 1 naming the file', r.returncode == 1 and 'truth/truth_P40_L32.npz' in r.stdout)
r = ops('watch', '--once', '--root', str(S2)); check('NaN: watch --once -> 2, OUT STOP + NONFINITE.json written, ALARM logged', r.returncode == 2 and (o2 / 'STOP').exists() and (o2 / 'NONFINITE.json').exists() and 'ALARM' in r.stdout)
x = sc['P']['80']; m = x['models']['emu_s1_L32']
print(f"tiny-run numbers (12 chains, not physics): emu_s1 L32 P80 r {m['r']['point']:.3f}, E_m2 {m['E_m2']['point']:.3f}; total {time.time() - t00:.0f} s", flush=True)
if '--keep' not in sys.argv:
    shutil.rmtree(S, ignore_errors=True); shutil.rmtree(S2, ignore_errors=True)
print('ALL PASS' if ok else 'FAILURES'); sys.exit(0 if ok else 1)
