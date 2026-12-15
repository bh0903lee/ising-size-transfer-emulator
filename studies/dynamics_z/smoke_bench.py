"""Tiny smoke + throughput bench (outputs to /tmp only). Prints seconds per record (2 sweeps) and peak GPU memory."""
import time, json, os, sys, torch, numpy as np
import dz
out = {}; T = '/tmp/user_dz_smoke'; os.makedirs(T, exist_ok=True)
def bench(label, fn):
    torch.cuda.reset_peak_memory_stats(); t = time.time(); fn(); torch.cuda.synchronize(); s = time.time() - t
    out[label] = dict(sec=round(s, 2), peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2)); print(label, out[label], flush=True)
dn = open(os.devnull, 'w')
for f in os.listdir(T): os.remove(os.path.join(T, f))
nets = {k: dz.load(*k) for k in [('C4r5', 1), ('C4r5h2', 1)]}
for L in (32, 64, 128):
    bench(f'eq truth L{L} 192ch 400rec', lambda: dz.eq_run('truth', None, L, 192, 0, 800, 'b', f'{T}/t{L}.npz', prefix='dz-smoke', log=dn))
    for k, n in nets.items():
        if L == 128 or k[0] == 'C4r5':
            bench(f'eq {k[0]} L{L} 192ch 100rec', lambda: dz.eq_run('emu', n, L, 192, 0, 200, 'b', f'{T}/e{k[0]}{L}.npz', prefix='dz-smoke', log=dn))
bench('quench truth L128 512ch 64rec', lambda: dz.quench_run('truth', None, 128, 512, 128, 'truth', f'{T}/qt.npz', prefix='dz-smoke', log=dn))
bench('quench C4r5 L128 512ch 64rec', lambda: dz.quench_run('emu', nets[('C4r5', 1)], 128, 512, 128, 'C4r5_s1', f'{T}/qe.npz', prefix='dz-smoke', log=dn))
q1, q2 = np.load(f'{T}/qt.npz')['A'], np.load(f'{T}/qe.npz')['A']
print('smoke: quench shapes', q1.shape, q2.shape, 'x0 shared', bool((q1[0] == q2[0]).all()), 'zq (truth, tiny window)', dz.z_quench(q1, 128, (16, 128))[0])
e = np.load(f'{T}/eC4r5128.npz'); print('smoke: eq emu L128', e['A'].shape, e['A'].dtype, 'finite m2', float(dz.m2_series(e['A'], 128).mean()))
json.dump(out, open(os.path.join(dz.HERE, 'smoke_bench.json'), 'w'), indent=1)
