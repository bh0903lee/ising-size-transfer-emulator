"""Estimator tests: python test_obs.py (CUDA when available, else CPU). Each test prints PASS/FAIL; exits nonzero on failure."""
import sys, numpy as np, torch, scipy.stats, scipy.ndimage
import obs
fails = []
def check(name, cond, info=''):
    print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)
    if not cond: fails.append(name)

# 1. tau_int on AR(1): tau_int = (1+phi)/(2(1-phi)); autocov per chain unbiased form
rs = np.random.RandomState(0)
for phi in (0.5, 0.9, 0.98):
    n, C = 20000, 200; x = np.zeros((n, C)); e = rs.randn(n, C)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, n): x[t] = phi * x[t - 1] + e[t]
    g = obs.acov_chains(x, 2000, np.zeros(C)).mean(0); tau, W, ok = obs.tau_int(g); ex = (1 + phi) / (2 * (1 - phi))
    rho_ok = abs(g[5] / g[0] - phi ** 5) < 0.01
    check(f'tau_int AR1 phi={phi}', ok and abs(tau / ex - 1) < 0.03 and rho_ok, f'tau {tau:.3f} exact {ex:.3f} W {W} rho5 {g[5]/g[0]:.4f} vs {phi**5:.4f}')
# direct autocov formula check
x = rs.randn(300, 3); g = obs.acov_chains(x, 10, np.full(3, 0.1))
gd = np.array([[np.mean((x[:300 - k, c] - .1) * (x[k:, c] - .1)) for k in range(10)] for c in range(3)])
check('acov vs direct', np.abs(g - gd).max() < 1e-10)

# 2. W1 / KS vs scipy
a = rs.randint(-50, 51, 5000); b = rs.randint(-40, 61, 7000)
h1 = np.bincount(a + 60, minlength=121).astype(float); h2 = np.bincount(b + 60, minlength=121).astype(float)
w, ks = obs.cdf_dist(h1, h2, 1.0)
check('W1 vs scipy', abs(w - scipy.stats.wasserstein_distance(a, b)) < 1e-9, f'{w} {scipy.stats.wasserstein_distance(a, b)}')
check('KS vs scipy', abs(ks - scipy.stats.ks_2samp(a, b).statistic) < 1e-9)
A = rs.randint(-5, 6, (100, 4)); H = obs.chain_hist(A, 11)
check('chain_hist', all((H[c] == np.bincount(A[:, c] + 5, minlength=11)).all() for c in range(4)))

# 3. clusters vs scipy.ndimage.label with periodic union (reference)
def ref_hist(y):
    l = y.shape[0]; N = l * l; h = np.zeros(N + 1)
    for sgn in (1, -1):
        m = (y * sgn) > 0; lab, nl = scipy.ndimage.label(m); par = list(range(nl + 1))
        def f(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        for i in range(l):
            for (a1, b1) in ((lab[i, 0], lab[i, -1]), (lab[0, i], lab[-1, i])):
                if a1 and b1: par[f(a1)] = f(b1)
        roots = np.array([f(v) for v in lab.flatten()]).reshape(l, l) * m
        s = np.bincount(roots.flatten(), minlength=nl + 1)[1:]
        for v in s[s > 0]: h[v] += 1
    return h
for l, p0 in ((8, 0.2), (16, 0.2), (16, 0.0), (32, 0.1)):
    y = rs.choice([-1, -.5, 0, .5, 1], size=(20, l, l), p=[(1 - p0) / 4, (1 - p0) / 4, p0, (1 - p0) / 4, (1 - p0) / 4]).astype(np.float32)
    y[0] = 1.; y[1, :, : l // 2] = -1; y[1, :, l // 2:] = 1  # spanning / wrap cases
    hg = obs.cluster_hist(torch.as_tensor(y, device=obs.DEV)).cpu().numpy()
    ok = all(np.array_equal(hg[i], ref_hist(y[i])) for i in range(20))
    check(f'clusters l={l} p0={p0}', ok)
    if l == 16 and p0 == 0.0:
        sizes = (hg * np.arange(l * l + 1)).sum(1); nz = ((y > 0) | (y < 0)).sum((1, 2))
        check('cluster sizes sum to occupied sites', np.array_equal(sizes, nz))

# 4. Spatial accumulators: Parseval and NN correlation from S(k); bond_sum vs loops
y = torch.as_tensor(rs.choice([-1, -.5, 0, .5, 1], size=(6, 8, 8)).astype(np.float32), device=obs.DEV)
sp = obs.Spatial(6, 8); sp.add(y); r = sp.result(); yn = y.cpu().numpy()
check('Parseval S(k)', np.allclose(r['Sk'].mean((1, 2)), r['y2']))
k = 2 * np.pi * np.arange(8) / 8; cosx = np.cos(k)[:, None] + np.cos(k)[None]
check('c1 from S(k)', np.allclose((r['Sk'] * cosx).mean((1, 2)) / 2, r['c1']))
bs = np.array([sum(yn[b, i, j] * (yn[b, (i + 1) % 8, j] + yn[b, i, (j + 1) % 8]) for i in range(8) for j in range(8)) for b in range(6)])
check('bond_sum vs loops', np.allclose(obs.bond_sum(y).cpu().numpy(), bs))
cd = np.array([np.mean([.5 * yn[b, i, j] * (yn[b, (i + 1) % 8, (j + 1) % 8] + yn[b, (i + 1) % 8, (j - 1) % 8]) for i in range(8) for j in range(8)]) for b in range(6)])
check('diag corr vs loops', np.allclose(r['cd'], cd))
check('block-value distribution sums to 1', np.allclose(r['pv'].sum(1), 1))

# 5. integer series range (Audit audit A11): bounds are attained by the fully ordered field; int16 is rejected where it overflows
for L in (32, 64, 128, 256):
    l = L // 2; y1 = torch.ones(1, l, l, device=obs.DEV); b = obs.series_bounds(L)
    att = dict(A=int(2 * y1.sum()), E=int(4 * obs.bond_sum(y1)), O=int(4 * (y1 * y1).sum()))
    check(f'series bounds attained L={L}', att == b, f'{att}')
    tiny = (torch.tensor(float(b['E']), device=obs.DEV).to(torch.int16).item() == b['E'])
    fits16 = all(v <= 32767 for v in b.values())
    check(f'int16 cast faithful iff fits L={L}', tiny == fits16, f'bounds {b} fits16 {fits16}')
def raises(L, dt):
    try: obs.check_series_dtype(L, dt); return False
    except ValueError: return True
check('int16 rejected at L128 (E=32768)', raises(128, torch.int16) and obs.series_bounds(128)['E'] == 32768)
check('int16 accepted at L64', not raises(64, torch.int16))
check('int32 accepted up to L4096', all(not raises(L, torch.int32) for L in (128, 256, 1024, 4096)))
check('default dtype is int32', obs.SERIES_DTYPE == torch.int32)
# existing raw outputs (L <= 64, written as int16) stay inside their bounds -> no overflow happened
import glob, os
ok = True
for f in glob.glob(os.path.join(obs.OUT, '*.npz')):
    d = np.load(f); b = obs.series_bounds(int(d['L']))
    ok &= abs(d['A']).max() <= b['A'] and abs(d['E']).max() <= b['E'] and ('O' not in d.files or abs(d['O']).max() <= b['O'])
    ok &= abs(d['E']).max() < 32767  # strictly below int16 max: no wrapped value possible
if glob.glob(os.path.join(obs.OUT, '*.npz')): check('existing raw/*.npz within bounds and below int16 max', ok)
else: print('SKIP existing raw/*.npz within bounds and below int16 max: raw arrays not released', flush=True)
print('ALL PASS' if not fails else f'FAILED: {fails}'); sys.exit(1 if fails else 0)
