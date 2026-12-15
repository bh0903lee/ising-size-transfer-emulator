"""N5-04 probe: analysis memory/time at the REAL L128 truth shape (753 500 records x 192 chains, int32 -> float64 m^2), synthetic
AR(1) magnetisation with tau_int(m) ~ 1320 records (no simulation data, no emulator output). CPU only. Writes analysis_mem_probe.json.
  python analysis_mem_probe.py chunked     : dz.tau_m2_full (chain-chunked obs.acov_chains on CPU, bootstrap in row blocks) under the
                                             analyze_main RLIMIT_DATA cap; also checks equality with the one-shot path on a column subset
  python analysis_mem_probe.py oneshot     : the ORIGINAL path (obs.acov_chains on all 192 chains at once + W @ g in one block) on CPU,
                                             uncapped, to measure what the original code would have needed (proxy for its GPU footprint)"""
import os, sys, json, time, resource
os.environ.setdefault('DZ_DEVICE', 'cpu')
import numpy as np
from scipy.signal import lfilter
import dz, analyze_main

MODE = sys.argv[1]; L = 128; n = 1507000 // 2; C = 192
OUT = os.path.join(dz.HERE, 'analysis_mem_probe.json')


def series():
    rs = np.random.RandomState(20261019); phi = np.exp(-1 / 1320.); A = np.empty((n, C), np.int32)
    for c0 in range(0, C, 8):  # generated in column blocks so that the baseline RSS does not mask the analysis peak
        y = lfilter([1.], [1., -phi], rs.randn(n, 8) * np.sqrt(1 - phi ** 2), axis=0)
        A[:, c0:c0 + 8] = np.round(np.clip(0.35 * y, -1, 1) * L * L / 2)
    return A


def rss_gb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


res = json.load(open(OUT)) if os.path.exists(OUT) and MODE != 'chunked' else {}
A = series(); base = rss_gb()
if MODE == 'chunked':
    lim = analyze_main.set_mem_cap()
    t0 = time.time(); r = dz.tau_m2_full(A, L, W=dz.wmat(C, dz.NB, 1)); dt = time.time() - t0
    gt = dz.tau_gates(r, A, L, 1507000, 96000)
    # equality with the one-shot obs.acov_chains on a 24-column subset (same formula; chunk boundaries inside the subset)
    x = dz.m2_series(A[:, :24], L); mu = np.full(24, x.mean()); ml = 5000
    g1 = dz.obs.acov_chains(x, ml, mu); g2 = dz.acov_chunked(x, ml, mu, chunk=5)
    res['chunked'] = dict(shape=[n, C], chunk=dz.ACOV_CHUNK, rlimit_data_gb=lim / 2 ** 30, peak_rss_gb=rss_gb(), rss_after_series_gb=base,
                          wall_s=dt, threads=os.environ.get('OMP_NUM_THREADS'), tau_point_sweeps=r['point'], tau_ci=dz.ci(r['boot']),
                          closed=r['closed'], boot_closed_frac=r['boot_closed_frac'], gate=gt,
                          equality_vs_oneshot=dict(max_abs=float(np.abs(g1 - g2).max()), max_rel=float(np.abs(g1 - g2).max() / np.abs(g1).max()),
                                                   bitwise=bool(np.array_equal(g1, g2))))
else:
    x = dz.m2_series(A, L); t0 = time.time()
    g = dz.obs.acov_chains(x, n // 4, np.full(C, x.mean())); W = dz.wmat(C, dz.NB, 1); gb = W @ g; dt = time.time() - t0
    res['oneshot_original'] = dict(shape=[n, C], peak_rss_gb=rss_gb(), rss_after_series_gb=base, wall_s=dt,
                                   note='original obs.acov_chains (192 chains in one 256-chain block) + W @ g [1000 x n/4] in one block; '
                                        'CPU proxy for the GPU footprint of the original analysis (p2.DEV=cuda)')
json.dump(res, open(OUT, 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
