"""Homogeneity of the reference runs of the same design (keys refh.*; full review of 2026-12-22, item R-20c;
supplementary section on the reference uncertainty).

Reads only locked reference arrays and the effective configurations of their studies (nothing is written):
  studies/<study>/<OUT>/truth/truth_P<P>_L<L>.npz   microscopic reference run (per-chain |m|, record times)
  studies/<study>/<OUT>/cfg_effective.json          drive, run length, cycle window, burn-in, chain count
Runs: every NN (J2 = 0) reference run of the standard drive T(t) = 2.27 + 0.25 sin(2 pi t / P) written by the dxi.py
scorer family (the run list RUNS below is fixed; a run directory that appears or disappears stops the build). A set =
runs with the same period, size, number of cycles, cycle window, burn-in, chain count and record interval. Designs with a
single run have nothing to compare and are left out: the period scan at its original run length (driven_xi/OUT, half the
cycles of the sets used here) and the sizes L = 16, 24, 32 of the size scan.
Test: per run the window-mean m^2 (mean over chains of the per-chain window mean) and its chain standard error; per set
chi^2 = sum ((x - weighted mean) / SE)^2 on (runs - 1) degrees of freedom; pooled chi^2 = sum over sets, with the
chi-square survival probability.
Loop area (keys refh.area.*): the same sets and the same test for the loop area A of the scorer (dxi.py quant:
proto.cycle_areas of the chain-mean m^2 in the (T, m^2) plane, absolute value per cycle, mean over the cycle window).
Its standard error is the SD of the scorer's stratified chain bootstrap (chains resampled with replacement within the
three initial-state groups, chain % 3; h2hlib.score.strat_resample), here with NBOOT replicates and a fixed seed per
run (the scorer uses 400). The signed shoelace area is linear in the chains and has the same sign in every window cycle
of every run (asserted), so A is the mean over chains of a per-chain signed area; the analytic standard error of that
mean (within-group variances) is computed as a check and gives the same chi^2 (asserted). The point values and the
bootstrap SDs agree with the stored score.json values of the runs that have them (asserted).
"""
import json
import re
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
N = ROOT / 'studies'
# run directories per (period, size); 104 runs in 15 sets (fixed 2026-12-22)
SHORT = ['colour_resample/OUT', 'driven_short_long/OUT_c0', 'driven_short_long/OUT_c1', 'driven_short_long/OUT_c2', 'failed_spatial/OUT',
         'local_kernel/OUT_dxi', 'prior_work/OUT_dxi_A', 'spatial_groups/OUT']
S128 = ['clock_rescale/OUT', 'drive_structure/OUT', 'drive_structure/OUT_c1', 'drive_structure/OUT_c2']
LONG = ['driven_long_c12/OUT_c1', 'driven_long_c12/OUT_c2', 'driven_xi_long/OUT']
P16 = ['colour_resample/OUT', 'failed_spatial/OUT', 'local_kernel/OUT_dxi', 'prior_work/OUT_dxi_A', 'spatial_groups/OUT'] + LONG
LS = 'drive_sensitivity/OUT_Lscan_32_64'
RUNS = {(200, 64): SHORT + [LS], (200, 128): SHORT + S128, (200, 256): SHORT,
        (400, 64): SHORT, (400, 128): SHORT + S128, (400, 256): SHORT,
        (1600, 64): P16 + [LS], (1600, 128): P16 + S128, (1600, 256): P16,
        (3200, 64): LONG, (3200, 128): LONG, (3200, 256): LONG,
        (6400, 64): LONG, (6400, 128): LONG, (6400, 256): LONG}


def design(d, P):
    """Design key of period P in a run directory, or None if the study is not an NN run of the standard drive."""
    c = json.loads((d / 'cfg_effective.json').read_text())
    dr = c.get('drive', {})
    if c.get('J2', 0) != 0 or dr.get('T_mid') != 2.27 or dr.get('amp') != 0.25:
        return None
    per = [x for x in c['periods'] if x['P'] == P]
    return (per[0]['n'], per[0]['window_start'], c['burn'], c['chains'], per[0].get('rec_every')) if per else None


NBOOT = 2000


def cycle_area_chains(t, T, m2, P, cycles):
    """Signed shoelace area of each chain's m^2 in the (T, m^2) plane per cycle -> [n_cycles, chains]; the scorer's loop
    area of chain weights w is mean over cycles of |S @ w| (proto.cycle_areas of the weighted mean, proto.cycle_of)."""
    cyc = (t - 1) // P; S = []
    for c in cycles:
        sel = cyc == c; x, v = T[sel], m2[sel]
        S.append((x @ np.roll(v, -1, 0) - np.roll(x, -1) @ v) / 2)
    return np.array(S)


def strat_weights(rs, B, nb):
    """nb stratified chain resamples as weight rows [nb, B] that sum to 1 (three initial-state groups, chain % 3)."""
    assert B % 3 == 0
    n = B // 3; w = np.empty((nb, B))
    for k in range(3):
        w[:, k::3] = rs.multinomial(n, np.full(n, 1 / n), size=nb) / B
    return w


def area_stats(S, rs, nb=NBOOT):
    """Loop area, its stratified-bootstrap SD and the analytic standard error of the per-chain signed areas."""
    sm = S.mean(1); assert (np.sign(sm) == np.sign(sm[0])).all()   # same orientation in every cycle: A is linear in the chains
    A = float(np.abs(sm).mean()); a = (S * np.sign(sm)[:, None]).mean(0)
    assert abs(a.mean() - A) < 1e-12
    sdb = float(np.abs(S @ strat_weights(rs, S.shape[1], nb).T).mean(0).std(ddof=1))
    sea = float(np.sqrt(sum(a[k::3].var(ddof=1) / len(a[k::3]) for k in range(3))) / 3)
    return A, sdb, sea


def chi2_set(x, se):
    x, se = np.asarray(x), np.asarray(se)
    w = 1 / se ** 2; mu = (x * w).sum() / w.sum(); z = (x - mu) / se
    return float((z ** 2).sum()), len(x) - 1, z


def values():
    V = {}

    def put(k, v, fmt, src):
        k = f'refh.{k}'
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    # the fixed list is complete: the runs on disk, grouped by design, are the sets of RUNS plus single-run designs
    found = defaultdict(dict)   # (P, L, cycles, window start, burn-in, chains, record interval) -> {run directory: True}
    for f in sorted(N.glob('*/OUT*/truth/truth_P*_L*.npz')):
        d = f.parents[1]
        if not (d / 'cfg_effective.json').exists():
            continue
        P, L = map(int, re.fullmatch(r'truth_P(\d+)_L(\d+)\.npz', f.name).groups())
        k = design(d, P)
        if k is not None:
            found[(P, L) + k][str(d.relative_to(N))] = True
    multi = {k: sorted(v) for k, v in found.items() if len(v) > 1}
    assert len({k[:2] for k in multi}) == len(multi)   # one multi-run design per (period, size)
    assert {k[:2]: v for k, v in multi.items()} == {pl: sorted(v) for pl, v in RUNS.items()}, \
        'reference runs of the standard NN drive on disk differ from the fixed list RUNS (update the list and the values asserted below)'
    DES = {k[:2]: k[2:] for k in multi}
    # designs with a single run (nothing to compare; left out): the period scan at its original run length
    # (driven_xi/OUT, P = 100-6400) and the small sizes of the size scan (L = 16, 24, 32)
    single = {(k[:2], d) for k, v in found.items() if len(v) == 1 for d in v}
    assert all(d == 'driven_xi/OUT' or (d.startswith('drive_sensitivity/OUT_Lscan_') and pl[1] <= 32) for pl, d in single) and len(single) == 27, sorted(single)

    tot, dof, per, nruns, seen = 0., 0, {}, 0, set()
    AR, ZM, nsc = {}, {}, 0   # loop area per set: [(run, A, bootstrap SD, analytic SE)]; window-mean m^2 z per run
    for (P, L), dirs in sorted(RUNS.items()):
        n, ws, burn, chains, _ = DES[P, L]
        assert chains == 1320 and ws * 2 == n   # second half of the run is the cycle window
        x, se = [], []; AR[P, L] = []
        for d in dirs:
            with np.load(N / d / 'truth' / f'truth_P{P}_L{L}.npz') as z:
                t, T, m = z['t'], z['T'].astype(np.float64), z['m'].astype(np.float64)
            assert m.shape[1] == chains and t[-1] == n * P
            pc = (m[t > ws * P] ** 2).mean(0)
            x.append(pc.mean()); se.append(pc.std(ddof=1) / np.sqrt(len(pc)))
            A, sdb, sea = area_stats(cycle_area_chains(t, T, m ** 2, P, range(ws, n)), np.random.RandomState(zlib.crc32(f'refh.area {d} {P} {L}'.encode())))
            assert abs(sdb / sea - 1) < 0.08, (d, P, L, sdb, sea)   # bootstrap SD = analytic chain standard error (Monte Carlo error of 2,000 replicates)
            AR[P, L].append((d, A, sdb, sea))
            sc = N / d / 'score.json'
            if sc.exists():   # stored scorer values of the same reference (400 replicates, the scorer's own seed)
                tr = json.loads(sc.read_text())['P'][str(P)]['truth']
                a = tr[str(L)]['A'] if str(L) in tr else tr['A']   # the structure and clock studies score L = 128 only
                assert abs(a['point'] - A) < 1e-9 and abs(a['sd'] / sea - 1) < 0.15, (d, P, L, a['point'], A, a['sd'], sea)
                nsc += 1
        x, se = np.array(x), np.array(se)
        ZM[P, L] = dict(zip(dirs, chi2_set(x, se)[2]))
        assert len(set(np.round(x, 12))) == len(x) and not seen & set(np.round(x, 12))   # distinct runs, no copied file
        seen |= set(np.round(x, 12))
        w = 1 / se ** 2; mu = (x * w).sum() / w.sum()
        per[P, L] = (float((((x - mu) / se) ** 2).sum()), len(x) - 1)
        tot += per[P, L][0]; dof += per[P, L][1]; nruns += len(x)

    from scipy.stats import chi2
    p = float(chi2.sf(tot, dof))
    src = 'studies/*/OUT*/truth/truth_P*_L*.npz (run list in ref_homogeneity.py RUNS; NN, T = 2.27 + 0.25 sin, 1,320 chains)'
    put('nruns', nruns, 'd', f'{src}: reference runs in sets of the same design')
    put('ngroups', len(RUNS), 'd', f'{src}: sets (period 200-6400 x L = 64, 128, 256; same cycles, cycle window, burn-in, chains)')
    put('chi2', tot, '.1f', f'{src}: pooled chi^2 of the window-mean m^2 about the weighted set means (chain standard errors)')
    put('dof', dof, 'd', 'same: degrees of freedom (runs - sets)')
    put('p', p, '.2f', 'same: chi-square survival probability')
    put('p1600.l128.chi2', per[1600, 128][0], '.1f', f'{src}: chi^2 of the set P = 1600, L = 128 (12 runs)')
    put('p1600.l128.dof', per[1600, 128][1], 'd', 'same: degrees of freedom')
    # values of the review report (R-20c): 104 runs, 15 sets, chi^2 = 91.0 on 89, p = 0.42; P = 1600, L = 128: 21.9 on 11
    assert (nruns, len(RUNS), dof, per[1600, 128][1]) == (104, 15, 89, 11)
    assert abs(tot - 91.0) < 0.051 and abs(p - 0.42) < 0.0051 and abs(per[1600, 128][0] - 21.9) < 0.051, (tot, p, per[1600, 128])
    # text: periods 200-6400, L = 64, 128 and 256; the pooled test does not reject; the P = 1600, L = 128 set is the one
    # set with an elevated value (the only one beyond the 95% point of its own chi-square distribution)
    assert sorted({P for P, _ in RUNS}) == [200, 400, 1600, 3200, 6400] and sorted({L for _, L in RUNS}) == [64, 128, 256]
    assert p > 0.05
    assert [k for k, (c, n) in per.items() if chi2.sf(c, n) < 0.05] == [(1600, 128)]

    # ---- loop area: the same sets, stratified chain-bootstrap SD (analytic chain standard error as a check)
    SG, FS = 'spatial_groups/OUT', 'failed_spatial/OUT'   # the two period-1600 references of n14b.xref.p1600.*
    pa, pe, za = {}, {}, {}
    for k, rows in AR.items():
        xa = [r[1] for r in rows]
        c, n, z = chi2_set(xa, [r[2] for r in rows]); pa[k] = (c, n); za[k] = dict(zip((r[0] for r in rows), z))
        pe[k] = chi2_set(xa, [r[3] for r in rows])[0]
    ta, te = sum(c for c, _ in pa.values()), sum(pe.values())
    assert sum(n for _, n in pa.values()) == dof and nsc == nruns   # every run has a score.json with the reference loop area
    p_a = float(chi2.sf(ta, dof))
    asrc = src + '; loop area of the scorer (cycle-mean shoelace area of the chain-mean m^2), stratified chain bootstrap, 2,000 replicates'
    put('area.chi2', ta, '.1f', f'{asrc}: pooled chi^2 of the loop area about the weighted set means')
    put('area.dof', dof, 'd', 'same: degrees of freedom (runs - sets)')
    put('area.p', p_a, '.2f', 'same: chi-square survival probability')
    put('area.chi2.analytic', te, '.1f', 'same with the analytic chain standard error of the per-chain signed loop area (check of the bootstrap)')
    put('area.p.analytic', float(chi2.sf(te, dof)), '.2f', 'same: chi-square survival probability')
    c16, n16 = pa[1600, 128]
    put('area.p1600.l128.chi2', c16, '.1f', f'{asrc}: chi^2 of the set P = 1600, L = 128 (12 runs)')
    put('area.p1600.l128.dof', n16, 'd', 'same: degrees of freedom')
    put('area.p1600.l128.p', float(chi2.sf(c16, n16)), '.3f', 'same: chi-square survival probability of that set alone')
    put('area.rest.chi2', ta - c16, '.1f', f'{asrc}: pooled chi^2 of the other 14 sets')
    put('area.rest.dof', dof - n16, 'd', 'same: degrees of freedom')
    put('area.rest.p', float(chi2.sf(ta - c16, dof - n16)), '.2f', 'same: chi-square survival probability')
    zall = {(k, d): v for k, zz in za.items() for d, v in zz.items()}
    kmax = max(zall, key=lambda q: abs(zall[q]))
    put('area.zmax', abs(zall[kmax]), '.1f', f'{asrc}: largest |z| of a run about its weighted set mean ({kmax[1]}, P = {kmax[0][0]}, L = {kmax[0][1]})')
    put('area.zmax.rest', max(abs(v) for q, v in zall.items() if q != kmax), '.1f', 'same: largest |z| of all other runs')
    put('area.nz3', sum(1 for v in zall.values() if abs(v) > 3), 'd', 'same: runs with |z| > 3')
    put('area.nz2', sum(1 for v in zall.values() if abs(v) > 2), 'd', 'same: runs with |z| > 2 (about 4.7 expected of 104 for independent normal deviates)')
    # the set P = 1600, L = 128 without its most deviant run (the chain-group reference spatial_groups/OUT)
    rows = [r for r in AR[1600, 128] if r[0] != SG]
    c11, n11, _ = chi2_set([r[1] for r in rows], [r[2] for r in rows])
    put('area.p1600.l128.loo.chi2', c11, '.1f', f'{asrc}: chi^2 of the set P = 1600, L = 128 without the chain-group reference (11 runs)')
    put('area.p1600.l128.loo.dof', n11, 'd', 'same: degrees of freedom')
    put('area.loo.chi2', ta - c16 + c11, '.1f', f'{asrc}: pooled chi^2 without the chain-group reference at P = 1600, L = 128 (103 runs)')
    put('area.loo.dof', dof - 1, 'd', 'same: degrees of freedom')
    put('area.loo.p', float(chi2.sf(ta - c16 + c11, dof - 1)), '.2f', 'same: chi-square survival probability')
    # the two period-1600 references of n14b.xref.p1600.* within their set
    for tag, d in (('sg', SG), ('fs', FS)):
        put(f'area.p1600.l128.z.{tag}', za[1600, 128][d], '+.1f', f'{asrc}: z of the loop area of {d} about the weighted mean of the set P = 1600, L = 128')
        put(f'p1600.l128.z.{tag}', ZM[1600, 128][d], '+.1f', f'{src}: z of the window-mean m^2 of {d} about the weighted mean of the set P = 1600, L = 128')
    A16 = {r[0]: r for r in AR[1600, 128]}
    put('area.p1600.l128.xref.pct', 100 * (A16[FS][1] / A16[SG][1] - 1), '+.1f', 'loop area of failed_spatial/OUT over spatial_groups/OUT - 1, % (P = 1600, L = 128; = n14b.xref.p1600.apct)')
    put('area.p1600.l128.xref.z', (A16[FS][1] - A16[SG][1]) / np.hypot(A16[FS][2], A16[SG][2]), '+.1f', 'same, z with the bootstrap SDs of this module (n14b.xref.p1600.az uses the stored 400-replicate SDs)')
    put('area.p1600.l128.sg.pct', 100 * (A16[SG][1] / np.mean([r[1] for r in rows]) - 1), '+.1f', 'loop area of spatial_groups/OUT over the mean of the other 11 runs of the set - 1, %')
    put('area.nsets.p05', sum(1 for c, n in pa.values() if chi2.sf(c, n) < 0.05), 'd', f'{asrc}: sets beyond the 95% point of their own chi-square distribution')
    from scipy.stats import norm
    put('area.zmax.pbonf', min(1., len(zall) * 2 * float(norm.sf(abs(zall[kmax])))), '.3f', 'same: two-sided normal tail probability of the largest |z| times the number of runs (Bonferroni)')
    zm = {(k, d): v for k, zz in ZM.items() for d, v in zz.items()}
    kmm = max(zm, key=lambda q: abs(zm[q]))
    put('zmax', abs(zm[kmm]), '.1f', f'{src}: largest |z| of the window-mean m^2 of a run about its weighted set mean ({kmm[1]}, P = {kmm[0][0]}, L = {kmm[0][1]})')
    put('zmax.pbonf', min(1., len(zm) * 2 * float(norm.sf(abs(zm[kmm])))), '.2f', 'same: two-sided normal tail probability times the number of runs (Bonferroni)')
    # values of the analysis of 2026-12-22: chi^2 = 107.4 on 89 (p = 0.09; analytic standard errors 106.6, p = 0.10); the set
    # P = 1600, L = 128 has 30.1 on 11 and is the only set beyond its own 95% point; the other 14 sets 77.3 on 78; the most
    # deviant run is the chain-group reference at P = 1600, L = 128 (z = -3.9; window-mean m^2 of the same run: z = -3.4, also
    # the largest); without it the pooled value is 91.0 on 88
    assert abs(ta - 107.4) < 0.051 and abs(te - 106.6) < 0.051 and abs(ta - te) < 2 and 0.05 < p_a < 0.10 and chi2.sf(te, dof) > 0.05, (ta, te, p_a)
    assert abs(c16 - 30.1) < 0.051 and n16 == 11 and abs(ta - c16 - 77.3) < 0.051 and abs(c11 - 13.8) < 0.051 and n11 == 10
    assert [k for k, (c, n) in pa.items() if chi2.sf(c, n) < 0.05] == [(1600, 128)]
    assert kmax == ((1600, 128), SG) and kmm == ((1600, 128), SG) and zall[kmax] < -3.5 and abs(za[1600, 128][FS]) < 1
    assert V['refh.area.nz3']['v'] == 1 and chi2.sf(ta - c16 + c11, dof - 1) > 0.3
    assert abs(V['refh.area.p1600.l128.xref.pct']['v'] - 4.7) < 0.051   # = n14b.xref.p1600.apct (+4.7)
    return V


if __name__ == '__main__':
    for k, e in values().items():
        print(f"{k:28s} {format(e['v'], e['fmt'])}")
