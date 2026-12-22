"""The four small-system extrapolations on the nine datasets of the main comparison (keys sxe.*; full review of
2026-12-22, items R-02, R-23a; analysis EXP-1): periodic drive of period 200, L = 128, cycles 8-23.

Reads only locked arrays and frozen score outputs (nothing is written). For each dataset <ds>
  studies/<run>/pred/small_hyst_L{8,16,24}.npz    microscopic small-system runs of the same drive
  studies/<run>/truth/truth_hyst_L128.npz         reference
  studies/<run>/pred/{emu,emu_s2,emu_s3}_hyst_L128.npz   emulator rollouts (model seeds 1-3)
  studies/<run>/score.json                        binding: recomputed r of time-resolved FSS and of the emulator
with <run> = protocol/{MAIN_OUT,REP_OUT_s1,REP_OUT_s2} (nn0-2), protocol_j2/I9_OUT_s{0,1,2} (j0-2),
potts/MAIN_OUT_proto, potts_c12/OUT_p{1,2}_proto (potts, potts1, potts2); the tags are those of claim_scope.py.

Extrapolations of <m^2>(t) from L = 8, 16, 24 to L = 128, per recorded time (definitions of
studies/driven_xi/dxi.py base_curves / nnls2, which scores them in the size scan and the period scan):
  fss   time-resolved FSS: power law in L fitted to the three sizes (log-log least squares)
  sa    L^-2 rescaling of the L = 24 run: <m^2>_24 (24/128)^2
  two   c2 + c3 L^-2, non-negative least squares
  cross crossover form 1 / (c0 + c1 L^2), non-negative least squares on 1/<m^2>
Scores against the reference on cycles 8-23: r = loop area / reference loop area - 1 (cycle-mean areas in the
(T, <m^2>) plane) and the phase-curve error E = mean over the 50 recorded phases of |log ratio| of the cycle-averaged curves.
chi = L^2 x window-mean <m^2> of the L = 24 run over that of the L = 128 reference (1 in the L^-2 regime).
NN dataset 2 (nn1): the reference is not periodic-stationary on the window, so its values are finite-window values
(as cs.unsc.*); they are reported per dataset and enter the NN ranges of chi and of the smallest |r|, as in the review.

Paired contrast |r_sa| - |r_emu| on the Potts datasets (sxe.potts.sa.emucloser.r.res): the stratified chain bootstrap of
dxi.py base_block / paired - one reference replicate shared by the extrapolation and the model, the L = 24 chains and the
model chains resampled independently, the extrapolation recomputed from the resampled small-system chains in every
replicate, interval = point +- 1.96 SD; 400 replicates, fixed seeds. The count for the phase-curve error
(sxe.potts.sa.emucloser.E) is of point estimates.
"""
import json
import zlib
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
N = 'studies'
RUN = {'nn0': f'{N}/protocol/MAIN_OUT', 'nn1': f'{N}/protocol/REP_OUT_s1', 'nn2': f'{N}/protocol/REP_OUT_s2',
       'j0': f'{N}/protocol_j2/I9_OUT_s0', 'j1': f'{N}/protocol_j2/I9_OUT_s1', 'j2': f'{N}/protocol_j2/I9_OUT_s2',
       'potts': f'{N}/potts/MAIN_OUT_proto', 'potts1': f'{N}/potts_c12/OUT_p1_proto', 'potts2': f'{N}/potts_c12/OUT_p2_proto'}
SYS = {'nn': ('nn0', 'nn1', 'nn2'), 'j2': ('j0', 'j1', 'j2'), 'potts': ('potts', 'potts1', 'potts2')}
BASES = ('fss', 'sa', 'two', 'cross')
SEEDS = ('emu', 'emu_s2', 'emu_s3')
P, LT, SA_L, C0, C1, NBOOT = 200, 128, 24, 8, 23, 400
# values of the review report (Review_261222_full_review.md section 5.2.1): (r, E) of fss, sa, two, cross; chi
REPORT = {'nn0': ((12.60, 1.83), (-0.557, 0.611), (12.76, 2.73), (1.244, 0.295), 0.538),
          'nn1': ((12.48, 1.84), (-0.562, 0.608), (12.63, 2.74), (1.223, 0.293), 0.539),
          'nn2': ((12.56, 1.84), (-0.559, 0.604), (12.71, 2.74), (1.237, 0.292), 0.540),
          'j0': ((12.81, 1.93), (-0.575, 0.524), (11.44, 2.81), (1.798, 0.408), 0.580),
          'j1': ((12.80, 1.92), (-0.576, 0.529), (11.42, 2.81), (1.794, 0.407), 0.576),
          'j2': ((12.76, 1.93), (-0.577, 0.528), (11.40, 2.81), (1.788, 0.410), 0.578),
          'potts': ((18.13, 1.88), (-0.135, 0.050), (28.30, 3.21), (1.515, 0.399), 0.935),
          'potts1': ((18.13, 1.88), (-0.135, 0.051), (28.29, 3.21), (1.515, 0.398), 0.933),
          'potts2': ((18.35, 1.88), (-0.130, 0.052), (28.38, 3.21), (1.561, 0.399), 0.932)}
FMT = {'fss': ('+.2f', '.2f', 0.0051), 'sa': ('+.3f', '.3f', 0.00051), 'two': ('+.2f', '.2f', 0.0051), 'cross': ('+.3f', '.3f', 0.00051)}


def nnls2(A, Y):
    """argmin_{x >= 0} |A x - y|^2 for two unknowns (dxi.py nnls2): the unconstrained solution if feasible, else the
    best one-column fit clipped at 0. A [n, 2], Y [n, m] -> x [2, m]."""
    A = np.asarray(A, float); Y = np.asarray(Y, float)
    c = [np.linalg.lstsq(A, Y, rcond=None)[0]]
    for i in (0, 1):
        x = np.zeros((2, Y.shape[1])); x[i] = np.maximum(A[:, i] @ Y / (A[:, i] @ A[:, i]), 0); c.append(x)
    res = np.array([((A @ x - Y) ** 2).sum(0) for x in c]); res[0, (c[0] < 0).any(0)] = np.inf
    return np.take_along_axis(np.array(c), res.argmin(0)[None, None], 0)[0]


def extrapolate(m2):
    """{L: chain-mean <m^2>(t) [nrec]} for L = 8, 16, 24 -> the four predictions at L = 128."""
    Ls = np.array(sorted(m2), float); Y = np.array([m2[int(a)] for a in Ls])
    lf = np.polyfit(np.log(Ls), np.log(Y), 1)
    a = nnls2(np.c_[np.ones(len(Ls)), Ls ** -2.], Y); c = nnls2(np.c_[np.ones(len(Ls)), Ls ** 2.], 1 / Y)
    return dict(fss=np.exp(lf[0] * np.log(LT) + lf[1]), sa=m2[SA_L] * (SA_L / LT) ** 2, two=a[0] + a[1] * LT ** -2.,
                cross=1 / (c[0] + c[1] * LT ** 2.))


def strat_weights(rs, n, nb):
    """nb stratified chain resamples (within the three initial-condition strata c % 3; h2hlib.score.strat_resample) as
    weight rows [nb, n] that sum to 1 (dxi.py Run)."""
    assert n % 3 == 0
    w = np.zeros((nb, n))
    for b in range(nb):
        for k in range(3):
            s = np.arange(k, n, 3); w[b] += np.bincount(s[rs.randint(0, len(s), len(s))], minlength=n)
    return w / n


class Drive:
    """One dataset: per-chain m^2 series of the reference, the small systems and the emulator seeds on the common grid."""

    def __init__(s, tag):
        s.tag, d = tag, ROOT / RUN[tag]
        with np.load(d / 'truth/truth_hyst_L128.npz') as z:
            s.t, s.T, s.ref = z['t'].astype(np.int64), z['T'].astype(np.float64), z['m'].astype(np.float64) ** 2
        s.cyc = (s.t - 1) // P; s.w = (s.cyc >= C0) & (s.cyc <= C1)
        s.nph = int((s.cyc == C0).sum())   # recorded phases per cycle (one record every four steps: 50)
        assert s.nph == 50 and s.w.sum() == (C1 - C0 + 1) * s.nph and all((s.cyc == k).sum() == s.nph for k in range(C0, C1 + 1))
        s.small, s.emu = {}, {}
        for L in (8, 16, 24):
            with np.load(d / f'pred/small_hyst_L{L}.npz') as z:
                assert np.array_equal(z['t'], s.t) and np.allclose(z['T'], s.T)
                s.small[L] = z['m'].astype(np.float64) ** 2
        for e in SEEDS:
            with np.load(d / f'pred/{e}_hyst_L128.npz') as z:
                assert np.array_equal(z['t'], s.t)
                s.emu[e] = z['m'].astype(np.float64) ** 2
        s.idx = [np.flatnonzero(s.cyc == k) for k in range(C0, C1 + 1)]

    def area(s, y):
        """Cycle-mean loop area in the (T, y) plane; y [nrec] or [nrec, n] -> scalar or [n]."""
        return np.mean([np.abs(np.tensordot(s.T[i], np.roll(y[i], -1, 0), (0, 0)) - np.tensordot(np.roll(s.T[i], -1), y[i], (0, 0))) / 2
                        for i in s.idx], 0)

    def phase(s, y):
        return y[s.w].reshape(C1 - C0 + 1, s.nph).mean(0)

    def score(s, y, ref):
        return float(s.area(y) / s.area(ref) - 1), float(np.abs(np.log(s.phase(y) / s.phase(ref))).mean())


def values():
    V = {}

    def put(k, v, fmt, src):
        k = f'sxe.{k}'
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    B, EM, CHI, BOOT = {}, {}, {}, {}
    for tag, run in RUN.items():
        D = Drive(tag); ref = D.ref.mean(1)
        cur = extrapolate({L: v.mean(1) for L, v in D.small.items()})
        B[tag] = {b: D.score(cur[b], ref) for b in BASES}
        EM[tag] = {e: D.score(v.mean(1), ref) for e, v in D.emu.items()}
        CHI[tag] = float(D.small[24].mean(1)[D.w].mean() * 24 ** 2 / (ref[D.w].mean() * LT ** 2))
        # binding to the scored files: the recomputed loop-area errors equal the stored ones (time-resolved FSS and
        # every scored emulator seed; NN dataset 2: the same window ratio from the stored per-cycle areas)
        c = json.loads((ROOT / run / 'score.json').read_text())['protocols']['hyst_L128']['cycles']
        assert c['pilot_window'] == list(range(C0, C1 + 1))
        wr = lambda m: sum(c['methods'][m]['A_m'][i] for i in c['pilot_window']) / sum(c['truth_A_m'][i] for i in c['pilot_window']) - 1
        assert abs(B[tag]['fss'][0] - wr('fss_t')) < 2e-3, (tag, B[tag]['fss'][0], wr('fss_t'))
        for e in SEEDS:
            assert abs(EM[tag][e][0] - wr(e)) < 1e-6, (tag, e)
            if 'rel_A_m' in c['methods'][e]:
                assert abs(EM[tag][e][0] - c['methods'][e]['rel_A_m']) < 1e-6
        src = f'{run}: pred/small_hyst_L{{8,16,24}}.npz against truth/truth_hyst_L128.npz, cycles {C0}-{C1}'
        for b, rep in zip(BASES, REPORT[tag]):
            fr, fe, tol = FMT[b]
            assert abs(B[tag][b][0] - rep[0]) < tol and abs(B[tag][b][1] - rep[1]) < tol, (tag, b, B[tag][b], rep)
            put(f'{tag}.{b}.r', B[tag][b][0], fr, f'{src}: {b} extrapolation to L = 128, r = loop area / reference - 1')
            put(f'{tag}.{b}.E', B[tag][b][1], fe, f'{src}: {b} extrapolation, phase-curve error')
        assert abs(CHI[tag] - REPORT[tag][4]) < 5.1e-4, (tag, CHI[tag])
        put(f'{tag}.chi', CHI[tag], '.3f', f'{src}: 24^2 x window-mean m^2 at L = 24 / (128^2 x that of the reference)')
        # table caption: in every dataset the L^-2 rescaling has the smallest |r| of the four
        assert min(BASES, key=lambda b: abs(B[tag][b][0])) == 'sa', tag
        if tag in SYS['potts']:   # paired chain bootstrap of |r_sa| - |r_emu| (dxi.py base_block / paired)
            rs = lambda role: np.random.RandomState(zlib.crc32(f'sxe|{tag}|{role}'.encode()))
            wt = strat_weights(rs('truth'), D.ref.shape[1], NBOOT)
            rt = D.area(D.ref @ wt.T)
            rsa = D.area(D.small[SA_L] @ strat_weights(rs('small24'), D.small[SA_L].shape[1], NBOOT).T * (SA_L / LT) ** 2) / rt - 1
            for e in SEEDS:
                re_ = D.area(D.emu[e] @ strat_weights(rs(e), D.emu[e].shape[1], NBOOT).T) / rt - 1
                d0 = abs(B[tag]['sa'][0]) - abs(EM[tag][e][0]); sd = float((np.abs(rsa) - np.abs(re_)).std(ddof=1))
                BOOT[tag, e] = (d0, d0 - 1.96 * sd, d0 + 1.96 * sd)

    isi = SYS['nn'] + SYS['j2']
    put('nn0.sa.absr', abs(B['nn0']['sa'][0]), '.2f', f"{RUN['nn0']}: |r| of the L^-2 rescaling of the L = 24 run (the smallest of the four extrapolations)")
    assert abs(abs(B['nn0']['sa'][0]) - 0.557) < 5.1e-4
    best = [min(abs(B[t][b][0]) for b in BASES) for t in isi]
    put('ising.base.absr.min', min(best), '.2f', 'smallest |r| of the four small-system extrapolations per dataset, NN 1-3 (dataset 2 finite-window) and J2 = 0.5 1-3: min')
    put('ising.base.absr.max', max(best), '.2f', 'same, max')
    assert abs(min(best) - 0.557) < 5.1e-4 and abs(max(best) - 0.577) < 5.1e-4
    assert min(best) > 0.5   # text: every one of the four misses the area by more than half on the two Ising models
    sa = [B[t]['sa'] for t in SYS['potts']]
    put('potts.sa.r.min', min(x[0] for x in sa), '+.3f', 'Potts datasets 1-3: r of the L^-2 rescaling of the L = 24 run, min'); put('potts.sa.r.max', max(x[0] for x in sa), '+.3f', 'same, max')
    put('potts.sa.absr.max', max(abs(x[0]) for x in sa), '.2f', 'Potts datasets 1-3: largest |r| of the L^-2 rescaling of the L = 24 run')
    put('potts.sa.E.min', min(x[1] for x in sa), '.3f', 'Potts datasets 1-3: phase-curve error of the L^-2 rescaling of the L = 24 run, min'); put('potts.sa.E.max', max(x[1] for x in sa), '.3f', 'same, max')
    assert abs(min(x[0] for x in sa) + 0.135) < 5.1e-4 and abs(max(x[0] for x in sa) + 0.130) < 5.1e-4
    assert abs(min(x[1] for x in sa) - 0.050) < 5.1e-4 and abs(max(x[1] for x in sa) - 0.052) < 5.1e-4
    for sname, tags in SYS.items():
        put(f'{sname}.chi.min', min(CHI[t] for t in tags), '.3f', f'chi_24 / chi_128 over the three {sname} datasets, min'); put(f'{sname}.chi.max', max(CHI[t] for t in tags), '.3f', 'same, max')
    assert max(CHI[t] for t in isi) < 0.6 < 0.9 < min(CHI[t] for t in SYS['potts'])   # text: Potts L = 24 close to the L^-2 regime, the Ising models not
    # emulator against the L^-2 rescaling on the nine Potts units
    units = [(t, e) for t in SYS['potts'] for e in SEEDS]
    nr = sum(abs(EM[t][e][0]) < abs(B[t]['sa'][0]) for t, e in units)
    nres = sum(BOOT[t, e][1] > 0 for t, e in units)
    larger = [(t, e) for t, e in units if not EM[t][e][1] < B[t]['sa'][1]]
    assert len(units) == 9 and nr == 9 and nres == 9 and larger == [('potts1', 'emu_s3')], (nr, nres, larger)
    assert all(BOOT[k][0] > 0 for k in BOOT)
    put('potts.sa.emucloser.r', nr, 'w', 'Potts units (3 datasets x 3 model seeds) with |r_emulator| < |r| of the L^-2 rescaling of the L = 24 run (point estimates)')
    put('potts.sa.emucloser.r.res', nres, 'w', f'same: units whose paired contrast |r_sa| - |r_emu| has its interval above zero (stratified chain bootstrap, {NBOOT} replicates, point +- 1.96 SD)')
    put('potts.sa.emucloser.r.dlo.min', min(BOOT[k][1] for k in BOOT), '.3f', 'same: smallest lower interval limit of |r_sa| - |r_emu| over the nine units')
    put('potts.sa.emucloser.E', 9 - len(larger), 'w', 'Potts units with a phase-curve error of the emulator below that of the L^-2 rescaling of the L = 24 run (point estimates; exception: dataset 2, model seed 3)')
    # all 18 scored-or-not Ising units: the emulator is closer in loop area than the closest extrapolation
    assert all(abs(EM[t][e][0]) < min(abs(B[t][b][0]) for b in BASES) for t in isi for e in SEEDS)
    return V


if __name__ == '__main__':
    for k, e in values().items():
        print(f"{k:40s} {format(e['v'], e['fmt']) if e['fmt'] != 'w' else e['v']}")
