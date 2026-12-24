"""The four small-system extrapolations on the ten temperature histories of the NN Ising model (keys hx.*), three datasets.

Same definitions as small_extrap_systems.py (extrapolate), target size = size of the history (128, or 64 for the two controls).
Error = mean over all recorded times of |ln(prediction / reference)| of the chain-mean m^2, as E_m2 in the stored score files.
Binding: the recomputed errors of time-resolved FSS and of the emulators equal the stored E_m2.
Reads only: studies/protocol/{MAIN_OUT,REP_OUT_s1,REP_OUT_s2}/{pred/small_*,score.json}.
"""
import json
from pathlib import Path
import numpy as np
try:
    from .small_extrap_systems import nnls2
except ImportError:
    from small_extrap_systems import nnls2

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
RUN = ['studies/protocol/' + r for r in ('MAIN_OUT', 'REP_OUT_s1', 'REP_OUT_s2')]
J2RUN = ['studies/protocol_j2/I9_OUT_s' + r for r in '012']   # diagonal couplings, temperatures rescaled to its Tc (keys hx.j2.*)
SEEDS = ('emu', 'emu_s2', 'emu_s3')


def extrapolate(m2, LT):
    Ls = np.array(sorted(m2), float); Y = np.array([m2[int(a)] for a in Ls]); lf = np.polyfit(np.log(Ls), np.log(Y), 1)
    a = nnls2(np.c_[np.ones(3), Ls ** -2.], Y); c = nnls2(np.c_[np.ones(3), Ls ** 2.], 1 / Y)
    return dict(fss=np.exp(lf[0] * np.log(LT) + lf[1]), sa=m2[24] * (24 / LT) ** 2, two=a[0] + a[1] * LT ** -2., cross=1 / (c[0] + c[1] * LT ** 2.))


def table(runs=RUN):
    R = {}
    for k, run in enumerate(runs):
        S = json.loads((ROOT / run / 'score.json').read_text())['protocols']
        assert len(S) == 10
        for p, q in S.items():
            name, LT = p.rsplit('_L', 1); LT = int(LT); ref = np.array(q['curves']['truth_m2'], float); m2 = {}
            for L in (8, 16, 24):
                with np.load(ROOT / run / f'pred/small_{name}_L{L}.npz') as z:
                    m2[L] = (z['m'].astype(np.float64) ** 2).mean(1)
            err = lambda y: float(np.abs(np.log(np.asarray(y, float) / ref)).mean())
            r = {b: err(y) for b, y in extrapolate(m2, LT).items()}
            r |= {e: err(q['curves'][f'{e}_m2']) for e in SEEDS}
            for b, key in (('fss', 'fss_t'), *((e, e) for e in SEEDS)):
                assert abs(r[b] - q['summary'][key]['E_m2']['point']) < 2e-3 * max(1, r[b]), (run, p, b, r[b], q['summary'][key]['E_m2']['point'])
            R[k, p] = r
    return R


def values():
    R = table(); V = {}; src = 'studies/protocol/{MAIN_OUT,REP_OUT_s1,REP_OUT_s2}: small_*.npz, score.json (history_extrap.py)'
    def put(k, v, fmt): V['hx.' + k] = dict(v=v, fmt=fmt, src=src)
    big = [k for k in R if k[1].endswith('L128')]; ctl = [k for k in R if k[1].endswith('L64')]
    for nm, ks in (('l128', big), ('l64', ctl)):
        for b in ('fss', 'sa', 'two', 'cross'):
            x = [R[k][b] for k in ks]; put(f'{nm}.{b}.min', min(x), '.2f'); put(f'{nm}.{b}.max', max(x), '.2f')
            put(f'{nm}.{b}.nwin', sum(R[k][e] < R[k][b] for k in ks for e in SEEDS), 'd')
        put(f'{nm}.n', 3 * len(ks), 'd')
        best = [min(R[k][b] for b in ('fss', 'sa', 'two', 'cross')) for k in ks]
        put(f'{nm}.best.nwin', sum(R[k][e] < m for k, m in zip(ks, best) for e in SEEDS), 'd')
        put(f'{nm}.best.min', min(best), '.2f'); put(f'{nm}.best.max', max(best), '.2f')
        em = [R[k][e] for k in ks for e in SEEDS]; put(f'{nm}.emu.min', min(em), '.2f'); put(f'{nm}.emu.max', max(em), '.2f')
        rt = [m / np.mean([R[k][e] for e in SEEDS]) for k, m in zip(ks, best)]; put(f'{nm}.bestratio.min', float(min(rt)), '.1f'); put(f'{nm}.bestratio.max', float(max(rt)), '.0f')
    J = table(J2RUN); jb = [k for k in J if k[1].endswith('L128')]
    jbest = [min(J[k][b] for b in ('fss', 'sa', 'two', 'cross')) for k in jb]; jem = [J[k][e] for k in jb for e in SEEDS]
    put('j2.emu.min', min(jem), '.2f'); put('j2.emu.max', max(jem), '.2f'); put('j2.best.min', min(jbest), '.2f'); put('j2.best.max', max(jbest), '.2f')
    put('j2.fss.min', min(J[k]['fss'] for k in jb), '.2f'); put('j2.fss.max', max(J[k]['fss'] for k in jb), '.2f')
    put('j2.n', 3 * len(jb), 'd'); put('j2.best.nwin', sum(J[k][e] < m for k, m in zip(jb, jbest) for e in SEEDS), 'd')
    for p in sorted({k[1] for k in R}):
        for b in ('fss', 'sa', 'two', 'cross', 'emu'):
            x = [R[k][b] for k in R if k[1] == p] if b != 'emu' else [R[k][e] for k in R if k[1] == p for e in SEEDS]
            put(f'{p.lower()}.{b}.min', min(x), '.2f'); put(f'{p.lower()}.{b}.max', max(x), '.2f')
    # effective size exponent of the window-mean m^2 between L = 16 and 24, Potts model, drive of period 200, three datasets
    from small_extrap_systems import Drive, SYS
    s = []
    for tag in SYS['potts']:
        D = Drive(tag); w = {L: D.small[L].mean(1)[D.w].mean() for L in (16, 24)}; s.append(float(-np.log(w[24] / w[16]) / np.log(1.5)))
    assert len({f'{x:.2f}' for x in s}) == 1, s
    put('potts.s1624', s[0], '.2f')
    return V


if __name__ == '__main__':
    for (k, p), r in [*table().items(), *table(J2RUN).items()]: print(k + 1, f'{p:18s}', ' '.join(f'{b}={v:.3f}' for b, v in r.items()))
    for k, v in values().items(): print(k, v['v'])
