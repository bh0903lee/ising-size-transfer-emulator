"""colour_resample_small: independent colour resampling of AR4-RF5 at the training sizes L = 16 and 24 (same networks,
drive, window and chain count as the L = 128 runs of e3_colour_resample.py; microscopic references of the same size from
colour_resample/OUT/pred/small_P*_L*.npz; plus equilibrium at T = 2.27 and 2.52).

Reads only (sha256 pinned): studies/colour_resample_small/OUT/score.json (crs_small_post.py score).
Keys e3s.*
"""
import spatial_lock as SL

SRC = 'studies/colour_resample_small/OUT/score.json'
PINS = {SRC: '016e7b5be0baf95a2c378074763f019d0927c2307d136457679fd4f2324f15ab'}
SIZES, PS, SEEDS = (16, 24), (200, 400, 1600), range(1, 7)


def values():
    SL.pinned(PINS)
    S = SL.rd(SRC)
    assert S['summary']['complete'] is True and not S['missing'] and S['smoke'] is False
    V = {}

    def put(k, v, fmt, src):
        V[f'e3s.{k}'] = dict(v=v, fmt=fmt, src=f'{SRC}: {src}')

    D = S['drive']
    assert set(D) == {f'L{L}_P{P}' for L in SIZES for P in PS}
    U = lambda L, P, a: [D[f'L{L}_P{P}']['units'][f'{a}_s{s}']['m2_ratio']['point'] for s in SEEDS]
    for a, sl in (('intact', 'int'), ('cut-rep', 'rep')):
        allv = []
        for L in SIZES:
            v = [x for P in PS for x in U(L, P, a)]
            allv += v
            put(f'm2r.{sl}.l{L}.min', min(v), '.2f', f'window-mean m2 / reference of the same size, {a}, L={L}, min over P and seeds')
            put(f'm2r.{sl}.l{L}.max', max(v), '.2f', 'same, max')
        put(f'm2r.{sl}.min', min(allv), '.2f', f'window-mean m2 / reference, {a}, min over L=16,24, P and seeds')
        put(f'm2r.{sl}.max', max(allv), '.2f', 'same, max')

    # text: the excess lies above 1 at both sizes and every period, and grows with the lattice size (16 < 24 < 128) at every period
    E3 = SL.rd('studies/colour_resample/OUT/score.json')
    for P in PS:
        ref = E3['P'][str(P)]['truth']['128']['m2w']['point']
        big = [E3['P'][str(P)]['models'][f'emu_s{200 + s}_L128']['m2w']['point'] / ref for s in SEEDS]
        assert min(U(16, P, 'cut-rep')) > 1.2 and max(U(16, P, 'cut-rep')) < min(U(24, P, 'cut-rep'))
        assert max(U(24, P, 'cut-rep')) < min(big) and min(big) > 10
        for L in SIZES:
            assert D[f'L{L}_P{P}']['seed_level']['cut-rep']['m2_ratio']['ci95'][0] > 1
            assert all(0.95 < x < 1.02 for x in U(L, P, 'intact'))

    # text: the resampled rule stays about equally ordered at every size while the reference falls with the lattice size
    W = [D[f'L{L}_P{P}']['units'][f'cut-rep_s{s}']['m2w']['point'] for L in SIZES for P in PS for s in SEEDS]
    W += [E3['P'][str(P)]['models'][f'emu_s{200 + s}_L128']['m2w']['point'] for P in PS for s in SEEDS]
    R = {L: [D[f'L{L}_P{P}']['reference']['m2w']['point'] for P in PS] for L in SIZES}
    R[128] = [E3['P'][str(P)]['truth']['128']['m2w']['point'] for P in PS]
    assert all(R[16][i] > R[24][i] > R[128][i] for i in range(3)) and max(W) - min(W) < 0.06
    put('m2w.rep.min', min(W), '.2f', 'window-mean m2, cut-rep, min over L=16,24,128, P and seeds (L=128: colour_resample/OUT/score.json)')
    put('m2w.rep.max', max(W), '.2f', 'same, max')
    for L in (16, 128):
        put(f'm2w.ref.l{L}.min', min(R[L]), '.2f', f'window-mean m2 of the reference, L={L}, min over P')
        put(f'm2w.ref.l{L}.max', max(R[L]), '.2f', 'same, max')

    # steady-state (rollout and reference both periodic-stationary) and finite-window comparisons
    fin = [(L, P, u) for L in SIZES for P in PS for u, x in D[f'L{L}_P{P}']['units'].items()
           if not (x['stationarity']['passed'] and D[f'L{L}_P{P}']['reference']['stationarity']['passed'])]
    n = sum(len(D[k]['units']) for k in D)
    assert n == 72 and all(P == 1600 for _, P, _ in fin)
    # text: all L=16 comparisons at period 1600 (the reference itself) and two resampled runs at L=24
    assert sum(L == 16 for L, _, _ in fin) == 12 and [u[:7] for L, _, u in fin if L == 24] == ['cut-rep'] * 2
    assert not D['L16_P1600']['reference']['stationarity']['passed']
    put('n', n, 'd', 'driven comparisons (2 rules x 6 seeds x 2 sizes x 3 periods)')
    put('nsteady', n - len(fin), 'd', 'of them steady-state comparisons')

    # equilibrium at the same sizes: seed-mean m2 ratio
    for T, ts in (('2.27', 't227'), ('2.52', 't252')):
        for L in SIZES:
            e = S['eq'][f'L{L}']
            key = [k for k in e['seed_level']['cut-rep'] if abs(float(k) - float(T)) < 1e-9][0]
            r = e['seed_level']['cut-rep'][key]['m2_ratio']
            i = e['seed_level']['intact'][key]['m2_ratio']
            assert r['ci95'][0] > 1.2 and i['ci95'][0] < 1 < i['ci95'][1]
            put(f'eq.{ts}.l{L}.rep', r['mean'], '.2f', f'equilibrium T={T}, L={L}: seed-mean m2 ratio, cut-rep')
            put(f'eq.{ts}.l{L}.int', i['mean'], '.2f', f'equilibrium T={T}, L={L}: seed-mean m2 ratio, intact')
    return V


if __name__ == '__main__':
    for k, e in values().items():
        print(k, format(e['v'], e['fmt']))
