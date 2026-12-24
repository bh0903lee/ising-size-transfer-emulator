"""Window-mean <m^2> of the four small-system extrapolations on NN dataset 1 (main comparison: period 200, L = 128, cycles 8-23),
for the opening comparison of the main text (keys fm.*). Reads the stored arrays of the main
comparison through small_extrap_systems (same extrapolation code, same window); nothing is written. The reference, the L = 24
run and the emulator range are the existing keys mt.drv.wm2.*; they are recomputed here and asserted equal."""
import json
import numpy as np
import small_extrap_systems as sx


def _m2(f):
    d = np.load(f); return d['t'], (d['m'].astype(np.float64) ** 2).mean(1)


def values():
    V = {}; run = sx.ROOT / sx.RUN['nn0']
    S = {L: _m2(run / 'pred' / f'small_hyst_L{L}.npz') for L in (8, 16, 24)}
    t, ref = _m2(run / 'truth' / 'truth_hyst_L128.npz')
    assert all(np.array_equal(S[L][0], t) for L in S)
    c = json.loads((run / 'cfg_effective.json').read_text()); p = next(q for q in c['protocols'] if q['name'] == 'hyst')
    assert (p['period'], p['window_start'], p['n_periods']) == (sx.P, sx.C0, sx.C1 + 1)
    import sys; sys.path.insert(0, str(sx.ROOT / 'studies' / 'protocol'))
    import os; os.environ.setdefault('H2H_DEVICE', 'cpu')
    import proto
    w = np.isin(proto.cycle_of(t, p), np.arange(sx.C0, sx.C1 + 1))
    B = sx.extrapolate({L: S[L][1] for L in S}); R = float(ref[w].mean())
    assert abs(R - 0.024108481657310304) < 1e-9 and abs(float(S[24][1][w].mean()) - 0.3686062485393121) < 1e-9
    src = f"{sx.RUN['nn0']}: window-mean <m^2> at L = 128 (cycles 8-23), "
    m = {k: float(np.asarray(B[k])[w].mean()) for k in sx.BASES}
    V['fm.fss.wm2'] = dict(v=m['fss'], fmt='.2f', src=src + 'time-resolved FSS')
    V['fm.sa.wm2'] = dict(v=m['sa'], fmt='.3f', src=src + 'L^-2 rescaling of the L = 24 run')
    V['fm.cross.wm2'] = dict(v=m['cross'], fmt='.3f', src=src + 'crossover form 1/(c0 + c1 L^2)')
    V['fm.cross.m2r'] = dict(v=m['cross'] / R, fmt='.1f', src=src + 'crossover form over the reference')
    V['fm.fss.m2r'] = dict(v=m['fss'] / R, fmt='.0f', src=src + 'time-resolved FSS over the reference')
    V['fm.sa.m2r'] = dict(v=m['sa'] / R, fmt='.2f', src=src + 'L^-2 rescaling over the reference')
    V['fm.two.m2r'] = dict(v=m['two'] / R, fmt='.0f', src=src + 'c2 + c3 L^-2 over the reference')
    F = json.loads((sx.ROOT / 'paper/figures/F11_values.json').read_text()); FW, FR = F['window_mean_m2'], F['loop_area_rel_error_r']
    assert abs(FW['ref'] - R) < 1e-9
    r = {k: float(sx.Drive('nn0').score(np.asarray(B[k]), ref)[0]) for k in sx.BASES}
    for k, f in (('fss', '.1f'), ('sa', '.2f'), ('two', '.1f'), ('cross', '.1f')):
        V[f'fm.{k}.ar'] = dict(v=1 + r[k], fmt=f, src=src.replace('window-mean <m^2>', 'loop area over the reference') + k)
    V['fm.two.wm2'] = dict(v=m['two'], fmt='.2f', src=src + 'c2 + c3 L^-2')
    for tag, ms, ar in (('emu', ('emu', 'emu_s2', 'emu_s3'), FR['NN_c0']), ('mpnn', ('mpnn_s1', 'mpnn_s2', 'mpnn_s3'), FR['NN_c0_backbones'])):
        w2 = [FW[k] for k in ms]; q = [1 + ar[k] for k in ms]
        for end, g in (('min', min), ('max', max)):
            V[f'fm.{tag}.wm2.{end}'] = dict(v=g(w2), fmt='.3f', src=f'paper/figures/F11_values.json window_mean_m2 ({tag}, three seeds, {end})')
            V[f'fm.{tag}.ar.{end}'] = dict(v=g(q), fmt='.2f', src=f'paper/figures/F11_values.json 1 + loop_area_rel_error_r ({tag}, three seeds, {end})')
        if tag == 'emu':   # abstract, introduction: "to within about 5%"
            V['fm.emu.dev'] = dict(v=max(abs(x / R - 1) for x in w2) * 100, fmt='.0f', src='largest |window-mean m^2 / reference - 1| of the three emulator seeds, per cent')
    V['fm.mpnn.dev'] = dict(v=100 * max(abs(V[f'fm.mpnn.ar.{e}']['v'] - 1) for e in ('min', 'max')), fmt='.0f', src='largest deviation of the MPNN loop-area ratio from 1, per cent (Table 1)')
    # window-mean m^2 over the reference on every dataset (all model seeds, cycles 8-23)
    adev = []
    for nm, tags in sx.SYS.items():
        q = []
        for tag in tags:
            D = sx.Drive(tag); R0 = D.ref.mean(1)[D.w].mean(); q += [float(D.emu[e].mean(1)[D.w].mean() / R0) for e in sx.SEEDS]; adev += [abs(float(D.score(D.emu[e].mean(1), D.ref.mean(1))[0])) for e in sx.SEEDS]
        for end, g in (('min', min), ('max', max)):
            V[f'fm.m2r.{nm}.{end}'] = dict(v=g(q), fmt='.2f', src=f'window-mean m^2 of the emulator over the reference, L = 128, period 200, cycles 8-23; {nm}: 3 datasets x 3 seeds, {end}')
        V[f'fm.m2dev.{nm}'] = dict(v=100 * max(abs(x - 1) for x in q), fmt='.0f', src=f'largest deviation of that ratio from 1, per cent; {nm}')
    V['fm.emu.adev'] = dict(v=100 * max(adev), fmt='.0f', src='largest |r| of the emulator, L = 128, period 200, 3 models x 3 datasets x 3 seeds, per cent')
    ee = [u['E'] for u in F['panel_d']['units'] if u['method'] == 'emu']; assert len(ee) == 23
    V['fm.emu.emax'] = dict(v=max(ee), fmt='.2f', src='paper/figures/F11_values.json panel_d: largest phase-curve error of the emulator, 23 steady-state units')
    assert len(adev) == 27 and abs(max(adev) - 0.11041327264243328) < 1e-6
    # effective size exponents of the points drawn in figure 3(a) (cycles 24-47)
    G = json.loads((sx.ROOT / 'paper/figures/F19_values.json').read_text())['points']; g_ = lambda L: G[f'P200_L{L}']
    for L1, L2 in ((16, 24), (64, 128)):
        f = lambda a, b: float(-np.log(b / a) / np.log(L2 / L1))
        V[f'fm.s{L1}{L2}'] = dict(v=f(g_(L1)['ref'], g_(L2)['ref']), fmt='.2f', src=f'F19_values.json: reference exponent between L = {L1} and {L2}, period 200')
    assert V['fm.m2dev.nn']['v'] < 5.5 and V['fm.s1624']['v'] < 1 < 1.8 < V['fm.s64128']['v']
    # text: too large / too small; the crossover form is the closest in the mean, the L^-2 rescaling the closest in the area
    assert m['fss'] > 5 * R and m['two'] > 5 * R and m['sa'] < .6 * R and 1.2 < m['cross'] / R < 1.6
    return V


if __name__ == '__main__':
    for k, e in values().items(): print(k, format(e['v'], e['fmt']), e['v'])
