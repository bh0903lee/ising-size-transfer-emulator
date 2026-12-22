"""Follow-ups to the external evaluation of 2026-11-23 (paper/manuscript/review/external_review_20261123):
  sk.*   long-wavelength structure factor of the driven runs: studies/driven_xi_long/SK_OUT/sk_long.json
         (PLAN studies/driven_xi_long/PLAN.md section 5; N8 records, P = 1600-6400, L = 128 and 256, every emulator unit)
  cl.*   crossover-closure baseline (post hoc, not blind): studies/closure_baseline/OUT_r3/score.json (r3, reported; r2 cl2.* from OUT/)
         (PLAN studies/closure_baseline/PLAN.md r2; predictions locked in OUT/PRED_LOCK.json before scoring)
  n9.*   N9 driven_xi_long (three emulator seeds at L = 128 and 256, P = 1600-6400, doubled runs, window = second half):
         studies/driven_xi_long/OUT/score.json (lock verified; independent verification 2026-11-26)
Every universal statement made with these numbers is asserted here.
"""
import json
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
SK = ROOT / 'studies/driven_xi_long/SK_OUT/sk_long.json'
N9 = ROOT / 'studies/driven_xi_long/OUT/score.json'
CL = ROOT / 'studies/closure_baseline/OUT_r3/score.json'   # r3 (PLAN section 6): self-averaging map, the reported closure
CL2 = ROOT / 'studies/closure_baseline/OUT/score.json'
N9_SHA = '5cfc7db9b638b1386ef4742f251698c9a62a15efdccb2db3981fb1cf0d77c8c4'
SK_SHA = '60a2921e9d5b416eba5681b14b8770e080001c44c67a7acbd5f066d3c6a74a92'   # r2: free L-exponent (specification defect), disclosed
PS = (100, 200, 400, 800, 1600, 3200, 6400)
BIG = (1600, 3200, 6400)


def values():
    V = {}

    def put(k, v, fmt, src):
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt, src=src)
    d = json.loads(SK.read_text())
    rows = [r for r in d['rows'] if r['study'] == 'N8' and r['P'] in BIG]
    assert len(rows) == 3 * (15 + 5)
    r9 = [r for r in d['rows'] if r['study'] == 'N9']
    assert len(r9) == 3 * (15 + 15)
    put('sk9.ratio.absmax', max(abs(r['ratio']) for r in r9), '.2f', 'sk_long.json rows (study N9): max |window-mean S_pred / S_ref - 1|')
    put('sk9.mult.min', min(r['multiple'] for r in r9), '.1f', 'same: min E_S / noise floor'); put('sk9.mult.max', max(r['multiple'] for r in r9), '.1f', 'same: max')
    put('sk9.nunits', len({(r['P'], r['L'], r['unit']) for r in r9}), 'd', 'same: (period, size, unit) combinations')   # three periods x (L = 128: 3 seeds x 5 modes; L = 256: seed 1 x 5 modes)
    wl = [r['wavelength'] for r in rows]
    assert min(wl) > 24
    src = 'studies/driven_xi_long/SK_OUT/sk_long.json rows (study N8, P = 1600-6400)'
    put('sk.wl.min', min(wl), '.0f', f'{src}: shortest microscopic wavelength L/|n|')
    put('sk.wl.max', max(wl), '.0f', f'{src}: longest wavelength')
    q = [abs(r['ratio']) for r in rows]
    put('sk.ratio.absmax', max(q), '.2f', f'{src}: max |window-mean S_pred / S_ref - 1|')
    assert max(q) < 0.10   # text: 'within 10%'
    m = [r['multiple'] for r in rows]
    put('sk.mult.min', min(m), '.1f', f'{src}: min E_S / noise floor')
    put('sk.mult.max', max(m), '.1f', f'{src}: max E_S / noise floor')
    e = [r['E_S'] for r in rows]
    put('sk.E.min', min(e), '.3f', f'{src}: min E_S'); put('sk.E.max', max(e), '.3f', f'{src}: max E_S')
    put('sk.nunits', len({(r['P'], r['L'], r['unit']) for r in rows}), 'w', f'{src}: (period, size, unit) combinations')
    # ------------------------------------------------------------------ N9
    n9 = json.loads(N9.read_text()); assert n9['lock']['ok'] and n9['truth_manifest']['ok']
    src = 'studies/driven_xi_long/OUT/score.json P.<P>.models.emu_s*_L<L>'
    S = ('emu_s1', 'emu_s2', 'emu_s3'); M = {(P, L, s): n9['P'][str(P)]['models'][f'{s}_L{L}'] for P in BIG for L in (128, 256) for s in S}
    assert all(m['stationarity']['passed'] for m in M.values())   # text: periodic stationarity established for every unit
    assert all(n9['P'][str(P)]['truth'][str(L)]['stationarity']['passed'] for P in BIG for L in (64, 128, 256))
    put('n9.nunits', len(M), 'd', f'{src}: emulator units (3 periods x 2 sizes x 3 seeds)')
    put('n9.n256', sum(1 for k in M if k[1] == 256), 'w', f'{src}: units at L = 256')
    for L in (128, 256):
        r = [abs(M[(P, L, s)]['r']['point']) for P in BIG for s in S]; E = [M[(P, L, s)]['E_m2']['point'] for P in BIG for s in S]
        assert all(M[(P, L, s)]['r']['ci95'][1] < 0 for P in BIG for s in S)   # every unit underestimates the loop area
        put(f'n9.l{L}.absr.min', min(r), '.2f', f'{src}: min |r| at L = {L}'); put(f'n9.l{L}.absr.max', max(r), '.2f', 'same, max')
        put(f'n9.l{L}.E.min', min(E), '.3f', f'{src}: min E^log_m2 at L = {L}'); put(f'n9.l{L}.E.max', max(E), '.3f', 'same, max')
        B = [n9['P'][str(P)]['baselines'][str(L)][b]['E_m2']['point'] for P in BIG for b in ('fss_t', 'sa', 'two', 'cross')]
        put(f'n9.l{L}.base.E.min', min(B), '.2f', f'studies/driven_xi_long/OUT/score.json baselines.{L}: min E^log_m2 of the four small-system extrapolations'); put(f'n9.l{L}.base.E.max', max(B), '.2f', 'same, max')
        assert min(B) > 4 * max(E)
    for P in BIG:   # supplementary table
        for L in (128, 256):
            r = [M[(P, L, s)]['r']['point'] for s in S]; E = [M[(P, L, s)]['E_m2']['point'] for s in S]
            put(f'n9.p{P}.l{L}.r.min', min(r), '+.3f', f'{src}: r, min over seeds'); put(f'n9.p{P}.l{L}.r.max', max(r), '+.3f', 'same, max')
            put(f'n9.p{P}.l{L}.E.min', min(E), '.3f', 'same: E^log_m2 min'); put(f'n9.p{P}.l{L}.E.max', max(E), '.3f', 'same, max')
            B = [n9['P'][str(P)]['baselines'][str(L)][b]['E_m2']['point'] for b in ('fss_t', 'sa', 'two', 'cross')]
            put(f'n9.p{P}.l{L}.base.min', min(B), '.2f', 'same: four small-system extrapolations, E^log_m2 min'); put(f'n9.p{P}.l{L}.base.max', max(B), '.2f', 'same, max')
        x = [M[(P, 256, s)]['xi_ratio']['point'] for s in S]
        put(f'n9.p{P}.xi.min', min(x), '.2f', 'same (L = 256): xi ratio min'); put(f'n9.p{P}.xi.max', max(x), '.2f', 'same, max')
    ra = [abs(M[k]['r']['point']) for k in M]
    put('n9.absr.min', min(ra), '.2f', f'{src}: min |r| over both sizes'); put('n9.absr.max', max(ra), '.2f', 'same, max')
    x = [M[(P, 256, s)]['xi_ratio']['point'] for P in BIG for s in S]
    assert all(M[(P, 256, s)]['xi_ratio']['ci95'][1] < 1 for P in BIG for s in S)   # systematic underestimate of the largest xi at L = 256
    put('n9.xi256.min', min(x), '.2f', f'{src} (L = 256): min xi ratio at the reference maximum phase'); put('n9.xi256.max', max(x), '.2f', 'same, max')
    se = [n9['P'][str(P)]['s'][f'{s}_128_256']['window']['point'] for P in BIG for s in S]
    put('n9.s.emu.min', min(se), '.2f', 'score.json P.<P>.s.emu_s*_128_256.window: emulator self-averaging exponent, min'); put('n9.s.emu.max', max(se), '.2f', 'same, max')
    st = [n9['P'][str(P)]['s']['128_256']['window']['point'] for P in BIG]
    put('n9.s.ref.min', min(st), '.2f', 'score.json P.<P>.s.128_256.window: reference, min'); put('n9.s.ref.max', max(st), '.2f', 'same, max')
    # ---- final measurement of the period scan (structure review 2026-12-09, TERMS rule 10c): for P >= 1600 the long runs
    # (all three model seeds at L = 128 and 256, window = second half, own reference) replace the scan runs of the same
    # checkpoints; P <= 800 stay the scan runs (driven_xi.py). Keys n9.p<P>.* (reference rows of tab:dxi/tab:dxifull)
    # and scan.* (statements over all periods). Input pinned by sha256 (same file as above).
    import hashlib
    assert hashlib.sha256(N9.read_bytes()).hexdigest() == N9_SHA, 'driven_xi_long score.json changed'
    import driven_xi
    D = driven_xi.values()
    SHORT = (100, 200, 400, 800)
    for P in BIG:
        p = n9['P'][str(P)]
        for L in (128, 256):
            t = p['truth'][str(L)]; x = t['xi_valid_max']
            put(f'n9.p{P}.l{L}.xi', x['point'], '.1f', f'score.json P.{P}.truth.{L}.xi_valid_max.point (long-run reference)')
            put(f'n9.p{P}.l{L}.band.lo', t['train_band']['lo_max'], '.1f', f'score.json P.{P}.truth.{L}.train_band.lo_max')
            put(f'n9.p{P}.l{L}.nvalid', t['n_valid'], 'd', f'score.json P.{P}.truth.{L}.n_valid')
            sc = t['state_counts']
            assert (sc['over_quarter'] + sc['undefined_nonOZ'] + sc['undefined_low'] > 0) == (L == 128 or P >= 3200), (P, L)   # caption: as in the scan
        # L = 256: the simultaneous band lies above 24 on part of the cycle; L = 128: no validated phase above 24
        assert p['truth']['256']['train_label'].startswith('measured correlation length exceeds') and p['truth']['256']['train_band']['lo_max'] > 24
        assert not p['truth']['128']['train_label'].startswith('measured correlation length exceeds')
        assert all(not (s_ == 'valid' and v is not None and v > 24) for s_, v in zip(p['truth']['128']['xi_state'], p['truth']['128']['xi']))
        for ab in ('16_24', '128_256'):
            put(f'n9.p{P}.s{ab.replace("_", "")}', p['s'][ab]['window']['point'], '.2f', f'score.json P.{P}.s.{ab}.window.point')
        assert p['s']['16_24']['window']['ci95'][1] < 2 - 0.25
        for L in (128, 256):   # every model seed closer to the reference than all four extrapolations, both metrics
            bl = p['baselines'][str(L)]
            assert min(bl[b]['E_m2']['point'] for b in ('fss_t', 'sa', 'two', 'cross')) > max(M[(P, L, s)]['E_m2']['point'] for s in S)
            assert min(abs(bl[b]['r']['point']) for b in ('fss_t', 'sa', 'two', 'cross')) > max(abs(M[(P, L, s)]['r']['point']) for s in S)
    bl_ = [n9['P'][str(P)]['truth']['256']['train_band']['lo_max'] for P in BIG]
    put('scan.big.bandlo.min', min(bl_), '.1f', 'long runs P.1600-6400.truth.256.train_band.lo_max (min)')
    put('scan.big.bandlo.max', max(bl_), '.1f', 'long runs P.1600-6400.truth.256.train_band.lo_max (max)')
    # emulator at L = 128 over the final measurement: scan runs for P <= 800, long runs for P >= 1600
    sc_raw = (ROOT / driven_xi.SC).read_bytes(); assert hashlib.sha256(sc_raw).hexdigest() == driven_xi.SHA
    sc_d = json.loads(sc_raw)

    def E128(P, k):
        if P in SHORT:
            return [sc_d['P'][str(P)]['models'][f'emu_s{i}_L128'][k] for i in (1, 2, 3)]
        return [M[(P, 128, s)][k] for s in S]
    lowE = [x['point'] for P in (100, 200, 400) for x in E128(P, 'E_m2')]
    highE = [x['point'] for P in (800,) + BIG for x in E128(P, 'E_m2')]
    put('scan.emu.E.high.min', min(highE), '.3f', 'emulator E^log_m2 at L = 128, P = 800 (scan) and 1600-6400 (long runs), min')
    put('scan.emu.E.high.max', max(highE), '.3f', 'same, max')
    assert max(lowE) < min(highE)   # text: rises from P <= 400 to P >= 800
    mean = {P: sum(x['point'] for x in E128(P, 'E_m2')) / 3 for P in (800,) + BIG}
    # text: 'no longer grows with the period': seed means for P >= 800 within 30% of each other, and P = 6400 not above P = 1600
    assert max(mean.values()) / min(mean.values()) < 1.30 and mean[6400] < mean[1600]
    hf = [x for P in (800,) + BIG for x in ([sc_d['P'][str(P)]['models'][f'emu_s{i}_L128']['floor_multiples']['E_m2'] for i in (1, 2, 3)]
                                            if P in SHORT else [M[(P, 128, s)]['floor_multiples']['E_m2'] for s in S])]
    put('scan.emu.Efl.high.min', min(hf), '.0f', 'emulator E^log_m2 / noise floor at L = 128, P >= 800 (final measurement), min')
    put('scan.emu.Efl.high.max', max(hf), '.0f', 'same, max')
    assert min(hf) > 2
    ar = [abs(x['point']) for P in SHORT + BIG for x in E128(P, 'r')]
    put('scan.emu.absr.max', max(ar), '.3f', 'emulator |r| at L = 128, every period (final measurement), max (fraction)')
    bu = [1 - M[(P, 128, s)]['m2_ratio']['point'] for P in BIG for s in S]
    assert all(M[(P, 128, s)]['m2_ratio']['ci95'][1] < 1 for P in BIG for s in S)
    put('scan.emu.m2under.big.min', 100 * min(bu), '.0f', 'long runs: 1 - emulator m2_ratio at L = 128, P = 1600-6400 (min, percent)')
    put('scan.emu.m2under.big.max', 100 * max(bu), '.0f', 'same, max')
    s128 = [sc_d['P'][str(P)]['s']['128_256']['window']['point'] for P in SHORT] + [n9['P'][str(P)]['s']['128_256']['window']['point'] for P in BIG]
    put('scan.s128256.min', min(s128), '.2f', 'reference s_{128,256}: scan P <= 800, long runs P >= 1600 (min)')
    put('scan.s128256.max', max(s128), '.2f', 'same, max')
    nb = 0
    for P in SHORT + BIG:
        bl = (sc_d['P'][str(P)] if P in SHORT else n9['P'][str(P)])['baselines']['128']
        bE = {b: bl[b]['E_m2']['point'] for b in ('fss_t', 'sa', 'two', 'cross')}
        nb += min(bE, key=bE.get) == 'cross'
    put('scan.cross.nbest', nb, 'w', 'periods where the crossover form has the lowest L = 128 E^log_m2 of the four (final measurement)')
    # structure factor of the long runs (the final measurement at P >= 1600; replaces the scan-run analysis)
    assert hashlib.sha256(SK.read_bytes()).hexdigest() == SK_SHA, 'sk_long.json changed'
    put('sk9.E.min', min(r['E_S'] for r in r9), '.3f', 'sk_long.json rows (study N9): min E_S'); put('sk9.E.max', max(r['E_S'] for r in r9), '.3f', 'same, max')
    wl9 = [r['wavelength'] for r in r9]; assert min(wl9) > 24
    put('sk9.wl.min', min(wl9), '.0f', 'sk_long.json rows (study N9): shortest microscopic wavelength'); put('sk9.wl.max', max(wl9), '.0f', 'same, longest')
    # ------------------------------------------------------------------ crossover closure
    c = json.loads(CL.read_text()); assert 'files' in c['lock']
    R = {(x['proto'], x['L']): x for x in c['rows']}
    src = 'studies/closure_baseline/OUT_r3/score.json rows'
    h = R[('hyst', 128)]
    put('cl.hyst.r', h['r'], '+.2f', f'{src} (I9 hyst, L = 128): r'); put('cl.hyst.E', h['E_m2'], '.2f', f'{src} (I9 hyst, L = 128): E^log_m2')
    put('cl.hyst.rms', h['fit_rms'], '.2f', f'{src} (I9 hyst): small-system RMS log residual of the fit')
    put('cl.hyst.fold', 1 + h['r'], '.1f', f'{src} (I9 hyst, L = 128): predicted / reference loop area')
    hs = R[('hystslow', 128)]; put('cl.hystslow.r', hs['r'], '+.2f', f'{src} (I9 hystslow, L = 128): r')
    g = R[('P6400', 128)]
    put('cl.p6400.rms', g['fit_rms'], '.3f', f'{src} (N8 P6400): small-system RMS log residual')
    put('cl.rms.max', max(R[(f'P{P}', 128)]['fit_rms'] for P in PS), '.2f', f'{src}: largest small-system RMS over the N8 periods')
    E = [R[(f'P{P}', 128)]['E_m2'] for P in PS]; r = [abs(R[(f'P{P}', 128)]['r']) for P in PS]
    put('cl.l128.E.min', min(E), '.2f', f'{src}: min E^log_m2 at L = 128 over P = 100-6400'); put('cl.l128.E.max', max(E), '.2f', 'same, max')
    put('cl.l128.absr.min', min(r), '.2f', f'{src}: min |r| at L = 128 over P = 100-6400'); put('cl.l128.absr.max', max(r), '.1f', 'same, max')
    for P in PS:   # supplementary table
        x = R[(f'P{P}', 128)]
        put(f'cl.p{P}.r', x['r'], '+.2f', f'{src} (N8 P{P}, L = 128): r'); put(f'cl.p{P}.E', x['E_m2'], '.2f', 'same: E^log_m2')
        put(f'cl.p{P}.rmsfit', x['fit_rms'], '.3f', 'same: small-system RMS log residual')
    put('cl.hystslow.E', hs['E_m2'], '.2f', f'{src} (I9 hystslow, L = 128): E^log_m2'); put('cl.hystslow.rms', hs['fit_rms'], '.3f', 'same: small-system RMS')
    put('cl.nb', c['rows'][0]['nboot'], 'd', f'{src}: bootstrap refits')
    good = [P for P in PS if R[(f'P{P}', 128)]['fit_rms'] <= 0.05]
    assert good == [6400]   # text: only P = 6400 fits the small systems within the threshold
    put('cl.ngood', len(good), 'w', f'{src}: periods whose small-system fit passes the 0.05 threshold')
    assert h['fit_poor'] and not g['fit_poor']
    # text: at every period and at the primary drive the closure is far less accurate than the emulator at L = 128
    import driven_xi
    D = driven_xi.values()
    for P in PS:
        assert R[(f'P{P}', 128)]['E_m2'] > 7 * D[f'dxi.p{P}.emu.E.max']['v'], P   # text: 'more than seven times'
    assert abs(h['r']) > 10 * 0.083
    # r3: the one period at which the closure's loop area is as close as the emulator's (P = 3200), with its m2 far off
    x = R[('P3200', 128)]; assert abs(x['r']) < 0.06 and x['m2w_ratio'] > 2.5
    put('cl.p3200.m2w', x['m2w_ratio'], '.1f', f'{src} (N8 P3200, L = 128): window-mean m2 ratio')
    assert [P for P in PS if abs(R[(f'P{P}', 128)]['r']) < 0.11] == [3200]
    put('cl.boot.warm.hyst', h['boot_from_point_fit'], 'd', f'{src} (I9 hyst): bootstrap refits in which the start at the point fit (one of nine starts) gave the lowest final cost')
    # r2 (disclosed): free L-exponent
    c2 = json.loads(CL2.read_text()); R2 = {(x['proto'], x['L']): x for x in c2['rows']}
    put('cl2.hyst.r', R2[('hyst', 128)]['r'], '+.2f', 'studies/closure_baseline/OUT/score.json (r2, I9 hyst, L = 128): r')
    E2 = [R2[(f'P{P}', 128)]['E_m2'] for P in PS]
    put('cl2.l128.E.min', min(E2), '.2f', 'same (r2): min E^log_m2 at L = 128'); put('cl2.l128.E.max', max(E2), '.2f', 'same, max')
    # S2 crossover-closure item (2026-12-21, full_review JUDGE_SCI R02-e, author decision): 'In a form whose size exponent for
    # l << L is tied to kappa_cl, ... the fitted exponents miss the L^-2 regime, and at L = 128 the phase-curve error is
    # larger at every period': r2 map <m2> ~ l^kappa L^(-kappa-eta), fitted kappa + eta at least 0.25 from 2 in every L = 128 row
    # (scan periods and the period-200 drive), and r2 E^log_m2 > r3 E^log_m2 at every scan period at L = 128
    assert all(R2[(f'P{P}', 128)]['E_m2'] > R[(f'P{P}', 128)]['E_m2'] for P in PS)
    assert all(abs(R2[k]['theta']['kappa'] + 0.25 - 2) >= 0.25 for k in R2 if k[1] == 128)
    return V
