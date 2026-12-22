"""Period scan at P = 1600-6400 on all three NN data sets (keys lp.*): data sets 1 and 2 from
studies/driven_long_c12 (docs/140; independent verification studies/driven_long_c12/review/VERIFY_20261211.md),
data set 0 from the runs already read by followups_1123.py (n9.*, sk9.*) and drive_eligibility.py (elig.n9.*).

Same design on every data set: the checkpoints of that data set (model seeds 1-3) rolled out at L = 128 and 256 over runs
of 20, 16 and 12 cycles (second half scored), 1,320 chains, against that data set's own reference at L = 64, 128, 256;
the four small-system extrapolations fitted to that data set's own L = 8-24 runs of the drive.
Pooled keys (lp.<quantity>) describe the 54 units (3 data sets x 3 periods x 2 sizes x 3 model seeds); per-data-set
keys lp.d<k>.p<P>.* (k = 1, 2) fill the rows of supplementary tab:dxifull (data set 0 rows keep the n9.* keys).
Every input is pinned by sha256 and every universal statement of the text is asserted here.
Reads only; nothing is written.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
G2 = 'studies/driven_long_c12'
SC = {1: f'{G2}/OUT_c1/score.json', 2: f'{G2}/OUT_c2/score.json'}
EL = {1: f'{G2}/ELIG/G2c1/OUT_c1/eligibility.json', 2: f'{G2}/ELIG/G2c2/OUT_c2/eligibility.json'}
SK = f'{G2}/SK_OUT/sk_long.json'
SHA = {SC[1]: '01fe9f2621f7e137264022dfc6f562a72ecbc47afc7424d8235837b66d772ed9',
       SC[2]: 'cf6e83f6b7a68f82627bd54e96511361d5cfd8c2e9307dafac246ac4da396198',
       EL[1]: '83b973d03d8cbbfc9305de58e91815c05a8703dd2f40d2b7fcb242aa2af4c840',
       EL[2]: '8ed36e6299232d89d56ae96b3dd1f20327e451cedbbc911c6a33cf680d5c93c2',
       SK: '990a0f61df91a1f2d92c69172b57f7b15a66096f100afd5ba49292638bead3de'}
N9_SC = 'studies/driven_xi_long/OUT/score.json'
N9_EL = 'studies/driven_addons/out/N9/OUT/eligibility.json'
N9_SK = 'studies/driven_xi_long/SK_OUT/sk_long.json'
BIG = (1600, 3200, 6400)
SIZES = (128, 256)
SEEDS = (1, 2, 3)
BASES = ('fss_t', 'sa', 'two', 'cross')
WORSE, BETTER, UNRES = 'baseline worse', 'baseline better', 'difference unresolved (CI includes 0)'


def _load(rel, sha):
    raw = (ROOT / rel).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha, f'{rel} changed'
    return json.loads(raw)


def data():
    """score.json and eligibility.json of data sets 0, 1, 2 (P >= 1600) and the S(k) rows, all sha256-checked."""
    import followups_1123
    import drive_eligibility
    S = {0: _load(N9_SC, followups_1123.N9_SHA)}
    E = {0: _load(N9_EL, drive_eligibility.EL_SHA['n9'])}
    for k in (1, 2):
        S[k] = _load(SC[k], SHA[SC[k]]); E[k] = _load(EL[k], SHA[EL[k]])
    for k in (0, 1, 2):
        rel = N9_SC if k == 0 else SC[k]
        assert E[k]['source']['score_sha256'] == hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), f'eligibility of data set {k} is stale'
        assert all(x['identical'] for x in E[k]['recheck'])
        assert S[k]['lock']['ok'] and S[k]['truth_manifest']['ok']
    sk1 = _load(SK, SHA[SK]); sk0 = _load(N9_SK, followups_1123.SK_SHA)
    rows = {0: [r for r in sk0['rows'] if r['study'] == 'N9'], 1: [r for r in sk1['rows'] if r['study'] == 'G2c1'],
            2: [r for r in sk1['rows'] if r['study'] == 'G2c2']}
    assert all(len(v) == 90 for v in rows.values()) and len(sk1['rows']) == 180
    return S, E, rows


def values():
    V = {}

    def put(k, v, fmt, src):
        k = f'lp.{k}'
        assert k not in V, k
        V[k] = dict(v=v if isinstance(v, int) else float(v), fmt=fmt, src=src)

    S, E, SKR = data()
    src = f'{N9_SC} (data set 0), {SC[1]}, {SC[2]}'
    M = {(k, P, L, s): S[k]['P'][str(P)]['models'][f'emu_s{s}_L{L}'] for k in (0, 1, 2) for P in BIG for L in SIZES for s in SEEDS}
    T = {(k, P, L): S[k]['P'][str(P)]['truth'][str(L)] for k in (0, 1, 2) for P in BIG for L in (64, 128, 256)}
    # same drive, run length and cycle window on every data set (table: one cycle-window entry per period)
    assert all(S[k]['P'][str(P)]['protocol'] == S[0]['P'][str(P)]['protocol'] for k in (1, 2) for P in BIG)
    # periodic stationarity in every unit and every reference -> all 54 units are steady-state comparisons
    assert all(m['stationarity']['passed'] for m in M.values()) and all(t['stationarity']['passed'] for t in T.values())
    for k in (0, 1, 2):
        el = E[k]['P']
        assert all(u['class'] == 'steady_state' for P in BIG for u in el[str(P)]['models'].values())
        assert all(el[str(P)]['reference'][str(L)]['stationary'] for P in BIG for L in (64, 128, 256))
    put('nunits', len(M), 'd', f'{src}: emulator units (3 data sets x 3 periods x 2 sizes x 3 model seeds), all steady-state comparisons')
    assert all(m['chains'] == 1320 for m in M.values())
    # loop area underestimated in every unit (interval below zero); window-mean m2 below the reference in every unit
    assert all(m['r']['ci95'][1] < 0 for m in M.values())
    assert all(m['m2_ratio']['ci95'][1] < 1 for m in M.values())
    for L in SIZES:
        a = [abs(m['r']['point']) for (k, P, LL, s), m in M.items() if LL == L]
        put(f'l{L}.absr.min', min(a), '.2f', f'{src}: min |r| at L = {L} over the 27 units'); put(f'l{L}.absr.max', max(a), '.2f', 'same, max')
        e = [m['E_m2']['point'] for (k, P, LL, s), m in M.items() if LL == L]
        put(f'l{L}.E.min', min(e), '.3f', f'{src}: min phase-curve error at L = {L}'); put(f'l{L}.E.max', max(e), '.3f', 'same, max')
    a = [abs(m['r']['point']) for m in M.values()]
    put('absr.min', min(a), '.2f', f'{src}: min |r| over all 54 units'); put('absr.max', max(a), '.2f', 'same, max')
    u = [1 - M[(k, P, 128, s)]['m2_ratio']['point'] for k in (0, 1, 2) for P in BIG for s in SEEDS]
    put('m2under.min', 100 * min(u), '.0f', f'{src}: 1 - window-mean m2 ratio at L = 128 (percent), min'); put('m2under.max', 100 * max(u), '.0f', 'same, max')
    # largest correlation length at L = 256: every unit below the reference (interval below one), all validated
    x = [M[(k, P, 256, s)]['xi_ratio'] for k in (0, 1, 2) for P in BIG for s in SEEDS]
    assert all(v['pred_state_at_phase'] == 'valid' and v['ci95'][1] < 1 for v in x)
    put('xi256.min', min(v['point'] for v in x), '.2f', f'{src}: xi ratio at L = 256 at the reference maximum phase, min over 27 units')
    put('xi256.max', max(v['point'] for v in x), '.2f', 'same, max')
    # the same ratio split by period (full review 2026-12-22, R-15c, R-24a): at P = 1600 every phase of the L = 256
    # reference is validated; at P = 3200 and 6400 the reference xi exceeds L/4 on part of the cycle, so its largest
    # validated value (and the emulator's) sits at that limit
    xp = {P: [M[(k, P, 256, s)]['xi_ratio']['point'] for k in (0, 1, 2) for s in SEEDS] for P in BIG}
    put('xi256.p1600.min', min(xp[1600]), '.2f', f'{src}: xi ratio at L = 256 at the reference maximum phase, P = 1600, min over 9 units (3 datasets x 3 model seeds)')
    put('xi256.p1600.max', max(xp[1600]), '.2f', 'same, max')
    lim = xp[3200] + xp[6400]
    put('xi256.lim.min', min(lim), '.2f', f'{src}: xi ratio at L = 256 at the reference maximum phase, P = 3200 and 6400 (reference maximum limited by L/4), min over 18 units')
    put('xi256.lim.max', max(lim), '.2f', 'same, max')
    assert len(xp[1600]) == 9 and len(lim) == 18
    assert abs(min(xp[1600]) - 0.8668) < 5e-5 and abs(max(xp[1600]) - 0.8995) < 5e-5 and abs(min(lim) - 0.7531) < 5e-5 and abs(max(lim) - 0.8491) < 5e-5   # review report 5.1.1
    assert min(min(xp[1600]), min(lim)) == V['lp.xi256.min']['v'] and max(max(xp[1600]), max(lim)) == V['lp.xi256.max']['v']
    assert max(lim) < min(xp[1600])   # the two ranges do not overlap
    sc = {(k, P): T[(k, P, 256)]['state_counts'] for k in (0, 1, 2) for P in BIG}
    assert all(sum(c.values()) == 100 and len(T[kp + (256,)]['xi_state']) == 100 for kp, c in sc.items())   # 100 phases per cycle
    assert all(c['l128_l256_disagree'] == c['noisy'] == c['undefined_low'] == 0 for c in sc.values())
    # P = 1600: all 100 phases validated for the reference and for every emulator unit at L = 256
    assert all(sc[k, 1600]['valid'] == 100 for k in (0, 1, 2)) and all(M[(k, 1600, 256, s)]['state_counts']['valid'] == 100 for k in (0, 1, 2) for s in SEEDS)
    # at P = 1600 the emulator's own largest validated xi over the reference's prints the same range as the ratio at the
    # reference maximum phase (the two differ by at most one phase of the maximum)
    own = [M[(k, 1600, 256, s)]['xi_valid_max']['point'] / T[(k, 1600, 256)]['xi_valid_max']['point'] for k in (0, 1, 2) for s in SEEDS]
    assert format(min(own), '.2f') == format(min(xp[1600]), '.2f') and format(max(own), '.2f') == format(max(xp[1600]), '.2f')
    for P in (3200, 6400):
        no = [sc[k, P]['over_quarter'] for k in (0, 1, 2)]
        put(f'xi256.p{P}.nover.min', min(no), 'd', f'{src}: truth.256.state_counts.over_quarter (phases of 100 with the reference xi above L/4), P = {P}, min over the three datasets')
        put(f'xi256.p{P}.nover.max', max(no), 'd', 'same, max')
        # the reference maximum is the largest validated value below L/4 = 64, and the emulator's own largest validated
        # value lies in the same band (within 6% of the reference's)
        assert all(0.9 * 64 < T[(k, P, 256)]['xi_valid_max']['point'] < 64 for k in (0, 1, 2))
        assert all(abs(M[(k, P, 256, s)]['xi_valid_max']['point'] / T[(k, P, 256)]['xi_valid_max']['point'] - 1) < 0.06 for k in (0, 1, 2) for s in SEEDS)
    nu = [sc[k, 6400]['undefined_nonOZ'] for k in (0, 1, 2)]
    put('xi256.p6400.nundef.min', min(nu), 'd', f'{src}: truth.256.state_counts.undefined_nonOZ (phases of 100 without a defined xi), P = 6400, min over the three datasets')
    put('xi256.p6400.nundef.max', max(nu), 'd', 'same, max')
    assert all(sc[k, 3200]['undefined_nonOZ'] == 0 for k in (0, 1, 2))
    assert (V['lp.xi256.p3200.nover.min']['v'], V['lp.xi256.p3200.nover.max']['v'], V['lp.xi256.p6400.nover.min']['v'], V['lp.xi256.p6400.nover.max']['v'], min(nu), max(nu)) == (13, 14, 8, 9, 29, 30)   # review report 5.1.1
    # effective size exponents between L = 128 and 256
    se = [S[k]['P'][str(P)]['s'][f'emu_s{s}_128_256']['window']['point'] for k in (0, 1, 2) for P in BIG for s in SEEDS]
    put('s.emu.min', min(se), '.2f', f'{src}: emulator s_128,256, min over 27 (data set, period, seed)'); put('s.emu.max', max(se), '.2f', 'same, max')
    sr = [S[k]['P'][str(P)]['s']['128_256']['window']['point'] for k in (0, 1, 2) for P in BIG]
    put('s.ref.min', min(sr), '.2f', f'{src}: reference s_128,256, min over 9 (data set, period)'); put('s.ref.max', max(sr), '.2f', 'same, max')
    # reference correlation length: L = 256 band above 24 on part of the cycle on every data set and period;
    # L = 128: no validated phase above 24 except data set 1 at P = 6400
    bl = [T[(k, P, 256)]['train_band']['lo_max'] for k in (0, 1, 2) for P in BIG]
    assert all(T[(k, P, 256)]['train_label'].startswith('measured correlation length exceeds') for k in (0, 1, 2) for P in BIG) and min(bl) > 24
    put('bandlo.min', min(bl), '.1f', f'{src}: truth.256.train_band.lo_max, min over 9 (data set, period)'); put('bandlo.max', max(bl), '.1f', 'same, max')
    exc128 = [(k, P) for k in (0, 1, 2) for P in BIG if any(st == 'valid' and v is not None and v > 24 for st, v in zip(T[(k, P, 128)]['xi_state'], T[(k, P, 128)]['xi']))]
    assert exc128 == [(1, 6400)], exc128
    assert T[(1, 6400, 128)]['train_label'].startswith('measured correlation length exceeds')
    t = T[(1, 6400, 128)]
    put('d1.p6400.l128.bandlo', t['train_band']['lo_max'], '.1f', 'same: train_band.lo_max')
    assert t['xi_valid_max']['point'] <= 128 / 4
    # the emulator's xi at that phase exceeds L/4 (not validated); not used in any ratio of the text
    assert all(M[(1, 6400, 128, s)]['xi_ratio']['pred_state_at_phase'] == 'over_quarter' for s in SEEDS)
    # phase-curve error at L = 128 does not grow with the period on any data set (seed means within 30%, the criterion of followups_1123)
    for k in (0, 1, 2):
        mean = [sum(M[(k, P, 128, s)]['E_m2']['point'] for s in SEEDS) / 3 for P in BIG]
        assert max(mean) / min(mean) < 1.30, (k, mean)
    # paired contrasts: per data set 72 (unit, extrapolation) rows at L = 128 and 256, two metrics each
    rows = {k: [x for P in BIG for x in E[k]['P'][str(P)]['paired']] for k in (0, 1, 2)}
    assert all(len(r) == 72 and all(x['family'] == 'emu' for x in r) for r in rows.values())
    base_fail = {k: {(int(P), int(L), b) for P in map(str, BIG) for L, bb in E[k]['P'][P]['baselines'].items() for b, v in bb.items()
                     if 'baseline' in v['failed_sides'] and int(L) >= 128} for k in (0, 1, 2)}
    cross256 = {(P, 256, 'cross') for P in BIG}
    assert base_fail[0] == cross256
    assert base_fail[1] == cross256 | {(6400, 128, 'cross')}
    assert base_fail[2] == cross256 | {(6400, 128, 'cross'), (6400, 256, 'fss_t')}
    lab = Counter()
    for k, r in rows.items():
        for x in r:
            assert (x['class'] == 'finite_window') == ((int(x['P']), int(x['L']), x['baseline']) in base_fail[k]), x
            for m in ('dE_m2', 'd_abs_r'):
                lab[k, x['class'], m, x[m]['label']] += 1
                assert x[m]['point'] > 0   # point contrast: every model seed closer than every extrapolation
    assert not any(l == BETTER for (*_, l) in lab)
    nw = [(k, x) for k, r in rows.items() for x in r for m in ('dE_m2', 'd_abs_r') if x[m]['label'] != WORSE]
    assert len(nw) == 3 and all(k == 2 and x['class'] == 'finite_window' and x['baseline'] == 'cross' and x['P'] == '3200' and int(x['L']) == 256
                                and x['d_abs_r']['label'] == UNRES and x['dE_m2']['label'] == WORSE for k, x in nw)
    assert sorted(x['model'] for _, x in nw) == ['emu_s1_L256', 'emu_s2_L256', 'emu_s3_L256']
    assert all(l == WORSE for (k, c, m, l), n in lab.items() if c == 'steady_state')
    put('ctr.unres', len(nw), 'w', f'{EL[2]}: |r| contrasts with the crossover form at P = 3200, L = 256 (model seeds 1-3) whose interval includes zero (finite-window)')
    # all paired contrasts of the period scan: data set 0 over P = 100-6400 (elig.final.*) plus data sets 1 and 2 at P >= 1600
    import drive_eligibility
    D = drive_eligibility.values()
    n12 = {c: sum(n for (k, cc, m, l), n in lab.items() if k in (1, 2) and cc == c) for c in ('steady_state', 'finite_window')}
    assert sum(n for (k, *_), n in lab.items() if k == 0) == D['elig.n9.emu.n']['v']
    put('ctr.n', D['elig.final.emu.n']['v'] + n12['steady_state'] + n12['finite_window'], 'd',
        'elig.final.emu.n + data sets 1 and 2 (eligibility.json paired, two metrics per row): emulator paired contrasts of the period scan')
    put('ctr.steady', D['elig.final.emu.steady']['v'] + n12['steady_state'], 'd', 'same: steady-state comparisons')
    put('ctr.finite', D['elig.final.emu.finite']['v'] + n12['finite_window'], 'd', 'same: finite-window comparisons')
    put('ctr.fav', V['lp.ctr.n']['v'] - len(nw), 'd', 'same: contrasts favouring the emulator with intervals above zero')
    # crossover form: lowest E^log_m2 of the four at L = 128 at every P >= 1600 on every data set (text: the crossover
    # form is the most accurate extrapolation at L = 128 at the long periods)
    for k in (0, 1, 2):
        for P in BIG:
            bE = {b: S[k]['P'][str(P)]['baselines']['128'][b]['E_m2']['point'] for b in BASES}
            assert min(bE, key=bE.get) == 'cross', (k, P)
    # pooled statements over all periods (data set 0 at P <= 800, data sets 0-2 at P >= 1600)
    import driven_xi
    sc = _load(driven_xi.SC, driven_xi.SHA)
    SHORT = (100, 200, 400, 800)
    ar = [abs(sc['P'][str(P)]['models'][f'emu_s{s}_L128']['r']['point']) for P in SHORT for s in SEEDS] + [abs(M[(k, P, 128, s)]['r']['point']) for k in (0, 1, 2) for P in BIG for s in SEEDS]
    put('scan.absr.max', max(ar), '.3f', f'{driven_xi.SC} (P <= 800) and {src} (P >= 1600): emulator |r| at L = 128, every period and data set, max')
    hE = [sc['P']['800']['models'][f'emu_s{s}_L128']['E_m2']['point'] for s in SEEDS] + [M[(k, P, 128, s)]['E_m2']['point'] for k in (0, 1, 2) for P in BIG for s in SEEDS]
    lowE = [sc['P'][str(P)]['models'][f'emu_s{s}_L128']['E_m2']['point'] for P in (100, 200, 400) for s in SEEDS]
    assert max(lowE) < min(hE)
    put('scan.E.high.min', min(hE), '.3f', 'emulator E^log_m2 at L = 128, P = 800 (data set 0) and 1600-6400 (data sets 0-2), min'); put('scan.E.high.max', max(hE), '.3f', 'same, max')
    hf = [sc['P']['800']['models'][f'emu_s{s}_L128']['floor_multiples']['E_m2'] for s in SEEDS] + [M[(k, P, 128, s)]['floor_multiples']['E_m2'] for k in (0, 1, 2) for P in BIG for s in SEEDS]
    assert min(hf) > 2
    put('scan.Efl.min', min(hf), '.0f', 'same: E^log_m2 / noise floor, min'); put('scan.Efl.max', max(hf), '.0f', 'same, max')
    s128 = [sc['P'][str(P)]['s']['128_256']['window']['point'] for P in SHORT] + sr
    put('scan.s128256.min', min(s128), '.2f', 'reference s_128,256: data set 0 at P <= 800, data sets 0-2 at P >= 1600, min'); put('scan.s128256.max', max(s128), '.2f', 'same, max')
    # long-wavelength structure factor, three data sets
    sk = [r for k in (0, 1, 2) for r in SKR[k]]
    assert min(r['wavelength'] for r in sk) > 24 and min(r['multiple'] for r in sk) > 3
    put('sk.nunits', len({(k, r['P'], r['L'], r['unit']) for k in (0, 1, 2) for r in SKR[k]}), 'd', f'{N9_SK} (N9), {SK} (G2c1, G2c2): (data set, period, size, model seed) combinations')
    put('sk.E.min', min(r['E_S'] for r in sk), '.3f', 'same: E_S min'); put('sk.E.max', max(r['E_S'] for r in sk), '.3f', 'same, max')
    put('sk.mult.min', min(r['multiple'] for r in sk), '.1f', 'same: E_S / noise floor, min'); put('sk.mult.max', max(r['multiple'] for r in sk), '.1f', 'same, max')
    put('sk.ratio.absmax', max(abs(r['ratio']) for r in sk), '.2f', 'same: max |window-mean S_pred / S_ref - 1|')
    # rows of supplementary tab:dxifull for data sets 1 and 2
    for k in (1, 2):
        for P in BIG:
            p = S[k]['P'][str(P)]; s_ = f'{SC[k]} P.{P}'
            for ab in ('16_24', '128_256'):
                put(f'd{k}.p{P}.s{ab.replace("_", "")}', p['s'][ab]['window']['point'], '.2f', f'{s_}.s.{ab}.window.point')
            for L in SIZES:
                put(f'd{k}.p{P}.l{L}.xi', p['truth'][str(L)]['xi_valid_max']['point'], '.1f', f'{s_}.truth.{L}.xi_valid_max.point')
                r = [M[(k, P, L, s)]['r']['point'] for s in SEEDS]; e = [M[(k, P, L, s)]['E_m2']['point'] for s in SEEDS]
                put(f'd{k}.p{P}.l{L}.r.min', min(r), '+.3f', f'{s_}.models.emu_s*_L{L}: r, min over seeds'); put(f'd{k}.p{P}.l{L}.r.max', max(r), '+.3f', 'same, max')
                put(f'd{k}.p{P}.l{L}.E.min', min(e), '.3f', 'same: E^log_m2 min'); put(f'd{k}.p{P}.l{L}.E.max', max(e), '.3f', 'same, max')
                B = [p['baselines'][str(L)][b]['E_m2']['point'] for b in BASES]
                put(f'd{k}.p{P}.l{L}.base.min', min(B), '.2f', f'{s_}.baselines.{L}: four small-system extrapolations, E^log_m2 min'); put(f'd{k}.p{P}.l{L}.base.max', max(B), '.2f', 'same, max')
            x = [M[(k, P, 256, s)]['xi_ratio']['point'] for s in SEEDS]
            put(f'd{k}.p{P}.xi.min', min(x), '.2f', f'{s_} (L = 256): xi ratio min'); put(f'd{k}.p{P}.xi.max', max(x), '.2f', 'same, max')
    return V
