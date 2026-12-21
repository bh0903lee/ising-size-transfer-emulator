"""N8 driven_xi (correlation length under periodic driving, period scan): numbers for m3_drive.tex (sec:drive-xi,
tab:dxi), the abstract, introduction, discussion and conclusion, and doc 114.

Reads only studies/driven_xi/OUT/score.json (frozen dxi.py score output, PLAN.md r4; sha256 pinned below and
checked by the independent verification studies/verification/driven_xi_completion/REPORT.md, which recomputed
these numbers without importing dxi.py). Nothing is written.

Conventions (score.json): xi = 2 xi_12 from the two lowest non-zero axial structure-factor modes (microscopic
lattice units); xi_valid_max = maximum over 'valid' phases, interval at that fixed phase (pointwise, not
selection-adjusted); band = simultaneous 95% bootstrap band over the fixed valid-phase set (lo_max, hi_max);
s_{a,b} = effective self-averaging exponent of the window-mean <m^2> between two sizes (s = 2 self-averaging);
E_m2 = mean over phases of |log<m^2>_pred - log<m^2>_ref|; r = A_pred/A_ref - 1 (loop area); m2r = window-mean
<m^2> ratio pred/ref; E_xi on the fixed phase set where truth and model are both valid (its size is a key);
paired contrasts dE_m2 = E_base - E_model, d|r| = |r_base| - |r_model| (positive = baseline worse), label by the
sign of the 95% interval only. Learned-model ranges are over three model seeds (a range, not an interval).
Emulator = C4r5 (AR4-RF5) contract-0 checkpoints emu_s1..3 at L = 128; emu_s1 also at L = 256 for P >= 1600.
Baselines (tier B, small-system runs L = 8, 16, 24 of the same drive): fss_t, sa (L^-2 from L = 24), two
(a + b L^-2, NNLS), cross (1/<m^2> = c0 + c1 L^2, NNLS).
"""
import hashlib
import json
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
SC = 'studies/driven_xi/OUT/score.json'
SHA = '83f0d1fb082b309bdb217dce009e9986c648b618b17d8729215dc505d0de376a'
PS = (100, 200, 400, 800, 1600, 3200, 6400)
BIG = (1600, 3200, 6400)          # periods with the emulator (seed 1) at L = 256
LOW, HIGH = (100, 200, 400), (800, 1600, 3200, 6400)
BASES = ('fss_t', 'sa', 'two', 'cross')
EMU = tuple(f'emu_s{i}_L128' for i in (1, 2, 3))
MPNN = tuple(f'mpnn_s{i}_L128' for i in (1, 2, 3))
WORSE = 'baseline worse'
EASY = 'consistent with the easy case on all phases (objection not rejected)'
EXCEED = 'measured correlation length exceeds the training size'
SA_OK = 'compatible with self-averaging within delta = 0.25'


def values():
    raw = (ROOT / SC).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA, 'score.json changed since the independent verification'
    d = json.loads(raw)
    assert d['lock']['ok'] and d['truth_manifest']['ok'] and d['truth_manifest']['lock_match']
    assert d['dropped']['P'] == [] and d['dropped']['emu_big'] is False and d['dropped']['mpnn_dropped_by_stop_rule'] == []
    assert sorted(int(p) for p in d['P']) == list(PS)
    V = {}

    def put(k, v, fmt, src):
        assert f'dxi.{k}' not in V, k
        V[f'dxi.{k}'] = dict(v=v, fmt=fmt, src=f'{SC} {src}')

    put('nP', len(PS), 'w', 'P (number of periods)')
    put('nP.d', len(PS), 'd', 'P (number of periods, digits)')
    put('Pmin', PS[0], 'd', 'P (shortest period)')
    put('Pmax', PS[-1], 'd', 'P (longest period)')
    put('nboot', d['nboot'], 'd', 'nboot')
    put('npred', d['lock']['n_predictions'], 'd', 'lock.n_predictions (files under the prediction lock)')
    put('ntruth', d['truth_manifest']['n'], 'd', 'truth_manifest.n (reference npz files)')
    put('gpuh', d['dropped']['total_gpu_h'], '.1f', 'dropped.total_gpu_h (benchmark estimate without MPNN; stop rule 400)')
    assert d['dropped']['total_gpu_h'] < d['dropped']['rule']['max_gpu_h']
    t = d['P']['200']['truth']['128']
    put('p200.l128.ndisagree', t['state_counts']['l128_l256_disagree'], 'd', 'P.200.truth.128.state_counts.l128_l256_disagree')
    t = d['P']['6400']['truth']['128']
    put('p6400.l128.xi128', t['ratios']['target_L']['point'], '.3f', 'P.6400.truth.128.ratios.target_L.point (xi/L at the single valid phase)')

    # ------------------------------------------------------------------ truth: correlation length and s
    n24 = {}
    for P in PS:
        p = d['P'][str(P)]
        for L in (128, 256):
            t = p['truth'][str(L)]
            x = t['xi_valid_max']
            src = f'P.{P}.truth.{L}'
            put(f'p{P}.l{L}.xi', x['point'], '.1f', f'{src}.xi_valid_max.point')
            put(f'p{P}.l{L}.xi.lo', x['ci95'][0], '.1f', f'{src}.xi_valid_max.ci95[0]')
            put(f'p{P}.l{L}.xi.hi', x['ci95'][1], '.1f', f'{src}.xi_valid_max.ci95[1]')
            q = t['ratios']['train_L']
            put(f'p{P}.l{L}.xi24', q['point'], '.2f', f'{src}.ratios.train_L.point (xi_valid_max/24)')
            put(f'p{P}.l{L}.xi24.lo', q['ci95'][0], '.2f', f'{src}.ratios.train_L.ci95[0]')
            put(f'p{P}.l{L}.xi24.hi', q['ci95'][1], '.2f', f'{src}.ratios.train_L.ci95[1]')
            b = t['train_band']
            put(f'p{P}.l{L}.band.lo', b['lo_max'], '.1f', f'{src}.train_band.lo_max')
            put(f'p{P}.l{L}.band.hi', b['hi_max'], '.1f', f'{src}.train_band.hi_max')
            put(f'p{P}.l{L}.nphase', t['n_phase'], 'd', f'{src}.n_phase')
            put(f'p{P}.l{L}.nvalid', t['n_valid'], 'd', f'{src}.n_valid')
            n = sum(1 for s, v in zip(t['xi_state'], t['xi']) if s == 'valid' and v is not None and v > 24)
            n24[P, L] = n
            put(f'p{P}.l{L}.n24', n, 'd', f'{src} count of valid phases with xi > 24')
        for ab in ('64_128', '128_256', '16_24'):
            s = p['s'][ab]['window']
            k = ab.replace('_', '')
            put(f'p{P}.s{k}', s['point'], '.2f', f'P.{P}.s.{ab}.window.point')
            put(f'p{P}.s{k}.lo', s['ci95'][0], '.2f', f'P.{P}.s.{ab}.window.ci95[0]')
            put(f'p{P}.s{k}.hi', s['ci95'][1], '.2f', f'P.{P}.s.{ab}.window.ci95[1]')
        # s_{16,24} deviates from 2 at every period: the L = 24 training lattice is not self-averaging under this drive
        assert p['s']['16_24']['label'] == 'deviates from 2' and p['s']['16_24']['window']['ci95'][1] < 2 - 0.25
        # s_{128,256} is within delta of 2 at every period
        assert p['s']['128_256']['label'] == SA_OK
    s1624 = [d['P'][str(P)]['s']['16_24']['window']['point'] for P in PS]
    put('s1624.min', min(s1624), '.2f', 'P.*.s.16_24.window.point (min over periods)')
    put('s1624.max', max(s1624), '.2f', 'P.*.s.16_24.window.point (max over periods)')
    s128 = [d['P'][str(P)]['s']['128_256']['window']['point'] for P in PS]
    put('s128256.min', min(s128), '.2f', 'P.*.s.128_256.window.point (min over periods)')
    put('s128256.max', max(s128), '.2f', 'P.*.s.128_256.window.point (max over periods)')

    t200 = d['P']['200']['truth']
    put('p200.l128.xi.rf', t200['128']['ratios']['rf']['point'], '.1f', 'P.200.truth.128.ratios.rf.point (xi_valid_max/10)')
    # P = 200: the largest validated length is below the training size; L = 64-128 and 128-256 within delta of
    # s = 2; L = 256 all phases valid and the simultaneous band below 24 ('easy case' not rejected)
    assert t200['128']['xi_valid_max']['ci95'][1] < 24 and t200['128']['train_band']['hi_max'] < 24
    assert t200['256']['train_label'] == EASY and t200['256']['n_valid'] == t200['256']['n_phase']
    assert d['P']['200']['s']['64_128']['label'] == SA_OK
    # the L = 128 reference at P = 200 is a finite-time window response (stationarity not established)
    assert t200['128']['stationarity']['passed'] is False
    for P in (100, 200, 400, 800):  # L = 256: consistent with the easy case up to P = 800
        assert d['P'][str(P)]['truth']['256']['train_label'] == EASY and n24[P, 256] == 0
    for P in BIG:  # L = 256 truth: simultaneous band above 24 at P = 1600-6400
        t = d['P'][str(P)]['truth']['256']
        assert t['train_label'].startswith(EXCEED) and t['train_band']['lo_max'] > 24 and n24[P, 256] > 0
    for P in PS[:-1]:  # at L = 128 the length never exceeds 24 on a valid phase below P = 6400 ...
        assert n24[P, 128] == 0
    assert n24[6400, 128] == 1  # ... and at P = 6400 only on one valid phase (text: 'one validated phase exceeds 24')
    # text (m3 sec:drive-xi, S6 sec:dxi, m7 limitations; audit audit 2026-11-13 P3-IA-001): that phase is the L = 128
    # valid maximum; it lies just below L/4; its simultaneous band lies above 24 (the frozen rule labels L = 128 at
    # P = 6400 'exceeds'); the L = 256 estimate is not defined at that phase, so the cross-size check (state
    # l128_l256_disagree: both defined and each outside the other's interval) does not apply there.
    t = d['P']['6400']['truth']['128']; tb = d['P']['6400']['truth']['256']; im = t['phase_max']
    assert t['xi_state'][im] == 'valid' and t['xi'][im] > 24 and t['xi_valid_max']['ci95'][0] > 24
    assert t['xi'][im] / 128 <= 0.25 and t['ratios']['target_L']['point'] > 0.24
    assert t['train_label'].startswith(EXCEED) and t['train_band']['lo_max'] > 24 and t['train_band']['lo_max_phase'] == im
    assert tb['xi'][im] is None and tb['xi_state'][im].startswith('undefined')
    for P in PS[:-1]:  # below P = 6400 the L = 128 band never lies above 24
        assert not d['P'][str(P)]['truth']['128']['train_label'].startswith(EXCEED)
    # tab:dxi caption: for P >= 800 some L = 128 phases are over_quarter or have no defined xi; at L = 256 this
    # happens for P >= 3200 only; the L = 128 reference at P = 100 and 200 is a finite-time window response
    for P in PS:
        for L in (128, 256):
            sc = d['P'][str(P)]['truth'][str(L)]['state_counts']
            lim = sc['over_quarter'] + sc['undefined_nonOZ'] + sc['undefined_low']
            assert (lim > 0) == (P >= (800 if L == 128 else 3200)), (P, L)
        assert d['P'][str(P)]['truth']['128']['stationarity']['passed'] is (P >= 400)
    bl_ = [d['P'][str(P)]['truth']['256']['train_band']['lo_max'] for P in BIG]
    put('big.bandlo.min', min(bl_), '.1f', 'P.1600-6400.truth.256.train_band.lo_max (min)')
    put('big.bandlo.max', max(bl_), '.1f', 'P.1600-6400.truth.256.train_band.lo_max (max)')
    put('big.n24.min', min(n24[P, 256] for P in BIG), 'd', 'valid L = 256 phases with xi > 24, P = 1600-6400 (min)')
    put('big.n24.max', max(n24[P, 256] for P in BIG), 'd', 'valid L = 256 phases with xi > 24, P = 1600-6400 (max)')

    # ------------------------------------------------------------------ learned models
    def rng(P, fam, key, f=lambda x: x):
        ms = EMU if fam == 'emu' else MPNN
        return [f(d['P'][str(P)]['models'][m][key]['point']) for m in ms]

    for P in PS:
        p = d['P'][str(P)]
        for fam in ('emu', 'mpnn'):
            for key, k, fmt in (('E_m2', 'E', '.3f'), ('r', 'r', '+.3f'), ('m2_ratio', 'm2r', '.2f')):
                x = rng(P, fam, key)
                put(f'p{P}.{fam}.{k}.min', min(x), fmt, f'P.{P}.models.{fam}_s*_L128.{key}.point (min)')
                put(f'p{P}.{fam}.{k}.max', max(x), fmt, f'P.{P}.models.{fam}_s*_L128.{key}.point (max)')
        fl = [p['models'][m]['floor_multiples']['E_m2'] for m in EMU]
        put(f'p{P}.emu.Efl.min', min(fl), '.1f', f'P.{P}.models.emu_s*_L128.floor_multiples.E_m2 (min)')
        put(f'p{P}.emu.Efl.max', max(fl), '.1f', f'P.{P}.models.emu_s*_L128.floor_multiples.E_m2 (max)')
        # the emulator underestimates the loop area for every seed and period
        assert all(p['models'][m]['r']['point'] < 0 for m in EMU)
    lowE = [e for P in LOW for e in rng(P, 'emu', 'E_m2')]
    highE = [e for P in HIGH for e in rng(P, 'emu', 'E_m2')]
    put('emu.E.low.min', min(lowE), '.3f', 'emu_s*_L128 E_m2, P <= 400 (min)')
    put('emu.E.low.max', max(lowE), '.3f', 'emu_s*_L128 E_m2, P <= 400 (max)')
    put('emu.E.high.min', min(highE), '.3f', 'emu_s*_L128 E_m2, P >= 800 (min)')
    put('emu.E.high.max', max(highE), '.3f', 'emu_s*_L128 E_m2, P >= 800 (max)')
    # 'rises from P <= 400 to P >= 800': every seed and period above 400 is above every one at or below 400
    assert max(lowE) < min(highE)
    # 'then flat': per-period seed means for P >= 800 within 25% of each other
    mean = {P: sum(rng(P, 'emu', 'E_m2')) / 3 for P in HIGH}
    assert max(mean.values()) / min(mean.values()) < 1.25
    hr = [abs(r) for P in HIGH for r in rng(P, 'emu', 'r')]
    put('emu.absr.high.min', 100 * min(hr), '.0f', 'emu_s*_L128 |r|, P >= 800 (min, percent)')
    put('emu.absr.high.max', 100 * max(hr), '.0f', 'emu_s*_L128 |r|, P >= 800 (max, percent)')
    _ar = [abs(r) for P in PS for r in rng(P, 'emu', 'r')]
    put('emu.absr.max', max(_ar), '.3f', 'emu_s*_L128 |r|, all periods (max; fraction) (added 2026-12-05)')
    lr = [abs(r) for P in LOW for r in rng(P, 'emu', 'r')]
    put('emu.absr.low.min', 100 * min(lr), '.0f', 'emu_s*_L128 |r|, P <= 400 (min, percent)')
    put('emu.absr.low.max', 100 * max(lr), '.0f', 'emu_s*_L128 |r|, P <= 400 (max, percent)')
    # periods where the L = 256 reference length exceeds the training size (P = 1600-6400)
    br_ = [abs(r) for P in BIG for r in rng(P, 'emu', 'r')]
    put('emu.absr.big.min', 100 * min(br_), '.0f', 'emu_s*_L128 |r|, P = 1600-6400 (min, percent)')
    put('emu.absr.big.max', 100 * max(br_), '.0f', 'emu_s*_L128 |r|, P = 1600-6400 (max, percent)')
    bu = [1 - x for P in BIG for x in rng(P, 'emu', 'm2_ratio')]
    put('emu.m2under.big.min', 100 * min(bu), '.0f', '1 - emu_s*_L128 m2_ratio, P = 1600-6400 (min, percent)')
    put('emu.m2under.big.max', 100 * max(bu), '.0f', '1 - emu_s*_L128 m2_ratio, P = 1600-6400 (max, percent)')
    hu = [1 - x for P in HIGH for x in rng(P, 'emu', 'm2_ratio')]
    put('emu.m2under.high.min', 100 * min(hu), '.0f', '1 - emu_s*_L128 m2_ratio, P >= 800 (min, percent)')
    put('emu.m2under.high.max', 100 * max(hu), '.0f', '1 - emu_s*_L128 m2_ratio, P >= 800 (max, percent)')
    for P in HIGH:  # the under-prediction of <m^2> is resolved (interval below 1) for every seed
        assert all(d['P'][str(P)]['models'][m]['m2_ratio']['ci95'][1] < 1 for m in EMU)
    hf = [d['P'][str(P)]['models'][m]['floor_multiples']['E_m2'] for P in HIGH for m in EMU]
    put('emu.Efl.high.min', min(hf), '.0f', 'emu_s*_L128 floor_multiples.E_m2, P >= 800 (min)')
    put('emu.Efl.high.max', max(hf), '.0f', 'emu_s*_L128 floor_multiples.E_m2, P >= 800 (max)')
    assert min(hf) > 2  # above sampling noise

    # emulator seed 1 at L = 256 (P = 1600-6400)
    a256 = {'r': [], 'u': [], 'xi': [], 'med': []}
    for P in BIG:
        p = d['P'][str(P)]
        m = p['models']['emu_s1_L256']
        src = f'P.{P}.models.emu_s1_L256'
        put(f'p{P}.emu256.E', m['E_m2']['point'], '.3f', f'{src}.E_m2.point')
        put(f'p{P}.emu256.r', m['r']['point'], '+.3f', f'{src}.r.point')
        put(f'p{P}.emu256.m2r', m['m2_ratio']['point'], '.2f', f'{src}.m2_ratio.point')
        put(f'p{P}.emu256.Exi', m['E_xi']['point'], '.2f', f'{src}.E_xi.point')
        put(f'p{P}.emu256.Exi.n', m['E_xi']['n_phase'], 'd', f'{src}.E_xi.n_phase')
        put(f'p{P}.emu256.xir', m['xi_ratio']['point'], '.2f', f'{src}.xi_ratio.point (at the truth valid-max phase)')
        assert m['xi_ratio']['pred_state_at_phase'] == 'valid' and m['xi_ratio']['ci95'][1] < 1
        assert m['m2_ratio']['ci95'][1] < 1 and m['r']['ci95'][1] < 0
        # every emulator L = 256 run fails the stationarity diagnostic: a finite-time window response
        assert m['stationarity']['passed'] is False
        t = p['truth']['256']
        rat = sorted(mx / tx for tx, mx, ts, ms in zip(t['xi'], m['xi'], t['xi_state'], m['xi_state'])
                     if ts == 'valid' and ms == 'valid' and tx > 24)
        assert len(rat) == n24[P, 256]  # the model is valid on every truth-valid phase with xi > 24
        n = len(rat)
        med = rat[n // 2] if n % 2 else (rat[n // 2 - 1] + rat[n // 2]) / 2
        put(f'p{P}.emu256.xi24med', med, '.2f', f'{src}.xi / P.{P}.truth.256.xi, median over valid phases with truth xi > 24')
        a256['r'].append(abs(m['r']['point'])); a256['u'].append(1 - m['m2_ratio']['point'])
        a256['xi'].append(1 - m['xi_ratio']['point']); a256['med'].append(med)
        # model-pair s at L = 128/256 within delta of 2
        assert p['s'][f'emu_s1_128_256']['label'] == SA_OK
    put('emu256.absr.min', 100 * min(a256['r']), '.0f', 'emu_s1_L256 |r|, P = 1600-6400 (min, percent)')
    put('emu256.absr.max', 100 * max(a256['r']), '.0f', 'emu_s1_L256 |r|, P = 1600-6400 (max, percent)')
    put('emu256.m2under.min', 100 * min(a256['u']), '.0f', '1 - emu_s1_L256 m2_ratio (min, percent)')
    put('emu256.m2under.max', 100 * max(a256['u']), '.0f', '1 - emu_s1_L256 m2_ratio (max, percent)')
    put('emu256.xiunder.min', 100 * min(a256['xi']), '.0f', '1 - emu_s1_L256 xi_ratio at the truth valid-max phase (min, percent)')
    put('emu256.xiunder.max', 100 * max(a256['xi']), '.0f', '1 - emu_s1_L256 xi_ratio at the truth valid-max phase (max, percent)')
    put('emu256.xi24med.min', min(a256['med']), '.2f', 'emu_s1_L256 / truth xi median on xi > 24 phases (min over P)')
    put('emu256.xi24med.max', max(a256['med']), '.2f', 'emu_s1_L256 / truth xi median on xi > 24 phases (max over P)')
    en = [d['P'][str(P)]['models']['emu_s1_L256']['E_xi']['n_phase'] for P in BIG]
    assert all(d['P'][str(P)]['truth']['256']['n_phase'] == 100 for P in BIG)
    put('emu256.Exi.n.min', min(en), 'd', 'emu_s1_L256 E_xi.n_phase, P = 1600-6400 (min; of 100 phases)')
    put('emu256.Exi.n.max', max(en), 'd', 'emu_s1_L256 E_xi.n_phase, P = 1600-6400 (max; of 100 phases)')
    exi = [d['P'][str(P)]['models']['emu_s1_L256']['E_xi']['point'] for P in BIG]
    put('emu256.Exi.min', min(exi), '.2f', 'emu_s1_L256 E_xi, P = 1600-6400 (min)')
    put('emu256.Exi.max', max(exi), '.2f', 'emu_s1_L256 E_xi, P = 1600-6400 (max)')
    # L = 128 E_xi phase sets are a minority of the cycle (text names them; verification caveat 2)
    for P in PS:
        p = d['P'][str(P)]
        n = {p['models'][m]['E_xi']['n_phase'] for m in EMU}
        assert len(n) == 1
        put(f'p{P}.emu.Exi.n', n.pop(), 'd', f'P.{P}.models.emu_s*_L128.E_xi.n_phase')
        x = rng(P, 'emu', 'E_xi')
        put(f'p{P}.emu.Exi.min', min(x), '.3f', f'P.{P}.models.emu_s*_L128.E_xi.point (min)')
        put(f'p{P}.emu.Exi.max', max(x), '.3f', f'P.{P}.models.emu_s*_L128.E_xi.point (max)')

    # MPNN: worse than every emulator seed for seeds 1 and 2 at P <= 400; ranges overlap the emulator's at P >= 800
    for P in LOW:
        e = max(rng(P, 'emu', 'E_m2'))
        assert all(d['P'][str(P)]['models'][m]['E_m2']['point'] > e for m in MPNN[:2])
    m4 = d['P']['400']['models']
    # S3d: at P = 400 only marginally for MPNN seed 1, whose |r| is the smallest of the six model seeds
    assert 0 < m4['mpnn_s1_L128']['E_m2']['point'] - max(rng(400, 'emu', 'E_m2')) < 1e-3
    assert abs(m4['mpnn_s1_L128']['r']['point']) < min(abs(m4[m]['r']['point']) for m in EMU + MPNN[1:])
    for P in HIGH:
        e, m = rng(P, 'emu', 'E_m2'), rng(P, 'mpnn', 'E_m2')
        assert min(m) <= max(e) and min(e) <= max(m)
    mh = [x for P in HIGH for x in rng(P, 'mpnn', 'E_m2')]
    put('mpnn.E.high.min', min(mh), '.3f', 'mpnn_s*_L128 E_m2, P >= 800 (min)')
    put('mpnn.E.high.max', max(mh), '.3f', 'mpnn_s*_L128 E_m2, P >= 800 (max)')
    ml = [x for P in LOW for x in rng(P, 'mpnn', 'E_m2')]
    put('mpnn.E.low.min', min(ml), '.3f', 'mpnn_s*_L128 E_m2, P <= 400 (min)')
    put('mpnn.E.low.max', max(ml), '.3f', 'mpnn_s*_L128 E_m2, P <= 400 (max)')

    # ------------------------------------------------------------------ baselines and paired contrasts
    n_emu = n_emu_worse = n_mp = n_mp_worse = n_mp_better = 0
    best_cross = 0
    eratio = []
    for P in PS:
        p = d['P'][str(P)]
        for L in (64, 128, 256):
            for b in BASES:
                bb = p['baselines'][str(L)][b]
                if L in (128, 256):
                    put(f'p{P}.l{L}.{b}.E', bb['E_m2']['point'], '.2f', f'P.{P}.baselines.{L}.{b}.E_m2.point')
                    put(f'p{P}.l{L}.{b}.r', bb['r']['point'], '+.2f', f'P.{P}.baselines.{L}.{b}.r.point')
                for m, c in bb['paired'].items():
                    for met in ('dE_m2', 'd_abs_r'):
                        lab = c[met]['label']
                        assert (lab == WORSE) == (c[met]['ci95'][0] > 0)
                        if m.startswith('emu'):
                            n_emu += 1; n_emu_worse += lab == WORSE
                        else:
                            n_mp += 1; n_mp_worse += lab == WORSE; n_mp_better += lab == 'baseline better'
                            if lab != WORSE:
                                assert b == 'cross', (P, L, b, m, met)
        bl = {b: p['baselines']['128'][b] for b in BASES}
        bE = {b: bl[b]['E_m2']['point'] for b in BASES}
        best_cross += min(bE, key=bE.get) == 'cross'
        put(f'p{P}.base.E.min', min(bE.values()), '.2f', f'P.{P}.baselines.128.*.E_m2.point (min over the four)')
        put(f'p{P}.base.E.max', max(bE.values()), '.2f', f'P.{P}.baselines.128.*.E_m2.point (max over the four)')
        ar = [abs(bl[b]['r']['point']) for b in BASES]
        put(f'p{P}.base.absr.min', min(ar), '.2f', f'P.{P}.baselines.128.*.|r| (min over the four)')
        put(f'p{P}.base.absr.max', max(ar), '.1f', f'P.{P}.baselines.128.*.|r| (max over the four)')
        eratio.append(min(bE.values()) / max(rng(P, 'emu', 'E_m2')))
        # every emulator seed beats every baseline at L = 128 in both metrics, by point too
        assert min(bE.values()) > max(rng(P, 'emu', 'E_m2'))
        assert min(abs(bl[b]['r']['point']) for b in BASES) > max(abs(x) for x in rng(P, 'emu', 'r'))
    # every paired contrast of a baseline with an emulator seed (L = 128 seeds 1-3, L = 256 seed 1; both metrics;
    # every period): 'baseline worse' with the interval above zero
    assert n_emu == n_emu_worse == len(PS) * 4 * 3 * 2 + len(BIG) * 4 * 2
    put('n.emu', n_emu, 'd', 'P.*.baselines.*.*.paired.emu_*.{dE_m2,d_abs_r} (count)')
    put('n.mpnn', n_mp, 'd', 'P.*.baselines.*.*.paired.mpnn_*.{dE_m2,d_abs_r} (count)')
    put('n.mpnn.notworse', n_mp - n_mp_worse, 'd', 'paired contrasts vs MPNN not labelled baseline worse (all crossover)')
    put('n.mpnn.notworse.w', n_mp - n_mp_worse, 'w', 'same, spelled out for prose')
    put('n.mpnn.better', n_mp_better, 'd', 'paired contrasts vs MPNN labelled baseline better')
    assert n_mp - n_mp_worse == 4 and n_mp_better == 1
    put('cross.nbest', best_cross, 'w', 'periods where the crossover form has the lowest L = 128 E_m2 of the four baselines')
    put('cross.nbest.d', best_cross, 'd', 'same, digits')
    assert best_cross == 5
    put('base.Eratio.min', min(eratio), '.0f', 'min over P of (lowest baseline E_m2 / highest emulator E_m2), L = 128')
    put('base.Eratio.max', max(eratio), '.0f', 'max over P of (lowest baseline E_m2 / highest emulator E_m2), L = 128')

    # P = 200: the closest baseline (crossover) against the emulator seeds
    p = d['P']['200']
    bE = {b: p['baselines']['128'][b]['E_m2']['point'] for b in BASES}
    assert min(bE, key=bE.get) == 'cross'
    br = {b: abs(p['baselines']['128'][b]['r']['point']) for b in BASES}
    assert min(br, key=br.get) == 'sa'  # lowest |r| at P = 200 is the L^-2 rescaling; text names both
    c = p['baselines']['128']['cross']['paired']
    for met, k in (('dE_m2', 'dE'), ('d_abs_r', 'dr')):
        x = [c[m][met]['point'] for m in EMU]
        put(f'p200.cross.{k}.min', min(x), '.2f', f'P.200.baselines.128.cross.paired.emu_s*_L128.{met}.point (min)')
        put(f'p200.cross.{k}.max', max(x), '.2f', f'P.200.baselines.128.cross.paired.emu_s*_L128.{met}.point (max)')
        put(f'p200.cross.{k}.lo', min(c[m][met]['ci95'][0] for m in EMU), '.2f',
            f'P.200.baselines.128.cross.paired.emu_s*_L128.{met}.ci95[0] (min)')
    x = [c[m]['dE_m2'] for m in MPNN]
    assert x[1]['label'] != WORSE and x[1]['ci95'][0] < 0 < x[1]['ci95'][1]
    put('p200.cross.mpnn2.dE', x[1]['point'], '.2f', 'P.200.baselines.128.cross.paired.mpnn_s2_L128.dE_m2.point')
    put('p200.cross.mpnn2.dE.lo', x[1]['ci95'][0], '+.2f', 'P.200.baselines.128.cross.paired.mpnn_s2_L128.dE_m2.ci95[0]')
    put('p200.cross.mpnn2.dE.hi', x[1]['ci95'][1], '.2f', 'P.200.baselines.128.cross.paired.mpnn_s2_L128.dE_m2.ci95[1]')

    # ------------------------------------------------------------------ reproducibility against I9/N3 (P = 200, 400)
    R = d['reproducibility_I9']
    put('repro.n', len(R), 'd', 'reproducibility_I9 (rows)')
    put('repro.within', sum(r['within'] for r in R), 'd', 'reproducibility_I9 (rows within the combined 95% interval)')
    assert [(r['P'], r['method'], r['quantity']) for r in R if not r['within']] == [(200, 'fss_t', 'E_m2')]
    RI = [r for r in R if r.get('halfwidth95') is not None]
    RF = [r for r in R if r.get('halfwidth95') is None]
    put('repro.nci', len(RI), 'd', 'reproducibility_I9 (rows with a combined 95% interval)')
    put('repro.within.ci', sum(r['within'] for r in RI), 'd', 'reproducibility_I9 (interval rows within the combined 95% interval)')
    # S2: the two rows without an interval are file checks of the recomputed time-resolved FSS curve
    assert [r['quantity'] for r in RF] == ['recomputed I9 curve equals pred/fss_t npz'] * 2 and all(r['within'] for r in RF)
    assert len(RI) == len(R) - 2 and [(r['P'], r['method'], r['quantity']) for r in RI if not r['within']] == [(200, 'fss_t', 'E_m2')]
    return V
