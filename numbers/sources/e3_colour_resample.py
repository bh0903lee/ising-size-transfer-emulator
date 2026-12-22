"""E3 colour_resample (is the same-step dependence between the colour stages what the four-stage output needs under the
drive? sampling-time intervention on the trained AR4-RF5, no retraining): numbers for docs/138 (and later the
manuscript).

Reads only (sha256 pinned below; integrity checks in spatial_lock.py):
  studies/colour_resample/OUT/e3_score.json      contrasts and gap fractions (crs_post.py score, PLAN.md section 6)
  studies/colour_resample/OUT/score.json         driven metrics per unit (frozen dxi scorer; r, E_m2, m2w, stationarity)
  studies/colour_resample/OUT_SPAT/e3_short.json short-distance g(d) by colour parity (N14b group estimator)
  studies/colour_resample/OUT_SPAT/sgr.json      N14b group comparison of I(R), I_L per arm (sgr_post.analyse, unchanged)
  studies/colour_resample/OUT_SPAT/why_spatial.json  N14 estimators (wsp.py r2b, unchanged) on the views of OUT
Execution and post-processing ran on the A5000 pool (copy at /home/user/p3a5k); OUT, OUT_VIEW and OUT_SPAT were returned
to the NAS with a RETURN_MANIFEST (sha256 per file, verified).
Design (PLAN.md): L = 128, 1320 chains, T(t) = 2.27 + 0.25 sin(2 pi t / P), P = 200, 400, 1600 (window = second half);
one reference per (P, L). Arms on the N13 retrained AR4-RF5 nets (seeds 1-6, same weights in every arm): intact (frozen
sampler), cut-rep (each colour from its own independent intact draw: all same-step cross-colour dependence removed,
per-colour one-step law unchanged), cut-prev (visible values of the current step replaced by the previous frame),
partial cuts cut-rows [0,0,1,1], cut-cols [0,1,0,1], cut-nn [0,1,1,0], cut-last [0,0,0,1]; natively trained AR1-RF5 and
AR1-RF9 (N13, seeds 1-6). Primary contrast: F_rep(E_m2_phase) = mean_s[X(cut-rep) - X(intact)] / mean_s[X(AR1-RF5) - X(intact)]
per period, seed-level nominal 95% interval (paired moment covariance + bounded Fieller, df 5); every other number descriptive.
"""
import math

from spatial_lock import ROOT, sha, rd, pinned, check_return, check_lock

FS = 'studies/colour_resample'
F = f'{FS}/OUT/e3_score.json'
PINS = {
    F: '95e981b3996a8b397874baed97e2c3b667724105d4d70fe931136d8f897f4331',
    f'{FS}/OUT/score.json': '2a6c0964b49e3e49db3faed2d6ea3f17833f2be5e42eb9a31e10abf752b7c746',
    f'{FS}/OUT/LOCK.json': 'df2cae9f1f16cb60c9742cefc03cb97139a23702f952643c5ab1bd662e0965f5',
    f'{FS}/OUT_SPAT/e3_short.json': 'f583944e6023cd522e2beae2d0a69c882789c8b37ec265ae5b8bdec595c649ad',
    f'{FS}/OUT_SPAT/sgr.json': 'd48db5a0ab499f514ce45a0bc78f4b7fe77e5689c1574479667d6965feb061b9',
    f'{FS}/OUT_SPAT/why_spatial.json': '0e43b518fa944d2831f06c7307def9f5e7bfba9e6fc62de5adf94bdb48199904',
    f'{FS}/PLAN.md': '4ad30c31431a39165e3a665926c2acc068505963556177ef26c708f6d15aa45e',
    f'{FS}/crs_post.py': 'fb92cb4656f248c18becbd05c6ffbe1b9356af590c34cbd937154fcd313022e9',
}
PS = (200, 400, 1600)
ARMS = ('intact', 'cut-rep', 'cut-prev', 'cut-rows', 'cut-cols', 'cut-nn', 'cut-last', 'AR1-RF5', 'AR1-RF9')
CODE = {a: i + 1 for i, a in enumerate(ARMS)}          # role emu_s<100 code + seed>
VIEW = {'intact': 'intact', 'cut-rep': 'cutrep', 'cut-prev': 'cutprev', 'cut-rows': 'cutrows', 'cut-cols': 'cutcols',
        'cut-nn': 'cutnn', 'cut-last': 'cutlast', 'AR1-RF5': 'aronerffive', 'AR1-RF9': 'aronerfnine'}
SLUG = {'intact': 'int', 'cut-rep': 'rep', 'cut-prev': 'prev', 'cut-rows': 'rows', 'cut-cols': 'cols', 'cut-nn': 'nn',
        'cut-last': 'last', 'AR1-RF5': 'ar1r5', 'AR1-RF9': 'ar1r9'}
GAPS = {'F_rep': 'rep', 'F_prev': 'prev', 'F_rows': 'rows', 'F_cols': 'cols', 'F_nn': 'nn', 'F_last': 'last', 'F_rep_RF9': 'rep9'}
MET = {'E_m2_phase': 'em2', 'abs_r': 'absr'}
SEEDS = [1, 2, 3, 4, 5, 6]


def values():
    pinned(PINS)
    out = check_return(f'{FS}/OUT', rehash=False)
    for k in ('e3_score.json', 'e3_score.md', 'STATUS.json', 'DONE'):
        assert sha(ROOT / FS / 'OUT' / k) == out[k], k
    spat = check_return(f'{FS}/OUT_SPAT')                   # every returned post-processing file re-hashed
    view = check_return(f'{FS}/OUT_VIEW')
    ncode, npred, ntruth, lsha = check_lock(f'{FS}/OUT')
    E = rd(F)
    assert E['lock_sha256'] == lsha and E['score_sha256'] == sha(ROOT / FS / 'OUT/score.json')
    S = rd(f'{FS}/OUT/score.json')
    St = rd(f'{FS}/OUT/STATUS.json')
    assert St['stage'] == 'done' and St['jobs_done'] == St['jobs_total'] == 180 and not St['alarms']
    assert all(not j['failed'] and j['done'] == j['total'] for j in St['jobs'].values()) and St['jobs']['emu']['total'] == 162
    cfg = rd(f'{FS}/OUT/cfg_effective.json')
    # spatial post-processing ran on the locked predictions and the manifest truth files
    W = rd(f'{FS}/OUT_SPAT/why_spatial.json')
    assert W['checks']['identities_all_passed'] and not W['checks']['failed'] and W['checks']['stationarity']['runs_unknown'] == 0
    assert W['meta']['code_sha256'] == sha(ROOT / 'studies/why_spatial/wsp.py')
    roles = rd(f'{FS}/OUT_VIEW/VIEW_MAP.json')['roles']
    inv = {v: k for k, v in roles.items()}
    assert len(roles) == 54 and all(inv[f'{VIEW[a]}_s{s}'] == f'emu_s{100 * CODE[a] + s}' for a in ARMS for s in SEEDS)
    L = rd(f'{FS}/OUT/LOCK.json'); T = rd(f'{FS}/OUT/truth/TRUTH_MANIFEST.json')['files']
    nin = 0
    for k, h in W['meta']['inputs_sha256'].items():
        _, who, P, Lx = k.split('|')
        ref = T[f'truth/truth_{P}_{Lx}.npz'] if who == 'truth' else L['predictions'][f'pred/{inv.get(who, who)}_{P}_{Lx}.npz']
        assert h == ref, k; nin += 1
    G = rd(f'{FS}/OUT_SPAT/sgr.json')
    assert G['meta']['integrity']['lock_sha256'] == lsha and G['identity_ok'] and G['meta']['G'] == 40 and G['meta']['L'] == 128
    assert G['meta']['integrity']['truth_manifest_sha256'] == sha(ROOT / FS / 'OUT/truth/TRUTH_MANIFEST.json')
    SH = rd(f'{FS}/OUT_SPAT/e3_short.json')
    assert SH['aggs'][0] == 'window' and SH['cross_colour'] == ['d10', 'd11', 'd21'] and SH['same_colour'] == ['d20', 'd22']

    V = {}

    def put(k, v, fmt, src):
        assert f'e3.{k}' not in V, k
        V[f'e3.{k}'] = dict(v=v, fmt=fmt, src=f'{F} {src}')

    put('lock.ncode', ncode, 'd', 'LOCK.json code+config entries whose content (pool prefix mapped to the NAS root) has the locked sha256')
    put('lock.npred', npred, 'd', 'LOCK.json predictions (= OUT/RETURN_MANIFEST hashes)')
    put('lock.ntruth', ntruth, 'd', 'truth/TRUTH_MANIFEST.json files')
    put('nret', len(out), ',d', 'OUT/RETURN_MANIFEST files (verified)')
    put('nspat', len(spat) + len(view), 'd', 'OUT_SPAT + OUT_VIEW returned files, all re-hashed')
    put('ninputs', nin, 'd', 'why_spatial.json meta.inputs_sha256 entries matched to LOCK predictions / truth manifest')
    put('identity', G['identity_maxrel'], 'x1', 'sgr.json identity_maxrel (group mean vs full spectrum, / I_L)')
    put('njobs', St['jobs_total'], 'd', 'OUT/STATUS.json jobs (small, emu, truth), all done, none failed')
    put('nunits', St['jobs']['emu']['total'], 'd', 'emulator units (9 arms x 6 seeds x 3 periods)')
    put('narm', len(E['arms']), 'd', 'arms'); assert set(E['arms']) == set(ARMS)
    put('nseed', len(SEEDS), 'd', 'model seeds per arm')
    put('chains', 1320, ',d', 'chains per run (score.json models[*].chains)')
    put('G', G['meta']['G'], 'd', 'chain groups per run')
    for a in ARMS:
        assert E['models'][E['arms'][a]['model']]['seeds'] == SEEDS
    assert {E['arms'][a]['model'] for a in ARMS[:7]} == {'AR4-RF5-retrain'}
    assert E['primary']['num'] == ['cut-rep', 'intact'] and E['primary']['den'] == ['AR1-RF5', 'intact'] and E['primary']['metric'] == 'E_m2_phase'

    # --- units: stationarity, window m2 ---
    nsc = 0
    unsc = []
    for P in PS:
        b = E['P'][str(P)]
        assert b['truth_stationary'] and len(b['units']) == 54
        assert all(S['P'][str(P)]['truth'][Lx]['stationarity']['passed'] for Lx in ('64', '128', '256'))
        for a in ARMS:
            for s in SEEDS:
                u = b['units'][f'{a}_s{s}']
                m = S['P'][str(P)]['models'][f'emu_s{100 * CODE[a] + s}_L128']
                assert u['role'] == f'emu_s{100 * CODE[a] + s}' and m['chains'] == 1320
                assert u['E_m2_phase']['point'] == m['E_m2']['point'] and u['r']['point'] == m['r']['point']   # copied from the frozen scorer
                assert u['scored'] == (u['stationarity']['passed'] is True)
                nsc += u['scored']
                if not u['scored']:
                    unsc.append((a, s, P))
    assert sorted(unsc) == [('cut-last', 1, 200), ('cut-last', 4, 200), ('cut-last', 5, 1600)]
    put('nscored', nsc, 'd', 'units with periodic stationarity (model and reference), of 162')
    put('nunscored', len(unsc), 'd', 'units without (all cut-last: seeds 1, 4 at P 200, seed 5 at P 1600)')

    def m2w(P, a):
        return [S['P'][str(P)]['models'][f'emu_s{100 * CODE[a] + s}_L128']['m2w']['point'] for s in SEEDS]
    for P in PS:
        ref = S['P'][str(P)]['truth']['128']['m2w']['point']
        put(f'p{P}.m2w.ref', ref, '.3f', f'score.json P {P} truth L128 m2w (window-mean m2 of the reference)')
        for a in ('intact', 'cut-rep', 'cut-prev', 'cut-last', 'AR1-RF5', 'AR1-RF9'):
            v = m2w(P, a)
            put(f'p{P}.m2w.{SLUG[a]}.min', min(v), '.3f', f'score.json m2w, {a}, min over seeds')
            put(f'p{P}.m2w.{SLUG[a]}.max', max(v), '.3f', 'same, max')
    # the failed arms sit on the ordered branch: window m2 about 0.6 for cut-rep, AR1-RF5, AR1-RF9 at every P
    hi = [x for P in PS for a in ('cut-rep', 'AR1-RF5', 'AR1-RF9') for x in m2w(P, a)]
    put('m2w.fail.min', min(hi), '.2f', 'window m2 of cut-rep, AR1-RF5, AR1-RF9, min over P and seeds')
    put('m2w.fail.max', max(hi), '.2f', 'same, max')
    assert min(hi) > 0.5 and max(m2w(P, 'intact')[i] for P in PS for i in range(6)) < 0.06
    # the same as multiples of the reference of each period (manuscript form, two decimals as n13.c0.m2r.*): failure arms and intact
    # m5 sec:mechanism-structure "At L=128 and periods 200, 400 and 1600 the suppression is lost" (integrated_review_20261221 B-5)
    assert PS == (200, 400, 1600) and all(str(P) in S['P'] for P in PS)
    rr = lambda arms: [x / S['P'][str(P)]['truth']['128']['m2w']['point'] for P in PS for a in arms for x in m2w(P, a)]
    put('m2r.rep.min', min(rr(('cut-rep',))), '.2f', 'm2w / reference m2w, cut-rep, min over P and seeds')
    put('m2r.rep.max', max(rr(('cut-rep',))), '.2f', 'same, max')
    put('m2r.fail.min', min(rr(('cut-rep', 'AR1-RF5', 'AR1-RF9'))), '.2f', 'm2w / reference m2w, cut-rep, AR1-RF5, AR1-RF9, min over P and seeds')
    put('m2r.fail.max', max(rr(('cut-rep', 'AR1-RF5', 'AR1-RF9'))), '.2f', 'same, max')
    put('m2r.int.min', min(rr(('intact',))), '.2f', 'm2w / reference m2w, intact AR4-RF5, min over P and seeds')
    put('m2r.int.max', max(rr(('intact',))), '.2f', 'same, max')
    mi = [x for P in PS for x in m2w(P, 'intact')]
    put('m2w.int.min', min(mi), '.3f', 'window m2 of intact, min over P and seeds'); put('m2w.int.max', max(mi), '.3f', 'same, max')
    em_int = [E['P'][str(P)]['units'][f'intact_s{s}']['E_m2_phase']['point'] for P in PS for s in SEEDS]
    ar_int = [E['P'][str(P)]['units'][f'intact_s{s}']['abs_r']['point'] for P in PS for s in SEEDS]
    put('int.em2.max', max(em_int), '.3f', 'intact E_m2_phase, max over P and seeds')
    put('int.absr.max', max(ar_int), '.3f', 'intact |r|, max over P and seeds')
    for P in PS:
        put(f'p{P}.floor.em2', E['P'][str(P)]['noise_half_split']['E_m2'], '.3f', f'P {P} reference half-split noise floor of E_m2')
    em_fail = [E['P'][str(P)]['units'][f'{a}_s{s}']['E_m2_phase']['point'] for P in PS for a in ('cut-rep', 'AR1-RF5', 'AR1-RF9') for s in SEEDS]
    put('fail.em2.min', min(em_fail), '.2f', 'E_m2_phase of cut-rep, AR1-RF5, AR1-RF9, min over P and seeds')
    put('fail.em2.max', max(em_fail), '.2f', 'same, max')
    for a in ('cut-rep', 'AR1-RF5', 'AR1-RF9'):
        v = [E['P'][str(P)]['units'][f'{a}_s{s}']['r']['point'] for P in PS for s in SEEDS]
        put(f'{SLUG[a]}.r.min', min(v), '+.2f', f'{a} r, min over P and seeds'); put(f'{SLUG[a]}.r.max', max(v), '+.2f', 'same, max')
    # AR1-RF5 seed 1 is the |r| outlier of its arm (r close to AR1-RF9)
    r5 = {P: [E['P'][str(P)]['units'][f'AR1-RF5_s{s}']['r']['point'] for s in SEEDS] for P in PS}
    assert all(min(range(6), key=lambda i: r5[P][i]) == 0 for P in PS)
    # text: at P 1600 r < 0 for every seed of cut-rep and AR1-RF9, only for seed 1 of AR1-RF5; r > 0 at P 200, 400 for all three
    rr = lambda a, P: [E['P'][str(P)]['units'][f'{a}_s{s}']['r']['point'] for s in SEEDS]
    assert all(x < 0 for a in ('cut-rep', 'AR1-RF9') for x in rr(a, 1600))
    assert [x < 0 for x in rr('AR1-RF5', 1600)] == [True] + [False] * 5
    assert all(x > 0 for a in ('cut-rep', 'AR1-RF5', 'AR1-RF9') for P in (200, 400) for x in rr(a, P))

    # --- primary contrast ---
    for P in PS:
        pr = E['P'][str(P)]['primary']; sl = pr['seed_level']
        assert pr['name'] == 'F_rep' and pr['metric'] == 'E_m2_phase'
        assert pr['seeds_num'] == pr['seeds_den'] == SEEDS and pr['seed_interval_status'] == 'evaluated'
        assert pr['gap_resolved'] is True and sl['bounded'] and sl['df'] == 5 and sl['selection_adjusted'] is False
        assert sl['estimand'] == 'ratio_of_seed_mean_finite_budget_error_differences'
        # PSD projection of the between-seed covariance: clipped only at P 400 (one small negative eigenvalue)
        assert sl['psd_projection']['clipped'] == (P == 400) and sl['psd_projection']['n_negative'] == (P == 400)
        b = f'p{P}.F'
        put(b, pr['point'], '.2f', f'P.{P}.primary.point (F_rep, E_m2_phase)')
        put(f'{b}.lo', sl['ci95'][0], '.2f', 'primary.seed_level.ci95 lo (nominal 95%, paired moment covariance + bounded Fieller, df 5)')
        put(f'{b}.hi', sl['ci95'][1], '.2f', 'same, hi')
        put(f'{b}.clo', pr['ci95'][0], '.3f', 'primary.ci95 lo, conditional on the trained nets (chain sampling)')
        put(f'{b}.chi', pr['ci95'][1], '.3f', 'same, hi')
        put(f'{b}.num', pr['numerator']['point'], '.2f', 'numerator: seed mean E_m2_phase(cut-rep) - E_m2_phase(intact)')
        put(f'{b}.den', pr['denominator']['point'], '.2f', 'denominator: seed mean E_m2_phase(AR1-RF5) - E_m2_phase(intact)')
        put(f'{b}.denlo', sl['denominator_ci95'][0], '.2f', 'denominator seed-level 95% lo'); put(f'{b}.denhi', sl['denominator_ci95'][1], '.2f', 'same, hi')
        st = pr['steady_state']
        assert st['seeds_num'] == st['seeds_den'] == SEEDS and abs(st['point'] - pr['point']) < 1e-12
        cs = pr['common_seeds']
        assert cs['seeds_num'] == cs['seeds_den'] == [1, 2, 3]
        put(f'{b}.s13', cs['point'], '.2f', 'common_seeds (sensitivity, seeds 1-3) point')
        put(f'{b}.s13.lo', cs['seed_level']['ci95'][0], '.2f', 'same, seed-level lo (df 2)'); put(f'{b}.s13.hi', cs['seed_level']['ci95'][1], '.2f', 'same, hi')
    Fp = [E['P'][str(P)]['primary'] for P in PS]
    assert all(f['seed_level']['ci95'][0] > 1 for f in Fp)        # text: every seed-level interval lies above 1
    put('F.min', min(f['point'] for f in Fp), '.2f', 'F_rep over the three periods, min'); put('F.max', max(f['point'] for f in Fp), '.2f', 'same, max')
    put('F.den.min', min(f['denominator']['point'] for f in Fp), '.1f', 'F_rep denominator over P, min')
    put('F.den.max', max(f['denominator']['point'] for f in Fp), '.1f', 'same, max')

    # --- gap fractions (descriptive) ---
    for P in PS:
        gf = E['P'][str(P)]['gap_fraction']
        assert set(gf) == set(GAPS)
        for g, gs in GAPS.items():
            for met, ms in MET.items():
                x = gf[g][met]; sl = x['seed_level']
                assert x['seeds_num'] == x['seeds_den'] == SEEDS and x['gap_resolved'] is True and sl['bounded']
                b = f'p{P}.g.{gs}.{ms}'
                put(b, x['point'], '.2f', f'P.{P}.gap_fraction.{g}.{met}.point')
                put(f'{b}.lo', sl['ci95'][0], '.2f', 'same, seed-level 95% lo'); put(f'{b}.hi', sl['ci95'][1], '.2f', 'same, hi')

    # --- contrasts (descriptive): seed mean and seed-level t interval ---
    CON = {'cut-rep_minus_AR1-RF9': 'rep_r9', 'cut-rep_minus_AR1-RF5': 'rep_r5', 'AR1-RF9_minus_AR1-RF5': 'r9_r5',
           'cut-prev_minus_cut-rep': 'prev_rep', 'cut-nn_minus_cut-rep': 'nn_rep', 'cut-last_minus_cut-rep': 'last_rep',
           'cut-rows_minus_cut-cols': 'rows_cols'}
    for P in PS:
        c = E['P'][str(P)]['contrasts']
        for k, ks in CON.items():
            for met, ms in MET.items():
                x = c[k][met]['mean']; t = x['seed_t']
                assert x['n_seeds'] == 6 and t['df'] == 5
                b = f'p{P}.c.{ks}.{ms}'
                put(b, t['mean'], '+.3f', f'P.{P}.contrasts.{k}.{met}.mean.seed_t.mean (seed mean)')
                put(f'{b}.lo', t['ci95'][0], '+.3f', 'same, seed-level t 95% lo (df 5)'); put(f'{b}.hi', t['ci95'][1], '+.3f', 'same, hi')
    # text: cut-rep and AR1-RF9 do not differ in E_m2_phase at any period (seed t intervals include 0)
    for P in PS:
        t = E['P'][str(P)]['contrasts']['cut-rep_minus_AR1-RF9']['E_m2_phase']['mean']['seed_t']['ci95']
        assert t[0] < 0 < t[1]
        t = E['P'][str(P)]['contrasts']['cut-rows_minus_cut-cols']['E_m2_phase']['mean']['seed_t']['ci95']
        assert t[0] < 0 < t[1]
        t = E['P'][str(P)]['contrasts']['cut-rep_minus_AR1-RF5']['E_m2_phase']['mean']['seed_t']['ci95']
        assert t[0] > 0
    d9 = [abs(E['P'][str(P)]['contrasts']['cut-rep_minus_AR1-RF9']['E_m2_phase']['mean']['seed_t']['mean']) for P in PS]
    put('c.rep_r9.em2.absmax', max(d9), '.3f', 'max over P of |seed mean E_m2_phase(cut-rep) - E_m2_phase(AR1-RF9)|')
    # partial cuts and cut-prev: gap fraction (E_m2_phase) decreases with the period
    for gn in ('F_nn', 'F_rows', 'F_cols', 'F_last', 'F_prev'):
        v = [E['P'][str(P)]['gap_fraction'][gn]['E_m2_phase']['point'] for P in PS]
        assert v[0] > v[1] > v[2], gn
    # cut-prev has a smaller E_m2_phase than cut-rep at every period
    assert all(E['P'][str(P)]['contrasts']['cut-prev_minus_cut-rep']['E_m2_phase']['mean']['seed_t']['ci95'][1] < 0 for P in PS)
    # partial-cut ordering in E_m2_phase at every period: last < rows ~ cols < nn <= rep
    for P in PS:
        g = {gs: E['P'][str(P)]['gap_fraction'][gn]['E_m2_phase']['point'] for gn, gs in GAPS.items()}
        assert g['last'] < min(g['rows'], g['cols']) and max(g['rows'], g['cols']) < g['nn'] < g['rep']

    # --- spatial: I(R) group comparison per arm (window, seed-pooled) ---
    for P in PS:
        fam = G['P'][str(P)]['families']
        assert set(fam) == set(VIEW.values())
        for a in ARMS:
            f = fam[VIEW[a]]; w = f['spectral']['window']
            assert f['seeds'] == SEEDS
            fr = f['first_R']['window']['first_resolved']
            if a == 'intact':
                assert w['I_R4']['label'] == 'consistent' and fr == {200: None, 400: 12, 1600: 8}[P]
            else:
                assert fr == 4 and all(w[q]['label'] == 'excess' for q in ('I_R4', 'I_R8', 'I_R12', 'I_R24', 'I_all'))
            if a in ('intact', 'cut-rep', 'AR1-RF5', 'AR1-RF9', 'cut-last'):
                b = f'p{P}.s.{SLUG[a]}'
                for q, qs in (('I_R4', 'r4'), ('I_R24', 'r24'), ('I_all', 'il')):
                    put(f'{b}.{qs}', w[q]['mean'], '+.3f', f'sgr.json P {P} families.{VIEW[a]}.spectral.window.{q}.mean (log model / reference, seed-pooled)')
                    put(f'{b}.{qs}.lo', w[q]['lo'], '+.3f', 'same, lo'); put(f'{b}.{qs}.hi', w[q]['hi'], '+.3f', 'same, hi')
                put(f'{b}.ilx', math.exp(w['I_all']['mean']), '.1f', 'exp of I_all log ratio (model / reference L^2 <m^2>)')
    i4 = [abs(G['P'][str(P)]['families']['intact']['spectral']['window']['I_R4']['mean']) for P in PS]
    put('s.int.r4.absmax', max(i4), '.3f', 'intact |I_R4 log ratio|, max over P')
    put('s.ncut', sum(1 for a in ARMS if a != 'intact') * len(PS), 'd', 'non-intact arm x period rows, all with I(4) excess resolved (first resolved R = 4)')

    # --- short-distance g(d) by colour parity (window) ---
    arms = {(x['family'], x['P']): x for x in SH['arms']}
    assert len(arms) == 27
    for P in PS:
        for a in ARMS:
            x = arms[VIEW[a], P]
            assert x['seeds'] == SEEDS
            pc = x['parity_contrast'][0]
            b = f'p{P}.pc.{SLUG[a]}'
            put(b, pc['mean'], '+.3f', f'e3_short.json arms[{VIEW[a]}, P {P}].parity_contrast[window].mean (cross - same colour log ratio of g)')
            put(f'{b}.lo', pc['lo'], '+.3f', 'same, pooled lo'); put(f'{b}.hi', pc['hi'], '+.3f', 'same, pooled hi')
        for a in ('cut-rep', 'AR1-RF5', 'AR1-RF9'):
            q = arms[VIEW[a], P]['q']
            gs = [q[d][0]['mean'] for d in SH['displacements']]
            put(f'p{P}.g.{SLUG[a]}.min', min(gs), '+.2f', f'e3_short.json {VIEW[a]} P {P}: window log ratio of g(d) over d10..d22, min')
            put(f'p{P}.g.{SLUG[a]}.max', max(gs), '+.2f', 'same, max')
            assert all(q[d][0]['label'] == 'deficit' for d in SH['displacements'])
        q = arms['intact', P]['q']
        put(f'p{P}.g.int.absmax', max(abs(q[d][0]['mean']) for d in SH['displacements']), '.3f', f'intact P {P}: max |window log ratio of g(d)|')
    # text: the sign of the cut-rep (and AR1-RF9) parity contrast changes with the period (negative at 200 and 400, positive at 1600)
    for f in ('cutrep', 'aronerfnine'):
        pcs = [arms[f, P]['parity_contrast'][0] for P in PS]
        assert pcs[0]['hi'] < 0 and pcs[1]['hi'] < 0 and pcs[2]['lo'] > 0, f
    ga = [arms[f, P]['q'][d][0]['mean'] for f in ('aronerffive', 'aronerfnine') for P in PS for d in SH['displacements']]
    put('g.ar1.min', min(ga), '+.2f', 'e3_short.json AR1-RF5 and AR1-RF9: window log ratio of g(d), min over arm, P and d')
    put('g.ar1.max', max(ga), '+.2f', 'same, max')
    gr = [arms[VIEW['cut-rep'], P]['q'][d][0]['mean'] for P in PS for d in SH['displacements']]
    put('g.rep.min', min(gr), '+.2f', 'e3_short.json cut-rep: window log ratio of g(d), min over P and d'); put('g.rep.max', max(gr), '+.2f', 'same, max')
    assert all(abs(arms['intact', P]['parity_contrast'][0]['mean']) < 0.005 for P in PS)
    return V
