"""G1 backbone_j2_potts (the two learned backbones of N3, MPNN and dilated ResNet, on the J2 = 0.5 contracts 0-2 and on
the Potts contract, against the emulator and the baselines of the same task): numbers for docs/120.

Reads only frozen outputs (nothing is written):
  studies/backbone_j2_potts/OUT_j2_s{0,1,2}/i9/score_i9.json        frozen mlb score (j2_mlb.py; PLAN.md r5)
  studies/backbone_j2_potts/OUT_potts/score.json                    frozen pbb score
  .../phase_metrics_v2.json next to each score                          gated phase post-processing (phase_metrics_gated.py)
  .../LOCK.json, cfg_effective.json                                     for the binding checks only
Binding: score.our_lock.lock_sha256 == sha256(LOCK.json); phase_metrics_v2 provenance and result name the current score
file and LOCK by sha256; external lock and truth manifest verified; frozen point reproduction passed.

Quantities (PLAN.md section 5; two DIFFERENT log errors, never merged):
  r                 = A_unit / A_ref - 1, window-mean <m^2> loop area (cycles 8-23 for hyst P = 200, 5-15 for hystslow P = 400)
  E_m2_phase        = mean over phases of |log c_unit(phi) - log c_ref(phi)| on the cycle window (the N8 / N9 E^log definition)
  E_m2_full_record  = the score's E_m2: mean over ALL record times of |log m2_unit(t) - log m2_ref(t)| (incl. the transient)
  D_emu             = |r_unit| - |r_emulator of the same model seed| on shared reference resamples (hyst only; positive
                      favours the emulator, the manuscript's sign for a paired contrast)
Classes (two-sided, phase_metrics.py): steady_state = the reference passed the phase-curve test on the window AND the unit
did; otherwise finite_window. Asserted here to equal score.cycles.truth_test.passed and methods.<u>.stationary_test.passed.
Note: SUMMARY.md / SUMMARY.json (summarize.py) read <base>/phase_metrics.json, which the gated path does not write (it
writes phase_metrics_v2.json). Their 'class' and E_m2_phase fields are therefore empty and 'n_steady_state' is 0; their
'stationary' counts are the unit-side test only. This source takes the class from phase_metrics_v2.json.
Keys: g1.<task>.<fam>.s<j>.<p>.{r, r.lo, r.hi, E, E.lo, E.hi, Efull}, g1.<task>.<fam>.s<j>.d{,.lo,.hi}; task j0, j1, j2,
potts; fam dilres, mpnn, emu; p = h (hyst) or hs (hystslow, J2 only); counts and ranges below.
"""
import hashlib
import json

import numpy as np
from pathlib import Path

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
G = 'studies/backbone_j2_potts'
TASKS = {'j0': f'{G}/OUT_j2_s0', 'j1': f'{G}/OUT_j2_s1', 'j2': f'{G}/OUT_j2_s2', 'potts': f'{G}/OUT_potts',
         'potts1': 'studies/potts_c12/OUT_p1_bb', 'potts2': 'studies/potts_c12/OUT_p2_bb'}   # Potts datasets 1-3 (docs/120, 144)
POTTS = ('potts', 'potts1', 'potts2')
UPRE = {'potts': 'p', 'potts1': 'pc1', 'potts2': 'pc2'}   # unit-name prefix of the Potts backbone runs
FAMS = ('dilres', 'mpnn')
SCORE_SHA = {'j0': 'c4324c09790714bf4cda34d77dc06917555601aceeb00bd8bb7f017efff76304', 'j1': '0e0739e95355388ece4008f01a8d68f0ca7329e7f966603e5bcf8d4962020161', 'j2': '7e7aafd7d09eba35f361829243234964de8c36c3cd1a593671aaa8bab3f20b64', 'potts': '1cee13493a415cef8f9fd6cedf88129e0bd2454a11029f2b6cfd9ef01532b39f',
             'potts1': '8ce5c06ec8478de76e33bb0a910ab94bc9c3464aff8372bba383fc52bfd62f2a', 'potts2': 'c067f86c5ef12986f0d42dd4b2dd890deda4bf55eb2763207bad604cd1073029'}   # pinned 2026-12-09 (potts1, potts2: 2026-12-16)
SEEDS = (1, 2, 3)
PK = {'h': 'hyst_L128', 'hs': 'hystslow_L128'}


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def load(task):
    out = TASKS[task]
    base = f'{out}/i9' if task not in POTTS else out
    sp = f'{base}/score_i9.json' if task not in POTTS else f'{base}/score.json'
    sc = json.loads((ROOT / sp).read_text())
    ph = json.loads((ROOT / f'{base}/phase_metrics_v2.json').read_text())
    cfg = json.loads((ROOT / f'{out}/cfg_effective.json').read_text())
    # integrity and binding
    assert sc['our_lock']['ok'] and sc['our_lock']['lock_sha256'] == sha(f'{base}/LOCK.json'), sp
    assert sc['external_lock']['ok'] and sc['external_truth_manifest']['ok'] and sc['frozen_point_reproduction']['passed'], sp
    pv = ph['provenance']
    assert ph['schema'] == 'g1_phase_metrics_v2_gated' and pv['score_sha256'] == sha(sp) == ph['result']['score_sha256'], f'{base}: phase_metrics_v2 stale'
    assert pv['our_lock_sha256'] == sc['our_lock']['lock_sha256'] and pv['external_lock_ok'] and pv['truth_manifest_ok'] and not pv['allow_external_integrity_failure']
    assert not (ROOT / f'{base}/phase_metrics.json').exists()   # the file summarize.py looks for (see docstring)
    # the analysis code recorded in the provenance is the current code and the current ANALYSIS_MANIFEST.json
    am = json.loads((ROOT / f'{G}/ANALYSIS_MANIFEST.json').read_text())
    assert pv['analysis_manifest_sha256'] == sha(f'{G}/ANALYSIS_MANIFEST.json') and pv['analysis_files'] == am['files']
    assert all(sha(f) == h for f, h in pv['analysis_files'].items())
    assert pv['phase_metrics_sha256'] == sha(f'{G}/phase_metrics.py') and pv['gate_sha256'] == sha(f'{G}/phase_metrics_gated.py')
    if task in POTTS:
        assert sc['notes'] == [] and sc['training_failed'] == []
        emu = {j: cfg['reference']['emu_of_seed'][str(j)] for j in SEEDS}
        units = {(f, j): f'{UPRE[task]}{f}_s{j}' for f in FAMS for j in SEEDS}
        assert sorted(sc['protocols']) == ['hyst_L128']
    else:
        # the only note is the frozen mlb label for a protocol subset: here the planned scope A (hyst, hystslow), no eval override
        assert sc['notes'] == ['SMOKE: protocol subset / eval override'] and cfg['i9_protocols'] == ['hyst', 'hystslow'] and 'i9_eval_override' not in cfg
        k = task[1]
        assert not list((ROOT / out / f's{k}' / 'pred').glob('*_TRAINING_FAILED.json')) and not (ROOT / out / 'subsets').exists()
        emu = {1: 'emu', 2: 'emu_s2', 3: 'emu_s3'}
        units = {(f, j): f'j{k}{f}_s{j}' for f in FAMS for j in SEEDS}
        assert sorted(sc['protocols']) == ['hyst_L128', 'hystslow_L128']
    return sp, sc, ph['result'], units, emu


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'g1.{k}' not in V, k
        V[f'g1.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    U = {}      # (task, fam, seed, p) -> record; fam includes 'emu'
    REF = {}    # (task, p) -> reference passed
    BASE = {}   # (task, p, method) -> record (fss_t, relax)
    FLOOR = {}
    srcs = {}
    for task in TASKS:
        sp, sc, ph, units, emu = load(task)
        srcs[task] = sp
        for p, key in PK.items():
            if key not in sc['protocols']:
                continue
            cyc = sc['protocols'][key]['cycles']; summ = sc['protocols'][key]['summary']; pe = ph['protocols'][key]
            W = pe['window_cycles']
            assert W == cyc['truth_test']['window'] and W == list(range(8, 24) if p == 'h' else range(5, 16))
            REF[task, p] = cyc['truth_test']['passed']
            FLOOR[task, p] = pe['methods'][units['mpnn', 1]]['noise_floor']
            for n, m in pe['methods'].items():   # class = two-sided stationarity (asserted for every method of the file)
                st = cyc['methods'][n]['stationary_test']['passed']
                assert (m['class'] == 'steady_state') == (REF[task, p] and st), (task, key, n)
                assert abs(m['E_m2_full_record'] - summ[n]['E_m2']['point']) < 1e-5   # recomputation = score
            allu = dict(units); allu.update({('emu', j): emu[j] for j in SEEDS})
            for (f, j), u in allu.items():
                c, m = cyc['methods'][u], pe['methods'][u]
                rec = dict(u=u, r=c['rel_A_m'], ci=c['rel_A_m_ci95'], E=m['E_m2_phase'], Eci=m['E_m2_phase_ci95'],
                           Efull=summ[u]['E_m2']['point'], Efse=summ[u]['E_m2']['se'], cls=m['class'], st=c['stationary_test']['passed'])
                if p == 'h' and f != 'emu':
                    q = sc['primaries'][f'{u}_vs_{emu[j]}']['primary']
                    assert q['spec']['pair'] == [u, emu[j]] and q['spec']['protocol'] == 'hyst'
                    rec.update(d=q['point'], dci=q['ci95'])
                    assert abs(q['point'] - (abs(c['rel_A_m']) - abs(cyc['methods'][emu[j]]['rel_A_m']))) < 1e-9
                    dist = sc['primaries'][f'{u.rsplit("_s", 1)[0]}_vs_fss_t']['distribution']
                    x = [y for y in dist['units'] if y['method'] == u]
                    assert len(x) == 1 and dist['n_available'] == dist['n_units'] == 3
                    rec.update(dfss=x[0]['delta'], dfssci=x[0]['ci95'])   # |r_unit| - |r_fss_t|, shared reference resamples
                U[task, f, j, p] = rec
            for b in ('fss_t', 'relax'):
                BASE[task, p, b] = dict(r=cyc['methods'][b]['rel_A_m'], E=pe['methods'][b]['E_m2_phase'], cls=pe['methods'][b]['class'])

    src = f'{G}/OUT_*/(i9/)score*.json + phase_metrics_v2.json'
    # ---- design and eligibility
    bk = [k for k in U if k[1] != 'emu']
    put('nunits', len({k[:3] for k in bk}), 'd', f'{src}: backbone units (4 tasks x 2 backbones x 3 seeds)')
    for p in PK:
        R = [k for k in REF if k[1] == p]
        put(f'{p}.nref', len(R), 'd', f'{src}: references of protocol {PK[p]}'); put(f'{p}.nref.steady', sum(REF[k] for k in R), 'd', 'same: periodic-stationary on the window')
        for f in FAMS + ('emu',):
            ks = [k for k in U if k[1] == f and k[3] == p]
            put(f'{p}.{f}.n', len(ks), 'd', f'{src}: {f} units on {PK[p]}')
            put(f'{p}.{f}.nsteady', sum(U[k]['cls'] == 'steady_state' for k in ks), 'd', 'same: steady-state (reference and unit periodic-stationary)')
            put(f'{p}.{f}.nfinite', sum(U[k]['cls'] != 'steady_state' for k in ks), 'd', 'same: finite-window')
            assert sum(U[k]['st'] for k in ks) == sum(U[k]['cls'] == 'steady_state' for k in ks)   # every reference passed: one-sided = two-sided
    assert all(REF.values()) and all(u['cls'] == 'steady_state' for u in U.values())   # text: every unit (backbones and emulators) is steady-state
    assert V['g1.nunits']['v'] == 36 and V['g1.h.dilres.n']['v'] == 18 and V['g1.hs.dilres.n']['v'] == 9

    # ---- per unit
    tag = {'j0': 'J2 contract 0', 'j1': 'J2 contract 1', 'j2': 'J2 contract 2', 'potts': 'Potts contract 0', 'potts1': 'Potts contract 1', 'potts2': 'Potts contract 2'}
    for (task, f, j, p), u in U.items():
        b = f'{task}.{f}.s{j}.{p}'
        s = f'{srcs[task]} ({tag[task]}) {PK[p]} {u["u"]}'
        put(f'{b}.r', u['r'], '+.3f', f'{s}: cycles.methods.rel_A_m'); put(f'{b}.r.lo', u['ci'][0], '+.3f', 'same, ci95[0]'); put(f'{b}.r.hi', u['ci'][1], '+.3f', 'same, ci95[1]')
        put(f'{b}.E', u['E'], '.3f', f'{s}: phase_metrics_v2 E_m2_phase'); put(f'{b}.E.lo', u['Eci'][0], '.3f', 'same, ci95[0]'); put(f'{b}.E.hi', u['Eci'][1], '.3f', 'same, ci95[1]')
        put(f'{b}.Efull', u['Efull'], '.3f', f'{s}: summary.E_m2.point (E_m2_full_record, all record times)')
        put(f'{b}.Efull.se', u['Efse'], '.3f', f'{s}: summary.E_m2.se (bootstrap SE)')
        if 'd' in u:
            bd = f'{task}.{f}.s{j}'
            put(f'{bd}.d', u['d'], '+.3f', f'{s}: primaries.{u["u"]}_vs_emu*.primary.point (D_emu = |r_unit| - |r_emu|)')
            put(f'{bd}.d.lo', u['dci'][0], '+.3f', 'same, ci95[0]'); put(f'{bd}.d.hi', u['dci'][1], '+.3f', 'same, ci95[1]')
            put(f'{bd}.dfss', u['dfss'], '+.2f', f'{s}: primaries.<family>_vs_fss_t.distribution.units delta (D_fss = |r_unit| - |r_fss_t|)')
            put(f'{bd}.dfss.lo', u['dfssci'][0], '+.2f', 'same, ci95[0]'); put(f'{bd}.dfss.hi', u['dfssci'][1], '+.2f', 'same, ci95[1]')
    for (task, p, b), x in BASE.items():
        assert x['cls'] == 'steady_state'
        put(f'{task}.{b}.{p}.r', x['r'], '+.2f', f'{srcs[task]} {PK[p]} cycles.methods.{b}.rel_A_m')
        put(f'{task}.{b}.{p}.E', x['E'], '.2f', f'{srcs[task]} phase_metrics_v2 {PK[p]} {b} E_m2_phase')
    for (task, p), fl in FLOOR.items():
        put(f'{task}.floor.{p}', fl, '.3f', f'{srcs[task]} phase_metrics_v2 {PK[p]} noise_floor of E_m2_phase (backbone chain count)')

    # ---- per task and family: signed r range over the three model seeds (main-text tab:replication, structure review
    # 2026-12-09); score files pinned by sha256
    for task in TASKS:
        assert sha(srcs[task]) == SCORE_SHA[task], f'{srcs[task]} changed'
        for f in FAMS + ('emu',):
            rr = [U[k]['r'] for k in U if k[0] == task and k[1] == f and k[3] == 'h']
            assert len(rr) == 3
            put(f'{task}.{f}.h.r.min', min(rr), '+.3f', f'{srcs[task]} hyst_L128: r over the three model seeds, min')
            put(f'{task}.{f}.h.r.max', max(rr), '+.3f', 'same, max')
    # ---- summaries (steady-state units; all units are steady-state, asserted above)
    def rng(name, vals, fmt, s):
        put(f'{name}.min', min(vals), fmt, f'{s}, min'); put(f'{name}.max', max(vals), fmt, 'same, max')

    for p in PK:
        for f in FAMS + ('emu',):
            ks = [k for k in U if k[1] == f and k[3] == p]
            rng(f'{p}.{f}.absr', [abs(U[k]['r']) for k in ks], '.3f', f'{src}: |r| of the {f} units on {PK[p]}')
            rng(f'{p}.{f}.E', [U[k]['E'] for k in ks], '.3f', f'{src}: E_m2_phase of the {f} units on {PK[p]}')
            rng(f'{p}.{f}.Efull', [U[k]['Efull'] for k in ks], '.3f', f'{src}: E_m2_full_record of the {f} units on {PK[p]}')
        # dilated ResNet: |r| <= ~0.2, a loop area many times the reference (r > 5), or in between (one Potts unit, r = +2.7)
        ks = [k for k in U if k[1] == 'dilres' and k[3] == p]
        small = [k for k in ks if abs(U[k]['r']) < 1]; big = [k for k in ks if U[k]['r'] > 5]
        mid = [k for k in ks if k not in small and k not in big]
        assert all(abs(U[k]['r']) < 0.2 for k in small) and all(1 < U[k]['r'] < 5 for k in mid)
        assert [k[:3] for k in mid] == ([('potts1', 'dilres', 2)] if p == 'h' else [])
        put(f'{p}.dilres.nsmall', len(small), 'd', f'{src}: dilated ResNet units on {PK[p]} with |r| < 1')
        put(f'{p}.dilres.nbig', len(big), 'd', 'same: r > 5 (loop area more than six times the reference)')
        put(f'{p}.dilres.nmid', len(mid), 'w', 'same: 1 <= |r| <= 5')
        if mid:
            put(f'{p}.dilres.mid.r', U[mid[0]]['r'], '+.1f', 'same: r of that unit')
            put(f'{p}.dilres.mid.ratio', 1 + U[mid[0]]['r'], '.1f', 'same: loop area / reference (1 + r)')
        rng(f'{p}.dilres.small.absr', [abs(U[k]['r']) for k in small], '.3f', 'same: |r| of the |r| < 1 units')
        rng(f'{p}.dilres.small.E', [U[k]['E'] for k in small], '.3f', 'same: E_m2_phase of the |r| < 1 units')
        rng(f'{p}.dilres.big.r', [U[k]['r'] for k in big], '.1f', 'same: r of the r > 5 units')
        rng(f'{p}.dilres.big.E', [U[k]['E'] for k in big], '.2f', 'same: E_m2_phase of the r > 5 units')
        rng(f'{p}.dilres.big.ratio', [1 + U[k]['r'] for k in big], '.0f', 'same: loop area / reference (1 + r) of the r > 5 units')
        for t in TASKS:
            if (t, p) in REF:
                put(f'{p}.{t}.dilres.nbig', sum(1 for k in big if k[0] == t), 'd', f'{src}: dilated ResNet seeds with r > 5, {t}, {PK[p]}')
        if p == 'h':
            # the dilated ResNet seeds that transfer and those that do not are the same seeds on both protocols (J2)
            pass
    hb = {k[:3] for k in U if k[1] == 'dilres' and k[3] == 'h' and U[k]['r'] > 5}
    hsb = {k[:3] for k in U if k[1] == 'dilres' and k[3] == 'hs' and U[k]['r'] > 5}
    assert hsb == {k for k in hb if k[0] not in POTTS}   # text: same J2 seeds fail on both periods
    # MPNN: |r| < 0.14 everywhere (largest: Potts dataset 3, model seed 1, 0.134)
    assert max(abs(U[k]['r']) for k in U if k[1] == 'mpnn') < 0.14

    # ---- paired contrast with the emulator (hyst)
    for f in FAMS:
        for grp, tasks in (('all', TASKS), ('j2', ('j0', 'j1', 'j2')), ('potts', POTTS)):
            ks = [k for k in U if k[1] == f and k[3] == 'h' and k[0] in tasks]
            d = [U[k] for k in ks]
            b = f'h.{f}.{grp}.d'
            put(f'{b}.n', len(d), 'd', f'{src}: D_emu contrasts, {f}, {grp}')
            put(f'{b}.neg', sum(x['d'] < 0 for x in d), 'd', 'same: D_emu < 0 (backbone closer to the reference)')
            put(f'{b}.pos', sum(x['d'] > 0 for x in d), 'd', 'same: D_emu > 0 (emulator closer)')
            put(f'{b}.neg.res', sum(x['dci'][1] < 0 for x in d), 'd', 'same: interval below 0')
            put(f'{b}.pos.res', sum(x['dci'][0] > 0 for x in d), 'd', 'same: interval above 0')
            put(f'{b}.unres', sum(x['dci'][0] <= 0 <= x['dci'][1] for x in d), 'd', 'same: interval contains 0')
        ks = [k for k in U if k[1] == f and k[3] == 'h']
        rng(f'h.{f}.d', [U[k]['d'] for k in ks], '+.3f', f'{src}: D_emu, {f}, hyst')
    # MPNN contrasts are small: |D_emu| < 0.1 for every MPNN unit (text)
    mk = [k for k in U if k[1] == 'mpnn' and k[3] == 'h']
    assert max(abs(U[k]['d']) for k in mk) < 0.1

    # ---- against time-resolved FSS of the same task
    # hyst: paired statistic D_fss = |r_unit| - |r_fss_t| from the score (shared reference resamples, 95 % interval);
    # hystslow: point comparison only (the scorer computes paired statistics on the primary protocol only)
    for f in FAMS:
        ks = [k for k in U if k[1] == f and k[3] == 'h']
        put(f'h.{f}.fss.closer', sum(U[k]['dfssci'][1] < 0 for k in ks), 'd', f'{src}: hyst, D_fss interval below 0 (unit closer than fss_t)')
        put(f'h.{f}.fss.farther', sum(U[k]['dfssci'][0] > 0 for k in ks), 'd', 'same: interval above 0 (fss_t closer)')
        put(f'h.{f}.fss.unres', sum(U[k]['dfssci'][0] <= 0 <= U[k]['dfssci'][1] for k in ks), 'd', 'same: interval contains 0')
        put(f'h.{f}.fss.closer.pt', sum(abs(U[k]['r']) < abs(BASE[k[0], 'h', 'fss_t']['r']) for k in ks), 'd', f'{src}: hyst, |r| < |r_fss_t| (point estimates, PLAN 8 (d))')
        ks = [k for k in U if k[1] == f and k[3] == 'hs']
        put(f'hs.{f}.fss.closer.pt', sum(abs(U[k]['r']) < abs(BASE[k[0], 'hs', 'fss_t']['r']) for k in ks), 'd', f'{src}: hystslow, |r| < |r_fss_t| (point estimates)')
    for p in PK:
        rng(f'{p}.fss.r', [BASE[k]['r'] for k in BASE if k[1] == p and k[2] == 'fss_t'], '.1f', f'{src}: r of fss_t, {PK[p]}')
        rng(f'{p}.fss.E', [BASE[k]['E'] for k in BASE if k[1] == p and k[2] == 'fss_t'], '.2f', f'{src}: E_m2_phase of fss_t, {PK[p]}')
        rng(f'{p}.floor', [v for k, v in FLOOR.items() if k[1] == p], '.3f', f'{src}: noise floor of E_m2_phase, {PK[p]}')
    rng('h.relax.r', [BASE[k]['r'] for k in BASE if k[1] == 'h' and k[2] == 'relax'], '.1f', f'{src}: r of the relaxation model, hyst')
    # ---- J2: spread between contracts and between seeds (PLAN 8), |r| and D_emu
    for f in FAMS + ('emu',):
        for p in PK:
            per = {t: [abs(U[t, f, j, p]['r']) for j in SEEDS] for t in ('j0', 'j1', 'j2')}
            within = [max(v) - min(v) for v in per.values()]; means = [float(np.mean(v)) for v in per.values()]
            put(f'{p}.{f}.j2.seedspread.min', min(within), '.3f', f'{src}: J2, per contract max - min of |r| over the 3 seeds, {PK[p]}; min over contracts')
            put(f'{p}.{f}.j2.seedspread.max', max(within), '.3f', 'same, max over contracts')
            put(f'{p}.{f}.j2.cspread', max(means) - min(means), '.3f', f'{src}: J2, max - min over contracts of the seed-mean |r|, {PK[p]}')
    assert all(V[f'g1.{p}.{f}.j2.seedspread.max']['v'] > V[f'g1.{p}.{f}.j2.cspread']['v'] for p in PK for f in FAMS + ('emu',))
    # Potts (three datasets, nine units): by point estimate the MPNN is farther than the emulator in six units; five of
    # them have intervals above zero (dataset 3, model seed 2: interval includes zero); of the three closer units one has
    # its interval below zero (docs/144 section 4). The former assert 'every positive Potts contrast has its
    # interval above zero' (one dataset) no longer holds and is replaced by these counts.
    assert (V['g1.h.mpnn.potts.d.pos']['v'], V['g1.h.mpnn.potts.d.pos.res']['v'], V['g1.h.mpnn.potts.d.neg.res']['v'], V['g1.h.mpnn.potts.d.unres']['v']) == (6, 5, 1, 3)
    # text: every MPNN unit is closer than fss_t (resolved on hyst); every dilated ResNet unit with |r| < 1 is too
    assert V['g1.h.mpnn.fss.closer']['v'] == 18 and V['g1.hs.mpnn.fss.closer.pt']['v'] == 9
    sm = [k for k in U if k[1] == 'dilres' and k[3] == 'h' and abs(U[k]['r']) < 1]
    assert all(U[k]['dfssci'][1] < 0 for k in sm)
    return V
