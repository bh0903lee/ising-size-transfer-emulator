"""Likelihood-fitted Ginzburg--Landau model (stochastic continuous-field model A with local terms up to eighth order and
temperature-dependent coefficients, fitted to the one-step transition likelihood of the small-system data of NN data set 0
and calibrated by simulation; five variants, the one with the smallest rollout-validation score is used) and its periodic
drive at L = 128 (periods 200, 400, 1600) against a reference generated after the predictions were hashed, beside the three
AR4-RF5 emulator model seeds on the same reference: numbers for docs/143 (internal study N17 sgle_baseline;
independent verification studies/sgle_baseline/review/VERIFY_20261212.md).

Reads only frozen outputs (nothing is written), all pinned by sha256 (values of docs/143):
  studies/sgle_baseline/MAIN_OUT/score.json        large-system scoring ('primary' = the fresh reference only;
                                                       the re-evaluation on pre-existing references is not used)
  studies/sgle_baseline/MAIN_OUT/LOCK.json         prediction and code hashes, written before the reference existed
  studies/sgle_baseline/MAIN_OUT/selection.json    rollout-validation scores of the five variants, choice, convergence
  studies/sgle_baseline/MAIN_OUT/gate_A1..A5.json, gate_emu_s1.json   small-system check of every variant and of the
                                                       emulator checkpoint of model seed 1 (same definitions)
  studies/sgle_baseline/MAIN_OUT/fit_A3.json       fitted coefficients and convergence of the chosen variant
Internal names -> manuscript: A1-A5 = the five variants (phi^4, phi^6, phi^8 with nearest-neighbour gradient term; phi^8 with
an added diagonal gradient term; phi^8 with a quadratic temperature term in a2); A3 = the variant used; emu_s1-3 = emulator
(AR4-RF5, data set 0) model seeds 1-3, the same prediction files as n12 (driven_short_long/OUT_c0) and the period scan
(driven_xi/OUT, P = 1600), scored here against the fresh reference.
Metrics: r = A/A_ref - 1; E = phase-curve error (dxi E_m2); m2r = window-mean m^2 ratio. Paired contrasts: model minus emulator
(positive favours the emulator; TERMS rule 4), chain-bootstrap 95 % intervals for fixed fits. tau_int: coarse steps x 2 = sweeps.
Windows: P = 200 cycles 24-47 of 48, P = 400 16-31 of 32, P = 1600 4-9 of 10 (asserted).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
K = 'studies/sgle_baseline/MAIN_OUT'
CANDS = ('A1', 'A2', 'A3', 'A4', 'A5')
PIN = {f'{K}/score.json': '46c83139b0ddf2220936a0f67ab4c0a8bfb1fe7bf8480daf097370cb4a18c6f7',
       f'{K}/LOCK.json': 'b44bff0ac90eace2fd2c293f63cbf1c054ceefa05cd589d6febe3da08490a4e5',
       f'{K}/selection.json': '302ba5850f8e80f2ed921d35a856b934d8dee7e873815ecf73f76bfd66e2c6fc',
       f'{K}/gate_A1.json': '2e67850504d9dde0483ef6d51ad38ad235eb3632fb12c76403964233da9aaae7',
       f'{K}/gate_A2.json': 'bd37bb6947c5bbffa2a0d1cec061fd72c41c96441acd92b7e9810968aa2bfe2d',
       f'{K}/gate_A3.json': '9e28b4ea6c84deeb98db1f639de79a16282e38b732bd0cae3f3c57b32f2d1f29',
       f'{K}/gate_A4.json': 'c2eab3e0b6157308129337f39a40032563c5f3c23a5138192d7ff14d436354de',
       f'{K}/gate_A5.json': '03f0748251506a56f076a77e5d6131cd1c8651adcb977d8293badf7c5e5bc8a7',
       f'{K}/gate_emu_s1.json': '1a4972357225a621f2a3597f1e8c79a94a44e4ed2eb5c3df89c0ff7c6e52a8d6',
       f'{K}/fit_A3.json': '504e394ecc21494da1bee3bfd879d5360ac63ab376a1ac8512154323ec28813e',
       f'{K}/fit_A1.json': '8e25d7786a9e731926a2eeb5547bfcb4450343068023212f8d4d1825f91ab67f',
       f'{K}/fit_A2.json': 'ca1475f3143ae5d747292fe97750ccd60cfdc754b64d838fee71f3800c9ae60b',
       f'{K}/fit_A4.json': 'fa25be32ad653ccf0d00be2197cf0ce08e7aa1e7d250d15f95f2deb3db283241',
       f'{K}/fit_A5.json': '56164997c07d4e6ef3a68e69c9f11fe3a29fdcbeab792a0009eaa18197937f66',
       f'{K}/log.txt': 'ce25629d2797e8203a6770873f171f60472ff46260b0575afe5ccba881c64b62'}
PS = ('200', '400', '1600')
WIN = {'200': (24, 48), '400': (16, 32), '1600': (4, 10)}   # window start, number of cycles
EM = ('emu_s1', 'emu_s2', 'emu_s3')


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def js(p):
    return json.loads((ROOT / p).read_text())


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'sgl.{k}' not in V, k
        V[f'sgl.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    def rng(name, vals, fmt, s):
        put(f'{name}.min', min(vals), fmt, f'{s}, min'); put(f'{name}.max', max(vals), fmt, 'same, max')

    for p, h in PIN.items():
        assert sha(p) == h, f'{p} changed since doc 143'
    sc = js(f'{K}/score.json'); sel = js(f'{K}/selection.json'); lock = js(f'{K}/LOCK.json')
    assert sc['lock_sha256'] == PIN[f'{K}/LOCK.json'] and sc['cand'] == 'A3' and sel['chosen'] == 'A3'
    assert sc['missing_optional'] == [] and len(sc['primary']) == 1
    pr = sc['primary'][0]; assert pr['reference'] == 'fresh' and pr['kind'] == 'fresh'
    # every prediction file scored is hashed in the lock; the fresh reference files are the ones scored
    for name, f in pr['files'].items():
        if name.startswith('truth'):
            assert sha(f['path']) == f['sha256'], name
        else:
            assert lock['files'][f['path']] == f['sha256'], name
    # ---- small-system check of the five variants (validation chains of data set 0, L = 16 and 24)
    G = {c: js(f'{K}/gate_{c}.json') for c in CANDS}
    for c in CANDS:
        g = G[c]; assert g['passed'] is False and sel['candidates'][c]['passed'] is False
        assert abs(g['V_eq'] - sel['candidates'][c]['V_eq']) < 1e-15
        oks = [g['G1'][e]['ok'] for e in ('entry0_L16', 'entry1_L24')] + [g['G2'][e]['ok'] for e in ('entry0_L16', 'entry1_L24')] \
            + [g['G3'][L]['ok'] for L in ('L16', 'L24')] + [g['G4']['ok']]
        assert not any(oks), c                      # every variant exceeds every bound of the check (7 errors each)
        assert g['G1']['entry0_L16']['thr'] == 0.02 and g['G2']['entry0_L16']['thr'] == 0.05 and g['G3']['L16']['thr'] == 0.1
        conv = sel['convergence'][c]
        assert conv['likelihood']['chosen'] == 'L1_em' and conv['likelihood']['budget_limited'] is False
        assert conv['static']['budget_exhausted'] is True and conv['static']['n_evals'] >= conv['static']['maxfev'] == 300
        assert conv['hconv']['ok'] and conv['hconv']['h_scale'] == 1.0
    veq = [G[c]['V_eq'] for c in CANDS]
    assert min(veq) == G['A3']['V_eq']
    put('nvar', len(CANDS), 'w', f'{K}/selection.json: number of variants')
    put('nvar.n', len(CANDS), 'd', f'{K}/selection.json: number of variants (numeral, table S6)')
    put('npass', sum(sel['candidates'][c]['passed'] for c in CANDS), 'd', 'same: variants passing the small-system check')
    rng('veq', veq, '.2f', f'{K}/gate_A1..A5.json V_eq (rollout-validation score) over the five variants')
    put('veq.sel', G['A3']['V_eq'], '.3f', f'{K}/gate_A3.json V_eq (variant used)')
    put('veq.d', sorted(veq)[1] - sorted(veq)[0], 'x1', 'same: difference to the second-smallest score (A5)')
    ge = js(f'{K}/gate_emu_s1.json'); ve = ge['recorded_rollout_val']['score']
    put('veq.emu', ve, '.3f', f'{K}/gate_emu_s1.json recorded_rollout_val.score (emulator, model seed 1, same definition)')
    put('veq.ratio', G['A3']['V_eq'] / ve, '.0f', 'ratio of the score of the variant used to that of the emulator')
    g3 = G['A3']
    rng('sel.eu4', [g3['G1'][e]['E_U4'] for e in ('entry0_L16', 'entry1_L24')], '.3f', f'{K}/gate_A3.json G1 E_U4 at L = 16, 24')
    rng('sel.em2', [g3['G2'][e]['E_m2'] for e in ('entry0_L16', 'entry1_L24')], '.2f', 'same, G2 E_m2')
    rng('sel.eq', [g3['G3'][L]['E_q'] for L in ('L16', 'L24')], '.2f', 'same, G3 quench error E_q')
    put('sel.etau', g3['G4']['E_tau'], '.1f', 'same, G4 median |log tau ratio| over the eight near-critical cells')
    rng('emu.eu4', [ge['recorded_rollout_val']['detail'][e]['E_U4'] for e in ('entry0_L16', 'entry1_L24')], '.3f', f'{K}/gate_emu_s1.json: emulator E_U4')
    rng('emu.em2', [ge['recorded_rollout_val']['detail'][e]['E_m2'] for e in ('entry0_L16', 'entry1_L24')], '.3f', 'same, E_m2')
    put('emu.etau', ge['G4']['E_tau'], '.2f', 'same, G4 E_tau'); assert ge['G4']['ok'] and all(ge['G3'][L]['ok'] for L in ('L16', 'L24'))
    # mismatch of the variant used: autocorrelation time near Tc (coarse steps -> sweeps) and size dependence of m^2
    cells = g3['G4']['cells']; assert len(cells) == 8 and all(x['closed_model'] and x['closed_val'] for x in cells)
    rng('sel.tau', [2 * x['tau_model'] for x in cells], '.0f', f'{K}/gate_A3.json G4 cells: model tau_int(m^2) x 2 (sweeps), L = 16, 24 near Tc')
    rng('data.tau', [2 * x['tau_val'] for x in cells], '.0f', 'same: validation-chain tau_int(m^2) x 2 (sweeps)')
    taus = {c: [x['tau_model'] for x in G[c]['G4']['cells']] for c in CANDS}
    for c in CANDS:   # tau_int near Tc stays at 2-4 coarse steps except in the variants A2 (longer) and A4
        assert c in ('A2', 'A4') or max(taus[c]) < 4, c
    d16 = {round(x['T'], 4): x for x in g3['rollout_val']['detail']['entry0_L16']['per_T']}
    d24 = {round(x['T'], 4): x for x in g3['rollout_val']['detail']['entry1_L24']['per_T']}
    TS = [t for t in sorted(d16) if 2.26 <= t <= 2.341]
    assert len(TS) == 9
    rm = [d24[t]['m2_model'] / d16[t]['m2_model'] for t in TS]; rd = [d24[t]['m2_val'] / d16[t]['m2_val'] for t in TS]
    rng('sz.model', rm, '.2f', f'{K}/gate_A3.json rollout_val per_T: model m^2(L=24)/m^2(L=16), T = 2.261-2.340 (nine grid temperatures)')
    rng('sz.data', rd, '.2f', 'same: validation data m^2(L=24)/m^2(L=16)')
    assert min(rm) > .98 and max(rd) < .91
    # ---- fit conditions of the variant used
    f = js(f'{K}/fit_A3.json')
    assert f['convergence']['likelihood']['chosen'] == 'L1_em'
    lk = f['likelihood']
    assert lk['L1_em']['opt']['converged'] and not lk['L2_final']['opt']['converged']
    put('lik.gtol', lk['L2_final']['opt']['gtol'], 'x1', f'{K}/fit_A3.json likelihood: gradient tolerance')
    put('lik.l2grad', lk['L2_final']['opt']['grad_max_abs'], 'x1', 'same: largest gradient component at the end of the moment-closure likelihood')
    th = f['th']
    put('a6', th['a6'], '.2f', f'{K}/fit_A3.json th.a6'); put('a8', th['a8'], '.4f', 'same, th.a8')
    st = f['static']; assert st['names'][-1] == 'z8' and st['z'][-1] == -6.0 and abs(th['a8'] - np.exp(-6.0)) < 1e-12
    assert f['convergence']['static']['at_edge']['z8'] is True
    ncoef = sum(len(th[k]) for k in ('a2', 'la4', 'K1', 'lG')) + 2; assert all(x == 0 for x in th['K2'])
    put('ncoef', ncoef, 'd', f'{K}/fit_A3.json th: coefficients of the fitted model (cubic polynomials of v2, ln v4, kappa1, ln Gamma; v6, v8; kappa2 = 0)')
    put('a8.lnlo', -6, 'd', 'same: lower end of the search box of ln a8 (a8 at this bound)')
    put('nm.max', sel['convergence']['A3']['static']['maxfev'], 'd', f'{K}/selection.json convergence.static.maxfev')
    kin = f['kinetic']; assert not any(kin['at_edge'].values())
    put('g0', kin['g0'], '.2f', f'{K}/fit_A3.json kinetic.g0'); put('g1', kin['g1'], '.2f', 'same, kinetic.g1')
    # ---- periodic drive at L = 128 against the fresh reference
    for P in PS:
        q = pr['P'][P]; assert q['status'] == 'scored' and q['missing_emulator_files'] == []
        pc = q['protocol']; assert pc['period'] == int(P) and pc['amp'] == .25 and pc['T_mid'] == 2.27
        assert (pc['window_start'], pc['n_periods']) == WIN[P]
        assert q['truth']['stationarity']['passed']
        put(f'p{P}.ref.m2w', q['truth']['m2w']['point'], '.4f', f'{K}/score.json primary.P.{P}.truth.m2w (reference window-mean m^2)')
        put(f'p{P}.floor.E', q['noise_half_split']['E_m2'], '.3f', f'{K}/score.json primary.P.{P}.noise_half_split.E_m2 (noise floor of the phase-curve error, half-split definition as n16 / prior_work)')
        u = q['units']['sgle_A3_L128']; assert u['class'] == 'steady_state' and u['stationary_both']
        for m_, key, fmt in (('r', 'r', '+.3f' if P == '1600' else '+.2f'), ('E', 'E_m2', '.2f'), ('m2r', 'm2_ratio', '.2f')):
            x = u['raw'][key]; assert x['point'] == q['models']['sgle_A3_L128'][key]['point']
            put(f'p{P}.{m_}', x['point'], fmt, f'{K}/score.json primary.P.{P}.units.sgle_A3_L128.raw.{key}')
            put(f'p{P}.{m_}.lo', x['ci95'][0], fmt, 'same, 95 % interval, lower end'); put(f'p{P}.{m_}.hi', x['ci95'][1], fmt, 'same, upper end')
        st_e, r_e, E_e = [], [], []
        for j, e in enumerate(EM, 1):
            ue = q['units'][f'{e}_L128']
            put(f'p{P}.e{j}.r', ue['raw']['r']['point'], '+.3f', f'same: emulator model seed {j}, r')
            put(f'p{P}.e{j}.st', int(ue['class'] == 'steady_state'), 'd', 'same: 1 = steady-state comparison')
            put(f'p{P}.e{j}.E', ue['raw']['E_m2']['point'], '.3f', 'same: emulator phase-curve error')
            put(f'p{P}.e{j}.absr', abs(ue['raw']['r']['point']), '.3f', 'same: |r|')
            st_e.append(ue['class'] == 'steady_state'); r_e.append(ue['raw']['r']['point']); E_e.append(ue['raw']['E_m2']['point'])
        ss = [r for r, s in zip(r_e, st_e) if s]
        put(f'p{P}.emu.r.m', float(np.mean(ss)), '+.3f', 'same: emulator r, mean over the steady-state model seeds')
        put(f'p{P}.emu.r.sd', float(np.std(ss, ddof=1)), '.3f', 'same, SD (ddof 1)'); put(f'p{P}.emu.r.n', len(ss), 'd', 'same, n')
        rng(f'p{P}.emu.E', E_e, '.3f', 'same: emulator phase-curve error over the three model seeds')
        # paired contrasts sGL - emulator (positive favours the emulator)
        pairs = q['paired']['steady_state'] + q['paired']['finite_window']
        assert sorted(x['emulator'] for x in pairs) == list(EM)
        for mk, key in (('dE', 'dE_m2'), ('dr', 'd_abs_r')):
            pts = [x[key]['point'] for x in pairs]; cis = [x[key]['ci95'] for x in pairs]
            rng(f'p{P}.{mk}', pts, '+.2f' if P != '1600' or mk == 'dE' else '+.3f', f'same: paired contrast {key} (model - emulator)')
            put(f'p{P}.{mk}.above', sum(c[0] > 0 for c in cis), 'd', 'same: intervals above zero')
            put(f'p{P}.{mk}.below', sum(c[1] < 0 for c in cis), 'd', 'same: intervals below zero')
        put(f'p{P}.nfw', len(q['paired']['finite_window']), 'd', 'same: finite-window pairs (emulator side not periodic-stationary)')
        if P == '1600':
            m_ = [x['d_abs_r']['point'] for x in pairs]
            put('p1600.dr.m', float(np.mean(m_)), '+.3f', 'same: mean of the three |r| contrasts'); put('p1600.dr.sd', float(np.std(m_, ddof=1)), '.3f', 'same, SD')
        stra = q['models']['sgle_A3_L128']['init']['strata']
        for s_ in ('plus', 'minus', 'random'):
            put(f'p{P}.init.{s_}.m', stra[s_]['mw']['point'], 'z+.2f', f'same: window-mean m of the chains started {s_}')
    # ---- GPU job-hours (A6000): fit and check jobs (their own timers), emulator check, prediction stage and reference runs
    #      (stage times of log.txt; the prediction stage ran the three periods in one job)
    import re
    LG = (ROOT / f'{K}/log.txt').read_text().splitlines()
    def tstamp(pat):
        hit = [l for l in LG if re.search(pat, l)]; assert len(hit) == 1, pat
        h, m, s_ = map(int, hit[0][:8].split(':')); return 3600 * h + 60 * m + s_
    t_pred = (tstamp(r'^\S+ stage lock ') - tstamp(r'^\S+ stage predict ')) % 86400
    t_truth = sum(float(x) for x in re.findall(r'truth truth_P\d+_L128\.npz \((\d+) s\)', '\n'.join(LG)))
    assert 8 * 3600 < t_pred < 9 * 3600 and 600 < t_truth < 700
    t_fit = sum(js(f'{K}/fit_{c}.json')['fit_s'] for c in CANDS); t_gate = sum(G[c]['s'] for c in CANDS) + ge['s']
    put('gpuh', (t_fit + t_gate + t_pred + t_truth) / 3600, ',.0f', f'{K}: fit_A*.json fit_s + gate_*.json s + log.txt prediction stage and reference runs (h)')
    # statements of the text (asserted)
    q2 = pr['P']['200']; assert [x['emulator'] for x in q2['paired']['finite_window']] == ['emu_s3']
    for P in ('200', '400'):
        assert V[f'sgl.p{P}.dE.above']['v'] == 3 and V[f'sgl.p{P}.dr.above']['v'] == 3 and V[f'sgl.p{P}.r.lo']['v'] > 0
    assert V['sgl.p1600.dE.above']['v'] == 3 and V['sgl.p1600.dr.below']['v'] == 3          # loop area closer, phase curve farther
    assert V['sgl.p1600.r.lo']['v'] < 0 < V['sgl.p1600.r.hi']['v'] and V['sgl.p1600.m2r.lo']['v'] > 1.5
    assert V['sgl.p200.init.plus.m']['v'] > .4 and V['sgl.p200.init.minus.m']['v'] < -.4
    assert V['sgl.npass']['v'] == 0
    dEs = [V[f'sgl.p{P}.dE.{e}']['v'] for P in PS for e in ('min', 'max')]; drs = [V[f'sgl.p{P}.dr.{e}']['v'] for P in ('200', '400') for e in ('min', 'max')]
    assert min(dEs) == V['sgl.p1600.dE.min']['v'] and max(dEs) == V['sgl.p200.dE.max']['v']     # ranges quoted over the nine / six contrasts
    assert min(drs) == V['sgl.p400.dr.min']['v'] and max(drs) == V['sgl.p200.dr.max']['v']
    return V
