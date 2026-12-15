"""Emulator structure AR4-RF9 (two widths) and an MPNN with two processor steps on the J2 = 0.5 data sets 0-2 under the
period-200 drive at L = 128 (cycles 8-23), paired with the AR4-RF5 emulator and the radius-7 MPNN of the same data set and
model seed: numbers for docs/142 (internal study rf_match_j2; independent verification
studies/rf_match_j2/review/VERIFY_20261212.md).

Reads only frozen outputs (nothing is written):
  studies/rf_match_j2/SUMMARY.json            per-unit rows and block statistics (rf_summary.py)
  studies/rf_match_j2/OUT_<task>/i9/rf_post.json   per task (3 arms x 3 data sets): r, phase-curve error, contrasts
  studies/rf_match_j2/FREEZE_MANIFEST.json    code gate named by every rf_post.json
  studies/rf_match_j2/OUT_<task>/s<k>/pred/net_<alias>_s<j>.manifest.json   parameter counts and structure
Every input is pinned by sha256 (values of docs/142). The SUMMARY rows are re-derived from the rf_post files
(asserted), the block statistics are recomputed from the rows (asserted), and the AR4-RF5 and radius-7 MPNN values of the
rows are asserted against the bb.* keys of bb_compare.py (same score files, same windows).
Internal names -> manuscript: arm a = AR4-RF9 (width 64), arm ap = AR4-RF9 with width 40 (parameter count close to AR4-RF5
and to the radius-7 MPNN), arm b = MPNN with two processor steps (coarse-lattice receptive radius 2); emu = AR4-RF5;
mp7 = MPNN with seven processor steps (radius 7), the MPNN of the manuscript.
Contrast sign (as in rf_post): D = |r_new| - |r_ref| (or E_new - E_ref, NLL_new - NLL_ref); negative: the new model is closer
to the reference (has the lower NLL). Intervals: chain bootstrap 95 % intervals for fixed checkpoints.
Mean +- SD over the units with a value (ddof = 1). NLL differences in 1e-4 nats per coarse site.
Only the period-200 blocks belong to the study design; the p400 blocks of SUMMARY.json are not read.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from _root import ROOT  # data root: ISEMU_DATA_ROOT, default <repo>/results
K = 'studies/rf_match_j2'
ARMS = ('a', 'ap', 'b')
ALIAS = {'a': 'rf9', 'ap': 'rf9p', 'b': 'mp2'}
PIN = {f'{K}/SUMMARY.json': '1aabb380ee1dd7fca6e5d41f08baf536b64a98903499f9d3da829ae0c932ccda',
       f'{K}/FREEZE_MANIFEST.json': 'ddc64f916715143480081d83acc27c98af25019863a32d7e189f6affe0a0dcd5',
       f'{K}/OUT_a0/i9/rf_post.json': 'a6cea4170659cf90bda2dc9d0f347e8f915c92df99a2a586d4505fe8cc7a3666',
       f'{K}/OUT_a1/i9/rf_post.json': '907e201bfefac97c00b435db55d671ea571c8ef3a62c7b76bb078a36545ff378',
       f'{K}/OUT_a2/i9/rf_post.json': '6cccfdc83db00dfd57873bccb4abd989aef99a24c26b50c879692b35b7fad82b',
       f'{K}/OUT_ap0/i9/rf_post.json': '8125a87c8cd2092a8db0ecd70084e772adcf7d1d201c43c447063ac64b835f99',
       f'{K}/OUT_ap1/i9/rf_post.json': '29aebd5f449d697e19085b0975b90b2d4a98abb7e8da0a107d2ab65ba9bbf115',
       f'{K}/OUT_ap2/i9/rf_post.json': '188acb902223ca781dba29e8056486a3e3d35d22401eea8b2710db5eed58ca0a',
       f'{K}/OUT_b0/i9/rf_post.json': 'b960a9014d2fef6af76b7d028475782469e59ea84d629a4f1f18c25d561fd40c',
       f'{K}/OUT_b1/i9/rf_post.json': '269451da247b1478a7f78b24e3fc6709b8f88dce62825281de243abbf12896a6',
       f'{K}/OUT_b2/i9/rf_post.json': '6c32960e8b4e8539a196facf1da4cc14b25d4e03d5939dda4c58659dc2d45617'}
CONTRASTS = ('D_r_emu', 'D_r_mp7', 'D_Eph_emu', 'D_Eph_mp7')


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def js(p):
    return json.loads((ROOT / p).read_text())


def values():
    V = {}

    def put(k, v, fmt, src):
        assert f'rfm.{k}' not in V, k
        V[f'rfm.{k}'] = dict(v=v if isinstance(v, int) and not isinstance(v, bool) else float(v), fmt=fmt, src=src)

    for p, h in PIN.items():
        assert sha(p) == h, f'{p} changed since doc 142'
    S = js(f'{K}/SUMMARY.json')
    assert S['complete'] is True and S['missing'] == [] and S['allow_unfrozen'] is False
    rows = {(r['arm'], r['data_set'], r['seed']): r for r in S['rows'] if r['stage'] == 'p200'}
    assert sorted(rows) == sorted((a, k, j) for a in ARMS for k in range(3) for j in (1, 2, 3))
    assert all(r['status'] == 'ok' and r['protocol'] == 'hyst_L128' and r['window_r'] == list(range(8, 24))
               and r['window_phase'] == list(range(8, 24)) and r['reference_stationary'] for r in rows.values())
    src = f'{K}/SUMMARY.json rows (stage p200) = OUT_<arm><k>/i9/rf_post.json'
    # ---- rf_post <-> SUMMARY rows; code gate
    for a in ARMS:
        for k in range(3):
            rp = js(f'{K}/OUT_{a}{k}/i9/rf_post.json')
            assert rp['code_gate']['freeze_manifest_sha256'] == PIN[f'{K}/FREEZE_MANIFEST.json']
            assert rp['score_frozen_point_gate']['passed'] and rp['task']['arm'] == a and rp['task']['contract'] == k
            pr = rp['protocols']['hyst_L128']
            assert pr['reference_stationary'] and pr['reference_verdict_agreement']
            for j in (1, 2, 3):
                row = rows[a, k, j]; u = row['unit']
                assert u == f'r{k}{ALIAS[a]}_s{j}'
                assert pr['r'][u] == row['r_new'] and pr['stationary'][u] == row['stationary_new']
                assert pr['E_m2_phase'][u]['point'] == row['E_m2_phase_new']['point']
                assert pr['r'][row['ref_emu']] == row['r_emu'] and pr['r'][row['ref_mp7']] == row['r_mp7']
                for c in CONTRASTS:
                    assert pr['units'][u][c]['point'] == row[c]['point'], (a, k, j, c)
    # ---- parameter counts and receptive radius from the net manifests (every data set and model seed)
    par, rad = {}, {}
    for a in ARMS:
        P, R = set(), set()
        for k in range(3):
            for j in (1, 2, 3):
                m = js(f'{K}/OUT_{a}{k}/s{k}/pred/net_r{k}{ALIAS[a]}_s{j}.manifest.json')
                P.add(m['n_params']); ar = m['arch']
                if a == 'b':
                    assert ar['family'] == 'mpnn' and ar['width'] == 58; R.add(ar['steps'])
                else:
                    assert ar['family'] == 'femu' and ar['rf'] == 9 and ar['ar'] == 4 and ar['hist'] == 1
                    assert ar['hidden'] == {'a': 64, 'ap': 40}[a]; R.add((ar['rf'] - 1) // 2)
                assert ar['noise'] == 0.0 and m['contract_J2'] == 0.5
        assert len(P) == 1 and len(R) == 1
        par[a], rad[a] = P.pop(), R.pop()
    assert par == {'a': 119941, 'ap': 48085, 'b': 49189} and rad == {'a': 4, 'ap': 4, 'b': 2}
    for a in ARMS:
        put(f'par.{a}', par[a], ',d', f'{K}/OUT_{a}<k>/s<k>/pred/net_*.manifest.json n_params (all 9 nets)')
        put(f'rad.{a}', rad[a], 'd', 'same: coarse-lattice receptive radius ((rf-1)/2 of the emulator; processor steps of the MPNN)')
    put('width.ap', 40, 'd', 'same: hidden width of the AR4-RF9 arm with the smaller parameter count (asserted)')
    put('width.b', 58, 'd', 'same: hidden width of the MPNN with two processor steps (asserted)')
    put('nunits', 9, 'd', f'{src}: units per model (3 data sets x model seeds 1-3; asserted complete)')
    put('nall', 27, 'd', 'same: units of the three models')
    put('nsteady', sum(r['stationary_new'] for r in rows.values()), 'd', 'same: steady-state units of the three models')
    put('width.a', 64, 'd', 'same: hidden width of the AR4-RF9 arm (asserted; = AR4-RF5 width)')
    # ---- per-unit r and stationarity
    for (a, k, j), row in rows.items():
        put(f'{a}.d{k}.s{j}.r', row['r_new'], '+.3f', f'{src}: r_new ({row["unit"]})')
        put(f'{a}.d{k}.s{j}.st', int(row['stationary_new']), 'd', 'same: 1 = periodic stationarity of the unit established')
        put(f'{a}.d{k}.s{j}.eph', row['E_m2_phase_new']['point'], '.4f', f'{src}: E_m2_phase_new (phase-curve error, {row["unit"]})')
    nfw = [(a, k, j) for (a, k, j), row in rows.items() if not row['stationary_new']]
    assert nfw == [('ap', 0, 1)], nfw
    assert all(row['stationary_emu'] and row['stationary_mp7'] for row in rows.values())

    def stat(name, vals, fmt, s):
        vals = [float(v) for v in vals]
        put(f'{name}.m', float(np.mean(vals)), fmt, f'{s}, mean'); put(f'{name}.n', len(vals), 'd', 'same, n')
        put(f'{name}.sd', float(np.std(vals, ddof=1)), fmt.lstrip('+'), 'same, SD (ddof 1)')
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    # ---- |r| and phase-curve error, mean +- SD over steady-state units (block statistics recomputed and asserted)
    for a in ARMS:
        blk = S['blocks'][f'{a}/p200']; assert blk['complete'] and blk['status'] == 'run'
        al = blk['all']; assert al['n_ok'] == 9 and al['n_training_failed'] == 0
        R = [rows[a, k, j] for k in range(3) for j in (1, 2, 3)]
        ar_ = [abs(r['r_new']) for r in R if r['stationary_new']]
        m, sd = stat(f'{a}.absr', ar_, '.3f', f'{src}: |r_new| over steady-state units')
        assert abs(m - al['abs_r_new']['mean']) < 1e-12 and abs(sd - al['abs_r_new']['sd']) < 1e-12 and len(ar_) == al['abs_r_new']['n']
        eph = [r['E_m2_phase_new']['point'] for r in R]
        m, sd = stat(f'{a}.eph', eph, '.3f', f'{src}: E_m2_phase_new (phase-curve error, all units)')
        assert abs(m - al['E_m2_phase_new']['mean']) < 1e-12 and len(eph) == al['E_m2_phase_new']['n']
        for c in CONTRASTS:
            pts = [(r[c]['point'], r[c]['ci95']) for r in R if r[c]['point'] is not None]
            st = al[c]
            assert len(pts) == st['n'] and sum(p < 0 for p, _ in pts) == st['n_negative'] and sum(p > 0 for p, _ in pts) == st['n_positive']
            below = sum(ci[1] < 0 for _, ci in pts); above = sum(ci[0] > 0 for _, ci in pts)
            assert below + above == st['n_ci_excludes_0']
            cn = {'D_r_emu': 'dremu', 'D_r_mp7': 'drmp7', 'D_Eph_emu': 'deemu', 'D_Eph_mp7': 'demp7'}[c]
            m, sd = stat(f'{a}.{cn}', [p for p, _ in pts], '+.3f', f'{src}: {c} = new - reference (negative: new closer)')
            assert abs(m - st['mean']) < 1e-12 and abs(sd - st['sd']) < 1e-12
            put(f'{a}.{cn}.neg', st['n_negative'], 'd', f'same {c}: number negative')
            put(f'{a}.{cn}.pos', st['n_positive'], 'd', f'same {c}: number positive')
            put(f'{a}.{cn}.below', below, 'd', f'same {c}: number with the 95 % interval below zero')
            put(f'{a}.{cn}.above', above, 'd', f'same {c}: number with the 95 % interval above zero')
            put(f'{a}.{cn}.unres', len(pts) - below - above, 'd', f'same {c}: number with the interval including zero')
            if c.startswith('D_Eph'):   # finite-window classification of the phase-curve contrasts
                ncl = sum(r[c].get('class') == 'finite_window' for r in R)
                assert ncl == (1 if a == 'ap' else 0)
            for kk in range(3):   # data-set means of the contrasts
                pk = [rows[a, kk, j][c]['point'] for j in (1, 2, 3) if rows[a, kk, j][c]['point'] is not None]
                put(f'{a}.{cn}.d{kk}.m', float(np.mean(pk)), '+.3f', f'same {c}: mean over the model seeds of data set {kk}')
            for (aa, k, j), row in rows.items():
                if aa == a and row[c]['point'] is not None:
                    put(f'{a}.{cn}.d{k}.s{j}', row[c]['point'], '+.3f', f'same {c}: point ({row["unit"]})')
                    put(f'{a}.{cn}.d{k}.s{j}.lo', row[c]['ci95'][0], '+.3f', 'same, 95 % interval, lower end')
                    put(f'{a}.{cn}.d{k}.s{j}.hi', row[c]['ci95'][1], '+.3f', 'same, 95 % interval, upper end')
        # held-out NLL: new minus reference, lowest over all candidates and selected checkpoint (1e-4 nats per coarse site)
        for ref in ('emu', 'mp7'):
            for kind in ('min', 'sel'):
                c = f'D_nll_{kind}_{ref}'
                d = [r[c]['point'] * 1e4 for r in R]
                st = al[c]; assert len(d) == st['n'] == 9 and sum(x < 0 for x in d) == st['n_negative']
                m, sd = stat(f'{a}.dnll{kind}.{ref}', d, '+.1f', f'{src}: {c} x 1e4 (new - reference; negative: new lower)')
                assert abs(m - st['mean'] * 1e4) < 1e-9
                put(f'{a}.dnll{kind}.{ref}.neg', st['n_negative'], 'd', f'same {c}: number negative (new lower)')
                for (aa, k, j), row in rows.items():
                    if aa == a:
                        put(f'{a}.dnll{kind}.{ref}.d{k}.s{j}', row[c]['point'] * 1e4, '+.2f', f'same {c} x 1e4 ({row["unit"]})')
        put(f'{a}.ncand.min', min(al['nll_n_candidates_new']), 'd', f'{src}: number of candidate checkpoints, min')
        put(f'{a}.ncand.max', max(al['nll_n_candidates_new']), 'd', 'same, max')
    # ---- comparison units (same score files as bb_compare: asserted below)
    R = [rows['a', k, j] for k in range(3) for j in (1, 2, 3)]
    stat('emu.absr', [abs(r['r_emu']) for r in R], '.3f', f'{src}: |r_emu| (AR4-RF5), all steady state')
    stat('mp7.absr', [abs(r['r_mp7']) for r in R], '.3f', f'{src}: |r_mp7| (radius-7 MPNN), all steady state')
    stat('emu.eph', [r['E_m2_phase_emu']['point'] for r in R], '.3f', f'{src}: phase-curve error of AR4-RF5')
    stat('mp7.eph', [r['E_m2_phase_mp7']['point'] for r in R], '.3f', f'{src}: phase-curve error of the radius-7 MPNN')
    for (a, k, j), row in rows.items():   # the comparison units are the same in every arm
        r0 = rows['a', k, j]
        assert row['r_emu'] == r0['r_emu'] and row['r_mp7'] == r0['r_mp7'] and row['E_m2_phase_emu'] == r0['E_m2_phase_emu']
    # radius-7 MPNN minus AR4-RF5 (|r|), the contrast that the arms decompose
    dmp = [abs(r['r_mp7']) - abs(r['r_emu']) for r in R]
    stat('mp7.dremu', dmp, '+.3f', f'{src}: |r_mp7| - |r_emu| (point estimates; radius-7 MPNN minus AR4-RF5)')
    # same-step decomposition of that contrast: (MPNN r2 - MPNN r7) and (MPNN r2 - AR4-RF5) point means
    assert abs(V['rfm.b.dremu.m']['v'] - V['rfm.b.drmp7.m']['v'] - V['rfm.mp7.dremu.m']['v']) < 1e-12
    # first term of the decomposition in the text: |r_mp7| - |r_b| (radius-7 MPNN minus radius-2 MPNN) = -rfm.b.drmp7.m
    put('mp7.drb.m', -V['rfm.b.drmp7.m']['v'], '+.3f', f'{src}: mean of |r_mp7| - |r_b| (radius-7 MPNN minus radius-2 MPNN) = -rfm.b.drmp7.m')
    assert abs(V['rfm.mp7.drb.m']['v'] + V['rfm.b.dremu.m']['v'] - V['rfm.mp7.dremu.m']['v']) < 1e-12
    # ---- cross-check against bb_compare (same score / phase / selection files of the manuscript keys)
    import bb_compare
    B = bb_compare.values()
    for (a, k, j), row in rows.items():
        if a != 'a':
            continue
        t = f'j{k}'
        assert abs(abs(row['r_emu']) - B[f'bb.{t}.r200.emu.s{j}']['v']) < 1e-12
        assert abs(abs(row['r_mp7']) - B[f'bb.{t}.r200.mpnn.s{j}']['v']) < 1e-12
        assert abs(row['E_m2_phase_emu']['point'] - B[f'bb.{t}.eph.emu.s{j}']['v']) < 1e-12
        assert abs(row['E_m2_phase_mp7']['point'] - B[f'bb.{t}.eph.mpnn.s{j}']['v']) < 1e-12
        dn = (row['nll']['mp7']['lowest'] - row['nll']['emu']['lowest']) * 1e4
        assert abs(dn - B[f'bb.{t}.dnll.s{j}']['v']) < 1e-6, (t, j, dn, B[f'bb.{t}.dnll.s{j}']['v'])
    assert B['bb.par.emu']['v'] == 46085 and B['bb.par.mpnn']['v'] == 47653 and B['bb.rad.emu']['v'] == 2 and B['bb.rad.mpnn']['v'] == 7
    dmax = max(abs(V[f'rfm.{a}.eph.m']['v'] - V['rfm.emu.eph.m']['v']) for a in ARMS)
    put('eph.dmax', dmax, '.3f', f'{src}: largest |mean phase-curve error of a model - that of AR4-RF5| over the three models')
    # ---- statements of the text (asserted)
    assert V['rfm.ap.dremu.n']['v'] == 8 and V['rfm.ap.dremu.neg']['v'] == 8           # all steady-state units closer than AR4-RF5
    assert V['rfm.ap.drmp7.neg']['v'] == 4 and V['rfm.ap.drmp7.pos']['v'] == 4         # no sign preference against MPNN r7
    assert V['rfm.b.drmp7.pos']['v'] == 7 and V['rfm.b.drmp7.above']['v'] == 1          # MPNN r2 farther than r7 in 7 of 9
    assert V['rfm.b.dremu.neg']['v'] == 7 and V['rfm.b.dremu.below']['v'] == 5          # MPNN r2 still closer than AR4-RF5
    for a in ARMS:   # phase-curve error smaller than that of the radius-7 MPNN in 7 of 9 units for every arm
        assert V[f'rfm.{a}.demp7.neg']['v'] == 7
    assert V['rfm.a.dremu.neg']['v'] == 8 and V['rfm.a.dremu.above']['v'] == 1
    return V
