"""N16 paired model-vs-model contrasts on SHARED truth replicates (internal audit r3 M2). Import-only use of the frozen
studies/driven_xi/dxi.py estimators; called by lk_post.py after dxi's score stage.

For every pair (a, b) of cfg['n16_pairs'] (family names, mapped to dxi roles by cfg['role_map']; the emulator is a role
like any other), every period P and the target size L = cfg['target_L']:
  * the truth run and both model runs are rebuilt exactly as dxi.score_P does it: dxi.Run with the SAME keys
    (('truth', P, L) and (role, P, L)), hence the same bootstrap weights as score.json; dxi.quant; dxi.errs;
  * the model point estimates are cross-checked against score.json (r and E_m2 must agree to 1e-9; otherwise refused);
  * dE_m2 = E_m2(a) - E_m2(b) and d_abs_r = |r_a| - |r_b| replicate-wise on the shared truth replicates (the two models'
    chains are independent and resampled independently), interval and label by dxi.paired (margin None: no
    noise-floor label). dxi's label words are rewritten: 'baseline worse' -> '<a> worse', 'baseline better' -> '<a> better';
  * eligibility (Audit r1 F08): steady_state only if periodic stationarity is established for the truth AND both
    models (dxi.stationarity, as in score.json); otherwise finite_window, and the label moves to label_finite_window.
Reads only the locked predictions (h2hlib.lock.Locked, hash-checked), the truth files (after lock.verify and the truth
manifest check, as dxi.stage_score) and score.json.
"""
import json
from pathlib import Path

import numpy as np

NOT_SS = 'not a steady-state comparison (stationarity not established for the truth and both models)'


def relabel(c, a):
    lab = c.get('label', '')
    c['label'] = lab.replace('baseline worse', f'{a} worse').replace('baseline better', f'{a} better')
    return c


def compute(out, cfg, score=None):
    """{P: {'<a>_vs_<b>': dict(dE_m2, d_abs_r, eligibility, a, b, roles)}} keyed by FAMILY names."""
    import lk_dxi
    dxi = lk_dxi.install(); lock = dxi.lock; out = Path(out)
    v = lock.verify(out / 'LOCK.json', out); tm = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tm['ok']:
        raise RuntimeError('integrity check failed (lock or truth manifest)')
    Lk = lock.Locked(out / 'LOCK.json', out); drop = Lk.json('pred/DROPPED.json')
    score = score if score is not None else json.loads((out / 'score.json').read_text())
    inv = {fam: role for role, fam in cfg['role_map'].items()}; Lt = cfg['target_L']; res = {}
    pairs = [tuple(x) for x in cfg.get('n16_pairs', [])]
    miss = sorted({f for pr in pairs for f in pr if f not in inv})
    if miss:
        raise RuntimeError(f'n16_pairs name families without a role: {miss}')
    for r in cfg['periods']:
        P = r['P']
        if P in drop['P']:
            continue
        p = dxi.proto_of(cfg, P); sc = score['P'][str(P)]
        RT = dxi.Run(dict(np.load(out / 'truth' / f'truth_P{P}_L{Lt}.npz')), p, Lt, ('truth', P, Lt), cfg)
        qt, bt = dxi.quant(RT, RT.w0), dxi.quant(RT, RT.w)
        t_st = bool((sc['truth'][str(Lt)].get('stationarity') or {}).get('passed') is True); E = {}
        for fam in sorted({f for pr in pairs for f in pr}):
            role = inv[fam]; R = dxi.Run(Lk.npz(f'pred/{role}_P{P}_L{Lt}.npz'), p, Lt, (role, P, Lt), cfg)
            q, b = dxi.quant(R, R.w0), dxi.quant(R, R.w); pt, bs = dxi.errs(q, qt), dxi.errs(b, bt)
            ref = sc['models'][f'{role}_L{Lt}']
            for k in ('r', 'E_m2'):
                if abs(float(pt[k][0]) - ref[k]['point']) > 1e-9 * max(1., abs(ref[k]['point'])):
                    raise RuntimeError(f'{role} P{P}: recomputed {k} {pt[k][0]} differs from score.json {ref[k]["point"]}')
            E[fam] = dict(E_m2=(pt['E_m2'][0], bs['E_m2']), r=(pt['r'][0], bs['r']), n=R.B, role=role,
                          stationary=bool((ref.get('stationarity') or {}).get('passed') is True))
        out_P = {}
        for a, b in pairs:
            A, B = E[a], E[b]
            dE = relabel(dxi.paired(A['E_m2'], B['E_m2'], None, RT.B, B['n']), a)
            dr = relabel(dxi.paired((abs(A['r'][0]), np.abs(A['r'][1])), (abs(B['r'][0]), np.abs(B['r'][1])), None, RT.B, B['n']), a)
            el = dict(truth_stationary=t_st, a_stationary=A['stationary'], b_stationary=B['stationary'])
            el['stationary_all'] = bool(t_st and A['stationary'] and B['stationary']); el['scope'] = 'steady_state' if el['stationary_all'] else 'finite_window'
            if not el['stationary_all']:
                for c in (dE, dr):
                    c['label_finite_window'] = c['label']; c['label'] = NOT_SS
            out_P[f'{a}_vs_{b}'] = dict(a=a, b=b, roles=[A['role'], B['role']], L=Lt, dE_m2=dE, d_abs_r=dr, eligibility=el,
                                        definition='dE_m2 = E_m2(a) - E_m2(b); d_abs_r = |r_a| - |r_b|; shared truth replicates; negative favours a')
        res[str(P)] = out_P
    return res
