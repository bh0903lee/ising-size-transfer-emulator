"""E3 post-processing (PLAN.md sections 5-7). CPU only; reads a finished OUT of crs_dxi.py; writes only new files.

  python -B crs_post.py score   --out OUT                 -> OUT/e3_score.json, OUT/e3_score.md
  python -B crs_post.py view    --out OUT [--view VIEW]   -> VIEW/ (links renamed <arm view>_s<seed>_P<P>_L<L>.npz + score.json view)
  python -B crs_post.py spatial --out OUT [--view VIEW] [--dest SPAT] [--jobs 4]
                                                          -> SPAT/why_spatial.json (N14 wsp.py, imported unchanged), SPAT/e3_short.json, .md
  python -B crs_post.py plot    --out OUT [--dest SPAT]   -> SPAT/fig_e3.pdf

score    per unit (arm, model seed, P): the frozen dxi scorer's r, E_m2 (= E_m2_phase), m2 ratio and periodic
         stationarity are COPIED from OUT/score.json; this script recomputes the replicate arrays with dxi's own
         functions and bootstrap keys (asserting the point values equal score.json) to form the arm contrasts on the
         shared truth replicates, the seed-level t intervals and the gap fractions F.
view     wsp.py identifies a model family by a letters-only file prefix; dxi names every role emu_s<k>. The view is a
         directory of symbolic links with the roles renamed to '<view name of the arm>_s<model seed>' and a copy of
         score.json with the model keys renamed likewise (numbers untouched), so wsp pools the seeds of each arm.
spatial  wsp.main(['run', ...]) on the view, then the parity-resolved short-distance correlations (PLAN 5.3).
"""
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
EM = 'E_m2_phase'


def _dxi():
    sys.path.insert(0, str(NEXT / 'driven_xi'))
    import dxi
    from h2hlib import lock
    return dxi, lock


def _wsp():
    if str(NEXT / 'why_spatial') not in sys.path:
        sys.path.insert(0, str(NEXT / 'why_spatial'))
    import wsp
    return wsp


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def cells_of(cfg):
    return {(e['arm'], e['seed']): r for r, e in cfg['role_map'].items()}


def t_interval(v):
    v = np.asarray(v, float); n = len(v)
    if n < 2 or not np.all(np.isfinite(v)):
        return dict(mean=_f(v.mean()) if n else None, se=None, df=n - 1, ci95=None)
    se = float(v.std(ddof=1) / math.sqrt(n)); h = float(stats.t.ppf(0.975, n - 1)) * se
    return dict(mean=float(v.mean()), se=se, df=n - 1, ci95=[float(v.mean() - h), float(v.mean() + h)])


def contrast(rep, a, b, seeds, X, ci):
    """X(arm a) - X(arm b) per model seed (cut arms and intact share the network of that seed; AR1-RF5 is paired by seed
    number only), on the shared truth replicates. Seed mean: bootstrap 'pc' interval (chain sampling, conditional on the
    trained nets) and seed-level t interval (df = n - 1). sensitivity: seeds whose two units and the truth are stationary."""
    per, pts, bss, ok = {}, [], [], []
    for s in seeds:
        pt = rep[(a, s)][X][0] - rep[(b, s)][X][0]; bs = rep[(a, s)][X][1] - rep[(b, s)][X][1]
        per[str(s)] = ci(pt, bs, 'pc'); pts.append(pt); bss.append(bs)
        if rep[(a, s)]['scored'] and rep[(b, s)]['scored']:
            ok.append(len(pts) - 1)

    def agg(ix):
        if not ix:
            return None
        P_ = np.array([pts[i] for i in ix]); B_ = np.mean([bss[i] for i in ix], 0)
        return dict(boot=ci(P_.mean(), B_, 'pc'), seed_t=t_interval(P_), n_seeds=len(ix), sign_consistent=bool(np.all(P_ > 0) or np.all(P_ < 0)))
    return dict(per_seed=per, mean=agg(list(range(len(seeds)))), sensitivity_scored_only=agg(ok), seeds=list(seeds))


def paired_joint_covariance(points, boots):
    """Option B of Audit r2-B R2B-E3-B01 (audit/followups_r2b_20261127/repair_candidates.py, unchanged logic).
    points [seed, 2] and boots [replicate, seed, 2] (numerator, denominator) on the SAME matched seeds, with the same
    intact realisation and the same truth replicate in both contrasts. Between-seed covariance minus the conditional
    (chain + truth) spread of the seed values, PSD-projected; plus the conditional covariance of the seed mean
    (including the shared truth). df = n_seeds - 1. Approximation; calibrated by crs_fcov.py."""
    y = np.asarray(points, float); b = np.asarray(boots, float)
    if y.ndim != 2 or y.shape[1] != 2 or len(y) < 2 or b.ndim != 3 or b.shape[1:] != y.shape or len(b) < 2:
        raise ValueError('require matched seeds >= 2, [seed, 2] and [replicate, seed, 2]')
    if not np.isfinite(y).all() or not np.isfinite(b).all():
        raise ValueError('nonfinite contrast draws')
    n, B = len(y), len(b); observed = np.cov(y, rowvar=False, ddof=1)
    eps = b - b.mean(axis=0, keepdims=True); centered = eps - eps.mean(axis=1, keepdims=True)
    conditional_seed_spread = np.einsum('bni,bnj->ij', centered, centered) / ((B - 1) * (n - 1))
    raw_between = observed - conditional_seed_spread; eig, vec = np.linalg.eigh((raw_between + raw_between.T) / 2)
    between = (vec * np.maximum(eig, 0.)) @ vec.T; conditional_mean = np.cov(b.mean(axis=1), rowvar=False, ddof=1)
    return dict(point=y.mean(axis=0), covariance=between / n + conditional_mean, df=n - 1, between_raw_eigenvalues=eig, between_psd=between, conditional_mean=conditional_mean)


def fieller_bounded(point, covariance, critical):
    """Bounded Fieller set for N / D; unbounded or disjoint sets are 'unresolved' (ci95 None)."""
    N, D = np.asarray(point, float); V = np.asarray(covariance, float); c2 = float(critical) ** 2
    A = D * D - c2 * V[1, 1]; B = -2 * (N * D - c2 * V[0, 1]); C = N * N - c2 * V[0, 0]; disc = B * B - 4 * A * C
    tol = 1e-12 * max(1., abs(B * B), abs(4 * A * C))
    if not all(map(np.isfinite, (A, B, C, disc))) or A <= 0 or disc < -tol:
        return dict(ci95=None, bounded=False, reason='unbounded/disjoint or unresolved ratio set')
    root = float(np.sqrt(max(disc, 0.)))
    return dict(ci95=[(-B - root) / (2 * A), (-B + root) / (2 * A)], bounded=True)


ESTIMAND_F = 'ratio_of_seed_mean_finite_budget_error_differences'
REPORT_NOTE = ('The seed-level interval is a nominal 95% small-sample approximation. "Gap resolved" denotes a bounded ratio interval with a '
               'denominator separated from zero and consistent seed signs; it is not a guarantee of 95% coverage conditional on passing that gate.')


def seed_interval_status(Sn, Sd):
    """Why a seed-level interval is or is not computed (narrow re-audit E): the primary keeps its own seed sets; unequal
    sets are never filled or replaced by a post-hoc intersection."""
    return 'unequal_seed_sets' if list(Sn) != list(Sd) else 'insufficient_seeds' if len(Sn) < 2 else 'evaluated'


def seed_of_lab(lab):
    import hashlib
    return int.from_bytes(hashlib.sha256(repr(lab).encode()).digest()[:4], 'little')


def seeds_with(rep, arms):
    """Model seeds for which every arm of `arms` has a unit (the pairing set of a contrast)."""
    S = [set(s for (a, s) in rep if a == x) for x in arms]
    return sorted(set.intersection(*S)) if S else []


def gap_fraction(rep, num, den, X, ci, sens=None):
    """F = mean_{s in S_num}[X(num0, s) - X(num1, s)] / mean_{s in S_den}[X(den0, s) - X(den1, s)]: the share of the
    native-AR1 minus AR4 gap that the intervention reproduces. Numerator and denominator are each paired within seed
    (same seed number) and use ALL seeds their arms share (S_num: the cut and intact arms, 6 seeds; S_den: AR1 and
    intact, the AR1 seeds). Two intervals, co-primary (audit M4): (i) 'conditional on the trained nets' = replicate-wise
    ratio on the shared truth replicates (chain sampling only), percentile; (ii) seed_level = two-level bootstrap over
    training seeds and chains (Audit r2-B E3-B01: paired moment covariance + bounded Fieller on the matched seed set,
    a nominal 95% approximation validated only in the scenarios of crs_fcov.py; unequal seed sets -> None with
    seed_interval_status). gap_resolved (F interpreted) only when that
    interval is bounded, the denominator's seed-level interval excludes 0 and its seeds agree in sign;
    gap_resolved_conditional is the chain-only version.
    steady_state: the same ratio on the both-sides-eligible units only (unit and reference periodic-stationary; the
    rule of driven_addons/eligibility.py that N13 r2c uses); None when a side has no such seed.
    common_seeds: the same ratio on the seeds shared by all four arms and listed in `sens` (cfg primary.sensitivity_seeds,
    seeds 1-3: the seeds N13's r1 grid trained for AR1), and per-seed ratios there (sensitivity)."""
    def mean_diff(pr, seeds, i):
        return np.mean([rep[(pr[0], s)][X][i] - rep[(pr[1], s)][X][i] for s in seeds], 0)

    def seed_level(Sn, Sd, nb2=4000):
        """Seed-level interval (Audit r2-B R2B-E3-B01). Requires the MATCHED seed set (numerator and denominator on the
        same seeds; otherwise None = unresolved, the estimand is not silently changed).
        Adopted (option B): paired_joint_covariance + bounded Fieller, df = n - 1, a NOMINAL 95% small-seed
        approximation (narrow re-audit). The same intact realisation and the same truth replicate enter both
        contrasts. Estimand ESTIMAND_F (finite-budget error, the protocol's chains / reference sampling / window fixed).
        Validation (crs_fcov.py / crs_fcov.json): near nominal in the Gaussian positive controls; it FAILS in recorded
        stress rows (a rare seed-level mode, a near-zero denominator after the gate), so it is no general guarantee and
        gap_resolved is no post-selection coverage guarantee (selection_adjusted False).
        Diagnostic only (option A, 'exploratory'): matched bootstrap with the same seed index and the same truth
        replicate column in numerator and denominator. It under-covers when the seed spread is large (0.79-0.89 in
        crs_fcov), so it is never used for gap_resolved."""
        from scipy import stats
        if seed_interval_status(Sn, Sd) != 'evaluated':
            return None
        Dn = np.array([rep[(num[0], s)][X][1] - rep[(num[1], s)][X][1] for s in Sn]); Dd = np.array([rep[(den[0], s)][X][1] - rep[(den[1], s)][X][1] for s in Sd])
        P = np.array([[rep[(num[0], s)][X][0] - rep[(num[1], s)][X][0], rep[(den[0], s)][X][0] - rep[(den[1], s)][X][0]] for s in Sn])
        try:
            jn = paired_joint_covariance(P, np.stack([Dn.T, Dd.T], -1))
        except ValueError as e:
            return dict(ci95=None, bounded=False, reason=str(e))
        tc = float(stats.t.ppf(0.975, jn['df'])); N_, D_ = jn['point']; V = jn['covariance']; r = fieller_bounded(jn['point'], V, tc)
        rs = np.random.RandomState(seed_of_lab(('crs_F2A', tuple(num), tuple(den), X, tuple(Sn))))
        idx = rs.randint(0, len(Sn), (nb2, len(Sn))); col = rs.randint(0, Dn.shape[1], size=nb2)[:, None]
        with np.errstate(all='ignore'):
            fa = Dn[idx, col].mean(1) / Dd[idx, col].mean(1)
        okA = np.isfinite(fa)
        ev = jn['between_raw_eigenvalues']
        return dict(ci95=r['ci95'], bounded=r['bounded'], method='paired moment covariance + bounded Fieller (nominal 95%, approximate)',
                    estimand=ESTIMAND_F, interval_scope='training-seed population under stated seed-effect assumptions', selection_adjusted=False,
                    reason=None if r['bounded'] else r.get('reason', 'unbounded_or_disjoint'),
                    psd_projection=dict(clipped=bool((ev < 0).any()), n_negative=int((ev < 0).sum()), min_raw_eigenvalue=float(ev.min())),
                    denominator_ci95=[D_ - tc * float(np.sqrt(V[1, 1])), D_ + tc * float(np.sqrt(V[1, 1]))], numerator_ci95=[N_ - tc * float(np.sqrt(V[0, 0])), N_ + tc * float(np.sqrt(V[0, 0]))],
                    df=jn['df'], covariance=V.tolist(), between_raw_eigenvalues=jn['between_raw_eigenvalues'].tolist(), n_seeds=len(Sn),
                    exploratory_matched_bootstrap=dict(ci95=[float(np.percentile(fa[okA], 2.5)), float(np.percentile(fa[okA], 97.5))] if okA.mean() > 0.95 else None,
                                                       note='option A, exploratory: under-covers with a large seed spread (crs_fcov)'))

    def frac(Sn, Sd):
        n0, d0, nb, db = mean_diff(num, Sn, 0), mean_diff(den, Sd, 0), mean_diff(num, Sn, 1), mean_diff(den, Sd, 1)
        dc = ci(d0, db, 'pc'); dps = [rep[(den[0], s)][X][0] - rep[(den[1], s)][X][0] for s in Sd]
        sign = all(x > 0 for x in dps) or all(x < 0 for x in dps)
        with np.errstate(all='ignore'):
            F = ci(n0 / d0 if d0 else float('nan'), nb / db, 'pct')
        F.update(denominator=dc, numerator=ci(n0, nb, 'pc'), seeds_num=list(Sn), seeds_den=list(Sd), interval='conditional on the trained nets (chain sampling only)')
        # M07 (audit 2026-12-01): an undefined point ratio is a normal, reported state (never replaced by 0 or an epsilon)
        F['point_reason'] = None if F['point'] is not None else ('denominator seed-mean difference exactly 0' if d0 == 0 else 'non-finite point ratio')
        F['gap_resolved_conditional'] = bool(dc['ci95'] and (dc['ci95'][0] > 0 or dc['ci95'][1] < 0) and sign)
        F['seed_level'] = sl = seed_level(Sn, Sd); F['seed_interval_status'] = seed_interval_status(Sn, Sd)
        F['estimand'] = ESTIMAND_F
        F['gap_resolved'] = bool(sl and sl.get('bounded') and (sl['denominator_ci95'][0] > 0 or sl['denominator_ci95'][1] < 0) and sign)   # seed level (audit M4, Audit r2-B E3-B01)
        return F
    Sn, Sd = seeds_with(rep, num), seeds_with(rep, den); Sc = sorted(set(Sn) & set(Sd) & set(sens if sens else Sn)); F = frac(Sn, Sd)
    ok = lambda pr, S: [s for s in S if rep[(pr[0], s)]['scored'] and rep[(pr[1], s)]['scored']]
    Sne, Sde = ok(num, Sn), ok(den, Sd)    # N13 r2c / driven_addons eligibility rule: steady-state claims only from units whose run AND reference are stationary
    F['steady_state'] = frac(Sne, Sde) if Sne and Sde else None
    if F['steady_state'] is not None:   # eligibility is not re-selected inside the bootstrap
        F['steady_state'].update(n_seeds_num=len(Sne), n_seeds_den=len(Sde), note='conditional on the selected eligible seeds (stationarity selection not repeated in the resampling)')
    if Sc:
        F['common_seeds'] = frac(Sc, Sc)
        F['common_seeds']['per_seed'] = [_f((rep[(num[0], s)][X][0] - rep[(num[1], s)][X][0]) / x) if x else None
                                         for s, x in ((s, rep[(den[0], s)][X][0] - rep[(den[1], s)][X][0]) for s in Sc)]
    return F


def stage_score(out):
    dxi, lock = _dxi(); cfg = json.loads((out / 'cfg_effective.json').read_text()); cells = cells_of(cfg)
    v = lock.verify(out / 'LOCK.json', out); tmf = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tmf['ok']:
        raise RuntimeError('integrity failed (lock / truth manifest)')
    Lk = lock.Locked(out / 'LOCK.json', out); sc = json.loads((out / 'score.json').read_text()); L = cfg['target_L']; ci = dxi.ci; C = cfg['contrasts']
    res = dict(plan=cfg['plan'], lock_sha256=v['lock_sha256'], score_sha256=lock.sha256(out / 'score.json'), arms=cfg['arms'], models=cfg['models'],
               primary=C['primary'], metric_note=f'{EM} = dxi E_m2: mean over record phases of |log <m2>_pred - log <m2>_ref| on the window-mean phase curves', P={})
    for r in cfg['periods']:
        P = r['P']; p = dxi.proto_of(cfg, P); blk = sc['P'][str(P)]
        RT = dxi.Run(dict(np.load(out / f'truth/truth_P{P}_L{L}.npz')), p, L, ('truth', P, L), cfg); qt, bt = dxi.quant(RT, RT.w0), dxi.quant(RT, RT.w)
        tst = bool(blk['truth'][str(L)]['stationarity']['passed']); rep = {}; units = {}
        for (arm, s), role in sorted(cells.items()):
            R = dxi.Run(Lk.npz(f'pred/{role}_P{P}_L{L}.npz'), p, L, (role, P, L), cfg)
            pt, bs = dxi.errs(dxi.quant(R, R.w0), qt), dxi.errs(dxi.quant(R, R.w), bt); m = blk['models'][f'{role}_L{L}']
            if not (np.isclose(pt['r'][0], m['r']['point'], rtol=1e-9, atol=1e-12) and np.isclose(pt['E_m2'][0], m['E_m2']['point'], rtol=1e-9, atol=1e-12)):
                raise RuntimeError(f'{role} P{P}: recomputed point values differ from score.json')
            scored = bool(m['stationarity']['passed'] and tst)
            units[f'{arm}_s{s}'] = dict(arm=arm, seed=s, role=role, r=m['r'], abs_r=ci(abs(pt['r'][0]), np.abs(bs['r']), 'pc'), **{EM: m['E_m2']},
                                        m2_ratio=m['m2_ratio'], stationarity=m['stationarity'], scored=scored, floor_multiples=m.get('floor_multiples'))
            rep[(arm, s)] = {'abs_r': (abs(pt['r'][0]), np.abs(bs['r'])), EM: (pt['E_m2'][0], bs['E_m2']), 'scored': scored}
        pr = C['primary']
        res['P'][str(P)] = dict(truth_stationary=tst, noise_half_split=blk.get('noise_half_split', {}).get(str(L)), units=units,
                                primary=dict(name=pr['name'], metric=pr['metric'], **gap_fraction(rep, pr['num'], pr['den'], pr['metric'], ci, pr.get('sensitivity_seeds'))),
                                contrasts={n: {X: contrast(rep, a, b, seeds_with(rep, [a, b]), X, ci) for X in C['metrics']} for n, (a, b) in C['pairs'].items()},
                                gap_fraction={n: {X: gap_fraction(rep, g['num'], g['den'], X, ci, pr.get('sensitivity_seeds')) for X in C['metrics']}
                                              for n, g in dict({pr['name']: pr}, **C['gap_fraction']).items()})
    (out / 'e3_score.json').write_text(json.dumps(res, indent=1, default=_f)); (out / 'e3_score.md').write_text(report(res)); print(report(res))
    return res


def _c(c, d=3):
    if not c or c.get('point') is None:
        return '-'
    return f"{c['point']:+.{d}f}" + (f" [{c['ci95'][0]:+.{d}f}, {c['ci95'][1]:+.{d}f}]" if c.get('ci95') else '')


def _ratio(c, d=2):
    """M07: None-safe formatter of a gap fraction (point may be None = undefined / unresolved, with its reason)."""
    if c and c.get('point') is not None:
        return _c(c, d)
    return 'undefined / unresolved' + (f" ({c['point_reason']})" if c and c.get('point_reason') else '')


def _t(t, d=3):
    return '-' if not t or not t.get('ci95') else f"[{t['ci95'][0]:+.{d}f}, {t['ci95'][1]:+.{d}f}] (df {t['df']})"


def report(res):
    o = ['# E3 colour_resample: driven metrics (L = 128)', '', res['metric_note'], '', 'Primary: ' + res['primary']['text'], '',
         f'Estimand of F: {ESTIMAND_F} (training-seed mean differences of the error measured with the protocol\'s fixed chains, reference sampling and window).', '', REPORT_NOTE, '',
         'Units: values copied from the frozen dxi scorer. A unit is "scored" when its run and the reference pass the periodic stationarity test.', '']
    for P, b in sorted(res['P'].items(), key=lambda x: int(x[0])):
        pm = b['primary']
        o += [f'## P = {P} (reference stationary: {b["truth_stationary"]})', '',
              f"PRIMARY {pm['name']} ({pm['metric']}): " + (format(pm['point'], '+.2f') if pm.get('point') is not None else _ratio(pm)) + (f"; seed-level nominal 95% [{pm['seed_level']['ci95'][0]:+.2f}, {pm['seed_level']['ci95'][1]:+.2f}] (paired moment covariance + bounded Fieller, approximate)" if pm.get('seed_level') and pm['seed_level'].get('ci95') else f"; seed-level interval: unresolved ({pm.get('seed_interval_status')}{'' if not pm.get('seed_level') else ', ' + str(pm['seed_level'].get('reason'))})")
              + f"; conditional on the trained nets {_ratio(pm)}; gap resolved (interpretability flag): {'yes' if pm['gap_resolved'] else 'no'}; numerator {_c(pm['numerator'])} (seeds {pm['seeds_num']}), denominator {_c(pm['denominator'])} (seeds {pm['seeds_den']})",
              f"steady-state (both-sides eligible units only): " + (f"{_ratio(pm['steady_state'])} (seeds {pm['steady_state']['seeds_num']} / {pm['steady_state']['seeds_den']})" if pm.get('steady_state') else 'no eligible seed on a side'), '', '| arm | seed | r (95%) | E_m2_phase (95%) | window m2 ratio | stationary |', '|---|---|---|---|---|---|']
        for u in b['units'].values():
            o.append(f"| {u['arm']} | {u['seed']} | {_c(u['r'])} | {_c(u[EM])} | {_c(u['m2_ratio'])} | {'yes' if u['stationarity']['passed'] else 'no'} |")
        o += ['', '| contrast | metric | seed mean, bootstrap 95% | seed t 95% | same sign | scored-only mean |', '|---|---|---|---|---|---|']
        for n, c in b['contrasts'].items():
            for X, e in c.items():
                m, s = e['mean'], e['sensitivity_scored_only']
                o.append(f"| {n} | {X} | {_c(m['boot'])} | {_t(m['seed_t'])} | {'yes' if m['sign_consistent'] else 'no'} | {(_c(s['boot']) + ' (n ' + str(s['n_seeds']) + ')') if s else '-'} |")
        o += ['', '| gap fraction | metric | F, conditional on the trained nets (95%) | F, seed level (95%) | numerator (seeds) | denominator (seeds) | gap resolved (seed level) | F on seeds 1-3 | per seed (1-3) |', '|---|---|---|---|---|---|---|---|---|']
        for n, g in b['gap_fraction'].items():
            for X, e in g.items():
                cs = e.get('common_seeds') or {}; ps = ', '.join('-' if x is None else f'{x:+.2f}' for x in cs.get('per_seed', []))
                sl = e.get('seed_level') or {}; slc = '-' if not sl.get('ci95') else f"[{sl['ci95'][0]:+.2f}, {sl['ci95'][1]:+.2f}]"
                o.append(f"| {n}{' (PRIMARY)' if n == res['primary']['name'] and X == res['primary']['metric'] else ''} | {X} | {_ratio(e)} | {slc} | {_c(e['numerator'])} ({len(e['seeds_num'])}) | "
                         f"{_c(e['denominator'])} ({len(e['seeds_den'])}) | {'yes' if e['gap_resolved'] else 'no'} | {_ratio(cs) if cs else '-'} | {ps} |")
        o.append('')
    return '\n'.join(o) + '\n'


# ------------------------------------------------------------------------------------------------ view for wsp.py

def build_view(out, view):
    """Links + renamed score.json (see module docstring). Refuses a non-empty existing view."""
    cfg = json.loads((out / 'cfg_effective.json').read_text()); sc = json.loads((out / 'score.json').read_text())
    if view.exists() and any(view.iterdir()):
        raise RuntimeError(f'{view} exists and is not empty')
    (view / 'pred').mkdir(parents=True); (view / 'truth').mkdir()
    ren = {r: f"{cfg['arms'][e['arm']]['view']}_s{e['seed']}" for r, e in cfg['role_map'].items()}
    for f in sorted((out / 'truth').glob('*.npz')):
        os.symlink(f.resolve(), view / 'truth' / f.name)
    n = 0
    for f in sorted((out / 'pred').glob('*.npz')):
        role = f.name.split('_P')[0]
        os.symlink(f.resolve(), view / 'pred' / (f.name.replace(role, ren[role], 1) if role in ren else f.name)); n += role in ren
    for P, b in sc['P'].items():
        b['models'] = {(ren[k.rsplit('_L', 1)[0]] + '_L' + k.rsplit('_L', 1)[1]): v for k, v in b['models'].items()}
        b.pop('seed_range', None)
    shutil.copyfile(out / 'cfg_effective.json', view / 'cfg_effective.json'); (view / 'score.json').write_text(json.dumps(sc, indent=1))
    (view / 'VIEW_MAP.json').write_text(json.dumps(dict(source=str(out), roles=ren, note='symbolic links to the locked files; score.json: model keys renamed, seed_range dropped, numbers untouched'), indent=1))
    print(f'view {view}: {n} model files'); return ren


# ------------------------------------------------------------------------------------------------ short-distance, parity-resolved

def images(a, b, l):
    """Row-major indices of the lattice-equivalent displacements of (a, b) on the l x l coarse torus."""
    S = {(sx * x % l, sy * y % l) for x, y in ((a, b), (b, a)) for sx in (1, -1) for sy in (1, -1)}
    return np.array(sorted(i * l + j for i, j in S))


def short_quants(S, l, disp):
    """Aggregated spectra [n, l, l//2+1] -> {name: [n]} of the connected normalised correlation
    g(d) = (C(d) - <m^2>_C) / (C(0) - <m^2>_C), C = irfft2(S) as wsp.spec_quants, averaged over the images of d."""
    C = np.fft.irfft2(np.asarray(S, np.float64), s=(l, l)).reshape(len(S), -1); m2 = C.sum(1) / l ** 2
    return {k: (C[:, images(a, b, l)].mean(1) - m2) / (C[:, 0] - m2) for k, (a, b) in disp.items()}


def _sgr_post():
    """spatial_groups/sgr_post.py (N14b group estimator), imported by path."""
    import importlib.util
    if 'crs_sgr_post' not in sys.modules:
        sp = importlib.util.spec_from_file_location('crs_sgr_post', NEXT / 'spatial_groups' / 'sgr_post.py'); m = importlib.util.module_from_spec(sp)
        sys.modules['crs_sgr_post'] = m; sp.loader.exec_module(m)
    return sys.modules['crs_sgr_post']


def group_terms(SkG, l, disp, aggs, names):
    """Per aggregate (window, heat, cool) and per chain group: A_k,g = C_g(d_k) - <m^2>_C,g (mean over the images of d_k)
    and B_g = C_g(0) - <m^2>_C,g, from the group spectra SkG [n_agg, G, l, lh] (aggregate names `names`). Linear in
    the spectrum, so mean_g A / mean_g B is the full-sample g(d) of short_quants."""
    out = {}
    for a in aggs:
        S = np.asarray(SkG[list(names).index(a)], np.float64); C = np.fft.irfft2(S, s=(l, l)).reshape(len(S), -1); m2 = C.sum(1) / l ** 2
        out[a] = dict(B=C[:, 0] - m2, **{k: C[:, images(x, y, l)].mean(1) - m2 for k, (x, y) in disp.items()})
    return out


def stage_short(view, dest, wsp):
    """Short-distance comparison by colour parity with the N14b GROUP estimator (spatial_groups/sgr_post.welch_loglin):
    per unit and displacement d, log[g_M(d) / g_R(d)] with g = mean_g A(d) / mean_g B (delta method per run with the
    per-group linearisation, Welch df, G = groups.G chain groups per run); parity contrast PC = mean over cross-colour d
    minus mean over same-colour d of those log ratios (the B terms cancel), same estimator. Arm level: seed mean with
    wsp.pooled_iv (mean +- t_df sqrt(sd^2 / n + se_R^2), df = min(n - 1, G - 1)) and, for PC, the seed-level t interval."""
    SP = _sgr_post(); cfg = json.loads((view / 'cfg_effective.json').read_text()); sr = cfg['short_range']; L = cfg['target_L']; disp = sr['displacements']
    runs = {}
    for f in sorted((view / 'truth').glob(f'truth_P*_L{L}.npz')) + sorted((view / 'pred').glob(f'*_s*_P*_L{L}.npz')):
        nm = wsp.parse_name(f); d = np.load(f)
        runs[(nm['role'], nm['P'])] = (nm, group_terms(d['SkG'], L // 2, disp, wsp.MAIN_AGGS, d['SkG_aggs']), int(d['SkG'].shape[1]))
    G = cfg['groups']['G']; cr, sm = sr['cross_colour'], sr['same_colour']
    out = dict(estimator='N14b group estimator (sgr_post.welch_loglin), G = %d chain groups per run' % G, displacements=disp, cross_colour=cr, same_colour=sm,
               aggs=list(wsp.MAIN_AGGS), definition='g(d) = (C(d) - <m2>_C) / (C(0) - <m2>_C) on the coarse lattice, d in coarse sites (micro distance 2|d|); cross-colour = d with an odd component',
               units=[], arms=[])
    for (role, P), (nm, q, Gm) in sorted(runs.items()):
        if role == 'truth':
            continue
        qr = runs[('truth', P)][1]; e = dict(family=nm['family'], seed=nm['seed'], P=P, q={}, parity_contrast=[])
        for k in disp:
            e['q'][k] = [SP.welch_loglin([(1, q[a][k]), (-1, q[a]['B'])], [(1, qr[a][k]), (-1, qr[a]['B'])]) for a in wsp.MAIN_AGGS]
        pc = lambda x, a: [(1 / len(cr), x[a][k]) for k in cr] + [(-1 / len(sm), x[a][k]) for k in sm]
        e['parity_contrast'] = [SP.welch_loglin(pc(q, a), pc(qr, a)) for a in wsp.MAIN_AGGS]
        out['units'].append(e)
    Gr = {}
    for e in out['units']:
        Gr.setdefault((e['family'], e['P']), []).append(e)
    for (fam, P), es in sorted(Gr.items()):
        a = dict(family=fam, P=P, seeds=sorted(e['seed'] for e in es), q={}, parity_contrast=[])
        def pool(entries):
            x = np.array([np.nan if v['log_ratio'] is None else v['log_ratio'] for v in entries]); ok = np.isfinite(x); n = int(ok.sum())
            r = dict(n=n, mean=_f(x[ok].mean()) if n else None, sd=_f(x[ok].std(ddof=1)) if n > 1 else None)
            if n > 1:
                r.update(wsp.pooled_iv(x[ok], float(np.nanmedian([v['se_ref'] for v in entries if v.get('se_ref') is not None])), G - 1))
            elif n == 1:
                v = [v for v in entries if v['log_ratio'] is not None][0]; r.update(lo=_f(v['lo']), hi=_f(v['hi']), label=v['label'])
            return r
        for k in disp:
            a['q'][k] = [pool([e['q'][k][i] for e in es]) for i in range(len(wsp.MAIN_AGGS))]
        for i in range(len(wsp.MAIN_AGGS)):
            p_ = pool([e['parity_contrast'][i] for e in es]); p_['seed_t'] = t_interval([np.nan if e['parity_contrast'][i]['log_ratio'] is None else e['parity_contrast'][i]['log_ratio'] for e in es])
            a['parity_contrast'].append(p_)
        out['arms'].append(a)
    dest.mkdir(parents=True, exist_ok=True); (dest / 'e3_short.json').write_text(json.dumps(out, indent=1, default=_f))
    c = lambda r: '-' if r['mean'] is None else f"{r['mean']:+.3f}" + (f" [{r['lo']:+.3f}, {r['hi']:+.3f}]" if r.get('lo') is not None else '') + {'deficit': ' D', 'excess': ' E', 'inconclusive': ' ?'}.get(r.get('label'), '')
    o = ['# E3 short-distance correlations by colour parity (window; log ratio model / reference of g(d); arm seed mean [pooled group interval])', '',
         out['definition'] + '. ' + out['estimator'] + '.', '', '| P | arm (view) | ' + ' | '.join(f"{k} ({'cross' if k in cr else 'same'})" for k in disp) + ' | parity contrast [pooled] |',
         '|---|---|' + '---|' * (len(disp) + 1)]
    for a in out['arms']:
        o.append(f"| {a['P']} | {a['family']} | " + ' | '.join(c(a['q'][k][0]) for k in disp) + f" | {c(a['parity_contrast'][0])} |")
    (dest / 'e3_short.md').write_text('\n'.join(o) + '\n'); print('\n'.join(o)); return out


def stage_spatial(out, view, dest, jobs=1, nboot=400):
    """N14 descriptive view (wsp.py r2 on the view), the N14b group comparison of I(R), I_conn(R), S(k) for every arm
    (sgr_post.analyse on OUT -> dest/sgr.json, .md) and the short-distance parity table with the group estimator."""
    wsp = _wsp(); SP = _sgr_post(); SP.verify_lock(out)   # before any truth file is read (audit MINOR 4)
    if not view.exists():
        build_view(out, view)
    wsp.main(['run', '--out-dirs', str(view), '--dest', str(dest), '--jobs', str(jobs), '--nboot', str(nboot)])
    dest.mkdir(parents=True, exist_ok=True); res = SP.analyse(out, max(nboot, 200)); (dest / 'sgr.json').write_text(json.dumps(res, indent=1, default=_f)); (dest / 'sgr.md').write_text(SP.report(res))
    if not res['identity_ok']:
        raise RuntimeError(f"group record identity check failed: {res['identity_maxrel']}")
    return stage_short(view, dest, wsp)


# ------------------------------------------------------------------------------------------------ figure

PLOT_ARMS = ('intact', 'cut-rep', 'cut-prev', 'AR1-RF5')   # bottom row: the four arms the question is about (fixed colour order)


def stage_plot(out, dest):
    """Two rows of small multiples (one column per period). Top: E_m2_phase of every arm (one neutral colour; seed
    points, seed mean bar; open marker = stationarity not established; the primary arms in the categorical colours).
    Bottom: short-distance log ratio g_model(d) / g_ref(d) per displacement for PLOT_ARMS (window, seed mean, pooled
    interval); the partial cuts are in the tables only (more series would need more than the fixed colour slots)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    res = json.loads((out / 'e3_score.json').read_text()); sh = json.loads((dest / 'e3_short.json').read_text())
    arms = list(res['arms']); views = {res['arms'][a]['view']: a for a in arms}; low = [a for a in PLOT_ARMS if a in arms]
    INK, MUTED, GRID = '#0b0b0b', '#52514e', '#d9d8d2'; Ps = sorted(res['P'], key=int)
    col = dict(zip(PLOT_ARMS, ('#2a78d6', '#eb6834', '#1baf7a', '#eda100'))); mk = dict(zip(PLOT_ARMS, ('o', 's', '^', 'D')))
    fig, ax = plt.subplots(2, len(Ps), figsize=(max(4.2 * len(Ps), 8.0), 6.4), squeeze=False, facecolor='#fcfcfb')
    for j, P in enumerate(Ps):
        a0 = ax[0, j]; U = res['P'][P]['units']
        for i, arm in enumerate(arms):
            us = [u for u in U.values() if u['arm'] == arm]; y = [u[EM]['point'] for u in us]; c = col.get(arm, MUTED); m = mk.get(arm, 'o')
            if not us:
                continue
            a0.scatter([i + 0.08 * (u['seed'] - 3.5) for u in us], y, s=22, color=c, marker=m, facecolors=[c if u['scored'] else 'none' for u in us], linewidths=1.1, zorder=3)
            a0.plot([i - 0.3, i + 0.3], [np.mean(y)] * 2, color=c, lw=2)
        a0.set_xticks(range(len(arms))); a0.set_xticklabels(arms, fontsize=7, color=INK, rotation=40, ha='right'); a0.set_yscale('log'); a0.set_title(f'P = {P}', fontsize=10, color=INK)
        a1 = ax[1, j]; ks = list(sh['displacements'])
        for i, arm in enumerate(low):
            A = next((a for a in sh['arms'] if views.get(a['family']) == arm and str(a['P']) == P), None)
            if A is None:
                continue
            x = np.arange(len(ks)) + 0.18 * (i - (len(low) - 1) / 2); m = np.array([np.nan if A['q'][k][0]['mean'] is None else A['q'][k][0]['mean'] for k in ks])
            lo = np.array([np.nan if A['q'][k][0].get('lo') is None else A['q'][k][0]['lo'] for k in ks], float); hi = np.array([np.nan if A['q'][k][0].get('hi') is None else A['q'][k][0]['hi'] for k in ks], float)
            a1.errorbar(x, m, yerr=[m - lo, hi - m], fmt=mk[arm], ms=5, color=col[arm], lw=1, capsize=0, label=arm)
        a1.axhline(0, color=MUTED, lw=0.8); a1.set_xticks(range(len(ks)))
        a1.set_xticklabels([f"({sh['displacements'][k][0]},{sh['displacements'][k][1]})\n{'cross' if k in sh['cross_colour'] else 'same'}" for k in ks], fontsize=8, color=INK)
        for a in (a0, a1):
            for s_ in ('top', 'right'):
                a.spines[s_].set_visible(False)
            a.grid(True, axis='y', color=GRID, lw=0.5); a.set_axisbelow(True); a.tick_params(colors=MUTED, labelcolor=INK)
    ax[0, 0].set_ylabel('E_m2_phase', color=INK); ax[1, 0].set_ylabel('log g_model(d) / g_ref(d)', color=INK)
    h, lb = ax[1, 0].get_legend_handles_labels(); fig.legend(h, lb, loc='lower center', ncol=max(len(low), 1), frameon=False, fontsize=8)
    fig.suptitle('Top: open marker = periodic stationarity not established. Bottom: window aggregate, seed mean, pooled interval.', fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97)); fig.savefig(dest / 'fig_e3.pdf'); fig.savefig(dest / 'fig_e3.png', dpi=110); print(dest / 'fig_e3.pdf')


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['score', 'view', 'spatial', 'plot']); ap.add_argument('--out', required=True)
    ap.add_argument('--view'); ap.add_argument('--dest'); ap.add_argument('--jobs', type=int, default=1); ap.add_argument('--nboot', type=int, default=400)
    a = ap.parse_args(argv); out = Path(a.out).resolve()
    view = Path(a.view).resolve() if a.view else out.parent / (out.name + '_VIEW'); dest = Path(a.dest).resolve() if a.dest else out.parent / (out.name + '_SPAT')
    if a.cmd == 'score':
        stage_score(out)
    elif a.cmd == 'view':
        build_view(out, view)
    elif a.cmd == 'spatial':
        stage_spatial(out, view, dest, a.jobs, a.nboot)
    else:
        stage_plot(out, dest)
    return 0


if __name__ == '__main__':
    sys.exit(main())
