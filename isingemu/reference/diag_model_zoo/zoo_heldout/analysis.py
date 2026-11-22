"""Final analysis of the held-out zoo (copy of zoo_primary/analysis.py): held-out replication of the primary zoo on a new
model zoo with the primary zoo's score and gate rules (gates 1 and 2 with identical thresholds; NN only). Differences,
all pre-registered: no gate 3 (the base checkpoint 101 is a reference model, not a zoo member), no gate 4 (no J050), a
descriptive dose-ladder table, and a descriptive pooled analysis of both zoos (pooled.py) that runs only if the primary
zoo's results_NN.json exists at analysis time.

One job (analysis_NN), the ONLY job of this study that reads large-size truth (role 'analysis'). Pre-registered rules:

E_L(model, t) = mean over the main truth cells at size L of |amp <m^2>_pred / <m^2>_true - 1| (E128 primary); nan if any
cell has no prediction (unresolved).
Gate set G_t = models with finite E128 AND finite S1 AND finite S2 (the scores compared by gate 1/gate 2). Spearman, its CI,
the CI of rho(S2) - rho(S1), and regret are computed on G_t only. If more than gates.max_unresolved (3) of the planned
models are outside G_t, or any planned job did not finish, the gates of that target are INCOMPLETE. S3/S4 are reported
on G_t intersected with their own finite sets. 'Unresolved = worst rank' is kept only as a descriptive sensitivity output.
  gate 1 (NN)  rho(S2,E128) >= rho_min, rho(S2) - rho(S1) >= margin, bootstrap lower bound of rho(S2) > rho(S1)
  gate 2 (NN)  E128(top-1 by S2) <= regret_max * min_G E128 and < E128(top-1 by S1) on G; and the same with top-1
             over ALL models with a finite score, where an unresolved selected model is a regret failure (both scores)
Bootstrap: models resampled with replacement within the set; truth and prediction chains resampled per cell (stratified).
The gate-3 and gate-4 code of the primary analysis (a3_3, paired_se, cal_replicates, shifted_E, the non-primary-target
branch of decide_target) is kept in this copy but is not reached with the held-out configuration (a3_3_base is null and
NN is the only target).
Legend: main = the calibration study using lib/legacy_core (its large-size truth cells are the "main truth cells").
"""
import json, math, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from .common import C, load_json, save_json, sha256, p3path
from . import models as Mo
from .jobs import truth_dir, tc_calibrate, tsm

SCORES = ('S1', 'S2', 'S3', 'S4')
warnings.filterwarnings('ignore', category=RuntimeWarning)


def worst(x):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), x, np.inf)


def spearman(a, b):
    """Spearman on the given entries; non-finite entries are ranked worst (only used for the descriptive sensitivity, or
    on sets that are finite by construction)."""
    ra, rb = rankdata(worst(a)), rankdata(worst(b))
    if len(ra) < 3 or ra.std() == 0 or rb.std() == 0:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def top_k(score, k):
    return list(np.argsort(worst(score), kind='stable')[:k])


def regret(score, E, k=1):
    E = np.asarray(E, float); best = np.nanmin(E) if np.isfinite(E).any() else float('nan')
    sel = top_k(score, k); v = float(np.mean(E[sel]))
    return dict(selected=[int(i) for i in sel], E=v, best=float(best), ratio=float(v / best) if best > 0 else float('nan'))


def regret_all(score, E, best):
    """top-1 over ALL models with a finite score (not only the gate set). An unresolved E128 of the selected model is
    a regret failure. `best` = min E128 over the gate set."""
    score = np.asarray(score, float); E = np.asarray(E, float); fin = np.flatnonzero(np.isfinite(score))
    if not len(fin):
        return dict(selected=None, E=float('nan'), ratio=float('nan'), resolved=False, failure=True, reason='no finite score')
    i = int(fin[np.argmin(score[fin])]); e = float(E[i]); ok = bool(np.isfinite(e))
    ratio = float(e / best) if ok and best > 0 else float('nan')
    return dict(selected=i, E=e, ratio=ratio, resolved=ok, failure=not ok, reason=None if ok else 'selected model unresolved (E128 nan)')


def gate_set(S, E):
    """Indices with finite E and finite S1 and S2."""
    return np.flatnonzero(np.isfinite(E) & np.isfinite(S['S1']) & np.isfinite(S['S2']))


# ------------------------------------------------------------------------------------------------ errors

def load_truth(cfg, t, L):
    z = np.load(truth_dir(cfg) / f'tlarge_{t}_L{L}.npz')
    return {k: np.asarray(z[k]) for k in z.files}


def load_pred(out, mid, t, L):
    f = out / f'eval_{mid}_{t}_L{L}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    return {k: np.asarray(z[k]) for k in z.files}


def cell_errors(pm2, pm4, amp, valid, tm2, tm4):
    p2 = np.nanmean(pm2, -1) * amp; t2 = tm2.mean(-1)
    rel = p2 / t2 - 1
    dU = (1 - np.nanmean(pm4, -1) / (3 * np.nanmean(pm2, -1) ** 2)) - (1 - tm4.mean(-1) / (3 * t2 ** 2))
    bad = ~np.asarray(valid, bool) | ~np.isfinite(rel) | ~np.isfinite(amp)
    return np.where(bad, np.nan, rel), np.where(bad, np.nan, dU)


def agg(x):
    """Mean |x| over cells; nan if any cell is unresolved."""
    x = np.asarray(x, float)
    return float(np.mean(np.abs(x))) if len(x) and np.isfinite(x).all() else float('nan')


def errors_table(cfg, out, ids, t, L, truth):
    rows = {}
    for mid in ids:
        p = load_pred(out, mid, t, L)
        if p is None:
            rows[mid] = dict(E=float('nan'), EU=float('nan'), present=False); continue
        if not np.allclose(p['T'], truth['T'], rtol=0, atol=1e-9):
            raise ValueError(f'evaluation temperatures of {mid} differ from the truth cells')
        rel, dU = cell_errors(p['m2c'], p['m4c'], float(p['amp']), p['valid'], truth['truth_m2c'], truth['truth_m4c'])
        rows[mid] = dict(E=agg(rel), EU=agg(dU), present=True, rel=rel.tolist(), dU=dU.tolist(), T_in=p['T_in'].tolist(),
                         max_rank_rhat=float(np.nanmax(p['rank_rhat_m2'])) if np.isfinite(p['rank_rhat_m2']).any() else None,
                         min_bulk_ess=float(np.nanmin(p['bulk_ess_m2'])) if np.isfinite(p['bulk_ess_m2']).any() else None)
    return rows


# ------------------------------------------------------------------------------------------------ bootstrap

def boot_E(cfg, out, ids, t, L, truth, B, rng):
    """[B, models] draws of E_L: truth chains (shared by all models in a draw) and prediction chains resampled per cell."""
    preds = [load_pred(out, mid, t, L) for mid in ids]; tm2, tm4 = truth['truth_m2c'], truth['truth_m4c']
    nC, ch = tm2.shape; draws = np.full((B, len(ids)), np.nan)
    for b in range(B):
        ti = np.stack([C.boot_idx(ch, 1, rng)[0] for _ in range(nC)])
        bt2, bt4 = np.take_along_axis(tm2, ti, -1), np.take_along_axis(tm4, ti, -1)
        for j, p in enumerate(preds):
            if p is None:
                continue
            pc = p['m2c'].shape[-1]; pi = np.stack([C.boot_idx(pc, 1, rng)[0] for _ in range(nC)])
            rel, _ = cell_errors(np.take_along_axis(p['m2c'], pi, -1), np.take_along_axis(p['m4c'], pi, -1), float(p['amp']), p['valid'], bt2, bt4)
            draws[b, j] = agg(rel)
    return draws


def rank_boot(S, Eb, idx, rng, keys):
    """Bootstrap of Spearman(S_k, E) and of rho(S2) - rho(S1), models resampled within `idx`."""
    B = Eb.shape[0]; out = {k: np.full(B, np.nan) for k in keys}; idx = np.asarray(idx)
    if len(idx) < 3:
        return out
    for b in range(B):
        ix = idx[rng.integers(0, len(idx), len(idx))]
        for k in keys:
            out[k][b] = spearman(S[k][ix], Eb[b, ix])
    return out


def ci(v, level):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v):
        return [float('nan'), float('nan')]
    return [float(np.quantile(v, (1 - level) / 2)), float(np.quantile(v, 1 - (1 - level) / 2))]


# ------------------------------------------------------------------------------------------------ decision

def decide_target(cfg, ids, S, E, Eb, complete, t, primary, rng):
    """S: {score: array over ids}; E: array (nan = unresolved); Eb: [B, ids] chain-bootstrap draws."""
    g = cfg['gates']; S = {k: np.asarray(S[k], float) for k in SCORES}; E = np.asarray(E, float)
    G = gate_set(S, E); n_out = len(ids) - len(G)
    res = dict(target=t, complete=complete, n_models=len(ids), gate_set=[ids[i] for i in G], n_gate_set=int(len(G)),
               n_unresolved=int(n_out), max_unresolved=g['max_unresolved'],
               failures=dict(E128_nonfinite=[ids[i] for i in np.flatnonzero(~np.isfinite(E))],
                             **{f'{k}_nonfinite': [ids[i] for i in np.flatnonzero(~np.isfinite(S[k]))] for k in SCORES}))
    # point estimates on G (S1, S2) and on G with finite S3/S4 (descriptive)
    sets = {k: G if k in ('S1', 'S2') else G[np.isfinite(S[k][G])] for k in SCORES}
    res['spearman'] = {k: spearman(S[k][sets[k]], E[sets[k]]) for k in SCORES}
    res['spearman_n'] = {k: int(len(sets[k])) for k in SCORES}
    rb = rank_boot(S, Eb, G, rng, ('S1', 'S2'))
    for k in ('S3', 'S4'):
        rb[k] = rank_boot(S, Eb, sets[k], rng, (k,))[k]
    res['spearman_ci'] = {k: ci(rb[k], g['ci']) for k in SCORES}
    res['rho_S2_minus_S1'] = res['spearman']['S2'] - res['spearman']['S1']
    res['rho_S2_minus_S1_ci'] = ci(rb['S2'] - rb['S1'], g['ci'])
    res['regret'] = {}
    for k in SCORES:
        Sk = sets[k]
        res['regret'][k] = dict(top1=regret(S[k][Sk], E[Sk], 1), top3=regret(S[k][Sk], E[Sk], 3)) if len(Sk) else None
        if len(Sk):
            for r in res['regret'][k].values():
                r['selected'] = [ids[Sk[i]] for i in r['selected']]
    bestG = float(np.min(E[G])) if len(G) else float('nan')
    res['regret_all'] = {k: regret_all(S[k], E, bestG) for k in SCORES}
    for r in res['regret_all'].values():
        if r['selected'] is not None:
            r['selected'] = ids[r['selected']]
    res['regret']['random_mean_ratio'] = float(np.mean(E[G]) / np.min(E[G])) if len(G) and np.min(E[G]) > 0 else None
    # descriptive sensitivity: unresolved ranked worst, all planned models
    res['sensitivity_worst_rank'] = {k: spearman(S[k], worst(E)) for k in SCORES}
    ok = complete and n_out <= g['max_unresolved'] and len(G) >= 3
    reason = None if ok else ('planned jobs missing' if not complete else f'{n_out} models unresolved (> {g["max_unresolved"]})' if n_out > g['max_unresolved'] else 'fewer than 3 models in the gate set')
    if not ok:
        res['gate_status'] = 'INCOMPLETE'; res['incomplete_reason'] = reason
        res.update(A3_1='INCOMPLETE', A3_2='INCOMPLETE') if primary else res.update(A3_4='INCOMPLETE')
        return res
    res['gate_status'] = 'COMPUTED'
    r1, r2 = res['spearman']['S1'], res['spearman']['S2']
    if primary:
        c = dict(rho_S2=r2, rho_S1=r1, rho_S2_ge_min=bool(r2 >= g['rho_min']), margin_ok=bool(r2 - r1 >= g['margin']),
                 ci_low_S2=res['spearman_ci']['S2'][0], ci_low_above_rho_S1=bool(res['spearman_ci']['S2'][0] > r1))
        c['passed'] = bool(c['rho_S2_ge_min'] and c['margin_ok'] and c['ci_low_above_rho_S1'])
        res['A3_1'] = c
        t2, t1 = res['regret']['S2']['top1'], res['regret']['S1']['top1']
        a2, a1 = res['regret_all']['S2'], res['regret_all']['S1']
        c2 = dict(E_top1_S2=t2['E'], E_best=t2['best'], ratio=t2['ratio'], E_top1_S1=t1['E'],
                  within_regret=bool(t2['ratio'] <= g['regret_max']), beats_S1=bool(t2['E'] < t1['E']),
                  all_top1_S2=a2['selected'], all_E_top1_S2=a2['E'], all_ratio_S2=a2['ratio'], all_failure_S2=a2['failure'],
                  all_top1_S1=a1['selected'], all_E_top1_S1=a1['E'], all_ratio_S1=a1['ratio'], all_failure_S1=a1['failure'])
        # same rule for both scores: an unresolved selection is a regret failure (worse than any resolved selection)
        c2['all_within_regret'] = bool(not a2['failure'] and a2['ratio'] <= g['regret_max'])
        c2['all_beats_S1'] = bool(not a2['failure'] and (a1['failure'] or a2['E'] < a1['E']))
        c2['passed'] = bool(c2['within_regret'] and c2['beats_S1'] and c2['all_within_regret'] and c2['all_beats_S1'])
        res['A3_2'] = c2
    else:
        res['A3_4'] = dict(rho_S2=r2, rho_S1=r1, passed=bool(np.isfinite(r2) and np.isfinite(r1) and r2 > r1 and r2 > 0))
    return res


# ------------------------------------------------------------------------------------------------ gate 3 calibration noise

def shifted_E(logm, Tin, Tin_b, amp_b, logm_true):
    """E re-evaluated at moved input temperatures by the local slope of the model's own prediction across its cells.
    logm: log<m^2>_pred (without amplitude) per cell at Tin; Tin_b, amp_b: recomputed calibration; logm_true per cell."""
    logm, Tin, Tin_b, logm_true = [np.asarray(v, float) for v in (logm, Tin, Tin_b, logm_true)]
    if len(Tin) < 2 or not (np.isfinite(logm).all() and np.isfinite(Tin).all()) or len(np.unique(Tin)) < len(Tin):
        return float('nan')
    slope = np.gradient(logm, Tin)
    rel = np.exp(logm + slope * (Tin_b - Tin) + np.log(amp_b) - logm_true) - 1
    return agg(rel)


def cal_replicates(cfg, out, mid, t, L, truth):
    """E_L of model `mid` for each of its E64 bootstrap replicates (nan where the replicate gives no calibration)."""
    p = load_pred(out, mid, t, L); fe, fw, fc = out / f'ecal_{mid}.json', out / f'wide_{mid}.npz', out / f'cal_{mid}_{t}.json'
    if p is None or not (fe.exists() and fw.exists() and fc.exists()):
        return np.array([])
    ec = load_json(fe); cal = load_json(fc); wd = np.load(fw); ts, _ = tsm(cfg, t)
    T = cal['eval'][str(L)]['T']; logm = np.log(np.nanmean(p['m2c'], -1)); logm_true = np.log(truth['truth_m2c'].mean(-1))
    out_ = []
    for tce in ec.get('E64_boot', []):
        if tce is None or not np.isfinite(tce):
            out_.append(np.nan); continue
        tin_b, amp_b = tc_calibrate(wd['T_wide'], wd['wide_L16_m2c'], wd['wide_L16_m4c'], ts['T_fine'], ts['fine_L16_m2c'], ts['fine_L16_m4c'], cal['tc'], tce, T)
        out_.append(shifted_E(logm, p['T_in'], tin_b, amp_b, logm_true) if np.isfinite(tin_b).all() else np.nan)
    return np.array(out_, float)


def paired_se(Eb_x, Eb_base, Ec_x, Ec_base):
    """sqrt(SE_chain^2 + SE_cal^2) of E_x - E_base. Eb_*: paired chain-bootstrap draws (same truth resample per draw);
    Ec_*: calibration replicates (paired by index; independent models)."""
    d = np.asarray(Eb_x, float) - np.asarray(Eb_base, float); d = d[np.isfinite(d)]
    se_chain = float(np.std(d, ddof=1)) if len(d) > 1 else float('nan')
    n = min(len(Ec_x), len(Ec_base)); dc = (np.asarray(Ec_x[:n], float) - np.asarray(Ec_base[:n], float))
    nan_frac = float(np.mean(~np.isfinite(dc))) if n else float('nan'); dc = dc[np.isfinite(dc)]
    se_cal = float(np.std(dc, ddof=1)) if len(dc) > 1 else float('nan')
    return dict(se_chain=se_chain, se_cal=se_cal, se_cal_nan_frac=nan_frac, se_cal_n=int(len(dc)), se=float(math.sqrt(se_chain ** 2 + se_cal ** 2)) if np.isfinite(se_chain) and np.isfinite(se_cal) else float('nan'))


def a3_3(cfg, ids, E, Eb, complete, cal_reps):
    """Interventions on the base checkpoint vs the base: E128 ratios at equal dNLL and control checks."""
    g = cfg['gates']; ms = {m['id']: m for m in Mo.models(cfg)}; base = cfg['a3_3_base']; ib = ids.index(base)
    rows = {}
    for j, mid in enumerate(ids):
        m = ms[mid]
        if m['kind'] not in ('intervention', 'wholelattice'):
            continue
        d = E[j] - E[ib]; se = paired_se(Eb[:, j], Eb[:, ib], cal_reps.get(mid, np.array([])), cal_reps.get(base, np.array([])))
        rows[mid] = dict(kind=m['kind'], direction=m.get('direction', 'wholelattice'), level=m.get('target', m.get('clock_factor')),
                         E=float(E[j]), E_base=float(E[ib]), ratio_to_base=float(E[j] / E[ib]) if np.isfinite(E[j]) and E[ib] > 0 else None,
                         diff=float(d) if np.isfinite(d) else None, **se,
                         control=bool(m['kind'] == 'wholelattice' or m.get('direction') == 'thermal'),
                         within_noise=bool(np.isfinite(d) and np.isfinite(se['se']) and abs(d) <= g['se_mult'] * se['se']))
    levels = sorted({r['level'] for r in rows.values() if r['kind'] == 'intervention'})
    same = {}
    for lv in levels:
        sel = {r['direction']: r['E'] for r in rows.values() if r['kind'] == 'intervention' and r['level'] == lv}
        v = list(sel.values())
        same[str(lv)] = dict(E=sel, max_over_min=float(max(v) / min(v)) if v and all(np.isfinite(v)) and min(v) > 0 else None)
    ctrl = [r for r in rows.values() if r['control']]
    out = dict(rows=rows, same_dnll=same)
    out['controls_within_noise'] = 'INCOMPLETE' if not complete or any(r['diff'] is None or not np.isfinite(r['se']) for r in ctrl) \
        else bool(ctrl and all(r['within_noise'] for r in ctrl))
    return out


# ------------------------------------------------------------------------------------------------ job

def main(cfg, out, t):
    from .common import role
    if role() != 'analysis':
        raise PermissionError('analysis must run with role analysis')
    if t not in cfg['targets']:
        raise ValueError(t)
    ids = [m['id'] for m in Mo.models(cfg)]; root = out.parent; st = root / 'state'; primary = t == cfg['primary_target']
    fs = out / f'scores_{t}.json'; lock = st / f'scores_{t}.done'
    if not fs.exists():
        raise FileNotFoundError(f'scores_{t}.json missing')
    if not lock.exists():
        raise FileNotFoundError(f'scores lock {lock} missing: refuse to read truth without a locked score file')
    want = json.loads(lock.read_text()).get('lock_sha256')
    if not want or want != sha256(fs):
        raise ValueError(f'scores_{t}.json does not match its lock')
    sj = load_json(fs); scores = sj['rows']
    rng = np.random.default_rng(np.random.SeedSequence([cfg['root_seed'], 3, 3, list(cfg['targets']).index(t)]))
    res = dict(config=cfg['name'], target=t, scores_lock=want, truth_files={})
    tr = {}; errs = {}
    for L in cfg['eval_sizes']:
        tr[L] = load_truth(cfg, t, L); res['truth_files'][f'{t}_L{L}'] = sha256(truth_dir(cfg) / f'tlarge_{t}_L{L}.npz')
        errs[L] = errors_table(cfg, out, ids, t, L, tr[L])
    Ld = cfg['decision_size']; L1 = cfg['eval_sizes'][0]; E = np.array([errs[Ld][m]['E'] for m in ids])
    complete = bool(sj['all_complete'] and all(errs[L][m]['present'] for L in cfg['eval_sizes'] for m in ids))
    Eb = boot_E(cfg, out, ids, t, Ld, tr[Ld], cfg['bootstrap_rank'], rng)
    S = {k: np.array([scores[m][k] for m in ids], float) for k in SCORES}
    dec = decide_target(cfg, ids, S, E, Eb, complete, t, primary, rng)
    if primary and cfg.get('a3_3_base') in ids:      # the primary zoo only; in the held-out zoo the base checkpoint is not a zoo member
        ms = {m['id']: m for m in Mo.models(cfg)}
        need = [cfg['a3_3_base']] + [m for m in ids if ms[m]['kind'] in ('intervention', 'wholelattice')]
        dec['A3_3'] = a3_3(cfg, ids, E, Eb, complete, {m: cal_replicates(cfg, out, m, t, Ld, tr[Ld]) for m in need})
    dec['dose_ladder'] = dose_ladder(cfg, out, ids, E, Eb, S)
    nat = np.array([i for i, m in enumerate(Mo.models(cfg)) if m['kind'] in ('natural', 'existing')])
    G = np.array([ids.index(m) for m in dec['gate_set']], int)
    natG = np.intersect1d(nat, G)
    E64 = np.array([errs[L1][m]['E'] for m in ids]); EU = np.array([errs[Ld][m]['EU'] for m in ids])
    dec['descriptive'] = dict(
        spearman_natural_only_gate_set={k: spearman(S[k][natG], E[natG]) for k in ('S1', 'S2')},
        spearman_E64_gate_set={k: spearman(S[k][G], E64[G]) for k in ('S1', 'S2')},
        spearman_U4_L128_gate_set={k: spearman(S[k][G], EU[G]) for k in ('S1', 'S2')},
        noise_floor_replica_E=agg(tr[Ld]['replica_m2c'].mean(-1) / tr[Ld]['truth_m2c'].mean(-1) - 1),
        S5_value_log_ratio_median=float(np.nanmedian(np.abs(np.log(
            np.array([scores[m].get('S2_rms_dlogm2') or np.nan for m in ids], float) * (Ld / cfg['s2_size']) ** (1 / sj['nu_hat']) / E)))),
        truth_unmixed_cells=int(np.sum((tr[Ld]['truth_rhat_m2'] >= cfg['mixing']['rhat_max']) | (tr[Ld]['truth_ess_m2'] < cfg['mixing']['ess_min']))))
    dec['models'] = {m: dict(**{k: scores[m][k] for k in SCORES + ('S5',)}, E128=errs[Ld][m]['E'], EU128=errs[Ld][m]['EU'],
                             E64=errs[L1][m]['E'], EU64=errs[L1][m]['EU'],
                             E_boot_sd=float(np.nanstd(Eb[:, i])) if np.isfinite(Eb[:, i]).sum() > 1 else None,
                             cells128=errs[Ld][m].get('rel')) for i, m in enumerate(ids)}
    res.update(dec)
    save_json(root / f'results_{t}.json', res)
    if primary and cfg.get('pooled'):
        from .pooled import run_pooled
        try:                      # the descriptive pooled analysis can never fail the gate job (results are saved above)
            run_pooled(cfg, root, t)
        except Exception as exc:  # noqa: BLE001
            save_json(root / f'pooled_{t}.json', dict(target=t, descriptive_only=True, status='ERROR', error=repr(exc),
                                                      note='re-run by hand later (job pooled_NN)'))
    combine(cfg, root, ids)
    return res


def dose_ladder(cfg, out, ids, E, Eb, S):
    """Descriptive: E128, S1, S2 and the held-out dNLL (paired SE, tune/heldout status) of every intervention model,
    ordered by direction and dose. The base checkpoint is not in the held-out zoo; the comparison with it (and with the primary zoo's doses
    0.01/0.03, 1.1/1.3) is in the pooled analysis when the primary zoo's results exist."""
    rows = {}
    for i, m in enumerate(Mo.models(cfg)):
        if m['kind'] not in ('intervention', 'wholelattice'):
            continue
        f = out / f"nll_{m['id']}.json"; iv = load_json(f).get('intervention', {}) if f.exists() else {}
        rows[m['id']] = dict(direction=m.get('direction', 'wholelattice'), dose=m.get('target', m.get('clock_factor')), E128=float(E[i]),
                             E128_boot_sd=float(np.nanstd(Eb[:, i])) if np.isfinite(Eb[:, i]).sum() > 1 else None,
                             S1=float(S['S1'][i]), S2=float(S['S2'][i]), strength=iv.get('strength', iv.get('stay')),
                             heldout_delta_nll=iv.get('heldout_delta_nll'), heldout_paired_se=iv.get('heldout_paired_se'),
                             tune_status=iv.get('tune_status'), heldout_status=iv.get('heldout_status'))
    return dict(rows=dict(sorted(rows.items(), key=lambda kv: (kv[1]['direction'], kv[1]['dose']))))


def verdict_of(p):
    a1, a2 = (p or {}).get('A3_1'), (p or {}).get('A3_2')
    if not isinstance(a1, dict) or not isinstance(a2, dict):
        return 'INCOMPLETE'
    if a1['passed'] and a2['passed']:
        return 'SCORE_SELECTS'
    return 'PARTIAL' if (a1['passed'] or a2['passed']) else 'NOT_CONFIRMED'


def combine(cfg, root, ids):
    per = {t: load_json(root / f'results_{t}.json') for t in cfg['targets'] if (root / f'results_{t}.json').exists()}
    res = dict(config=cfg['name'], verdict=verdict_of(per.get(cfg['primary_target'])), targets=per,
               pending=[t for t in cfg['targets'] if t not in per])
    save_json(root / 'results.json', res)
