"""Final analysis of the recalibration study (role 'analysis'; the only job of this study that reads E128_A, the primary zoo
results or large-size truth).

Question: does S2 still rank E128 when S2 is computed with a calibration (B) that is independent of the calibration (A)
that E128 was computed with?
  rho_B = Spearman(S2_B, E128_A) on the gate set G = models with finite S2_B, E128_A and S1 (the primary zoo, 39 models).
  rule 1  ROBUST                 rho_B >= 0.50 and the bootstrap 95% CI lower bound of rho_B >= 0.25
         NO_INDEPENDENT_SIGNAL  rho_B < 0.25
         PARTIAL                otherwise
         (thresholds fixed before any result of this study)
  rule 2  PASS iff the 95% CI lower bound of rho_B - rho(S1, E128_A) > 0
  INCOMPLETE (both) if more than 3 models are outside G (calibration B unresolved), any planned job did not finish, or |G| < 3.
Bootstrap (2,000 draws): models resampled with replacement within G; E128_A redrawn per draw by the primary zoo chain bootstrap
(zoo_primary/analysis.py::boot_E: truth chains shared by all models of a draw, prediction chains resampled per cell, stratified);
S2_B redrawn per draw by resampling its own L24 rollout chains per cell (stratified, calib.boot_idx). S1 is fixed (as in the primary zoo).
E128_A is recomputed from the primary zoo's eval files and the truth with the primary-zoo functions and must equal the
primary zoo's results_NN.json.
The CI is conditional on the single draw of calibration B (calibration-B noise of S2_B between models is not re-drawn).
Secondary, descriptive only: E128_B (the recalibration study's own L128 rollouts with calibration B, same error definition) gives
rho'(S2_A, E128_B), the same-calibration rho(S2_B, E128_B) (= the primary zoo's shared condition), test-retest rho(S2_A, S2_B) and
rho(E128_A, E128_B), and the attenuation-corrected rho_B / sqrt(rho_SS * rho_EE). The primary decision never uses E128_B.
Zoo keys / stream labels: 'a3' = primary zoo (calibration A), 'a3b' = held-out zoo, 'a3c' = this study (calibration B)."""
import json, math, warnings
import numpy as np
from .common import C, load_json, save_json, sha256, p3path, stream, role
from .jobs import models, zoo_cfg, zoo_pkg, active_zoos
from .scores import s2_inputs
from zoo_primary.analysis import spearman, regret, regret_all, ci, boot_E, errors_table, load_truth
from zoo_primary.scores import score_S2
from zoo_primary.jobs import truth_dir

warnings.filterwarnings('ignore', category=RuntimeWarning)


# ------------------------------------------------------------------------------------------------ decision (pure)

def classify(rho_B, ci_low_B, diff_ci_low, n_out, complete, n_G, g):
    """Pre-registered labels. g: cfg['gates_a3c'] (robust_rho, robust_ci_low, no_signal_rho, max_unresolved)."""
    if not complete:
        return dict(status='INCOMPLETE', reason='planned jobs missing', A3c_1='INCOMPLETE', A3c_2='INCOMPLETE')
    if n_out > g['max_unresolved']:
        return dict(status='INCOMPLETE', reason=f'{n_out} models outside the gate set (> {g["max_unresolved"]})', A3c_1='INCOMPLETE', A3c_2='INCOMPLETE')
    if n_G < 3 or not np.isfinite(rho_B):
        return dict(status='INCOMPLETE', reason='fewer than 3 models in the gate set or rho_B not finite', A3c_1='INCOMPLETE', A3c_2='INCOMPLETE')
    if rho_B >= g['robust_rho'] and np.isfinite(ci_low_B) and ci_low_B >= g['robust_ci_low']:
        a1 = 'ROBUST'
    elif rho_B < g['no_signal_rho']:
        a1 = 'NO_INDEPENDENT_SIGNAL'
    else:
        a1 = 'PARTIAL'
    a2 = 'PASS' if np.isfinite(diff_ci_low) and diff_ci_low > 0 else 'FAIL'
    return dict(status='COMPUTED', reason=None, A3c_1=a1, A3c_2=a2)


def rank_boot(S2b, S1, Eb, G, rng):
    """Per draw b: models resampled within G; rho_B(b) = Spearman(S2b[b], Eb[b]), rho_S1(b) = Spearman(S1, Eb[b]).
    S2b, Eb: [B, models]; S1: [models]."""
    B = Eb.shape[0]; rB, r1 = np.full(B, np.nan), np.full(B, np.nan); G = np.asarray(G)
    if len(G) < 3:
        return rB, r1
    for b in range(B):
        ix = G[rng.integers(0, len(G), len(G))]
        rB[b] = spearman(S2b[b, ix], Eb[b, ix]); r1[b] = spearman(S1[ix], Eb[b, ix])
    return rB, r1


def s2_boot(cfg, out, ids, t, B, rng):
    """[B, models] S2_B with the model's own L24 rollout chains resampled per cell (stratified thirds, calib.boot_idx)."""
    sc = cfg['scores']; res = np.full((B, len(ids)), np.nan)
    for j, mid in enumerate(ids):
        d = s2_inputs(cfg, out, mid, t)
        if d is None or d['amp'] is None:
            continue
        m2, m4 = d['m2c'], d['m4c']; nC, ch = m2.shape; la = math.log(d['amp']) if d['amp'] > 0 else np.nan
        for b in range(B):
            pi = np.stack([C.boot_idx(ch, 1, rng)[0] for _ in range(nC)])
            b2, b4 = np.take_along_axis(m2, pi, -1), np.take_along_axis(m4, pi, -1)
            Up = C.cell_U(b2, b4); Mp = np.log(np.nanmean(b2, -1)) + la
            res[b, j] = score_S2(Up, Mp, d['Ut'], d['Mt'], sc['su'], sc['sm'], sc['min_valid_frac'])[0]
    return res


def _desc(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else None, median=float(np.median(x)),
                q025=float(np.quantile(x, .025)), q975=float(np.quantile(x, .975)), max_abs=float(np.max(np.abs(x))))


# ------------------------------------------------------------------------------------------------ primary-zoo inputs (analysis only)

def a3_inputs(cfg, zoo, ids, t, L):
    """E128_A (recomputed and checked against the zoo's results file), S1, S2_A and calibration A summaries."""
    z = cfg['zoos'][zoo]; zc = zoo_cfg(cfg, zoo); mdir = p3path(z['model_dir'])
    res = load_json(p3path(z['results'].format(target=t)))
    if res.get('target') != t:
        raise ValueError(f'{zoo} results file is not for target {t}')
    fs = p3path(z['scores'].format(target=t)); lk = load_json(p3path(z['scores_lock'].format(target=t)))
    lock_ok = bool(lk.get('lock_sha256') == sha256(fs) == res.get('scores_lock'))
    truth = load_truth(zc, t, L); tsha = sha256(truth_dir(zc) / f'tlarge_{t}_L{L}.npz')
    if res['truth_files'].get(f'{t}_L{L}') != tsha:
        raise ValueError(f'{zoo}: truth file differs from the one its analysis used')
    errs = errors_table(zc, mdir, ids, t, L, truth); E = np.array([errs[m]['E'] for m in ids], float)
    Eres = np.array([res['models'][m]['E128'] for m in ids], float)
    same = np.all((np.isnan(E) & np.isnan(Eres)) | (np.abs(E - Eres) <= 1e-12))
    if not same:
        raise ValueError(f'{zoo}: E128 recomputed from eval files differs from results file')
    S1 = np.array([res['models'][m]['S1'] for m in ids], float); S2A = np.array([res['models'][m]['S2'] for m in ids], float)
    sA = load_json(fs)['rows']
    S2A_dU = np.array([sA[m].get('S2_rms_dU') or np.nan for m in ids], float); S2A_dM = np.array([sA[m].get('S2_rms_dlogm2') or np.nan for m in ids], float)
    E64A, sdA, c0A, ampA = [], [], [], []
    for m in ids:
        e = load_json(mdir / f'ecal_{m}.json'); E64A.append(np.nan if e['E64'] is None else e['E64']); sdA.append(e['boot_sd']['E64'])
        c0A.append(load_json(mdir / f'wide_{m}.json')['c0']); a = sA[m].get('amp'); ampA.append(np.nan if a is None else a)
    complete = bool(all(errs[m]['present'] for m in ids))
    kinds = {m['id']: m['kind'] for m in zoo_cfg(cfg, zoo)['models']}
    return dict(zc=zc, mdir=mdir, truth=truth, truth_sha256=tsha, E=E, S1=S1, S2A=S2A, S2A_dU=S2A_dU, S2A_dM=S2A_dM,
                E64A=np.array(E64A, float), E64A_sd=np.array(sdA, float), c0A=np.array(c0A, float), ampA=np.array(ampA, float),
                complete=complete, a3_scores_lock_ok=lock_ok, results_sha256=sha256(p3path(z['results'].format(target=t))), kinds=kinds)


def zoo_analysis(cfg, out, zoo, t, sB, rng):
    g = cfg['gates_a3c']; L = cfg['decision_size']; B = cfg['analysis']['bootstrap_rank']
    ids = [m for m, z in models(cfg) if z == zoo]; A = a3_inputs(cfg, zoo, ids, t, L); rows = sB['rows']
    S2B = np.array([rows[m]['S2_B'] for m in ids], float); E = A['E']; S1 = A['S1']
    S2B_dU = np.array([rows[m].get('S2_B_rms_dU') or np.nan for m in ids], float)
    S2B_dM = np.array([rows[m].get('S2_B_rms_dlogm2') or np.nan for m in ids], float)
    G = np.flatnonzero(np.isfinite(S2B) & np.isfinite(E) & np.isfinite(S1)); n_out = len(ids) - len(G)
    complete = bool(sB['all_complete'] and A['complete'] and all(rows[m]['complete_inputs'] for m in ids))
    Eb = boot_E(A['zc'], A['mdir'], ids, t, L, A['truth'], B, rng)
    S2b = s2_boot(cfg, out, ids, t, B, rng) if cfg['analysis'].get('s2_chain_boot', True) else np.tile(S2B, (B, 1))
    rB_b, r1_b = rank_boot(S2b, S1, Eb, G, rng)
    rA_b, _ = rank_boot(np.tile(A['S2A'], (B, 1)), S1, Eb, G, np.random.default_rng(stream(cfg, 'analysis_A', zoo)))
    rho_B = spearman(S2B[G], E[G]) if len(G) >= 3 else float('nan'); rho_S1 = spearman(S1[G], E[G]) if len(G) >= 3 else float('nan')
    rho_A = spearman(A['S2A'][G], E[G]) if len(G) >= 3 else float('nan')
    ciB = ci(rB_b, cfg['analysis']['ci']); ciD = ci(rB_b - r1_b, cfg['analysis']['ci'])
    lab = classify(rho_B, ciB[0], ciD[0], n_out, complete, len(G), g)
    # primary-zoo-style CI (S2_B fixed, only models + E chains resampled): descriptive sensitivity
    rB_fixed, _ = rank_boot(np.tile(S2B, (B, 1)), S1, Eb, G, np.random.default_rng(stream(cfg, 'analysis_fixed', zoo)))
    kinds = A['kinds']; nat = np.array([i for i in G if kinds[ids[i]] in ('natural', 'existing')], int)
    itv = np.array([i for i in G if kinds[ids[i]] in ('intervention', 'wholelattice')], int)
    both = np.flatnonzero(np.isfinite(S2B) & np.isfinite(A['S2A']))
    bestG = float(np.min(E[G])) if len(G) else float('nan')
    r_top = regret(S2B[G], E[G], 1) if len(G) else None
    if r_top:
        r_top['selected'] = [ids[G[i]] for i in r_top['selected']]
    r_all = regret_all(S2B, E, bestG)
    if r_all['selected'] is not None:
        r_all['selected'] = ids[r_all['selected']]
    E64B = np.array([np.nan if rows[m].get('E64_B') is None else rows[m]['E64_B'] for m in ids], float)
    sdB = np.array([rows[m].get('E64_B_boot_sd', np.nan) for m in ids], float)
    c0B = np.array([rows[m].get('c0_B', np.nan) for m in ids], float)
    ampB = np.array([np.nan if rows[m].get('amp_B') is None else rows[m]['amp_B'] for m in ids], float)
    dE64 = E64B - A['E64A']
    # ---- secondary (descriptive): E128_B from this study's own L128 rollouts
    EBt = errors_table(cfg, out, ids, t, L, A['truth']); EB = np.array([EBt[m]['E'] for m in ids], float)
    Eb_B = boot_E(cfg, out, ids, t, L, A['truth'], B, np.random.default_rng(stream(cfg, 'analysis_EB', zoo)))
    rngS = np.random.default_rng(stream(cfg, 'analysis_EB', zoo, 'ranks'))
    Gp = np.flatnonzero(np.isfinite(A['S2A']) & np.isfinite(EB) & np.isfinite(S1))
    Gs = np.flatnonzero(np.isfinite(S2B) & np.isfinite(EB) & np.isfinite(S1))
    rP_b, _ = rank_boot(np.tile(A['S2A'], (B, 1)), S1, Eb_B, Gp, rngS); rS_b, _ = rank_boot(S2b, S1, Eb_B, Gs, rngS)
    bothE = np.flatnonzero(np.isfinite(E) & np.isfinite(EB))
    rho_SS = spearman(A['S2A'][both], S2B[both]) if len(both) >= 3 else float('nan')
    rho_EE = spearman(E[bothE], EB[bothE]) if len(bothE) >= 3 else float('nan')
    att = float(rho_B / np.sqrt(rho_SS * rho_EE)) if np.isfinite(rho_SS) and np.isfinite(rho_EE) and rho_SS > 0 and rho_EE > 0 else float('nan')
    secondary = dict(
        n_E128_B_finite=int(np.isfinite(EB).sum()), E128_B_missing=[ids[i] for i in np.flatnonzero(~np.isfinite(EB))],
        rho_prime_S2A_E128B=spearman(A['S2A'][Gp], EB[Gp]) if len(Gp) >= 3 else float('nan'), rho_prime_ci=ci(rP_b, cfg['analysis']['ci']), n_prime=int(len(Gp)),
        rho_same_B_S2B_E128B=spearman(S2B[Gs], EB[Gs]) if len(Gs) >= 3 else float('nan'), rho_same_B_ci=ci(rS_b, cfg['analysis']['ci']), n_same_B=int(len(Gs)),
        rho_same_A_S2A_E128A=rho_A, test_retest_S2=rho_SS, test_retest_E128=rho_EE, n_test_retest_E128=int(len(bothE)),
        attenuation_corrected_rho_B=att, E128_B_minus_E128_A=_desc(EB - E),
        rho_S1_E128B=spearman(S1[Gs], EB[Gs]) if len(Gs) >= 3 else float('nan'))
    res = dict(zoo=zoo, n_models=len(ids), gate_set=[ids[i] for i in G], n_gate_set=int(len(G)), n_outside_gate_set=int(n_out),
               n_unresolved_B=int(np.sum(~np.isfinite(S2B))), unresolved_B=[ids[i] for i in np.flatnonzero(~np.isfinite(S2B))],
               complete=complete, **lab,
               rho_B=rho_B, rho_B_ci=ciB, rho_S1=rho_S1, rho_S1_ci=ci(r1_b, cfg['analysis']['ci']),
               rho_B_minus_S1=rho_B - rho_S1, rho_B_minus_S1_ci=ciD,
               rho_A_same_set=rho_A, rho_A_ci=ci(rA_b, cfg['analysis']['ci']), rho_B_ci_S2_fixed=ci(rB_fixed, cfg['analysis']['ci']),
               descriptive=dict(
                   test_retest=dict(spearman_S2A_S2B=spearman(A['S2A'][both], S2B[both]) if len(both) >= 3 else None, n=int(len(both)),
                                    diff_S2B_minus_S2A=_desc(S2B - A['S2A']), log_ratio=_desc(np.log(S2B / A['S2A'])),
                                    sd_S2A_between_models=float(np.nanstd(A['S2A'][both], ddof=1)) if len(both) > 1 else None),
                   E64_B_minus_E64_A=_desc(dE64), E64_boot_sd_A_mean=float(np.nanmean(A['E64A_sd'])), E64_boot_sd_B_mean=float(np.nanmean(sdB)),
                   E64_diff_z=_desc(dE64 / np.sqrt(A['E64A_sd'] ** 2 + sdB ** 2)),
                   c0_B_minus_c0_A=_desc(c0B - A['c0A']), amp_B_over_amp_A=_desc(ampB / A['ampA']),
                   regret_top1_S2B=r_top, regret_all_S2B=r_all,
                   random_mean_ratio=float(np.mean(E[G]) / np.min(E[G])) if len(G) and np.min(E[G]) > 0 else None,
                   subset_natural_existing=dict(n=int(len(nat)), rho_B=spearman(S2B[nat], E[nat]), rho_A=spearman(A['S2A'][nat], E[nat]), rho_S1=spearman(S1[nat], E[nat])),
                   subset_interventions=dict(n=int(len(itv)), rho_B=spearman(S2B[itv], E[itv]), rho_A=spearman(A['S2A'][itv], E[itv]), rho_S1=spearman(S1[itv], E[itv])),
                   U4_term_only=dict(rho_B=spearman(S2B_dU[G], E[G]), rho_A=spearman(A['S2A_dU'][G], E[G])),
                   amplitude_term_only=dict(rho_B=spearman(S2B_dM[G], E[G]), rho_A=spearman(A['S2A_dM'][G], E[G])),
                   a3_scores_lock_ok=A['a3_scores_lock_ok']),
               secondary_E128_B=secondary,
               provenance=dict(truth_sha256=A['truth_sha256'], results_sha256=A['results_sha256'], E128_recomputed_equal=True),
               models={m: dict(kind=kinds[m], S1=float(S1[i]), S2_A=float(A['S2A'][i]), S2_B=float(S2B[i]), E128_A=float(E[i]), E128_B=float(EB[i]),
                               E64_A=float(A['E64A'][i]), E64_B=float(E64B[i]), c0_A=float(A['c0A'][i]), c0_B=float(c0B[i]),
                               amp_A=float(A['ampA'][i]), amp_B=float(ampB[i]), S2_B_boot_sd=float(np.nanstd(S2b[:, i])) if np.isfinite(S2b[:, i]).sum() > 1 else None)
                       for i, m in enumerate(ids)})
    return res


def main(cfg, out, t):
    if role() != 'analysis':
        raise PermissionError('analysis must run with role analysis')
    if t != cfg['target']:
        raise ValueError(t)
    root = out.parent; st = root / 'state'; fs = out / f'scores_{t}.json'; lock = st / f'scores_{t}.done'
    if not fs.exists():
        raise FileNotFoundError(f'scores_{t}.json missing')
    if not lock.exists():
        raise FileNotFoundError(f'scores lock {lock} missing: refuse to read E128_A without a locked S2_B file')
    want = json.loads(lock.read_text()).get('lock_sha256')
    if not want or want != sha256(fs):
        raise ValueError(f'scores_{t}.json does not match its lock')
    sB = load_json(fs); rng = np.random.default_rng(stream(cfg, 'analysis', t))
    res = dict(config=cfg['name'], target=t, scores_lock=want, stream=cfg.get('stream', 'a3c'), zoos={})
    for zoo in active_zoos(cfg):
        res['zoos'][zoo] = zoo_analysis(cfg, out, zoo, t, sB, rng)
    p = res['zoos']['a3']
    res['verdict'] = dict(A3c_1=p['A3c_1'], A3c_2=p['A3c_2'], status=p['status'], primary_zoo='a3')
    save_json(root / f'results_{t}.json', res)
    return res
