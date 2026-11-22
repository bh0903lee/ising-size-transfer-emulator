"""Final analysis of the natural-variation recalibration (role 'analysis'; the only job of this study that reads E128_A, the
held-out zoo results or large-size truth).

ESTIMATION, not a gate (pre-registered). Set N = the 16 natural models of the held-out zoo. Calibration A = the held-out
zoo's own calibration (stream 'a3'); calibration B = this recalibration (stream 'a3p', everything from the L16 wide curve on re-drawn).
  primary    rho_EE = Spearman(E128_A, E128_B) on the models with both finite, with a bootstrap 95% CI, and the one-way
             variance decomposition of E128 over (model, calibration): within-model variance s_w^2 = mean_j (E_B - E_A)^2 / 2,
             between-model variance s_b^2 = var_j(mean of A, B) - s_w^2 / 2 (may be <= 0), ICC = s_b^2 / (s_b^2 + s_w^2).
  reading    cfg['reading']: rho_EE < close_below (0.30) -> CLOSE; rho_EE >= open_from (0.40) -> OPEN; else INDETERMINATE;
             INCOMPLETE if fewer than min_models (14) models have both E128 or any planned job is missing.
  secondary  rho(S2_A, S2_B); cross rho(S2_B, E128_A), rho(S2_A, E128_B) and their mean; same-calibration rho(S2_A, E128_A),
             rho(S2_B, E128_B); rho(S1, E128_A), rho(S1, E128_B); cross minus S1 (descriptive, NO pass/fail); term-only
             versions; E64 / c0 / amplitude reproducibility; per-variant summary.
Bootstrap (cfg['analysis']['bootstrap_rank'] draws): models resampled with replacement; per draw the truth chains are
resampled ONCE and shared by E128_A and E128_B of all models (the truth is the same data in both), prediction chains of A
and of B are resampled per cell independently (stratified, calib.boot_idx); S2_B from its own L24 rollout chains (as in zoo_recal);
S2_A and S1 fixed. All CIs are conditional on the single draws of calibrations A and B.
E128_A is recomputed from the held-out zoo's eval files and must equal the held-out zoo's results_NN.json (1e-12).
Zoo keys / stream labels: 'a3' = primary zoo, 'a3b' = held-out zoo, 'a3p' = this study."""
import json, math, warnings
import numpy as np
from .common import C, load_json, save_json, sha256, p3path, stream, role
from .jobs import models, zoo_cfg
from .scores import s2_inputs
from zoo_primary.analysis import spearman, ci, errors_table, load_truth, load_pred, cell_errors, agg
from zoo_primary.scores import score_S2
from zoo_primary.jobs import truth_dir

warnings.filterwarnings('ignore', category=RuntimeWarning)


# ------------------------------------------------------------------------------------------------ pure statistics

def reading(rho_EE, n_both, complete, g):
    """Pre-registered reading of the primary estimate. g = cfg['reading']."""
    if not complete or n_both < g['min_models'] or not np.isfinite(rho_EE):
        return 'INCOMPLETE'
    if rho_EE < g['close_below']:
        return 'CLOSE'
    if rho_EE >= g['open_from']:
        return 'OPEN'
    return 'INDETERMINATE'


def var_decomp(EA, EB):
    """One-way decomposition over models with two calibrations each. Returns dict (variances in E128 units squared)."""
    EA, EB = np.asarray(EA, float), np.asarray(EB, float); n = len(EA)
    if n < 3:
        return dict(n=int(n), s_w2=float('nan'), s_b2=float('nan'), icc=float('nan'), s_w2_centred=float('nan'), icc_centred=float('nan'),
                    mean_shift=float('nan'), var_mean=float('nan'), pearson=float('nan'))
    d = EB - EA; mu = (EA + EB) / 2
    s_w2 = float(np.mean(d ** 2) / 2); s_w2c = float(np.var(d, ddof=1) / 2); vm = float(np.var(mu, ddof=1))
    s_b2 = vm - s_w2 / 2; s_b2c = vm - s_w2c / 2

    def icc(b, w):
        return float(b / (b + w)) if b + w > 0 else float('nan')
    return dict(n=int(n), s_w2=s_w2, s_b2=float(s_b2), icc=icc(s_b2, s_w2), s_w2_centred=s_w2c, s_b2_centred=float(s_b2c), icc_centred=icc(s_b2c, s_w2c),
                mean_shift=float(d.mean()), var_mean=vm, sd_within=float(np.sqrt(s_w2)), sd_between=float(np.sqrt(max(s_b2, 0.))),
                sd_A=float(np.std(EA, ddof=1)), sd_B=float(np.std(EB, ddof=1)), pearson=float(np.corrcoef(EA, EB)[0, 1]))


def boot_E_pair(dirA, dirB, ids, t, L, truth, B, rng):
    """([B, models] E_A, [B, models] E_B): one truth-chain resample per draw shared by both calibrations and all models;
    prediction chains of A and B resampled per cell independently (same scheme as zoo_primary.analysis.boot_E)."""
    PA = [load_pred(dirA, m, t, L) for m in ids]; PB = [load_pred(dirB, m, t, L) for m in ids]
    tm2, tm4 = truth['truth_m2c'], truth['truth_m4c']; nC, ch = tm2.shape
    out = [np.full((B, len(ids)), np.nan), np.full((B, len(ids)), np.nan)]
    for b in range(B):
        ti = np.stack([C.boot_idx(ch, 1, rng)[0] for _ in range(nC)])
        bt2, bt4 = np.take_along_axis(tm2, ti, -1), np.take_along_axis(tm4, ti, -1)
        for k, P in enumerate((PA, PB)):
            for j, p in enumerate(P):
                if p is None:
                    continue
                pc = p['m2c'].shape[-1]; pi = np.stack([C.boot_idx(pc, 1, rng)[0] for _ in range(nC)])
                rel, _ = cell_errors(np.take_along_axis(p['m2c'], pi, -1), np.take_along_axis(p['m4c'], pi, -1), float(p['amp']), p['valid'], bt2, bt4)
                out[k][b, j] = agg(rel)
    return out


def s2_boot(cfg, out, ids, t, B, rng):
    """[B, models] S2_B with the model's own L24 rollout chains resampled per cell (copy of zoo_recal.analysis.s2_boot)."""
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


def _sp(a, b, ix):
    ix = np.asarray(ix, int)
    return spearman(np.asarray(a)[ix], np.asarray(b)[ix]) if len(ix) >= 3 else float('nan')


def _desc(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else None, median=float(np.median(x)),
                min=float(x.min()), max=float(x.max()), max_abs=float(np.max(np.abs(x))))


def estimates(S1, S2A, S2B, EA, EB, ix):
    """All point statistics on the index set ix (models finite in everything used)."""
    r = dict(rho_EE=_sp(EA, EB, ix), rho_SS=_sp(S2A, S2B, ix),
             rho_S2B_EA=_sp(S2B, EA, ix), rho_S2A_EB=_sp(S2A, EB, ix), rho_S2A_EA=_sp(S2A, EA, ix), rho_S2B_EB=_sp(S2B, EB, ix),
             rho_S1_EA=_sp(S1, EA, ix), rho_S1_EB=_sp(S1, EB, ix))
    r['rho_cross_mean'] = float((r['rho_S2B_EA'] + r['rho_S2A_EB']) / 2); r['rho_same_mean'] = float((r['rho_S2A_EA'] + r['rho_S2B_EB']) / 2)
    r['rho_S1_mean'] = float((r['rho_S1_EA'] + r['rho_S1_EB']) / 2)
    r['cross_minus_S1_fwd'] = float(r['rho_S2B_EA'] - r['rho_S1_EA']); r['cross_minus_S1_rev'] = float(r['rho_S2A_EB'] - r['rho_S1_EB'])
    r['cross_minus_S1_mean'] = float(r['rho_cross_mean'] - r['rho_S1_mean'])
    r['rho_S2mean_Emean'] = _sp((np.asarray(S2A) + np.asarray(S2B)) / 2, (np.asarray(EA) + np.asarray(EB)) / 2, ix)
    r['rho_S1_Emean'] = _sp(S1, (np.asarray(EA) + np.asarray(EB)) / 2, ix)
    v = var_decomp(np.asarray(EA)[ix], np.asarray(EB)[ix])
    r.update(icc=v['icc'], icc_centred=v['icc_centred'], pearson_EE=v['pearson'])
    return r


# ------------------------------------------------------------------------------------------------ zoo inputs (analysis only)

def zoo_inputs(cfg, zoo, ids, t, L):
    """E128_A (recomputed and checked against the zoo's results file), S1, S2_A and calibration-A summaries (copy of
    zoo_recal.analysis.a3_inputs)."""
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
    if not np.all((np.isnan(E) & np.isnan(Eres)) | (np.abs(E - Eres) <= 1e-12)):
        raise ValueError(f'{zoo}: E128 recomputed from eval files differs from results file')
    S1 = np.array([res['models'][m]['S1'] for m in ids], float); S2A = np.array([res['models'][m]['S2'] for m in ids], float)
    sA = load_json(fs)['rows']
    dU = np.array([sA[m].get('S2_rms_dU') or np.nan for m in ids], float); dM = np.array([sA[m].get('S2_rms_dlogm2') or np.nan for m in ids], float)
    E64A, sdA, c0A, ampA = [], [], [], []
    for m in ids:
        e = load_json(mdir / f'ecal_{m}.json'); E64A.append(np.nan if e['E64'] is None else e['E64']); sdA.append(e['boot_sd']['E64'])
        c0A.append(load_json(mdir / f'wide_{m}.json')['c0']); a = sA[m].get('amp'); ampA.append(np.nan if a is None else a)
    md = {m['id']: m for m in zc['models']}
    return dict(zc=zc, mdir=mdir, truth=truth, truth_sha256=tsha, E=E, S1=S1, S2A=S2A, S2A_dU=dU, S2A_dM=dM, errs=errs,
                E64A=np.array(E64A, float), E64A_sd=np.array(sdA, float), c0A=np.array(c0A, float), ampA=np.array(ampA, float),
                complete=bool(all(errs[m]['present'] for m in ids)), scores_lock_ok=lock_ok,
                results_sha256=sha256(p3path(z['results'].format(target=t))), variant={m: md[m].get('variant') for m in ids})


def main(cfg, out, t):
    if role() != 'analysis':
        raise PermissionError('analysis must run with role analysis')
    if t != cfg['target']:
        raise ValueError(t)
    root = out.parent; st = root / 'state'; fs = out / f'scores_{t}.json'; lock = st / f'scores_{t}.done'
    if not fs.exists():
        raise FileNotFoundError(f'scores_{t}.json missing')
    if not lock.exists():
        raise FileNotFoundError(f'scores lock {lock} missing: refuse to read E128 without a locked S2_B file')
    want = json.loads(lock.read_text()).get('lock_sha256')
    if not want or want != sha256(fs):
        raise ValueError(f'scores_{t}.json does not match its lock')
    sB = load_json(fs); rows = sB['rows']; L = cfg['decision_size']; B = cfg['analysis']['bootstrap_rank']; lev = cfg['analysis']['ci']
    zoo = cfg['zoo_list'][0]; ids = [m for m, z in models(cfg) if z == zoo]
    if len(cfg['zoo_list']) != 1 or [m for m, _ in models(cfg)] != ids:
        raise ValueError('the natural-variation recalibration analyses exactly one zoo')
    A = zoo_inputs(cfg, zoo, ids, t, L)
    S1, S2A, EA = A['S1'], A['S2A'], A['E']
    S2B = np.array([rows[m]['S2_B'] for m in ids], float)
    dUB = np.array([rows[m].get('S2_B_rms_dU') or np.nan for m in ids], float); dMB = np.array([rows[m].get('S2_B_rms_dlogm2') or np.nan for m in ids], float)
    EBt = errors_table(cfg, out, ids, t, L, A['truth']); EB = np.array([EBt[m]['E'] for m in ids], float)
    both = np.flatnonzero(np.isfinite(EA) & np.isfinite(EB))
    G = np.flatnonzero(np.isfinite(EA) & np.isfinite(EB) & np.isfinite(S2A) & np.isfinite(S2B) & np.isfinite(S1))
    complete = bool(sB['all_complete'] and A['complete'] and all(rows[m]['complete_inputs'] for m in ids) and all(EBt[m]['present'] for m in ids))
    rho_EE = _sp(EA, EB, both); vd = var_decomp(EA[both], EB[both]); est = estimates(S1, S2A, S2B, EA, EB, G)
    # ---- bootstrap
    rng = np.random.default_rng(stream(cfg, 'analysis', t))
    EAb, EBb = boot_E_pair(A['mdir'], out, ids, t, L, A['truth'], B, rng)
    S2b = s2_boot(cfg, out, ids, t, B, np.random.default_rng(stream(cfg, 'analysis', t, 'S2B')))
    rm = np.random.default_rng(stream(cfg, 'analysis', t, 'models'))
    keys = list(est.keys()); bs = {k: np.full(B, np.nan) for k in keys}; bEE = np.full(B, np.nan); bvd = {k: np.full(B, np.nan) for k in ('icc', 'icc_centred', 's_w2', 's_b2')}
    bEE_models_only = np.full(B, np.nan)
    for b in range(B):
        ib = both[rm.integers(0, len(both), len(both))] if len(both) >= 3 else both
        bEE[b] = _sp(EAb[b], EBb[b], ib); bEE_models_only[b] = _sp(EA, EB, ib)
        v = var_decomp(EAb[b][ib], EBb[b][ib])
        for k in bvd:
            bvd[k][b] = v[k]
        ig = G[rm.integers(0, len(G), len(G))] if len(G) >= 3 else G
        e = estimates(S1, S2A, S2b[b], EAb[b], EBb[b], ig)
        for k in keys:
            bs[k][b] = e[k]
    # chain-noise part of the within-model variance: variance over draws of (E_B - E_A) / 2 with the model set fixed
    chain_w2 = float(np.nanmean(np.nanvar(EBb[:, both] - EAb[:, both], axis=0, ddof=1)) / 2) if len(both) else float('nan')
    chain_sd_A = float(np.nanmean(np.nanstd(EAb[:, both], axis=0, ddof=1))) if len(both) else float('nan')
    chain_sd_B = float(np.nanmean(np.nanstd(EBb[:, both], axis=0, ddof=1))) if len(both) else float('nan')
    E64B = np.array([np.nan if rows[m].get('E64_B') is None else rows[m]['E64_B'] for m in ids], float)
    sdB = np.array([rows[m].get('E64_B_boot_sd', np.nan) for m in ids], float)
    c0B = np.array([rows[m].get('c0_B', np.nan) for m in ids], float)
    ampB = np.array([np.nan if rows[m].get('amp_B') is None else rows[m]['amp_B'] for m in ids], float)
    dE64 = E64B - A['E64A']
    # per-variant (two seeds each): descriptive
    variants = {}
    for i, m in enumerate(ids):
        variants.setdefault(A['variant'][m], []).append(i)
    vtab = {v: dict(models=[ids[i] for i in ix], E128_A=[float(EA[i]) for i in ix], E128_B=[float(EB[i]) for i in ix],
                    mean_E128=float(np.nanmean(np.r_[EA[ix], EB[ix]]))) for v, ix in variants.items()}
    lab = reading(rho_EE, len(both), complete, cfg['reading'])
    res = dict(config=cfg['name'], target=t, zoo=zoo, stream=cfg.get('stream'), scores_lock=want, kind='estimation (no gate)',
               n_models=len(ids), n_both_E128=int(len(both)), n_all_finite=int(len(G)), complete=complete,
               missing_E128_B=[ids[i] for i in np.flatnonzero(~np.isfinite(EB))], unresolved_S2_B=[ids[i] for i in np.flatnonzero(~np.isfinite(S2B))],
               primary=dict(rho_EE=rho_EE, rho_EE_ci=ci(bEE, lev), rho_EE_ci_models_only=ci(bEE_models_only, lev), rho_EE_boot_sd=float(np.nanstd(bEE)),
                            P_boot_rho_EE_below_close=float(np.nanmean(bEE < cfg['reading']['close_below'])),
                            P_boot_rho_EE_at_least_open=float(np.nanmean(bEE >= cfg['reading']['open_from'])),
                            variance=vd, icc_ci=ci(bvd['icc'], lev), icc_centred_ci=ci(bvd['icc_centred'], lev),
                            s_w2_ci=ci(bvd['s_w2'], lev), s_b2_ci=ci(bvd['s_b2'], lev),
                            chain_noise_within_var=chain_w2, calibration_noise_within_var=float(vd['s_w2'] - chain_w2) if np.isfinite(vd['s_w2']) else float('nan'),
                            chain_sd_E128_A=chain_sd_A, chain_sd_E128_B=chain_sd_B, reading=lab),
               secondary=dict(point=est, ci={k: ci(bs[k], lev) for k in keys},
                              U4_term_only=dict(rho_S2B_EA=_sp(dUB, EA, G), rho_S2A_EB=_sp(A['S2A_dU'], EB, G), rho_S2A_EA=_sp(A['S2A_dU'], EA, G), rho_S2B_EB=_sp(dUB, EB, G), rho_SS=_sp(A['S2A_dU'], dUB, G)),
                              amplitude_term_only=dict(rho_S2B_EA=_sp(dMB, EA, G), rho_S2A_EB=_sp(A['S2A_dM'], EB, G), rho_S2A_EA=_sp(A['S2A_dM'], EA, G), rho_S2B_EB=_sp(dMB, EB, G), rho_SS=_sp(A['S2A_dM'], dMB, G)),
                              E128_B_minus_E128_A=_desc(EB - EA), S2_B_minus_S2_A=_desc(S2B - S2A), sd_S2A_between=float(np.nanstd(S2A, ddof=1)),
                              S2_variance=var_decomp(S2A[G], S2B[G]),
                              E64_B_minus_E64_A=_desc(dE64), E64_boot_sd_A_mean=float(np.nanmean(A['E64A_sd'])), E64_boot_sd_B_mean=float(np.nanmean(sdB)),
                              E64_diff_z=_desc(dE64 / np.sqrt(A['E64A_sd'] ** 2 + sdB ** 2)),
                              c0_B_minus_c0_A=_desc(c0B - A['c0A']), amp_B_over_amp_A=_desc(ampB / A['ampA']), variants=vtab),
               provenance=dict(truth_sha256=A['truth_sha256'], results_sha256=A['results_sha256'], E128_A_recomputed_equal=True, zoo_scores_lock_ok=A['scores_lock_ok']),
               models={m: dict(variant=A['variant'][m], S1=float(S1[i]), S2_A=float(S2A[i]), S2_B=float(S2B[i]), E128_A=float(EA[i]), E128_B=float(EB[i]),
                               E64_A=float(A['E64A'][i]), E64_B=float(E64B[i]), c0_A=float(A['c0A'][i]), c0_B=float(c0B[i]), amp_A=float(A['ampA'][i]), amp_B=float(ampB[i]),
                               cells128_A=A['errs'][m].get('rel'), cells128_B=EBt[m].get('rel'),
                               max_rank_rhat_B=EBt[m].get('max_rank_rhat'), min_bulk_ess_B=EBt[m].get('min_bulk_ess'),
                               E128_A_chain_sd=float(np.nanstd(EAb[:, i], ddof=1)), E128_B_chain_sd=float(np.nanstd(EBb[:, i], ddof=1))) for i, m in enumerate(ids)})
    save_json(root / f'results_{t}.json', res)
    return res
