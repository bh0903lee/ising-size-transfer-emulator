"""The quench study pilot (L <= 24, before any large-size job) and final analysis (the only job that reads the large-size truth).
Pre-registered. Method codes M1..M5 and their variants: legend in jobs.py. tc = the Tc-precision study in
reference/diag_tc_precision."""
import glob, json, math, time
from pathlib import Path
import numpy as np
from . import common as K
from . import jobs as JB, decide as D, kernels as KR, calib_b1 as CB, fits as F


# ------------------------------------------------------------------------------------------------ OOD (analysis only)

def ood_table(cfg, hist_merged, run, times_of_snaps):
    """Per snapshot time: (time, fraction of patches with zero merged training count, fraction with count < rare)."""
    rare = cfg['ood']['rare_count']; rows = []
    for i, t in enumerate(times_of_snaps):
        z, r = KR.ood_fraction(run['snap'][i], hist_merged, rare)
        rows.append([float(t), z, r])
    return rows


def hist_merged(out, seed):
    return KR.merged_counts(np.load(Path(out) / f'hist_s{seed}.npz')['hist'])


def ood_all(cfg, out):
    """OOD patch fractions against each seed's training patches: pilot size (small truth, M1 and M2 rollouts) and the large
    sizes (M1, M3 rollouts and the large truth). Missing histograms / runs are skipped and listed."""
    res, skipped = {}, []
    Le = cfg['pilot']['eval_size']
    for s in cfg['seeds']:
        if not (Path(out) / f'hist_s{s}.npz').exists():
            skipped.append(f'hist_s{s}'); continue
        hm = hist_merged(out, s); d = {}
        for task in cfg['tasks']:
            items = [(f'truth_{t}_{task}_L{Le}', f'tsq_{t}_{task}_L{Le}', 1) for t in cfg['targets']]
            items += [(f'{sim}_{task}_L{Le}', f'sroll_{sim}_{task}_L{Le}', 2) for sim in [f'e{s}a'] + [f'e{s}u{t}' for t in cfg['targets']]]
            for L in JB.task_cfg(cfg, task)['sizes']:
                items += [(f'{sim}_{task}_L{L}', f'lroll_{sim}_{task}_L{L}', JB.unit_of(CB.parse_sim(sim)[0])) for sim in (f'e{s}a', f'm{s}')]
                items += [(f'truth_{t}_{task}_L{L}', f'tlq_{t}_{task}_L{L}', 1) for t in cfg['targets']]
            for key, f, u in items:
                p = Path(out) / f'{f}.npz'
                if p.exists():
                    r = JB.load_run(p); d[key] = ood_table(cfg, hm, r, r['snap_steps'] * u)
                else:
                    skipped.append(f)
        res[str(s)] = d
    m1 = [row[1] for s in cfg['seeds'] for task in cfg['tasks'] for row in res.get(str(s), {}).get(f'e{s}a_{task}_L{Le}', [])]
    mx = max(m1) if m1 else float('nan')
    return dict(tables=res, skipped=sorted(set(skipped)), max_zero_fraction_M1_pilot_size=mx,
                ood_warning=bool(np.isfinite(mx) and mx > cfg['ood']['warn_zero_fraction']))


# ------------------------------------------------------------------------------------------------ pilot

def job_pilot(cfg, out):
    """Pilot on L <= 24 only (does not need the source replay). M1 (clock fitted on the pilot fit sizes with the fixed tc log
    amplitude as shift, exactly the M1 rule of the final analysis) and M2 (no calibration: T_in = T, no amplitude, clock 1) are evaluated
    against the small-size truth at the pilot evaluation size. STOP iff the seed-mean Q1 error of M1 exceeds that of M2 for
    the pilot target (or cannot be computed)."""
    p = cfg['pilot']; seeds = cfg['seeds']; Le = p['eval_size']; res = dict(fit_sizes=p['fit_sizes'], eval_size=Le, targets={})
    for target in cfg['targets']:
        tr = {L: JB.load_run(out / f'tsq_{target}_Q1_L{L}.npz') for L in sorted(set(p['fit_sizes'] + [Le]))}
        tc = {L: (tr[L]['t'][1:], JB.curve_q1(tr[L])[1:]) for L in tr}; truth = dict(logm2=tc[Le][1]); tt = tc[Le][0]
        rows = []
        for s in seeds:
            a, u = f'e{s}a', f'e{s}u{target}'; la = math.log(K.load_json(out / f'cal_{a}.json')['amp'][target])
            sa = {L: JB.load_run(out / f'sroll_{a}_Q1_L{L}.npz') for L in tr}; su = JB.load_run(out / f'sroll_{u}_Q1_L{Le}.npz')
            pairs = [(tc[L][0], tc[L][1], sa[L]['t'], JB.curve_q1(sa[L]), la) for L in p['fit_sizes']]
            ck = F.fit_clock(pairs, cfg['clock']['bounds'], cfg['clock']['n_grid'])
            pm1 = JB.sim_prediction('Q1', sa[Le], None, tt, ck['c'], la) if np.isfinite(ck['c']) else None
            pm2 = JB.sim_prediction('Q1', su, None, tt, 1.0, 0.0)
            rows.append(dict(seed=s, clock=ck, log_amp=la, E_M1=D.err_q1(pm1, truth) if pm1 else float('nan'), E_M2=D.err_q1(pm2, truth)))
        e1 = float(np.mean([r['E_M1'] for r in rows])); e2 = float(np.mean([r['E_M2'] for r in rows]))
        res['targets'][target] = dict(rows=rows, E_M1=e1, E_M2=e2, decision=D.pilot_decision(e1, e2))
    res['decision'] = res['targets'][p['target']]['decision']
    res['gate'] = res['decision'] if cfg.get('pilot_enforce', True) else 'GO'
    res['pilot_enforce'] = bool(cfg.get('pilot_enforce', True))
    K.save_json(out / 'pilot.json', res)


def pilot_gate(data):
    """True iff the pilot is done and its gate is GO (checked before every post-pilot job)."""
    f = Path(data) / 'pilot.json'
    if not f.exists():
        return False
    try:
        return json.loads(f.read_text()).get('gate') == 'GO'
    except ValueError:
        return False


# ------------------------------------------------------------------------------------------------ truth curves

def truth_curves(task, run, w=None):
    if task == 'Q1':
        return dict(logm2=JB.curve_q1(run, w)[1:])
    lR, lS = JB.curve_q2(run, w)
    return dict(logR=lR[1:], logS=lS[1:])


def half_runs(run):
    B = run['m'].shape[1] // 2; a, b = {}, {}
    for k, v in run.items():
        if k in ('m', 'S', 's0', 's1'):
            a[k] = v[:, :B]; b[k] = v[:, B:2 * B]
        else:
            a[k] = v; b[k] = v
    return a, b


# ------------------------------------------------------------------------------------------------ one target: point + paired bootstrap

def errors_of(cfg, pred, truth):
    """{(method, task, L, metric): family error}."""
    E = {}
    for (m, task, L), v in pred.items():
        for mk, fn in D.METRICS[task].items():
            E[(m, task, L, mk)] = D.family_error(v['per_seed'], truth[(task, L)], fn)
    return E


def member_errors(cfg, pred, truth):
    """Per-member (seed) errors of every family, for the seed spread (reported; not part of the SE)."""
    out = {}
    for (m, task, L), v in pred.items():
        for mk, fn in D.METRICS[task].items():
            out['|'.join(map(str, (m, task, L, mk)))] = [fn(p_, truth[(task, L)]) if p_ is not None else None for p_ in v['per_seed']]
    return out


def sd_valid(x, min_frac):
    """(bootstrap SD over the finite replicates, number of finite replicates); NaN if fewer than min_frac are finite."""
    x = np.asarray(x, float); ok = np.isfinite(x)
    if len(x) < 2 or ok.mean() < min_frac:
        return float('nan'), int(ok.sum())
    return float(np.std(x[ok], ddof=1)), int(ok.sum())


def analyse_target(cfg, out, target, rng):
    sims, lr, cals = JB.lroll_inputs(cfg, out, target)
    cfile = out / f'clock_{target}.json'; clocks = K.load_json(cfile)['clocks'] if cfile.exists() else {}
    mfile = out / f'm4_{target}.json'; m4fit = K.load_json(mfile) if mfile.exists() else None
    pfile = out / f'pred_{target}.json'
    pred = JB.predict_all(cfg, target, lr, cals, clocks, m4fit)
    dev = 0.
    if pfile.exists():     # the analysis must reproduce the locked predictions exactly
        locked = K.load_json(pfile)['predictions']
        for key, v in JB.jsonable(pred).items():
            for a, b in zip(v['per_seed'], locked[key]['per_seed']):
                if (a is None) != (b is None):
                    raise RuntimeError(f'prediction {key}: availability differs from the locked file')
                if a is not None:
                    for k in a:
                        x, y = np.asarray(a[k], float), np.asarray(b[k], float)
                        if x.shape != y.shape or not np.allclose(x, y, rtol=0, atol=1e-9, equal_nan=True):
                            raise RuntimeError(f'prediction {key}/{k} differs from the locked file')
                        dev = max(dev, float(np.nanmax(np.abs(x - y))) if x.size and np.any(np.isfinite(x)) else 0.)
    else:
        pred = {k: dict(per_seed=[None] * len(v['per_seed']), sims=v['sims']) for k, v in pred.items()}   # no locked prediction -> missing
    truth_runs, truth, floor = {}, {}, {}
    for task in cfg['tasks']:
        for L in JB.task_cfg(cfg, task)['sizes']:
            p = out / f'tlq_{target}_{task}_L{L}.npz'
            if p.exists():
                truth_runs[(task, L)] = JB.load_run(p); truth[(task, L)] = truth_curves(task, truth_runs[(task, L)])
                h1, h2 = half_runs(truth_runs[(task, L)])
                floor[(task, L)] = {mk: fn(truth_curves(task, h1), truth_curves(task, h2)) for mk, fn in D.METRICS[task].items()}
            else:
                nt = cfg['tasks'][task]['n_t']
                truth[(task, L)] = dict(logm2=np.full(nt, np.nan)) if task == 'Q1' else dict(logR=np.full(nt, np.nan), logS=np.full((nt, L // 4), np.nan))
    missing_truth = [f'{t}|{L}' for (t, L) in truth if (t, L) not in truth_runs]
    E0 = errors_of(cfg, pred, truth); members = member_errors(cfg, pred, truth)
    # paired bootstrap: one resample of every run per replicate, shared by all methods; clocks and M4 refitted each time
    m4 = cfg['m4']; calsims = [s for s in sims if CB.calibrated(s)]
    tsq_c, sroll, _ = JB.small_inputs(cfg, out, target, calsims)
    m4runs = {(task, L): JB.load_run(out / f'tsq_{target}_{task}_L{L}.npz') for task, L in [('Q1', L) for L in m4['q1_sizes']] + [('Q2', m4['q2_size'])]
              if (out / f'tsq_{target}_{task}_L{L}.npz').exists()}
    have_m4 = m4fit is not None and len(m4runs) == len(m4['q1_sizes']) + 1

    def w_of(run):
        B = run['m'].shape[1]
        return np.bincount(rng.integers(0, B, B), minlength=B) / B
    boots = {k: [] for k in E0}
    for b in range(cfg['bootstrap'] if pfile.exists() else 0):
        wt = {k: w_of(r) for k, r in truth_runs.items()}; wq = {k: w_of(r) for k, r in tsq_c.items()}
        wm = {k: (wq[k] if k in wq else w_of(r)) for k, r in m4runs.items()}
        ws = {k: w_of(r) for k, r in sroll.items()}; wl = {k: w_of(r) for k, r in lr.items() if r is not None}
        tb = {k: (truth_curves(k[0], truth_runs[k], wt[k]) if k in truth_runs else truth[k]) for k in truth}
        cb = JB.fit_clocks(cfg, target, tsq_c, sroll, cals, wq, ws)
        mb = JB.m4_fit_all(cfg, {L: m4runs[('Q1', L)] for L in m4['q1_sizes']}, m4runs[('Q2', m4['q2_size'])],
                           w1={L: wm[('Q1', L)] for L in m4['q1_sizes']}, w2=wm[('Q2', m4['q2_size'])], warm=m4fit) if have_m4 else None
        pb = JB.predict_all(cfg, target, lr, cals, cb, mb, weights=wl)
        for k, v in errors_of(cfg, pb, tb).items():
            boots[k].append(v)
    B_ = {k: np.array(v, float) for k, v in boots.items()}; mf = cfg['decision']['min_valid_frac']
    comp = {}
    for (m, task, L, mk) in E0:
        if m not in D.REPORT_RIVALS:
            continue
        for ref in ('M1', 'M1fs', 'M1v2'):   # rivals M3fs / M5fs appear only as reported rows (REPORT_RIVALS excludes them)
            if (ref, task, L, mk) not in E0:
                continue
            delta = E0[(m, task, L, mk)] - E0[(ref, task, L, mk)]
            se, nv = sd_valid(B_[(m, task, L, mk)] - B_[(ref, task, L, mk)], mf) if len(B_[(m, task, L, mk)]) else (float('nan'), 0)
            comp[f'{ref}|{m}|{task}|{L}|{mk}'] = dict(delta=float(delta), se=se, n_valid=nv, cls=D.classify(delta, se, cfg['decision']['n_se']))
    se_of = {'|'.join(map(str, k)): sd_valid(v, mf)[0] if len(v) else float('nan') for k, v in B_.items()}
    seed_sd = {k: (float(np.std([x for x in v if x is not None], ddof=1)) if sum(x is not None for x in v) > 1 else None) for k, v in members.items()}
    return dict(target=target, errors={'|'.join(map(str, k)): v for k, v in E0.items()}, error_se=se_of, member_errors=members, seed_sd=seed_sd,
                comparisons=comp, noise_floor={f'{t}|{L}': v for (t, L), v in floor.items()}, missing_truth=missing_truth,
                missing_inputs=dict(pred=not pfile.exists(), clock=not cfile.exists(), m4=m4fit is None),
                locked_prediction_max_dev=dev, clocks=clocks, n_boot=len(next(iter(boots.values()), [])),
                truth_curves={f'{t}|{L}': {k: np.asarray(v).tolist() for k, v in c.items()} for (t, L), c in truth.items()},
                missing_rollouts=sorted(f'{s}|{t}|{L}' for (s, t, L), r in lr.items() if r is None))


# ------------------------------------------------------------------------------------------------ verdicts, cost

def verdicts(cfg, per_target):
    dec = cfg['decision']; out = {}
    for name, task, L, metrics in (('B1-1', 'Q1', dec['q1_size'], ['Em']), ('B1-2', 'Q2', dec['q2_size'], ['ER', 'ES'])):
        keys = [(t, r, mk) for t in cfg['targets'] for r in D.RIVALS_B1 for mk in metrics]
        comps = [per_target[t]['comparisons'].get(f'M1|{r}|{task}|{L}|{mk}', dict(cls='missing', delta=np.nan, se=np.nan)) for t, r, mk in keys]
        out[name] = dict(verdict=D.verdict(comps, dec['holm_alpha']), classes={f'{t}|{r}|{mk}': c['cls'] for (t, r, mk), c in zip(keys, comps)},
                         holm_any_worse=D.holm_any_worse(comps, dec['holm_alpha']) if all(c['cls'] != 'missing' for c in comps) else None)
    return out


def cost_table(cfg, out):
    rows = {}
    for f in glob.glob(str(Path(out) / 'cost' / '*.json')):
        d = json.load(open(f)); j = d['job']; p = j.split('_')
        if p[0] in ('sroll', 'lroll', 'cal'):
            kind, seed, r, tg = CB.parse_sim(p[1])
            fam = {'a': 'M1', 'v': 'M1v2', 'u': 'M2'}[r] if kind == 'emu' else ('M3' if kind == 'm3' else 'M5')
        elif p[0] in ('rep', 'm3cur'):
            fam = 'M3'
        elif p[0] == 'tsq':
            fam = 'shared_small_truth'
        elif p[0] == 'm4':
            fam = 'M4'
        elif p[0] == 'tlq':
            fam = 'truth_eval'
        else:
            fam = 'other'
        x = rows.setdefault(fam, dict(jobs=0, wall_s=0., chain_sweeps=0, site_sweeps=0))
        x['jobs'] += 1; x['wall_s'] += d['wall_s']; x['chain_sweeps'] += d.get('chain_sweeps', 0); x['site_sweeps'] += d.get('site_sweeps', 0)
    return rows


def main(cfg, out):
    out = Path(out); lk = JB.verify_lock(cfg, out)          # nothing of the truth is read before this point
    rng = K.np_rng(cfg, 'analysis_boot')
    per_target = {t: analyse_target(cfg, out, t, rng) for t in cfg['targets']}
    v = verdicts(cfg, per_target)
    pl = K.load_json(out / 'pilot.json') if (out / 'pilot.json').exists() else None
    res = dict(config=cfg['name'], lock_time_utc=lk['time_utc'], verdicts=v, targets=per_target, ood=ood_all(cfg, out),
               cost=cost_table(cfg, out), pilot=pl, finished_utc=time.strftime('%F %T', time.gmtime()))
    K.save_json(out.parent / 'results.json', res)
    return res
